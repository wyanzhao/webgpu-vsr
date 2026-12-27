/**
 * Unit and Dawn/Metal GPU tests for the Chrome WebNN Apple Neural Engine VSR backend:
 * - ane_backend.ts: API discovery, KRSC->OIHW transposition, U-Net graph topology,
 *   Neural Engine selection probe, depth-3 ring + BYOB outputTarget, context loss, factory caching;
 * - ComposedPipeline ANE mode on Dawn/Metal: WGSL bridge compilation, bit-exact x0 pack and
 *   PLANAR_D3 direct head read (zero unpack, zero cat0, MAP_WRITE BYOB upload, fused fold_pack)
 *   against the WebGPU ComposedPipeline (SDR and TrueHDR), sharpness=0 bypass;
 * - VideoSRSession ANE scheduler: synchronous VideoFrame.close() (maxOpen === 0), depth-3 VFG-OFF
 *   and depth-3 VFG-ON with real-frame prefetch, epoch invalidation on seek/pause/detach,
 *   manual backend pinning, automatic mode fallback, amortized
 *   ANE timing, retry on toggle, telemetry validation, and HUD formatting.
 */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ANE_FOLDED_STRIP_CHANNELS,
  ANE_PIPELINE_DEPTH,
  ANE_UNFOLDED_STRIP_CHANNELS,
  AneUnavailableError,
  buildUnetGraph,
  createWebNnUnet,
  defaultAneNetworkFactory,
  getWebNnApi,
  krscToOihw,
  krscToOihwSliced,
  probeNeuralEngine,
  resetNeuralEngineProbeForTests,
  type AneNetwork,
  type MLContextLike,
  type MLGraphBuilderLike,
  type MLGraphLike,
  type MLOperandDescriptorLike,
  type MLOperandLike,
  type MLTensorDescriptorLike,
  type MLTensorLike,
  type WebNnApi,
} from '../../src/pipeline/ane_backend';
import {
  buildIngestBlitShader,
  ComposedPipeline,
  type AnePipeSlot,
  type AneSourceSlot,
  type ComposedPipelineConfig,
} from '../../src/pipeline/composed_pipeline';
import { VsrPipeline } from '../../src/pipeline/vsr_pipeline';
import type { GpuContext, ModelId } from '../../src/pipeline/types';
import { GpuDeviceManager } from '../../src/pipeline/device';
import { GpuSessionFactory, type SessionAneStage, type SessionPipeline } from '../../src/content/session';
import type { VideoSessionContext } from '../../src/content/index';
import { EligibilityLatches } from '../../src/content/eligibility';
import { defaultSiteRule } from '../../src/content/site_rules';
import { formatHudLines } from '../../src/content/hud';
import { isSessionTelemetry, isUserSettings, type SessionTelemetry, type VideoReport } from '../../src/shared/messages';
import { defaultSettings, type UserSettings } from '../../src/shared/settings';
import { MODEL_CHANNELS, UNFOLDED_HEAD_OUT, type WeightBundle } from '../../src/weights/types';
import { createTrueHdrBundle, type TrueHdrBundle, type TrueHdrManifest } from '../../src/weights/truehdr_loader';
import { createVfgWeightBundle, type VfgWeightBundle, type VfgWeightManifest } from '../../src/weights/vfg_loader';
import { nodeBundle, nodeGpuContext } from '../harness/node_gpu';
import { FakeEnv, FakeNode } from './fake_dom';

const WEIGHTS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'public', 'weights');

// ---------------------------------------------------------------------------------------------
// Fake WebNN implementation for unit tests
// ---------------------------------------------------------------------------------------------

interface RecordedOp {
  op: string;
  options?: unknown;
}

class FakeWebNnHarness {
  readonly contexts: Array<{
    deviceType: 'npu' | 'gpu' | 'cpu';
    destroyed: boolean;
    tensorsDestroyed: number;
    dispatches: number;
    lose: (info?: { message?: string }) => void;
  }> = [];
  private readonly made: MLContextLike[] = [];
  readonly ops: RecordedOp[] = [];
  /** Output returned per deviceType on dispatch+readTensor. */
  outputFor: (deviceType: 'npu' | 'gpu' | 'cpu', input: Uint16Array) => Uint16Array = (_dev, input) => input.slice();
  failBuild = false;
  /** Placement reported by compiled graphs; undefined where the browser does not report it. */
  devicesFor: (deviceType: 'npu' | 'gpu' | 'cpu', build: number) => string[] | undefined = () => undefined;
  private builds = 0;
  byobUnsupported = false;
  byobReads = 0;

  api(): WebNnApi {
    return {
      createContext: async ({ deviceType }) => {
        let loseFn!: (info?: { message?: string }) => void;
        const lost = new Promise<unknown>((r) => {
          loseFn = r;
        });
        const rec = { deviceType, destroyed: false, tensorsDestroyed: 0, dispatches: 0, lose: loseFn };
        this.contexts.push(rec);
        const buffers = new Map<MLTensorLike, Uint16Array>();
        const ctx: MLContextLike = {
          lost,
          createTensor: async (desc: MLTensorDescriptorLike) => {
            const count = desc.shape.reduce((a, b) => a * b, 1);
            const t: MLTensorLike = {
              destroy: () => {
                rec.tensorsDestroyed++;
              },
            };
            buffers.set(t, new Uint16Array(count));
            return t;
          },
          writeTensor: (tensor, data) => {
            const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            const copy = new Uint16Array(bytes.slice().buffer);
            buffers.set(tensor, copy);
          },
          dispatch: (_graph: MLGraphLike, inputs, outputs) => {
            rec.dispatches++;
            const inTensor = Object.values(inputs)[0]!;
            const outTensor = Object.values(outputs)[0]!;
            const inData = buffers.get(inTensor) ?? new Uint16Array(0);
            const existing = buffers.get(outTensor)!;
            const produced = this.outputFor(deviceType, inData);
            if (produced.length === existing.length) {
              buffers.set(outTensor, produced);
            } else {
              const resized = new Uint16Array(existing.length);
              resized.set(produced.subarray(0, Math.min(produced.length, existing.length)));
              buffers.set(outTensor, resized);
            }
          },
          readTensor: async (tensor, outputData) => {
            const buf = buffers.get(tensor)!;
            if (outputData !== undefined) {
              if (this.byobUnsupported) throw new TypeError('BYOB readTensor not supported');
              this.byobReads++;
              const dst = new Uint8Array(outputData.buffer, outputData.byteOffset, outputData.byteLength);
              dst.set(new Uint8Array(buf.buffer, buf.byteOffset, Math.min(buf.byteLength, dst.byteLength)));
              return undefined;
            }
            return buf.slice().buffer;
          },
          destroy: () => {
            rec.destroyed = true;
          },
        };
        this.made.push(ctx);
        return ctx;
      },
      createGraphBuilder: (context): MLGraphBuilderLike => {
        const { deviceType } = this.contexts[this.made.indexOf(context)]!;
        const makeOp = (op: string, options?: unknown): MLOperandLike => {
          this.ops.push({ op, options });
          return { op };
        };
        return {
          input: (_name: string, desc: MLOperandDescriptorLike) => makeOp('input', desc),
          constant: (desc: MLOperandDescriptorLike) => makeOp('constant', desc),
          conv2d: (_i, _f, options) => makeOp('conv2d', options),
          elu: (_i, options) => makeOp('elu', options),
          add: () => makeOp('add'),
          mul: () => makeOp('mul'),
          sigmoid: () => makeOp('sigmoid'),
          averagePool2d: (_i, options) => makeOp('averagePool2d', options),
          resample2d: (_i, options) => makeOp('resample2d', options),
          concat: (_inputs, axis) => makeOp('concat', { axis }),
          build: async () => {
            if (this.failBuild) throw new Error('simulated WebNN build failure');
            return { devices: this.devicesFor(deviceType, this.builds++) };
          },
        };
      },
    };
  }
}

// ---------------------------------------------------------------------------------------------
// ane_backend.ts tests
// ---------------------------------------------------------------------------------------------

describe('ane_backend', () => {
  afterEach(() => {
    resetNeuralEngineProbeForTests();
  });

  it('getWebNnApi returns null when navigator.ml or MLGraphBuilder is missing', () => {
    expect(getWebNnApi({})).toBeNull();
    expect(getWebNnApi({ navigator: {} })).toBeNull();
    expect(getWebNnApi({ navigator: { ml: { createContext: async () => ({}) } } })).toBeNull();
    expect(
      getWebNnApi({
        navigator: { ml: { createContext: async () => ({}) } },
        MLGraphBuilder: class {},
      }),
    ).not.toBeNull();
  });

  it('krscToOihw transposes [K, R, S, C] to [K, C, R, S] bit-identically and rejects bad length', () => {
    const [K, R, S, C] = [2, 3, 2, 4];
    const krsc = new Uint16Array(K * R * S * C);
    for (let i = 0; i < krsc.length; i++) krsc[i] = 0x3000 + i;
    const oihw = krscToOihw(krsc, K, R, S, C);
    for (let k = 0; k < K; k++) {
      for (let r = 0; r < R; r++) {
        for (let s = 0; s < S; s++) {
          for (let c = 0; c < C; c++) {
            expect(oihw[((k * C + c) * R + r) * S + s]).toBe(krsc[((k * R + r) * S + s) * C + c]);
          }
        }
      }
    }
    expect(() => krscToOihw(krsc.subarray(0, 4), K, R, S, C)).toThrow(/expected/);

    // krscToOihwSliced keeps only selected input channels bit-identically.
    const keep = [0, 2];
    const sliced = krscToOihwSliced(krsc, K, R, S, C, keep);
    expect(sliced.length).toBe(K * keep.length * R * S);
    for (let k = 0; k < K; k++) {
      for (let r = 0; r < R; r++) {
        for (let s = 0; s < S; s++) {
          for (let ci = 0; ci < keep.length; ci++) {
            expect(sliced[((k * keep.length + ci) * R + r) * S + s]).toBe(krsc[((k * R + r) * S + s) * C + keep[ci]!]);
          }
        }
      }
    }
  });

  it('buildUnetGraph strips zero input channels for low (12->d3) and fuses sr_2x+sigmoid for high (3->12 residual)', async () => {
    const bundleLow = await nodeBundle('low');
    const h = new FakeWebNnHarness();
    const ctx = await h.api().createContext({ deviceType: 'npu' });
    const b = h.api().createGraphBuilder(ctx);
    const builtLow = buildUnetGraph(b, bundleLow, { width: 32, height: 32 });

    expect(builtLow.inputChannels).toBe(ANE_FOLDED_STRIP_CHANNELS.length);
    expect(builtLow.outputChannels).toBe(MODEL_CHANNELS.low[0]);
    expect(builtLow.outputKind).toBe('d3');
    expect((h.ops[0]!.options as MLOperandDescriptorLike).shape).toEqual([1, 12, 32, 32]);
    const count = (ops: RecordedOp[], op: string) => ops.filter((o) => o.op === op).length;
    expect(count(h.ops, 'input')).toBe(1);
    expect(count(h.ops, 'conv2d')).toBe(31); // 5*3 encoder + 4*4 decoder
    expect(count(h.ops, 'elu')).toBe(22); // 5*2 encoder + 4*3 decoder
    expect(count(h.ops, 'add')).toBe(9); // 5 encoder + 4 decoder RBs
    expect(count(h.ops, 'averagePool2d')).toBe(4);
    expect(count(h.ops, 'resample2d')).toBe(4);
    expect(count(h.ops, 'concat')).toBe(4);
    const convsWithBias = h.ops.filter((o) => o.op === 'conv2d' && Boolean((o.options as { bias?: unknown })?.bias)).length;
    expect(convsWithBias).toBe(22); // 9 biasless 1x1 skip projections

    // Unfolded high model: 3-ch stripped input, sr_2x head (2 convs + elu) + mul(2) + sigmoid -> 12-ch residual T.
    const bundleHigh = await nodeBundle('high');
    const hHigh = new FakeWebNnHarness();
    const ctxHigh = await hHigh.api().createContext({ deviceType: 'npu' });
    const builtHigh = buildUnetGraph(hHigh.api().createGraphBuilder(ctxHigh), bundleHigh, { width: 32, height: 32 });
    expect(builtHigh.inputChannels).toBe(ANE_UNFOLDED_STRIP_CHANNELS.length);
    expect(builtHigh.outputChannels).toBe(UNFOLDED_HEAD_OUT);
    expect(builtHigh.outputKind).toBe('residual');
    expect((hHigh.ops[0]!.options as MLOperandDescriptorLike).shape).toEqual([1, 3, 32, 32]);
    expect(count(hHigh.ops, 'conv2d')).toBe(33); // 31 U-Net + 2 sr_2x head convs
    expect(count(hHigh.ops, 'elu')).toBe(23); // 22 U-Net + 1 sr_2x head ELU
    expect(count(hHigh.ops, 'mul')).toBe(1);
    expect(count(hHigh.ops, 'sigmoid')).toBe(1);
  });

  it('probeNeuralEngine distinguishes explicit ANE selection from identical Core ML .all fallback', async () => {
    const same = new FakeWebNnHarness();
    same.outputFor = () => new Uint16Array(32 * 96 * 96).fill(0x3c00);
    expect(await probeNeuralEngine(same.api())).toBe('not-selected');
    expect(same.contexts.every((c) => c.destroyed)).toBe(true);

    const diff = new FakeWebNnHarness();
    diff.outputFor = (dev) => {
      const a = new Uint16Array(32 * 96 * 96).fill(0x3c00);
      if (dev === 'npu') a[17] = 0x3c01;
      return a;
    };
    expect(await probeNeuralEngine(diff.api())).toBe('neural-engine');
    expect(diff.contexts.every((c) => c.destroyed)).toBe(true);
  });

  it('rejects npu graphs that Chrome compiled for the CPU, in the probe and in the network', async () => {
    const differs = (dev: string) => new Uint16Array(32 * 96 * 96).fill(dev === 'npu' ? 0x3c01 : 0x3c00);
    const bundle = await nodeBundle('low');
    const scope = (h: FakeWebNnHarness) => {
      const api = h.api();
      return {
        navigator: { ml: { createContext: api.createContext } },
        MLGraphBuilder: function (ctx: MLContextLike) { return api.createGraphBuilder(ctx); },
      };
    };

    // CPU output differs from GPU output, which alone looks like the Neural Engine.
    const cpu = new FakeWebNnHarness();
    cpu.outputFor = differs;
    cpu.devicesFor = () => ['cpu'];
    expect(await probeNeuralEngine(cpu.api())).toBe('not-placed');
    await expect(defaultAneNetworkFactory(scope(cpu))!(bundle, { width: 16, height: 16 })).rejects.toThrow(/did not compile the network for the NPU/);
    expect(cpu.contexts.every((c) => c.destroyed && c.dispatches === 0)).toBe(true);

    // The probe reaches the NPU, the network does not.
    resetNeuralEngineProbeForTests();
    const late = new FakeWebNnHarness();
    late.outputFor = differs;
    late.devicesFor = (dev, build) => [build < 2 ? dev : 'cpu'];
    await expect(defaultAneNetworkFactory(scope(late))!(bundle, { width: 16, height: 16 })).rejects.toThrow(/^Neural Engine unavailable: Chrome did not compile/);
    expect(late.contexts).toHaveLength(3);
    expect(late.contexts.every((c) => c.destroyed)).toBe(true);

    // Partial and unreported placements stay usable.
    for (const devices of [['cpu', 'npu'], [], undefined]) {
      const h = new FakeWebNnHarness();
      h.outputFor = differs;
      h.devicesFor = () => devices;
      expect(await probeNeuralEngine(h.api())).toBe('neural-engine');
      (await createWebNnUnet(h.api(), bundle, { width: 16, height: 16 })).destroy();
    }
  });

  it('releases every successful allocation if one WebNN tensor fails mid-pair', async () => {
    const api = new FakeWebNnHarness().api();
    const ctx = await api.createContext({ deviceType: 'npu' });
    const destroy = vi.fn();
    const close = vi.spyOn(ctx, 'destroy');
    let requested = 0;
    ctx.createTensor = async () => {
      if (++requested === 2) throw new Error('output allocation failed');
      await Promise.resolve();
      return { destroy };
    };
    api.createContext = async () => ctx;
    await expect(createWebNnUnet(api, await nodeBundle('low'), { width: 16, height: 16 }))
      .rejects.toThrow('output allocation failed');
    expect(destroy).toHaveBeenCalledTimes(requested - 1);
    expect(requested).toBe(6);
    expect(close).toHaveBeenCalledOnce();
  });

  it('createWebNnUnet runs depth-3 ring with BYOB + external outputTarget + fallback, reports context loss, and destroys resources', async () => {
    const bundle = await nodeBundle('low');
    const h = new FakeWebNnHarness();
    h.outputFor = (_dev, input) => new Uint16Array(MODEL_CHANNELS.low[0] * 16 * 16).fill(input[0] ?? 0x4200);
    const net = await createWebNnUnet(h.api(), bundle, { width: 16, height: 16 });
    expect(net.inputChannels).toBe(12);
    expect(net.outputChannels).toBe(MODEL_CHANNELS.low[0]);
    expect(ANE_PIPELINE_DEPTH).toBe(3);
    expect(net.maxConcurrency).toBe(ANE_PIPELINE_DEPTH);
    expect(net.synchronousWrite).toBe(true);

    const toU16 = (res: ArrayBufferView | ArrayBuffer): Uint16Array =>
      res instanceof ArrayBuffer ? new Uint16Array(res) : new Uint16Array(res.buffer, res.byteOffset, res.byteLength / 2);

    // Run all 3 ring slots concurrently, passing a caller-owned BYOB outputTarget on slot 2.
    const x0A = new Uint16Array(12 * 16 * 16).fill(0x4200);
    const x0B = new Uint16Array(12 * 16 * 16).fill(0x4400);
    const x0C = new Uint16Array(12 * 16 * 16).fill(0x4600);
    const externalTarget = new Uint8Array(MODEL_CHANNELS.low[0] * 16 * 16 * 2);
    await expect(net.run(x0A, 3)).rejects.toThrow('Invalid ANE tensor slot');
    const [rawA, rawB, rawC] = await Promise.all([
      net.run(x0A, 0),
      net.run(x0B, 1),
      net.run(x0C, 2, externalTarget),
    ]);
    const d3A = toU16(rawA);
    const d3B = toU16(rawB);
    const d3C = toU16(rawC);
    expect(rawC).toBe(externalTarget);
    expect(d3A.length).toBe(MODEL_CHANNELS.low[0] * 16 * 16);
    expect(d3A[0]).toBe(0x4200);
    expect(d3B[0]).toBe(0x4400);
    expect(d3C[0]).toBe(0x4600);
    expect(h.byobReads).toBe(3);

    // BYOB TypeError falls back cleanly to 1-arg readTensor.
    h.byobUnsupported = true;
    const d3Fallback = toU16(await net.run(x0A, 0, externalTarget));
    expect(d3Fallback[0]).toBe(0x4200);

    // Losing the context surfaces as AneUnavailableError on the next run.
    h.contexts[0]!.lose({ message: 'gpu process reset' });
    await Promise.resolve();
    await expect(net.run(x0A, 0)).rejects.toBeInstanceOf(AneUnavailableError);

    net.destroy();
    expect(h.contexts[0]!.destroyed).toBe(true);
    expect(h.contexts[0]!.tensorsDestroyed).toBe(2 * ANE_PIPELINE_DEPTH);
    await expect(net.run(x0A, 0)).rejects.toThrow(/after destroy/);
  });

  it('defaultAneNetworkFactory rejects with AneUnavailableError when flag is off and caches the probe', async () => {
    const bundle = await nodeBundle('low');
    const h = new FakeWebNnHarness();
    h.outputFor = () => new Uint16Array(32 * 96 * 96).fill(0x3c00);
    const api = h.api();
    const fakeScope = {
      navigator: { ml: { createContext: api.createContext } },
      MLGraphBuilder: class {
        constructor(ctx: MLContextLike) {
          return api.createGraphBuilder(ctx);
        }
      },
    };
    const factory = defaultAneNetworkFactory(fakeScope);
    expect(factory).not.toBeNull();
    await expect(factory!(bundle, { width: 16, height: 16 })).rejects.toThrow(/webnn-coreml-explicit-gpu-or-npu/);
    const contextsAfterFirst = h.contexts.length;
    await expect(factory!(bundle, { width: 16, height: 16 })).rejects.toThrow(/webnn-coreml-explicit-gpu-or-npu/);
    // Cached probe verdict: did not re-create probe contexts.
    expect(h.contexts.length).toBe(contextsAfterFirst);
  });
});

// ---------------------------------------------------------------------------------------------
// ComposedPipeline ANE mode on Dawn/Metal
// ---------------------------------------------------------------------------------------------

function bytesPerRow256(width: number, bpp: number): number {
  return Math.ceil((width * bpp) / 256) * 256;
}

function makeSceneTexture(device: GPUDevice, w: number, h: number): GPUTexture {
  const tex = device.createTexture({
    size: [w, h],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  const bpr = bytesPerRow256(w, 8);
  const padded = new Uint8Array(bpr * h);
  const row = new Float16Array(w * 4);
  const rowBytes = new Uint8Array(row.buffer);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = x * 4;
      row[i] = ((x * 7 + y * 3) % 255) / 255;
      row[i + 1] = ((x * 5 + y * 11) % 255) / 255;
      row[i + 2] = ((x * 13 + y * 2) % 255) / 255;
      row[i + 3] = 1;
    }
    padded.set(rowBytes, y * bpr);
  }
  device.queue.writeTexture({ texture: tex }, padded, { bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
  return tex;
}

async function readTextureBytes(device: GPUDevice, tex: GPUTexture, w: number, h: number, bpp: number): Promise<Uint8Array> {
  const bpr = bytesPerRow256(w, bpp);
  const staging = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const out = new Uint8Array(w * h * bpp);
    for (let y = 0; y < h; y++) out.set(raw.subarray(y * bpr, y * bpr + w * bpp), y * w * bpp);
    return out;
  } finally {
    staging.destroy();
  }
}

async function readGpuBuffer(device: GPUDevice, buf: GPUBuffer): Promise<Uint16Array> {
  const staging = device.createBuffer({ size: buf.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, buf.size);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Uint16Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return copy;
  } finally {
    staging.destroy();
  }
}

describe('ComposedPipeline ANE mode on Dawn/Metal', () => {
  let ctx: GpuContext;
  let bundleLow: WeightBundle;
  let bundleHigh: WeightBundle;
  let trueHdrBundle: TrueHdrBundle;
  let vfgBundle: VfgWeightBundle;

  beforeAll(async () => {
    ctx = await nodeGpuContext();
    bundleLow = await nodeBundle('low');
    bundleHigh = await nodeBundle('high');
    const thManifest = JSON.parse(readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.json'), 'utf8')) as TrueHdrManifest;
    const thBin = readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.bin'));
    trueHdrBundle = await createTrueHdrBundle(
      thManifest,
      thBin.buffer.slice(thBin.byteOffset, thBin.byteOffset + thBin.byteLength),
    );
    const vfgManifest = JSON.parse(readFileSync(join(WEIGHTS_DIR, 'vfg-small.json'), 'utf8')) as VfgWeightManifest;
    const vfgBin = readFileSync(join(WEIGHTS_DIR, 'vfg-small.bin'));
    vfgBundle = await createVfgWeightBundle(
      vfgManifest,
      vfgBin.buffer.slice(vfgBin.byteOffset, vfgBin.byteOffset + vfgBin.byteLength),
    );
  }, 60000);

  afterAll(() => {
    ctx.device.destroy();
  });

  it('bounds Medium to two matching device and staging slots with a spare source', async () => {
    const h = new FakeWebNnHarness();
    const pipe = new ComposedPipeline({
      vsr: true, trueHdr: false, vfg: false, vsrModel: 'medium', directSource: 'texture2d',
      vsrWeights: await nodeBundle('medium'),
      aneNetwork: (bundle, size, depth) => createWebNnUnet(h.api(), bundle, size, depth),
    });
    try {
      await pipe.initialize(ctx, 128, 96, 256, 192);
      expect(pipe.aneMaxConcurrency()).toBe(2);
      const mem = pipe.memoryBreakdown();
      expect(mem.filter(m => m.label.startsWith('composed-ane-src'))).toHaveLength(3);
      expect(mem.find(m => m.label === 'composed-ane-staging')?.bytes).toBe(16 + 2 * 2 * (12 + 32) * 64 * 48 * 2);
      await expect(pipe.aneRunNetwork(0, 2)).rejects.toThrow('invalid d3Slot');
    } finally {
      pipe.destroy();
    }
    expect(h.contexts[0]!.tensorsDestroyed).toBe(4);
  });

  it('compiles ane_fold_pack_folded and ane_fold_pack_unfolded bridge shaders cleanly', async () => {
    const cases = [
      { kind: 'ane_fold_pack_folded' as const, entryPoint: 'fold_pack_folded' },
      { kind: 'ane_fold_pack_unfolded' as const, entryPoint: 'fold_pack_unfolded' },
    ];
    for (const { kind, entryPoint } of cases) {
      const code = buildIngestBlitShader({ kind });
      ctx.device.pushErrorScope('validation');
      const module = ctx.device.createShaderModule({ label: kind, code });
      const info = await module.getCompilationInfo();
      expect(info.messages.filter((m) => m.type === 'error')).toEqual([]);
      const pipe = await ctx.device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
      expect(pipe).toBeTruthy();
      expect(await ctx.device.popErrorScope()).toBeNull();
    }
  });

  it('matches the WebGPU ComposedPipeline bit-identically when fed exact d3 (SDR and TrueHDR)', async () => {
    const [inW, inH, outW, outH] = [64, 36, 128, 72];
    const srcTex = makeSceneTexture(ctx.device, inW, inH);
    const srcView = srcTex.createView();

    // Reference GPU VSR run: capture exact cat0 after fold (x0) and after tb3B (d3).
    const refVsr = new VsrPipeline({
      model: 'low',
      storageFormat: ctx.storageFormat,
      weights: bundleLow,
      source: 'texture2d',
      output: 'canvas',
      sharpness: 0.5,
    });
    await refVsr.initialize(ctx.device, inW, inH, outW, outH);
    const plan = refVsr.memoryPlan!;
    const { width: w0, height: h0 } = plan.levels[0]!;
    const stride = plan.catStride[0]!;
    const k0 = MODEL_CHANNELS.low[0]!;
    const dummyCanvas = ctx.device.createTexture({
      size: [outW, outH],
      format: ctx.storageFormat,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const runStop = async (stopAfter: string): Promise<Uint16Array> => {
      const enc = ctx.device.createCommandEncoder();
      refVsr.encodeFrame(enc, { kind: 'texture2d', view: srcView }, { kind: 'canvas', view: dummyCanvas.createView() }, undefined, stopAfter);
      ctx.device.queue.submit([enc.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();
      return readGpuBuffer(ctx.device, refVsr.activationBuffer('cat0')!);
    };
    const refCat0Fold = await runStop('fold');
    const refCat0D3 = await runStop('tb3B');
    const expectedX0 = new Uint16Array(ANE_FOLDED_STRIP_CHANNELS.length * w0 * h0);
    const exactD3 = new Uint16Array(k0 * w0 * h0);
    const plane = w0 * h0;
    for (let px = 0; px < plane; px++) {
      for (let ci = 0; ci < ANE_FOLDED_STRIP_CHANNELS.length; ci++) {
        expectedX0[ci * plane + px] = refCat0Fold[px * stride + ANE_FOLDED_STRIP_CHANNELS[ci]!]!;
      }
      for (let c = 0; c < k0; c++) exactD3[c * plane + px] = refCat0D3[px * stride + c]!;
    }
    refVsr.destroy();
    dummyCanvas.destroy();

    for (const trueHdr of [false, true]) {
      const fmt = trueHdr ? 'rgba16float' : ctx.storageFormat;
      const bpp = trueHdr ? 8 : 4;
      const gpuOut = ctx.device.createTexture({
        size: [outW, outH],
        format: fmt,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      const aneOut = ctx.device.createTexture({
        size: [outW, outH],
        format: fmt,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      });

      const baseCfg: ComposedPipelineConfig = {
        vsr: true,
        trueHdr,
        vfg: false,
        vsrModel: 'low',
        vsrSharpness: 0.5,
        directSource: 'texture2d',
        vsrWeights: bundleLow,
        trueHdrWeights: trueHdr ? trueHdrBundle : undefined,
        trueHdrNetSizeOverride: trueHdr ? { netW: 32, netH: 16 } : undefined,
      };
      const gpuPipe = new ComposedPipeline(baseCfg);
      await gpuPipe.initialize(ctx, inW, inH, outW, outH);
      const encGpu = ctx.device.createCommandEncoder();
      gpuPipe.encodeDirect(encGpu, srcView, gpuOut.createView());
      ctx.device.queue.submit([encGpu.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();

      let sawX0: Uint16Array | null = null;
      let sawByobTarget = false;
      let netDestroyed = false;
      const anePipe = new ComposedPipeline({
        ...baseCfg,
        paceAne: !trueHdr,
        aneNetwork: async (_bundle, level0): Promise<AneNetwork> => ({
          level0,
          inputChannels: ANE_FOLDED_STRIP_CHANNELS.length,
          outputChannels: k0,
          maxConcurrency: 3,
          synchronousWrite: true,
          run: async (x0Buf, _slot = 0, outputTarget) => {
            const bytes = x0Buf instanceof ArrayBuffer ? new Uint8Array(x0Buf) : new Uint8Array(x0Buf.buffer, x0Buf.byteOffset, x0Buf.byteLength);
            sawX0 = new Uint16Array(bytes.slice().buffer);
            if (outputTarget && outputTarget.byteLength === exactD3.byteLength) {
              sawByobTarget = true;
              new Uint8Array(outputTarget.buffer, outputTarget.byteOffset, outputTarget.byteLength).set(
                new Uint8Array(exactD3.buffer, exactD3.byteOffset, exactD3.byteLength),
              );
              return outputTarget;
            }
            return exactD3.slice();
          },
          destroy: () => {
            netDestroyed = true;
          },
        }),
      });
      expect(anePipe.aneMode).toBe(true);
      expect(anePipe.activeModelLabel()).toBe('rtx-vsr-low-ane');
      await anePipe.initialize(ctx, inW, inH, outW, outH);
      expect(anePipe.aneMaxConcurrency()).toBe(3);
      expect(anePipe.canResizeInPlace(inW, inH, outW, outH)).toBe(false);
      expect(anePipe.memoryBreakdown().some((m) => m.label === 'composed-ane-staging')).toBe(true);
      // PLANAR_D3 headOnly ANE mode skips allocating cat0 AND cat1..cat3/x4b4/mid in VsrPipeline!
      expect(anePipe.memoryBreakdown().some((m) => m.label === 'vsr-cat0')).toBe(false);
      expect(anePipe.memoryBreakdown().some((m) => m.label === 'vsr-cat1')).toBe(false);

      // Exercise fused ingest + aneEncodeFoldPack + BYOB MAP_WRITE upload + PLANAR_D3 head present.
      const encIn = ctx.device.createCommandEncoder();
      anePipe.aneIngest(encIn, srcView, 0);
      anePipe.aneEncodeFoldPack(encIn, 0, 2);
      ctx.device.queue.submit([encIn.finish()]);
      // Discard one job before presentation. Reusing the same mapped range must be safe.
      await anePipe.aneRunNetwork(0, 2, true, true);
      await anePipe.aneRunNetwork(0, 2, true, true);
      expect(sawByobTarget).toBe(true);
      const encOut = ctx.device.createCommandEncoder();
      const dest = trueHdr ? aneOut : anePipe.aneStagingTexture(2);
      anePipe.aneEncodePresent(encOut, 0, dest.createView(), undefined, 2);
      if (!trueHdr) {
        expect(anePipe.aneStagingTexture(2)).toBe(dest);
        expect(anePipe.memoryBreakdown().find(m => m.label === 'ane-output-2')?.bytes).toBe(outW * outH * bpp);
        encOut.copyTextureToTexture({ texture: dest }, { texture: aneOut }, [outW, outH]);
      }
      ctx.device.queue.submit([encOut.finish()]);
      anePipe.anePresented(2);
      await ctx.device.queue.onSubmittedWorkDone();

      // Packed x0 matches GPU fold bit-identically.
      expect(sawX0).not.toBeNull();
      expect(sawX0!.length).toBe(expectedX0.length);
      let x0Diffs = 0;
      for (let i = 0; i < expectedX0.length; i++) if (sawX0![i] !== expectedX0[i]) x0Diffs++;
      expect(x0Diffs).toBe(0);

      // Final output matches WebGPU ComposedPipeline bit-identically.
      const gpuBytes = await readTextureBytes(ctx.device, gpuOut, outW, outH, bpp);
      const aneBytes = await readTextureBytes(ctx.device, aneOut, outW, outH, bpp);
      expect(aneBytes).toEqual(gpuBytes);

      // The comparison pass reuses exactly the same decoded image on both sides.
      const compare = ctx.device.createCommandEncoder();
      anePipe.aneEncodePresent(compare, 0, aneOut.createView(), { split: true }, 2);
      ctx.device.queue.submit([compare.finish()]);
      const split = await readTextureBytes(ctx.device, aneOut, outW, outH, bpp);
      expect(split).not.toEqual(aneBytes);
      for (let row = 0; row < outH; row++) {
        const start = (row * outW + Math.floor(outW / 2)) * bpp;
        const end = (row + 1) * outW * bpp;
        expect(split.slice(start, end)).toEqual(aneBytes.slice(start, end));
      }

      // Zero sharpness bypasses the network.
      anePipe.setSharpness(0);
      expect(anePipe.aneNeedsNetwork()).toBe(false);

      gpuPipe.destroy();
      anePipe.destroy();
      expect(netDestroyed).toBe(true);
      gpuOut.destroy();
      aneOut.destroy();
    }
    srcTex.destroy();
  }, 60000);

  it('runs hybrid VFG (GPU) + VSR (ANE) + TrueHDR (GPU) with dual interp/d3 isolation', async () => {
    const [inW, inH, outW, outH] = [64, 36, 128, 72];
    const src0 = makeSceneTexture(ctx.device, inW, inH);
    const src1 = makeSceneTexture(ctx.device, inW, inH);
    const k0 = MODEL_CHANNELS.low[0]!;

    // Build exact GPU VSR + VFG + TrueHDR reference and hybrid ANE pipeline.
    const baseCfg: ComposedPipelineConfig = {
      vsr: true,
      trueHdr: true,
      vfg: true,
      vsrModel: 'low',
      vsrSharpness: 0.5,
      vsrWeights: bundleLow,
      trueHdrWeights: trueHdrBundle,
      trueHdrNetSizeOverride: { netW: 32, netH: 16 },
      vfgWeights: vfgBundle,
      vfgTargetHeight: 0,
    };
    const gpuPipe = new ComposedPipeline(baseCfg);
    await gpuPipe.initialize(ctx, inW, inH, outW, outH);

    // Run VFG on GPU to get the exact interpolated texture, then capture exact d3 for real and interp.
    const encRefVfg = ctx.device.createCommandEncoder();
    gpuPipe.encodeIngestTexture2d(encRefVfg, src0.createView(), 0);
    gpuPipe.encodeIngestTexture2d(encRefVfg, src1.createView(), 1);
    gpuPipe.encodeInterpolate(encRefVfg, 0, 1, { t: 0.5 });
    const gpuRealOut = ctx.device.createTexture({
      size: [outW, outH],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const gpuInterpOut = ctx.device.createTexture({
      size: [outW, outH],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    gpuPipe.encodePresentSlot(encRefVfg, 0, gpuRealOut.createView());
    gpuPipe.encodePresentInterp(encRefVfg, gpuInterpOut.createView());
    ctx.device.queue.submit([encRefVfg.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();

    // Capture exact d3 for slot0 and interpTex via VsrPipeline stopAfter='tb3B'.
    const captureD3 = async (view: GPUTextureView): Promise<Uint16Array> => {
      const refVsr = new VsrPipeline({
        model: 'low',
        storageFormat: ctx.storageFormat,
        weights: bundleLow,
        source: 'texture2d',
        output: 'canvas',
        sharpness: 0.5,
      });
      await refVsr.initialize(ctx.device, inW, inH, outW, outH);
      const plan = refVsr.memoryPlan!;
      const { width: w0, height: h0 } = plan.levels[0]!;
      const stride = plan.catStride[0]!;
      const dummy = ctx.device.createTexture({ size: [outW, outH], format: ctx.storageFormat, usage: GPUTextureUsage.STORAGE_BINDING });
      const enc = ctx.device.createCommandEncoder();
      refVsr.encodeFrame(enc, { kind: 'texture2d', view }, { kind: 'canvas', view: dummy.createView() }, undefined, 'tb3B');
      ctx.device.queue.submit([enc.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();
      const cat0 = await readGpuBuffer(ctx.device, refVsr.activationBuffer('cat0')!);
      const out = new Uint16Array(k0 * w0 * h0);
      const plane = w0 * h0;
      for (let px = 0; px < plane; px++) {
        for (let c = 0; c < k0; c++) out[c * plane + px] = cat0[px * stride + c]!;
      }
      refVsr.destroy();
      dummy.destroy();
      return out;
    };
    const exactRealD3 = await captureD3(gpuPipe.slotTexture(0)!.createView());
    const exactInterpD3 = await captureD3(gpuPipe.interpTexture(0)!.createView());

    // Hybrid ANE pipeline: returns exactRealD3 on calls 1 & 3, exactInterpD3 on call 2.
    let runCall = 0;
    const anePipe = new ComposedPipeline({
      ...baseCfg,
      aneNetwork: async (_bundle, level0): Promise<AneNetwork> => ({
        level0,
        outputChannels: k0,
        run: async () => {
          runCall++;
          if (runCall === 2) return exactInterpD3.slice().buffer;
          if (runCall === 3) return new Uint16Array(exactRealD3.length).fill(0x3c00).buffer; // distinct d3 for slot1
          return exactRealD3.slice().buffer;
        },
        destroy: () => undefined,
      }),
    });
    expect(anePipe.aneMode).toBe(true);
    expect(anePipe.features).toEqual({ vsr: true, trueHdr: true, vfg: true });
    await anePipe.initialize(ctx, inW, inH, outW, outH);

    // Reuses VFG slots (no redundant aneSrcTextures), allocates dual interp textures.
    const labels = anePipe.memoryBreakdown().map((m) => m.label);
    expect(labels).toContain('composed-vfg-slot0');
    expect(labels).toContain('composed-vfg-interp');
    expect(labels).toContain('composed-vfg-interp1');
    expect(labels).toContain('composed-ane-staging');
    expect(labels).not.toContain('composed-ane-src0');

    // Ingest both frames and run VFG into interp0 (and interp1 to test dual-slot isolation).
    const encVfg = ctx.device.createCommandEncoder();
    anePipe.encodeIngestTexture2d(encVfg, src0.createView(), 0);
    anePipe.encodeIngestTexture2d(encVfg, src1.createView(), 1);
    anePipe.encodeInterpolate(encVfg, 0, 1, { t: 0.5, interpSlot: 0 });
    ctx.device.queue.submit([encVfg.finish()]);

    // 1) Run ANE on slot 0 -> d3[0], present real frame.
    await anePipe.aneRunNetwork(0, 0);
    const aneRealOut = ctx.device.createTexture({
      size: [outW, outH],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const encReal = ctx.device.createCommandEncoder();
    anePipe.aneEncodePresent(encReal, 0, aneRealOut.createView(), undefined, 0);
    ctx.device.queue.submit([encReal.finish()]);

    // 2) Run ANE on interp0 -> d3[1].
    await anePipe.aneRunNetwork('interp0', 1);

    // 3) Simulate overlapping next frame BEFORE interp0 is presented: write interp1 and overwrite d3[0]!
    const encOverlap = ctx.device.createCommandEncoder();
    anePipe.encodeInterpolate(encOverlap, 1, 0, { t: 0.5, interpSlot: 1 });
    ctx.device.queue.submit([encOverlap.finish()]);
    await anePipe.aneRunNetwork(1, 0);

    // 4) Present interp0 using d3[1]: must be completely unaffected by step 3!
    const aneInterpOut = ctx.device.createTexture({
      size: [outW, outH],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const encInterp = ctx.device.createCommandEncoder();
    anePipe.aneEncodePresent(encInterp, 'interp0', aneInterpOut.createView(), undefined, 1);
    ctx.device.queue.submit([encInterp.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();

    expect(await readTextureBytes(ctx.device, aneRealOut, outW, outH, 8)).toEqual(
      await readTextureBytes(ctx.device, gpuRealOut, outW, outH, 8),
    );
    expect(await readTextureBytes(ctx.device, aneInterpOut, outW, outH, 8)).toEqual(
      await readTextureBytes(ctx.device, gpuInterpOut, outW, outH, 8),
    );

    gpuPipe.destroy();
    anePipe.destroy();
    gpuRealOut.destroy();
    gpuInterpOut.destroy();
    aneRealOut.destroy();
    aneInterpOut.destroy();
    src0.destroy();
    src1.destroy();
  }, 60000);

  it('runs unfolded high model on ANE with 3-ch fold_pack, precomputed 12-ch residual T, and concurrent depth-2 slots', async () => {
    const [inW, inH, outW, outH] = [48, 32, 96, 64];
    const src0 = makeSceneTexture(ctx.device, inW, inH);
    const src1 = makeSceneTexture(ctx.device, inW, inH);

    // 1. Run full WebGPU high model to capture cat0 after fold (x0) and after tb3B (d3),
    //    then evaluate exact CPU sr_2x + sigmoid(2*z) residual T matching ANE high output.
    const refVsr = new VsrPipeline({
      model: 'high',
      storageFormat: ctx.storageFormat,
      weights: bundleHigh,
      source: 'texture2d',
      output: 'canvas',
      sharpness: 0.5,
    });
    await refVsr.initialize(ctx.device, inW, inH, outW, outH);
    const plan = refVsr.memoryPlan!;
    const { width: w0, height: h0 } = plan.levels[0]!;
    expect([w0, h0]).toEqual([48, 32]);
    const stride = plan.catStride[0]!;
    const dummy = ctx.device.createTexture({ size: [outW, outH], format: ctx.storageFormat, usage: GPUTextureUsage.STORAGE_BINDING });
    const runStop = async (stopAfter: string): Promise<Uint16Array> => {
      const enc = ctx.device.createCommandEncoder();
      refVsr.encodeFrame(enc, { kind: 'texture2d', view: src0.createView() }, { kind: 'canvas', view: dummy.createView() }, undefined, stopAfter);
      ctx.device.queue.submit([enc.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();
      return readGpuBuffer(ctx.device, refVsr.activationBuffer('cat0')!);
    };
    const refFold = await runStop('fold');
    const refD3 = await runStop('tb3B');
    const plane = w0 * h0;
    const expectedX0 = new Uint16Array(3 * plane);
    for (let px = 0; px < plane; px++) {
      for (let c = 0; c < 3; c++) expectedX0[c * plane + px] = refFold[px * stride + c]!;
    }
    // Compute exact sr_2x residual T in f32 from refD3 (matching sr_head_unfolded.wgsl).
    const f16ToF32 = (h: number): number => {
      const tmp = new Float16Array(new Uint16Array([h]).buffer);
      return tmp[0]!;
    };
    const f32ToF16 = (v: number): number => {
      const tmp = new Float16Array([v]);
      return new Uint16Array(tmp.buffer)[0]!;
    };
    const w3 = bundleHigh.tensor('sr', 'weight', '3x3');
    const b3 = bundleHigh.tensor('sr', 'bias', '3x3');
    const w1 = bundleHigh.tensor('sr', 'weight', '1x1');
    const b1 = bundleHigh.tensor('sr', 'bias', '1x1');
    const k0 = MODEL_CHANNELS.high[0]!;
    const exactT = new Uint16Array(UNFOLDED_HEAD_OUT * plane);
    const hBuf = new Float32Array(16);
    for (let y = 0; y < h0; y++) {
      for (let x = 0; x < w0; x++) {
        for (let m = 0; m < 16; m++) {
          let acc = b3.data[m]!;
          for (let dy = -1; dy <= 1; dy++) {
            const sy = y + dy;
            if (sy < 0 || sy >= h0) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const sx = x + dx;
              if (sx < 0 || sx >= w0) continue;
              const srcBase = (sy * w0 + sx) * stride;
              const wBase = ((m * 3 + (dy + 1)) * 3 + (dx + 1)) * k0;
              for (let c = 0; c < k0; c++) {
                acc += f16ToF32(refD3[srcBase + c]!) * w3.data[wBase + c]!;
              }
            }
          }
          const r = f16ToF32(f32ToF16(acc));
          hBuf[m] = f16ToF32(f32ToF16(r >= 0 ? r : Math.exp(r) - 1));
        }
        const px = y * w0 + x;
        for (let k = 0; k < UNFOLDED_HEAD_OUT; k++) {
          let acc = b1.data[k]!;
          const wBase = k * 16;
          for (let m = 0; m < 16; m++) acc += hBuf[m]! * w1.data[wBase + m]!;
          const z = f16ToF32(f32ToF16(acc));
          const t = 1 / (1 + Math.exp(-2 * z));
          exactT[k * plane + px] = f32ToF16(t);
        }
      }
    }
    refVsr.destroy();
    dummy.destroy();

    // 2. Compare full WebGPU high ComposedPipeline vs ANE high ComposedPipeline (SDR and TrueHDR),
    //    and exercise concurrent depth-2 aneRunNetwork(0, 0) + aneRunNetwork(1, 1).
    for (const trueHdr of [false, true]) {
      const fmt = trueHdr ? 'rgba16float' : ctx.storageFormat;
      const bpp = trueHdr ? 8 : 4;
      const gpuOut = ctx.device.createTexture({ size: [outW, outH], format: fmt, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
      const aneOut = ctx.device.createTexture({ size: [outW, outH], format: fmt, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });

      const baseCfg: ComposedPipelineConfig = {
        vsr: true,
        trueHdr,
        vfg: false,
        vsrModel: 'high',
        vsrSharpness: 0.5,
        directSource: 'texture2d',
        vsrWeights: bundleHigh,
        trueHdrWeights: trueHdr ? trueHdrBundle : undefined,
        trueHdrNetSizeOverride: trueHdr ? { netW: 32, netH: 16 } : undefined,
      };
      const gpuPipe = new ComposedPipeline(baseCfg);
      await gpuPipe.initialize(ctx, inW, inH, outW, outH);
      const encGpu = ctx.device.createCommandEncoder();
      gpuPipe.encodeDirect(encGpu, src0.createView(), gpuOut.createView());
      ctx.device.queue.submit([encGpu.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();

      const sawSlots: number[] = [];
      let sawX0Slot0: Uint16Array | null = null;
      const anePipe = new ComposedPipeline({
        ...baseCfg,
        aneNetwork: async (_bundle, level0): Promise<AneNetwork> => ({
          level0,
          inputChannels: 3,
          outputChannels: UNFOLDED_HEAD_OUT,
          outputKind: 'residual',
          maxConcurrency: 2,
          synchronousWrite: true,
          run: async (x0Buf, slot = 0) => {
            sawSlots.push(slot);
            const bytes = x0Buf instanceof ArrayBuffer ? new Uint8Array(x0Buf) : new Uint8Array(x0Buf.buffer, x0Buf.byteOffset, x0Buf.byteLength);
            if (slot === 0) sawX0Slot0 = new Uint16Array(bytes.slice().buffer);
            return slot === 0 ? exactT.slice() : new Uint16Array(exactT.length).fill(0x3800);
          },
          destroy: () => undefined,
        }),
      });
      await anePipe.initialize(ctx, inW, inH, outW, outH);
      expect(anePipe.activeModelLabel()).toBe('rtx-vsr-high-ane');
      // precomputedResidual skips cat0 AND all body buffers AND GPU weights!
      expect(anePipe.memoryBreakdown().some((m) => m.label === 'vsr-cat0')).toBe(false);
      expect(anePipe.memoryBreakdown().some((m) => m.label === 'weights-high')).toBe(false);

      const encIn = ctx.device.createCommandEncoder();
      anePipe.aneIngest(encIn, src0.createView(), 0);
      anePipe.aneIngest(encIn, src1.createView(), 1);
      ctx.device.queue.submit([encIn.finish()]);

      // Concurrent depth-2 execution on slots 0 and 1!
      await Promise.all([anePipe.aneRunNetwork(0, 0), anePipe.aneRunNetwork(1, 1)]);
      expect(sawSlots.sort()).toEqual([0, 1]);
      expect(sawX0Slot0).toEqual(expectedX0);

      const encOut = ctx.device.createCommandEncoder();
      anePipe.aneEncodePresent(encOut, 0, aneOut.createView(), undefined, 0);
      ctx.device.queue.submit([encOut.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();

      const gpuBytes = await readTextureBytes(ctx.device, gpuOut, outW, outH, bpp);
      const aneBytes = await readTextureBytes(ctx.device, aneOut, outW, outH, bpp);
      if (trueHdr) {
        const g16 = new Float16Array(gpuBytes.buffer);
        const a16 = new Float16Array(aneBytes.buffer);
        let maxDiff = 0;
        for (let i = 0; i < g16.length; i++) maxDiff = Math.max(maxDiff, Math.abs(g16[i]! - a16[i]!));
        expect(maxDiff).toBeLessThanOrEqual(0.01);
      } else {
        let maxDiff = 0;
        for (let i = 0; i < gpuBytes.length; i++) maxDiff = Math.max(maxDiff, Math.abs(gpuBytes[i]! - aneBytes[i]!));
        expect(maxDiff).toBeLessThanOrEqual(1);
      }

      gpuPipe.destroy();
      anePipe.destroy();
      gpuOut.destroy();
      aneOut.destroy();
    }
    src0.destroy();
    src1.destroy();
  }, 60000);
});

// ---------------------------------------------------------------------------------------------
// VideoSRSession ANE scheduler unit tests
// ---------------------------------------------------------------------------------------------

class FakeVideoFrame {
  static created = 0;
  static closed = 0;
  static maxOpen = 0;
  readonly colorSpace = { transfer: 'bt709' };
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly visibleRect: { width: number; height: number };
  private open = true;
  constructor(source: { videoWidth: number; videoHeight: number }) {
    FakeVideoFrame.created++;
    const live = FakeVideoFrame.created - FakeVideoFrame.closed;
    if (live > FakeVideoFrame.maxOpen) FakeVideoFrame.maxOpen = live;
    this.displayWidth = source.videoWidth;
    this.displayHeight = source.videoHeight;
    this.visibleRect = { width: source.videoWidth, height: source.videoHeight };
  }
  close(): void {
    if (!this.open) return;
    this.open = false;
    FakeVideoFrame.closed++;
  }
  static get live(): number {
    return FakeVideoFrame.created - FakeVideoFrame.closed;
  }
}

class FakeDevice {
  readonly features = new Set(['shader-f16']);
  readonly lost = new Promise<GPUDeviceLostInfo>(() => undefined);
  readonly queue = {
    submit: (): void => undefined,
    onSubmittedWorkDone: vi.fn((): Promise<void> => Promise.resolve()),
    writeBuffer: (): void => undefined,
  };
  pushErrorScope(): void {
    // noop
  }
  popErrorScope(): Promise<null> {
    return Promise.resolve(null);
  }
  importExternalTexture(): object {
    return {};
  }
  readonly copy = vi.fn();
  createCommandEncoder(): object {
    return { copyTextureToTexture: this.copy, finish: () => ({}), resolveQuerySet: () => undefined, copyBufferToBuffer: () => undefined };
  }
  createBuffer(d: { size: number }): object {
    return { size: d.size, destroy: () => undefined };
  }
  createQuerySet(d: { count: number }): object {
    return { count: d.count, destroy: () => undefined };
  }
}

class FakeVideo extends FakeNode {
  readyState = 4;
  paused = false;
  mediaKeys: unknown = null;
  playbackRate = 1;
  callback: ((now: number, meta: { presentedFrames: number; mediaTime: number }) => void) | null = null;
  private handles = 0;
  requestVideoFrameCallback(cb: FakeVideo['callback']): number {
    this.callback = cb;
    return ++this.handles;
  }
  cancelVideoFrameCallback(): void {
    this.callback = null;
  }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
};

interface FakeComposedRecord {
  config: ComposedPipelineConfig;
  ingestedSlots: Array<0 | 1 | 2 | 3>;
  foldPacked: Array<{ source: AneSourceSlot; d3Slot: AnePipeSlot }>;
  interpolated: Array<{ prev: 0 | 1; curr: 0 | 1; interpSlot: 0 | 1 }>;
  runCalls: Array<{ source: AneSourceSlot; d3Slot: AnePipeSlot; preEncoded: boolean }>;
  presentedCalls: Array<{ source: AneSourceSlot; d3Slot: AnePipeSlot }>;
  directCount: number;
  destroyed: boolean;
  /** Pending resolvers for runNetwork calls when manual resolution is active. */
  pendingRuns: Array<{
    source: AneSourceSlot;
    d3Slot: AnePipeSlot;
    preEncoded: boolean;
    resolve: () => void;
    reject: (err: Error) => void;
  }>;
}

function aneSessionRig(opts: {
  initial?: Partial<UserSettings>;
  failAneInit?: boolean;
  manualAneRun?: boolean;
  staged?: boolean;
  displayImage?: (image: ImageBitmap) => void;
  aneRunMs?: number;
  hasAneFactory?: boolean;
  aneMaxConcurrency?: 1 | 2 | 3;
} = {}) {
  const fx = new FakeEnv();
  fx.canvasContext = {
    configure: vi.fn(), unconfigure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }),
    transferFromImageBitmap: opts.displayImage,
  };
  const body = new FakeNode();
  body.connectedRoot = true;
  const parent = new FakeNode();
  body.appendChild(parent);
  const video = new FakeVideo();
  parent.appendChild(video);
  parent.rect = { left: 0, top: 0, width: 1280, height: 720 };
  video.rect = { left: 0, top: 0, width: 1280, height: 720 };
  video.videoWidth = 640;
  video.videoHeight = 360;

  const device = new FakeDevice();
  const gpu = { adapter: {}, device, hasTimestamps: false, storageFormat: 'bgra8unorm', supportsHdrCanvas: false } as unknown as GpuContext;
  const manager = {
    current: gpu,
    generation: 1,
    acquire: async () => gpu,
    release: () => undefined,
    onLost: () => () => undefined,
    onRestored: () => () => undefined,
    whenRecovered: async () => ({ success: false, generation: 1 }),
  } as unknown as GpuDeviceManager;

  const created: FakeComposedRecord[] = [];
  let clock = 1000;
  let presented = 0;
  let rafSeq = 0;
  const rafs = new Map<number, FrameRequestCallback>();
  const settings = { current: { ...defaultSettings(), vsrOnAne: true, ...opts.initial } };
  const calls = { errors: [] as string[], active: 0, telemetry: [] as SessionTelemetry[] };
  const latches = new EligibilityLatches();

  const context: VideoSessionContext = {
    id: 'v1',
    video: video as unknown as HTMLVideoElement,
    siteRule: defaultSiteRule(),
    latches,
    getSettings: () => settings.current,
    getEligibility: () => ({
      eligible: true,
      point: null,
      reason: null,
      message: null,
      sourceWidth: 640,
      sourceHeight: 360,
      targetWidth: 1280,
      targetHeight: 720,
      features: { vsr: true, trueHdr: false, vfg: settings.current.vfgEnabled, displayHdr: false, needsUpscale: true },
    }),
    reportTelemetry: (t) => void calls.telemetry.push(t),
    reportActive: () => void calls.active++,
    reportError: (e) => void calls.errors.push(e),
    requestEvaluation: () => undefined,
  };

  const factory = new GpuSessionFactory({
    deviceManager: manager,
    now: () => clock,
    requestAnimationFrame: (cb) => {
      const id = ++rafSeq;
      rafs.set(id, cb);
      return id;
    },
    cancelAnimationFrame: (id) => {
      rafs.delete(id);
    },
    overlayEnvironment: fx.env(),
    aneNetwork: opts.hasAneFactory === false ? null : async (_b, level0) => ({ level0, outputChannels: 16, run: async (x) => x, destroy: () => undefined }),
    createComposedPipeline: (config): SessionPipeline => {
      const rec: FakeComposedRecord = {
        config,
        ingestedSlots: [],
        foldPacked: [],
        interpolated: [],
        runCalls: [],
        presentedCalls: [],
        directCount: 0,
        destroyed: false,
        pendingRuns: [],
      };
      created.push(rec);
      const isAne = Boolean(config.aneNetwork);
      const aneStage: SessionAneStage | undefined = isAne
        ? {
            stagingTexture: opts.staged ? () => ({ createView: () => ({}) }) as GPUTexture : undefined,
            ingest: (_enc, _ext, slot) => {
              rec.ingestedSlots.push(slot);
            },
            encodeFoldPack: (_enc, source, d3Slot = 0) => {
              rec.foldPacked.push({ source, d3Slot });
            },
            needsNetwork: () => true,
            runNetwork: (source, d3Slot = 0, preEncoded = false) => {
              rec.runCalls.push({ source, d3Slot, preEncoded });
              if (opts.manualAneRun) {
                return new Promise<void>((resolve, reject) => {
                  rec.pendingRuns.push({ source, d3Slot, preEncoded, resolve, reject });
                });
              }
              clock += opts.aneRunMs ?? 8;
              return Promise.resolve();
            },
            encodePresent: (_enc, source, _view, _opts, d3Slot = 0) => {
              rec.presentedCalls.push({ source, d3Slot });
            },
            maxConcurrency: () => opts.aneMaxConcurrency ?? 1,
          }
        : undefined;
      return {
        id: `rtx-vsr-${(config.vsrModel ?? 'streaming-low') as ModelId}${isAne ? '-ane' : ''}`,
        features: Object.freeze({ vsr: config.vsr, trueHdr: config.trueHdr, vfg: config.vfg }),
        canvasMode: () => (config.trueHdr ? 'hdr' : 'sdr'),
        initialize: async () => {
          if (isAne && opts.failAneInit) throw new AneUnavailableError('npu not selected (enable chrome://flags/#webnn-coreml-explicit-gpu-or-npu)');
        },
        encodeDirect: () => {
          rec.directCount++;
        },
        encodeIngest: (_enc, _ext, slot) => {
          rec.ingestedSlots.push(slot);
        },
        encodePresentSlot: () => undefined,
        encodeInterpolate: (_enc, prev, curr, iOpts) => {
          rec.interpolated.push({ prev, curr, interpSlot: iOpts?.interpSlot ?? 0 });
        },
        encodePresentInterp: () => undefined,
        setSharpness: () => undefined,
        setTrueHdrParams: () => undefined,
        setVfgShotCutDetection: () => undefined,
        shotCutBuffer: () => null,
        memoryBytes: () => 0,
        destroy: () => {
          rec.destroyed = true;
        },
        ane: aneStage,
      };
    },
  });

  const session = factory.create(context);
  return {
    session,
    video,
    created,
    calls,
    settings,
    rafs,
    copy: device.copy,
    workDone: device.queue.onSubmittedWorkDone,
    now: () => clock,
    frame: (dtMs = 33.3) => {
      const cb = video.callback;
      if (!cb) return false;
      video.callback = null;
      presented++;
      clock += dtMs;
      cb(clock, { presentedFrames: presented, mediaTime: presented / 30 });
      return true;
    },
    fireRaf: (ts?: number) => {
      const entries = Array.from(rafs.entries());
      rafs.clear();
      const t = ts ?? clock;
      for (const [, cb] of entries) cb(t);
      return entries.length;
    },
    tick: (ms: number) => {
      clock += ms;
    },
  };
}

describe('VideoSRSession ANE scheduler', () => {
  beforeEach(() => {
    vi.stubGlobal('chrome', { runtime: { id: 'test-extension', sendMessage: async () => undefined } });
    FakeVideoFrame.created = 0;
    FakeVideoFrame.closed = 0;
    FakeVideoFrame.maxOpen = 0;
    vi.stubGlobal('VideoFrame', FakeVideoFrame);
    vi.stubGlobal('GPUBufferUsage', { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, QUERY_RESOLVE: 512 });
    vi.stubGlobal('GPUTextureUsage', { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 });
    vi.stubGlobal('GPUMapMode', { READ: 1, WRITE: 2 });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('samples new timestamps without rVFC at 2x, paces results, and cancels on pause', async () => {
    let stamp = 0;
    vi.stubGlobal('VideoFrame', class extends FakeVideoFrame {
      readonly timestamp = stamp;
    });
    const r = aneSessionRig({ aneMaxConcurrency: 3 });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    const n = pipe.presentedCalls.length;
    stamp++;
    r.frame();
    r.fireRaf();
    await flush();
    expect(pipe.presentedCalls.length).toBe(n);
    r.fireRaf();
    await flush();
    expect(pipe.presentedCalls.length).toBe(n + 1);
    const jobs = pipe.runCalls.length;
    r.fireRaf();
    expect(pipe.runCalls.length).toBe(jobs);
    stamp++;
    r.fireRaf();
    await flush();
    expect(pipe.runCalls.length).toBe(jobs + 1);
    r.fireRaf();
    expect(pipe.presentedCalls.length).toBe(n + 2);
    r.video.paused = true;
    r.video.dispatch('pause');
    await flush();
    expect(r.rafs.size).toBe(0);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it('stages SDR output before refresh, copies once, and discards prepared frames on seek', async () => {
    const r = aneSessionRig({ aneMaxConcurrency: 3, staged: true });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    const n = pipe.presentedCalls.length;
    r.frame();
    r.fireRaf();
    await flush();
    expect(pipe.presentedCalls.length).toBe(n + 1);
    expect(r.copy).not.toHaveBeenCalled();
    r.fireRaf();
    await flush();
    expect(r.copy).toHaveBeenCalledTimes(1);
    for (let i = 0; i < 10; i++) {
      r.video.dispatch('seeked');
      r.frame();
      r.fireRaf();
      await flush();
    }
    expect(r.copy).toHaveBeenCalledTimes(1);
    r.fireRaf();
    await flush();
    expect(r.copy).toHaveBeenCalledTimes(2);
    expect(r.calls.errors).toEqual([]);
    r.session.destroy();
  });

  function installFakeSurface() {
    const images: Array<{ close: ReturnType<typeof vi.fn> }> = [];
    const displayImage = vi.fn();
    vi.stubGlobal('ImageBitmapRenderingContext', class {});
    vi.stubGlobal('OffscreenCanvas', class {
      constructor(public width: number, public height: number) {}
      getContext() {
        return { configure: vi.fn(), unconfigure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }) };
      }
      transferToImageBitmap() {
        const image = { close: vi.fn() };
        images.push(image);
        return image;
      }
    });
    return { images, displayImage };
  }

  it('hands off the rendered image once, closes queued images on seek, and restores manual GPU', async () => {
    const { images, displayImage } = installFakeSurface();
    const r = aneSessionRig({ aneMaxConcurrency: 3, staged: true, aneRunMs: 0, displayImage });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    expect(displayImage).toHaveBeenCalledTimes(1);
    r.frame();
    const tick = async () => {
      r.tick(1000 / 60);
      r.fireRaf();
      await flush();
    };
    await tick();
    const first = images.at(-1)!;
    // Timing starts with the prepared head. Presentation adds no GPU fence.
    expect(r.workDone).toHaveBeenCalledTimes(2);
    await tick();
    expect(displayImage).toHaveBeenCalledTimes(1);
    await tick();
    expect(displayImage).toHaveBeenLastCalledWith(first);
    expect(displayImage).toHaveBeenCalledTimes(2);
    expect(r.copy).not.toHaveBeenCalled();
    expect(r.workDone).toHaveBeenCalledTimes(4);
    r.video.dispatch('seeked');
    expect(first.close).not.toHaveBeenCalled();
    expect(images).toHaveLength(4);
    for (const image of images.slice(2)) expect(image.close).toHaveBeenCalledTimes(1);
    r.settings.current = { ...r.settings.current, vsrOnAne: false, autoAne: false };
    r.session.updateSettings(r.settings.current);
    r.frame();
    await tick();
    expect(r.created.at(-1)?.config.aneNetwork).toBeNull();
    expect(r.created.at(-1)?.directCount).toBeGreaterThan(0);
    expect(displayImage).toHaveBeenCalledTimes(2);
    expect(r.calls.errors).toEqual([]);
    r.session.destroy();
    expect(FakeVideoFrame.live).toBe(0);
  });

  it.each([60, 120])('paces three virtual minutes at %i Hz with variable inference and missed callbacks', async hz => {
    let timestamp = 0;
    vi.stubGlobal('VideoFrame', class extends FakeVideoFrame { readonly timestamp = timestamp; });
    const { displayImage } = installFakeSurface();
    const r = aneSessionRig({ aneMaxConcurrency: 3, staged: true, manualAneRun: true, displayImage,
      initial: { qualityLevel: 2, autoAne: false, qualityLock: true } });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    r.frame();
    const start = r.now();
    const due: Array<{ at: number; resolve: () => void }> = [];
    let last = 0;
    let peak = 0;
    const gaps: number[] = [];
    // Generate the same decoded 60 fps stream at 2x for both displays. Vary
    // completions between 17 and 24 ms, with no promises tied to real timers.
    for (let tick = 1; tick <= hz * 180; tick++) {
      if (tick % 241 === 0) continue;
      const now = tick * 1000 / hz + (tick % 3 - 1) * 0.12;
      timestamp = Math.round(tick * 2_000_000 / hz);
      while (due.length && due[0].at <= now) {
        const job = due.shift()!;
        r.tick(start + job.at - r.now());
        job.resolve();
        await Promise.resolve();
        await Promise.resolve();
      }
      const before = displayImage.mock.calls.length;
      r.tick(start + now - r.now());
      r.fireRaf();
      if (displayImage.mock.calls.length > before) {
        if (last && tick > 100) gaps.push(tick - last);
        last = tick;
      }
      for (const job of pipe.pendingRuns.splice(0)) due.push({ at: now + 17 + tick % 8, resolve: job.resolve });
      peak = Math.max(peak, due.length);
    }
    expect(peak).toBe(2);
    expect(gaps.length).toBeGreaterThan(10500);
    expect(Math.min(...gaps)).toBe(hz / 60);
    expect(Math.max(...gaps)).toBe(hz / 60 + 1);
    expect(r.copy).not.toHaveBeenCalled();
    expect(r.calls.errors).toEqual([]);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
    for (const job of due) job.resolve();
    await flush();
  }, 15000);

  it('paces a 60 fps source at double speed on a 120 Hz display', async () => {
    let stamp = 0;
    vi.stubGlobal('VideoFrame', class extends FakeVideoFrame {
      readonly timestamp = stamp;
    });
    const r = aneSessionRig({ aneMaxConcurrency: 3, aneRunMs: 0 });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    r.frame();
    let t = r.now();
    const tick = async () => {
      stamp += 16667;
      t += 1000 / 120;
      r.tick(1000 / 120);
      r.fireRaf(t);
      await Promise.resolve();
      await Promise.resolve();
    };
    for (let i = 0; i < 12; i++) await tick();
    await flush();
    const n = pipe.runCalls.length;
    const created = FakeVideoFrame.created;
    for (let i = 0; i < 12; i++) await tick();
    expect(pipe.runCalls.length - n).toBe(6);
    expect(FakeVideoFrame.created - created).toBe(6);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it('tracks display changes at 2x without a second rAF or a backend switch', async () => {
    let timestamp = 0;
    vi.stubGlobal('VideoFrame', class extends FakeVideoFrame {
      readonly timestamp = timestamp;
    });
    const r = aneSessionRig({ aneMaxConcurrency: 3, aneRunMs: 0, staged: true });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    r.frame();
    const ticks = async (hz: number, count: number) => {
      for (let i = 0; i < count; i++) {
        timestamp += Math.round(2_000_000 / hz);
        r.tick(1000 / hz);
        r.fireRaf();
        await flush();
      }
    };
    for (const hz of [120, 60, 120]) {
      await ticks(hz, 22);
      expect(r.rafs.size).toBe(1);
      const copies = r.copy.mock.calls.length;
      const runs = pipe.runCalls.length;
      await ticks(hz, 12);
      expect(r.copy.mock.calls.length - copies).toBe(hz === 120 ? 6 : 12);
      expect(pipe.runCalls.length - runs).toBe(hz === 120 ? 6 : 12);
    }
    expect(r.created).toHaveLength(1);
    expect(r.calls.errors).toEqual([]);
    r.session.destroy();
    expect(FakeVideoFrame.live).toBe(0);
  });

  it('keeps a queued image plus two active Medium predictions and starts waiting input before display', async () => {
    const r = aneSessionRig({ manualAneRun: true, aneMaxConcurrency: 3, staged: true,
      initial: { qualityLevel: 2, qualityLock: true, autoAne: false } });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    r.frame();
    for (let i = 0; i < 2; i++) {
      r.tick(1000 / 60);
      r.fireRaf();
    }
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(pipe.foldPacked).toHaveLength(3);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(pipe.runCalls[2]).toMatchObject({ d3Slot: 2, preEncoded: true });
    expect(r.copy).not.toHaveBeenCalled();
    r.video.dispatch('seeked');
    for (const run of pipe.pendingRuns.splice(0)) run.resolve();
    await flush();
    expect(r.copy).not.toHaveBeenCalled();
    expect(r.calls.errors).toEqual([]);
    expect(r.created).toHaveLength(1);
    r.session.destroy();
  });

  it('resumes on the first available refresh after a lost output tick without a short catch-up frame', async () => {
    const r = aneSessionRig({ aneMaxConcurrency: 3, staged: true, aneRunMs: 0 });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    r.frame();
    const tick = async (steps = 1) => {
      r.tick(steps * 1000 / 120);
      const before = r.copy.mock.calls.length;
      r.fireRaf();
      await flush();
      return r.copy.mock.calls.length - before;
    };
    for (let i = 0; i < 20; i++) await tick();
    if (!(await tick())) expect(await tick()).toBe(1);
    expect(await tick()).toBe(0);
    expect(await tick(2)).toBe(1);
    expect(await tick()).toBe(0);
    expect(await tick()).toBe(1);
    r.session.destroy();
  });

  it('does not leave an unfillable FIFO hole when a display capability changes during SDR inference', async () => {
    const r = aneSessionRig({ manualAneRun: true, aneMaxConcurrency: 3 });
    r.video.playbackRate = 2;
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    r.session.onDisplayDynamicRangeChange?.(true);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    r.frame();
    r.fireRaf();
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    const before = pipe.presentedCalls.length;
    r.fireRaf();
    await flush();
    expect(pipe.presentedCalls.length).toBe(before + 1);
    r.session.destroy();
  });

  it('closes every VideoFrame synchronously (maxOpen <= 1, live === 0) and presents via ANE', async () => {
    const r = aneSessionRig();
    r.session.attach();
    await flush();
    expect(r.created).toHaveLength(1);
    expect(r.created[0]!.config.aneNetwork).toBeTruthy();
    expect(r.created[0]!.presentedCalls.length).toBeGreaterThanOrEqual(1);
    expect(FakeVideoFrame.live).toBe(0);
    expect(FakeVideoFrame.maxOpen).toBeLessThanOrEqual(1);
    expect(r.calls.active).toBe(1);
    r.tick(600);
    r.frame();
    await flush();
    const last = r.calls.telemetry[r.calls.telemetry.length - 1]!;
    expect(last.vsrBackend).toBe('ane');
    expect(last.aneMs).toBeGreaterThan(0);
    expect(isSessionTelemetry(last)).toBe(true);
    r.session.destroy();
  });

  it('keeps one run in flight, never clobbers its slot, drops stale waiting frames, and flushes on seek', async () => {
    const r = aneSessionRig({ manualAneRun: true });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    // First frame started on slot 0 and is in flight.
    expect(pipe.pendingRuns).toHaveLength(1);
    const activeSlot = pipe.pendingRuns[0]!.source as 0 | 1;
    const otherSlot = activeSlot === 0 ? 1 : 0;

    // Two frames arrive while ANE is busy: both ingest into the OTHER slot; first waiting frame is dropped.
    r.frame();
    r.frame();
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.ingestedSlots.slice(-2)).toEqual([otherSlot, otherSlot]);
    expect(FakeVideoFrame.live).toBe(0);

    // Seek invalidates both the in-flight run and the waiting frame.
    r.video.dispatch('seeked');
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    // Stale in-flight frame was NOT presented, and stale pending frame did NOT start a run.
    expect(pipe.presentedCalls).toEqual([]);
    expect(pipe.pendingRuns).toHaveLength(0);

    // Next frame after seek presents normally.
    r.frame();
    await flush();
    expect(pipe.pendingRuns).toHaveLength(1);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    expect(pipe.presentedCalls).toHaveLength(1);
    r.session.destroy();
  });

  it.each([true, false])('guards sustained ANE overload only in auto mode (%s)', async (autoAne) => {
    const r = aneSessionRig({ manualAneRun: true, initial: { autoAne, qualityLevel: 2 } });
    r.session.attach();
    await flush();
    for (let i = 0; i < 45; i++) r.frame(33);
    await flush();
    expect(r.created).toHaveLength(1);
    for (let i = 0; i < 40; i++) r.frame(33);
    await flush();
    expect(r.created).toHaveLength(autoAne ? 2 : 1);
    if (autoAne) {
      expect(r.created[1]!.config.aneNetwork).toBeNull();
      expect(r.created[1]!.config).toMatchObject({
        vsr: true, vsrModel: 'streaming-medium', vsrFastFp16: false, vsrSharpness: 0.25,
      });
    }
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it.each([true, false])('keeps manual ANE pinned on failure (init=%s)', async (init) => {
    const r = aneSessionRig({ failAneInit: init, manualAneRun: true });
    r.session.attach();
    await flush();
    if (!init) {
      r.created[0]!.pendingRuns.shift()!.reject(new Error('lost'));
      await flush();
    }
    expect(r.created).toHaveLength(1);
    expect(r.calls.errors[0]).toContain('Manual ANE unavailable');
    r.session.destroy();
  });

  it('falls back to WebGPU when ANE init fails, reports aneFallback, and retries when toggled', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const r = aneSessionRig({ failAneInit: true, initial: { autoAne: true, qualityLevel: 2 } });
    r.session.attach();
    await flush();
    // First attempt was ANE (failed), second rebuilt on WebGPU and presented cleanly.
    expect(r.created.length).toBeGreaterThanOrEqual(2);
    expect(r.created[0]!.config.aneNetwork).toBeTruthy();
    expect(r.created[1]!.config.aneNetwork).toBeNull();
    expect(r.created[1]!.directCount).toBeGreaterThanOrEqual(1);
    expect(r.calls.errors).toEqual([]);
    r.tick(600);
    r.frame();
    await flush();
    const last = r.calls.telemetry[r.calls.telemetry.length - 1]!;
    expect(last.vsrBackend).toBe('webgpu');
    expect(last.aneFallback).toContain('webnn-coreml-explicit-gpu-or-npu');
    expect(isSessionTelemetry(last)).toBe(true);

    // Toggle off and back on: clears fallback latch and tries ANE again.
    r.settings.current = { ...r.settings.current, vsrOnAne: false };
    r.session.updateSettings(r.settings.current);
    await flush();
    const countBeforeRetry = r.created.length;
    r.settings.current = { ...r.settings.current, vsrOnAne: true };
    r.session.updateSettings(r.settings.current);
    r.frame();
    await flush();
    expect(r.created.slice(countBeforeRetry).some((c) => Boolean(c.config.aneNetwork))).toBe(true);
    r.session.destroy();
    warn.mockRestore();
  });

  it('recovers automatic ANE on runtime failure and keeps manual ANE on overload', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    // 1. Runtime failure in runNetwork (hard context loss -> fallback to WebGPU)
    const r1 = aneSessionRig({ manualAneRun: true, initial: { autoAne: true, qualityLevel: 2 } });
    r1.session.attach();
    await flush();
    r1.created[0]!.pendingRuns.shift()!.reject(new AneUnavailableError('WebNN context lost'));
    await flush();
    expect(r1.created.length).toBeGreaterThanOrEqual(2);
    expect(r1.created[1]!.config.aneNetwork).toBeNull();
    expect(r1.calls.errors).toEqual([]);
    r1.session.destroy();

    // 2. Sustained drops while ANE is slow: stays on ANE (no WebGPU fallback), counts droppedFrames.
    const r2 = aneSessionRig({ manualAneRun: true });
    r2.session.attach();
    await flush();
    for (let i = 0; i < 40; i++) r2.frame();
    await flush();
    expect(r2.created).toHaveLength(1);
    expect(r2.created[0]!.config.aneNetwork).toBeTruthy();
    // Resolve in-flight run and check telemetry confirms still on ANE with no fallback reason.
    r2.tick(600);
    r2.created[0]!.pendingRuns.shift()!.resolve();
    await flush();
    const last = r2.calls.telemetry[r2.calls.telemetry.length - 1]!;
    expect(last.vsrBackend).toBe('ane');
    expect(last.aneFallback).toBeUndefined();
    expect(last.droppedFrames).toBeGreaterThan(30);
    r2.session.destroy();
    warn.mockRestore();
  });

  it('runs VSR on ANE together with GPU VFG 2x without falling back to WebGPU', async () => {
    const r = aneSessionRig({ initial: { vfgEnabled: true, vsrOnAne: true }, aneRunMs: 6 });
    r.session.attach();
    await flush();
    expect(r.created).toHaveLength(1);
    const pipe = r.created[0]!;
    expect(pipe.config.vfg).toBe(true);
    expect(pipe.config.aneNetwork).toBeTruthy();

    // Prime display refresh (120 Hz -> 8.33 ms) + cadence (30 fps -> 33.3 ms), then drive steady frames.
    for (let i = 0; i < 6; i++) {
      r.frame(33.3);
      await flush();
      // Midpoint rAF fires ~16.7 ms after real-frame present; advance clock and flush rAF callbacks.
      r.tick(10);
      r.fireRaf(r.now());
      await flush();
      r.tick(10);
      r.fireRaf(r.now());
      await flush();
    }

    // Both GPU VFG interpolation and ANE VSR (real d3Slot=0 and interp d3Slot=1) ran cleanly.
    expect(pipe.interpolated.length).toBeGreaterThanOrEqual(4);
    expect(pipe.interpolated.some((x) => x.interpSlot === 0)).toBe(true);
    expect(pipe.interpolated.some((x) => x.interpSlot === 1)).toBe(true);
    expect(pipe.presentedCalls.some((p) => (p.source === 0 || p.source === 1) && p.d3Slot === 0)).toBe(true);
    expect(pipe.presentedCalls.some((p) => (p.source === 'interp0' || p.source === 'interp1') && p.d3Slot === 1)).toBe(true);
    expect(FakeVideoFrame.live).toBe(0);
    expect(FakeVideoFrame.maxOpen).toBeLessThanOrEqual(1);
    expect(r.created).toHaveLength(1); // never fell back to WebGPU
    expect(r.calls.errors).toEqual([]);

    r.tick(600);
    r.frame(33.3);
    await flush();
    const last = r.calls.telemetry[r.calls.telemetry.length - 1]!;
    expect(last.vsrBackend).toBe('ane');
    expect(last.activeStages?.vfg).toBe('active');
    expect(last.aneMs).toBeGreaterThan(0);
    expect(last.aneFallback).toBeUndefined();
    r.session.destroy();
  });

  it('keeps an unconsumed VFG+ANE midpoint intact when the next rVFC shares its vsync, and never falls back on slow ANE', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const r = aneSessionRig({ initial: { vfgEnabled: true, vsrOnAne: true }, manualAneRun: true });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    // Initial still frame: resolve so ANE is idle.
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Prime VFG (Frame 1 -> idle->primed, Frame 2 -> primed->steady).
    r.frame(33.3);
    await flush();
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 2: ingests slot 0 (alternating from Frame 1's slot 1), interpolates into interp0, starts ANE on real slot 1.
    r.frame(33.3);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe(1);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);
    r.tick(12);
    pipe.pendingRuns.shift()!.resolve(); // real frame presents at t+12; starts ANE on interp0 (d3Slot=1)
    await flush();

    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe('interp0');
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(1);
    r.tick(12);
    pipe.pendingRuns.shift()!.resolve(); // interp0 ANE finishes at t+24; midpoint armed for t+28.7
    await flush();

    // Frame 3 arrives at t+33.3 BEFORE midpoint rAF fires: must write interp1 (not interp0) and NOT cancel midpoint rAF!
    const presentedBefore = pipe.presentedCalls.length;
    r.frame(9.3);
    await flush();
    expect(pipe.interpolated[pipe.interpolated.length - 1]!.interpSlot).toBe(1);
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe(0);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);

    // Midpoint rAF fires right after Frame 3's rVFC: presents interp0 with d3Slot=1 BEFORE Frame 3's real frame!
    r.fireRaf(r.now());
    await flush();
    expect(pipe.presentedCalls.slice(presentedBefore)).toEqual([{ source: 'interp0', d3Slot: 1 }]);

    // Even under sustained drops while ANE stays stalled, must STAY on ANE (never fall back to WebGPU).
    for (let i = 0; i < 40; i++) r.frame(33.3);
    await flush();
    expect(r.created).toHaveLength(1);
    expect(r.created[0]!.config.aneNetwork).toBeTruthy();
    r.session.destroy();
    warn.mockRestore();
  });

  it('validates settings/telemetry schema and formats HUD lines for ANE and fallback', () => {
    expect(isUserSettings(defaultSettings())).toBe(true);
    expect(isUserSettings({ ...defaultSettings(), vsrOnAne: 'yes' })).toBe(false);

    const base: SessionTelemetry = {
      inputWidth: 960,
      inputHeight: 540,
      outputWidth: 1920,
      outputHeight: 1080,
      fps: 30,
      gpuTimeMeanMs: 1.5,
      gpuTimeP95Ms: 2.0,
      droppedFrames: 0,
      activeModel: 'rtx-vsr-streaming-low-ane',
      timingSource: 'timestamp',
      presentedFrames: 60,
      pipelineInits: 1,
      activeStages: { vsr: true, trueHdr: false, vfg: 'off', deband: false },
      stageMs: { vfg: 0, vsr: 1.5, trueHdr: 0 },
      vsrBackend: 'ane',
      aneMs: 8.4,
    };
    expect(isSessionTelemetry(base)).toBe(true);
    expect(isSessionTelemetry({ ...base, vsrBackend: 'cpu' })).toBe(false);

    const rep: VideoReport = {
      id: 'v1',
      state: 'active',
      point: null,
      reason: null,
      reasonText: null,
      sourceWidth: 960,
      sourceHeight: 540,
      targetWidth: 1920,
      targetHeight: 1080,
      telemetry: base,
      error: null,
    };
    const aneLines = formatHudLines(rep);
    expect(aneLines[0]).toBe('WebGPU VSR · ACTIVE · [VSR (ANE requested)]');
    expect(aneLines[4]).toBe('Stage ANE 8.40 · VSR 1.50 ms');

    const fbLines = formatHudLines({
      ...rep,
      telemetry: { ...base, vsrBackend: 'webgpu', aneMs: undefined, aneFallback: 'npu not selected (enable chrome://flags/#webnn-coreml-explicit-gpu-or-npu)' },
    });
    expect(fbLines[0]).toBe('WebGPU VSR · ACTIVE · [VSR]');
    expect(fbLines[2]).toContain('ANE off: npu not selected');
  });

  it('pipelines 2 concurrent VFG-OFF ANE runs across 3 source slots and preserves strict FIFO presentation', async () => {
    const r = aneSessionRig({ manualAneRun: true, aneMaxConcurrency: 2, initial: { qualityLevel: 3, vsrOnAne: true } });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    expect(pipe.config.vsrModel).toBe('high');
    // Frame 1 running on d3Slot 0, source 0.
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe(0);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);

    // Frame 2 arrives -> launches immediately in parallel on d3Slot 1, source 1!
    r.frame();
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(pipe.pendingRuns[1]!.source).toBe(1);
    expect(pipe.pendingRuns[1]!.d3Slot).toBe(1);

    // Frame 3 arrives while both slots are busy -> ingests safely into slot 2 (does NOT clobber 0 or 1)!
    r.frame();
    expect(pipe.ingestedSlots[pipe.ingestedSlots.length - 1]).toBe(2);
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(FakeVideoFrame.live).toBe(0);

    // Out-of-order completion: Frame 2 (d3Slot 1) resolves BEFORE Frame 1 (d3Slot 0)!
    // Must hold Frame 2 until Frame 1 presents so presentation order is strictly FIFO (0 -> 1).
    pipe.pendingRuns[1]!.resolve();
    await flush();
    expect(pipe.presentedCalls).toEqual([]);
    // Slot 1 stays held until presented, so Frame 3 hasn't overwritten d3[1] yet.
    expect(pipe.pendingRuns).toHaveLength(2);

    // Now Frame 1 resolves -> presents Frame 1 (0, d3=0), then immediately Frame 2 (1, d3=1),
    // and immediately kicks waiting Frame 3 (source 2)!
    pipe.pendingRuns[0]!.resolve();
    await flush();
    expect(pipe.presentedCalls).toEqual([
      { source: 0, d3Slot: 0 },
      { source: 1, d3Slot: 1 },
    ]);
    expect(pipe.pendingRuns).toHaveLength(3);
    expect(pipe.pendingRuns[2]!.source).toBe(2);
    r.session.destroy();
  });

  it('pipelines hybrid VFG (GPU) + VSR (ANE) real (slot 0) and interp (slot 1) concurrently without clobbering d3[1]', async () => {
    const r = aneSessionRig({
      initial: { qualityLevel: 3, vfgEnabled: true, vsrOnAne: true },
      manualAneRun: true,
      aneMaxConcurrency: 2,
    });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    expect(pipe.config.vsrModel).toBe('high');
    expect(pipe.config.vfg).toBe(true);
    // Initial still frame.
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Prime VFG (Frame 1 -> idle->primed).
    r.frame(33.3);
    await flush();
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 2 (steady): launches BOTH real (d3Slot 0) AND paired interp0 (d3Slot 1) concurrently!
    r.frame(33.3);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);
    expect(pipe.pendingRuns[1]!.source).toBe('interp0');
    expect(pipe.pendingRuns[1]!.d3Slot).toBe(1);

    // Resolve real (slot 0) and interp0 (slot 1): real presents, interp0 arms midpoint rAF with aneReady=true.
    r.tick(10);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    r.tick(10);
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 3 arrives BEFORE interp0's midpoint rAF fires:
    // - Frame 3's real launches immediately on d3Slot 0
    // - Frame 3's interp1 MUST wait and NOT overwrite d3Slot 1 while interp0 is unconsumed!
    const presentedBefore = pipe.presentedCalls.length;
    r.frame(10);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);

    // Now midpoint rAF fires -> presents interp0 (d3Slot 1), AND immediately kicks waiting interp1 on d3Slot 1!
    r.fireRaf(r.now());
    await flush();
    expect(pipe.presentedCalls.slice(presentedBefore)).toEqual([{ source: 'interp0', d3Slot: 1 }]);
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(pipe.pendingRuns[1]!.source).toBe('interp1');
    expect(pipe.pendingRuns[1]!.d3Slot).toBe(1);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it('discards stale depth-2 interp completions after a newer real frame presents without locking interp0', async () => {
    const r = aneSessionRig({
      initial: { qualityLevel: 3, vfgEnabled: true, vsrOnAne: true },
      manualAneRun: true,
      aneMaxConcurrency: 2,
    });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    // Prime VFG.
    r.frame(33.3);
    await flush();
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 2: launches real (slot 0) + interp0 (slot 1).
    r.frame(33.3);
    await flush();
    const [real2, interp2] = pipe.pendingRuns.splice(0, 2);
    // Real 2 finishes first, creating midpoint for interp0 (epoch E); interp2 is still in flight.
    r.tick(10);
    real2!.resolve();
    await flush();

    // Frame 3 arrives while interp2 (interp0) is STILL in flight -> writes interp1 and starts real3 (slot 0).
    r.frame(23.3);
    await flush();
    const real3 = pipe.pendingRuns.shift()!;
    // Real 3 finishes BEFORE stale interp2 -> discards epoch E midpoint and advances lastRealEpoch to E+1.
    r.tick(10);
    real3.resolve();
    await flush();

    // Now stale interp2 finishes late: must NOT poison aneVfgReadyInterp / lock interp0!
    interp2!.resolve();
    await flush();
    // Next pending interp (interp1 for epoch E+1) starts and completes cleanly.
    const interp3 = pipe.pendingRuns.shift()!;
    expect(interp3.source).toBe('interp1');
    interp3.resolve();
    await flush();
    r.tick(17);
    r.fireRaf(r.now());
    await flush();

    // Subsequent frame must be able to reuse interp0 again (not locked out!).
    const interpBefore = pipe.interpolated.length;
    r.frame(33.3);
    await flush();
    expect(pipe.interpolated.length).toBe(interpBefore + 1);
    expect(pipe.interpolated[pipe.interpolated.length - 1]!.interpSlot).toBe(0);
    r.session.destroy();
  });

  it('drains severe stalls without changing backend and restores parallelism after recovery', async () => {
    const r = aneSessionRig({ manualAneRun: true, aneMaxConcurrency: 2, initial: { qualityLevel: 2 } });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    const finish = async (dt: number) => {
      r.tick(dt);
      pipe.pendingRuns.shift()!.resolve();
      await flush();
    };
    r.frame(16);
    r.frame(16);
    await finish(180);
    expect(pipe.pendingRuns).toHaveLength(2);
    r.frame(16);
    await finish(180);
    expect(pipe.pendingRuns).toHaveLength(1);
    r.frame(16);
    await finish(180);
    for (let i = 0; i < 6; i++) {
      r.frame(16);
      expect(pipe.pendingRuns).toHaveLength(1);
      await finish(10);
    }
    r.frame(16);
    expect(pipe.pendingRuns).toHaveLength(2);
    expect(r.created).toHaveLength(1);
    expect(r.calls.errors).toEqual([]);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it('pipelines 3 concurrent VFG-OFF ANE runs across 4 source slots with fused fold_pack and amortized aneMs', async () => {
    const r = aneSessionRig({ manualAneRun: true, aneMaxConcurrency: 3, initial: { qualityLevel: 2, vsrOnAne: true } });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    // Frame 1 fused fold_pack into slot 0, d3Slot 0.
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe(0);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(0);
    expect(pipe.pendingRuns[0]!.preEncoded).toBe(true);

    // Frames 2 & 3 arrive immediately (1 ms apart) -> launch in parallel on d3Slot 1 & 2 with fused fold_pack!
    r.frame(1);
    r.frame(1);
    expect(pipe.pendingRuns).toHaveLength(3);
    expect(pipe.pendingRuns.map((p) => [p.source, p.d3Slot, p.preEncoded])).toEqual([
      [0, 0, true],
      [1, 1, true],
      [2, 2, true],
    ]);

    // Frame 4 arrives while all 3 pipeline slots are busy -> ingests safely into source slot 3 (NOT fused)!
    r.frame(1);
    expect(pipe.ingestedSlots[pipe.ingestedSlots.length - 1]).toBe(3);
    expect(pipe.pendingRuns).toHaveLength(3);

    // Resolve all 3 overlapped runs 10 ms apart -> amortized aneMs must be ~10 ms, NOT 20-30 ms!
    r.tick(10);
    pipe.pendingRuns[0]!.resolve();
    await flush();
    r.tick(10);
    pipe.pendingRuns[1]!.resolve();
    await flush();
    r.tick(10);
    pipe.pendingRuns[2]!.resolve();
    await flush();

    // FIFO presentation order preserved and Frame 4 kicked automatically.
    expect(pipe.presentedCalls).toEqual([
      { source: 0, d3Slot: 0 },
      { source: 1, d3Slot: 1 },
      { source: 2, d3Slot: 2 },
    ]);
    expect(pipe.pendingRuns).toHaveLength(4);
    expect(pipe.pendingRuns[3]!.source).toBe(3);
    expect(pipe.pendingRuns[3]!.preEncoded).toBe(false);

    r.tick(600);
    pipe.pendingRuns[3]!.resolve();
    await flush();
    const last = r.calls.telemetry[r.calls.telemetry.length - 1]!;
    // First 3 overlapped completions were 13ms, 10ms, 10ms (amortized), not 13ms, 22ms, 31ms!
    expect(last.aneMs).toBeLessThan(200);
    r.session.destroy();
  });

  it('depth-3 hybrid VFG+ANE prefetches the next real frame on d3[0]/d3[2] and presents immediately on rVFC', async () => {
    const r = aneSessionRig({
      initial: { qualityLevel: 2, vfgEnabled: true, vsrOnAne: true },
      manualAneRun: true,
      aneMaxConcurrency: 3,
    });
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    // Initial still frame on slot 0 (d3[0]).
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 1 (Case 1: idle -> primed): ingests slot 1 (d3[2]).
    r.frame(33.3);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(1);
    expect(pipe.pendingRuns[0]!.source).toBe(1);
    expect(pipe.pendingRuns[0]!.d3Slot).toBe(2);
    expect(pipe.pendingRuns[0]!.preEncoded).toBe(true);
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 2 (first steady frame: prevSlot=1 -> d3[2], currSlot=0 -> d3[0], interp0 -> d3[1]):
    // Launches real (slot 1, d3=2), interp0 (d3=1), AND prefetch of currSlot=0 (d3=0) concurrently!
    r.frame(33.3);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(3);
    expect(pipe.pendingRuns.map((p) => [p.source, p.d3Slot, p.preEncoded])).toEqual([
      [1, 2, true],
      ['interp0', 1, true],
      [0, 0, true],
    ]);

    // Finish real(1, d3=2), interp0(d3=1), and prefetch(0, d3=0) before Frame 3 arrives.
    r.tick(10);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    r.tick(10);
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    // Present interp0 at midpoint rAF.
    r.tick(6);
    r.fireRaf(r.now());
    await flush();
    // Prefetch of slot 0 (d3=0) finishes!
    r.tick(4);
    pipe.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 3 arrives (prevSlot=0, currSlot=1):
    // Prefetch HIT! Slot 0 (d3=0) presents IMMEDIATELY on rVFC without launching a real ANE run,
    // and only interp1 (d3=1) + prefetch of currSlot=1 (d3=2) launch on ANE!
    const presentedBefore = pipe.presentedCalls.length;
    r.frame(3.3);
    await flush();
    expect(pipe.presentedCalls.slice(presentedBefore)).toEqual([{ source: 0, d3Slot: 0 }]);
    expect(pipe.pendingRuns.map((p) => [p.source, p.d3Slot, p.preEncoded])).toEqual([
      ['interp1', 1, true],
      [1, 2, true],
    ]);
    expect(FakeVideoFrame.live).toBe(0);
    r.session.destroy();
  });

  it('drops out-of-order concurrent Case 1 real frames and invalidates pre-bypass Case 2 jobs (formal counterexample regression)', async () => {
    // Sub-case A: Out-of-order concurrent Case 1 frames on d3[0] & d3[2] (e.g. high playbackRate bypass).
    const r = aneSessionRig({
      initial: { qualityLevel: 2, vfgEnabled: true, vsrOnAne: true },
      manualAneRun: true,
      aneMaxConcurrency: 3,
    });
    r.video.playbackRate = 4.0; // triggers bypass === 'rate' (Case 1 stayIdle)
    r.session.attach();
    await flush();
    const pipe = r.created[0]!;
    // Resolve initial paused still frame so slot 0 is free.
    pipe.pendingRuns.shift()!.resolve();
    await flush();
    const presented0 = pipe.presentedCalls.length;

    // Frame 1 (Case 1 -> slot 1, d3[2]) and Frame 2 (Case 1 -> slot 0, d3[0]) run concurrently.
    r.frame(33.3);
    r.frame(33.3);
    await flush();
    expect(pipe.pendingRuns).toHaveLength(2);
    const [run1, run2] = pipe.pendingRuns;
    // Frame 2 finishes BEFORE Frame 1 -> Frame 2 presents, then Frame 1 MUST be dropped (no backward present).
    run2!.resolve();
    await flush();
    expect(pipe.presentedCalls.slice(presented0)).toEqual([{ source: run2!.source, d3Slot: run2!.d3Slot }]);
    run1!.resolve();
    await flush();
    expect(pipe.presentedCalls.slice(presented0)).toHaveLength(1);
    r.session.destroy();

    // Sub-case B: hardBypass (e.g. cadence gap) breaks out of Case 2 while a Case 2 real job is in flight.
    const r2 = aneSessionRig({
      initial: { qualityLevel: 2, vfgEnabled: true, vsrOnAne: true },
      manualAneRun: true,
      aneMaxConcurrency: 2,
    });
    r2.session.attach();
    await flush();
    const pipe2 = r2.created[0]!;
    pipe2.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 1 (idle -> primed on slot 1, d3[0]) finishes.
    r2.frame(33.3);
    await flush();
    pipe2.pendingRuns.shift()!.resolve();
    await flush();

    // Frame 2 (Case 2 steady): launches real (slot 1, d3[0]) and interp0 (d3[1]) in flight.
    r2.frame(33.3);
    await flush();
    expect(pipe2.pendingRuns).toHaveLength(2);
    const [staleCase2Real, staleCase2Interp] = pipe2.pendingRuns;

    // Frame 3 arrives after a huge cadence gap (hardBypass -> Case 1 on slot 0, d3[0] queued behind staleCase2Real).
    const presentedBeforeBypass = pipe2.presentedCalls.length;
    r2.frame(500);
    await flush();

    // Old pre-bypass Case 2 real & interp jobs complete: BOTH MUST be discarded (stale aneEpoch),
    // and only the post-bypass Case 1 frame may present!
    staleCase2Real!.resolve();
    staleCase2Interp!.resolve();
    await flush();
    expect(pipe2.presentedCalls.slice(presentedBeforeBypass)).toEqual([]);
    // Post-bypass Case 1 frame now runs and presents cleanly.
    const postBypassRun = pipe2.pendingRuns[pipe2.pendingRuns.length - 1]!;
    expect(postBypassRun).not.toBe(staleCase2Real);
    expect(postBypassRun).not.toBe(staleCase2Interp);
    postBypassRun.resolve();
    await flush();
    expect(pipe2.presentedCalls.slice(presentedBeforeBypass)).toHaveLength(1);
    r2.session.destroy();
  });
});
