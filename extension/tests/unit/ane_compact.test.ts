/** The 8-bit messages of the native Neural Engine host, converted by ane_compact.wgsl on a real GPU. */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { CODED_STRIDE, compactLayout, inputParts, type AneNetwork, type CompactLayout, type CompactUse } from '../../src/pipeline/ane_backend';
import { ComposedPipeline, type AneFrameOptions, type ComposedPipelineConfig } from '../../src/pipeline/composed_pipeline';
import type { GpuContext } from '../../src/pipeline/types';
import type { VfgPipeline } from '../../src/pipeline/vfg_pipeline';
import type { TrueHdrPipeline } from '../../src/pipeline/truehdr_pipeline';
import { createTrueHdrBundle, type TrueHdrBundle, type TrueHdrManifest } from '../../src/weights/truehdr_loader';
import { createVfgWeightBundle, type VfgWeightBundle, type VfgWeightManifest } from '../../src/weights/vfg_loader';
import type { WeightBundle } from '../../src/weights/types';
import { nodeBundle, nodeGpuContext, readBack } from '../harness/node_gpu';
import { encodeReply } from '../harness/block_code';
import { halfBits, halfFromBits } from '../reference/half';

const WEIGHTS = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'public', 'weights');
const [W, H] = [62, 34];
const [NET_W, NET_H] = [64, 64];
const DEBAND = { netW: 32, netH: 16 };

function file(name: string): ArrayBuffer {
  const b = readFileSync(join(WEIGHTS, name));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
}
const json = (name: string): unknown => JSON.parse(readFileSync(join(WEIGHTS, name), 'utf8'));

/** Smooth picture with some structure, `shift` pixels to the left. */
function scene(shift: number): Float64Array {
  const rgb = new Float64Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const u = x + shift;
      rgb.set([0.5 + 0.4 * Math.sin(u / 5), 0.5 + 0.3 * Math.cos(y / 4), 0.4 + 0.3 * Math.sin((u + y) / 7), 1], 4 * (y * W + x));
    }
  }
  return rgb;
}

const toInt8 = (v: number): number => Math.round(Math.min(1, Math.max(0, v)) * 255) - 128;

describe('compact Neural Engine messages on Dawn', () => {
  let ctx: GpuContext;
  let base: ComposedPipelineConfig;
  let sources: { view: GPUTextureView; rgb: Float64Array }[];
  const textures: GPUTexture[] = [];

  beforeAll(async () => {
    ctx = await nodeGpuContext();
    const vsr: WeightBundle = await nodeBundle('low');
    const hdr: TrueHdrBundle = await createTrueHdrBundle(json('truehdr-deband.json') as TrueHdrManifest, file('truehdr-deband.bin'));
    const vfg: VfgWeightBundle = await createVfgWeightBundle(json('vfg-small.json') as VfgWeightManifest, file('vfg-small.bin'));
    base = {
      vsr: true, trueHdr: true, vfg: true, vsrModel: 'low', vsrSharpness: 0.5, vsrWeights: vsr, trueHdrWeights: hdr,
      trueHdrNetSizeOverride: DEBAND, vfgWeights: vfg, vfgTargetHeight: 0,
    };
    sources = [0, 2].map((shift) => {
      const rgb = scene(shift);
      const texture = ctx.device.createTexture({
        size: [W, H], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const half = Uint16Array.from(rgb, (v) => halfBits(v));
      ctx.device.queue.writeTexture({ texture }, half, { bytesPerRow: W * 8 }, [W, H]);
      textures.push(texture);
      return { view: texture.createView(), rgb: Float64Array.from(half, (v) => halfFromBits(v)) };
    });
  });
  afterAll(() => textures.forEach((t) => t.destroy()));

  interface Rig {
    pipe: ComposedPipeline;
    layout: CompactLayout;
    /** Message bytes and requested networks of each run. */
    runs: { input: Int8Array; use?: CompactUse }[];
    /** Ingests both pictures and runs the network of the second one. */
    /** `deferred` leaves the reply in the mapped buffer until the next present, as the session does. */
    run(frame?: AneFrameOptions, deferred?: boolean): Promise<void>;
    present(interp?: boolean): Promise<Uint8Array>;
  }
  async function rig(output: (layout: CompactLayout) => Int8Array, cfg: Partial<ComposedPipelineConfig> = {}, ms = 1, net = { width: NET_W, height: NET_H }): Promise<Rig> {
    const runs: Rig['runs'] = [];
    let layout!: CompactLayout;
    let mapped = false;
    const config = { ...base, ...cfg };
    const pipe = new ComposedPipeline({
      ...config,
      aneNetwork: async (_bundle, _level0, _depth, request): Promise<AneNetwork> => {
        expect(request!.source).toEqual({ width: W, height: H });
        layout = compactLayout(net, request!.flow ?? null, request!.deband ?? null, { vsr: ms, flow: ms, deband: ms });
        return {
          native: true, compact: layout, outputKind: 'compact', inputChannels: 6, outputChannels: 24, maxConcurrency: 3,
          level0: { width: net.width / 2, height: net.height / 2 },
          synchronousWrite: true,
          run: async (x0, _slot, target, use) => {
            const bytes = x0 instanceof ArrayBuffer ? new Uint8Array(x0) : new Uint8Array(x0.buffer, x0.byteOffset, x0.byteLength);
            runs.push({ input: new Int8Array(bytes.slice().buffer), use: { ...use } });
            const reply = encodeReply(layout, output(layout), use);
            if (!target || !mapped) return reply;
            (target as Uint8Array).set(reply);
            return target;
          },
          destroy: () => undefined,
        };
      },
    });
    await pipe.initialize(ctx, W, H, 2 * W, 2 * H);
    return {
      pipe, layout, runs,
      run: async (frame, deferred = false) => {
        mapped = deferred;
        const enc = ctx.device.createCommandEncoder();
        sources.forEach(({ view }, i) => pipe.encodeIngestTexture2d(enc, view, i as 0 | 1));
        ctx.device.queue.submit([enc.finish()]);
        await pipe.aneRunNetwork(1, 1, false, deferred, frame);
      },
      present: async (interp = false) => {
        const format = config.trueHdr ? 'rgba16float' : ctx.storageFormat;
        const canvas = ctx.device.createTexture({ size: [2 * W, 2 * H], format, usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC });
        const enc = ctx.device.createCommandEncoder();
        if (interp) {
          pipe.encodeInterpolate(enc, 0, 1);
          pipe.encodePresentInterp(enc, canvas);
        } else {
          pipe.encodePresentSlot(enc, 1, canvas);
        }
        const bpr = 1024;
        const buffer = ctx.device.createBuffer({ size: bpr * 2 * H, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        enc.copyTextureToBuffer({ texture: canvas }, { buffer, bytesPerRow: bpr }, [2 * W, 2 * H]);
        ctx.device.queue.submit([enc.finish()]);
        pipe.anePresented(1);
        const padded = await readBack(ctx.device, buffer);
        const row = 2 * W * (config.trueHdr ? 8 : 4);
        const out = new Uint8Array(row * 2 * H);
        for (let y = 0; y < 2 * H; y++) out.set(padded.subarray(y * bpr, y * bpr + row), y * row);
        canvas.destroy();
        buffer.destroy();
        return out;
      },
    };
  }
  const zeros = (layout: CompactLayout): Int8Array => new Int8Array(layout.output.bytes);
  const at = (rgb: Float64Array, x: number, y: number): number[] => {
    const i = 4 * (Math.min(y, H - 1) * W + Math.min(x, W - 1));
    return [rgb[i]!, rgb[i + 1]!, rgb[i + 2]!];
  };
  const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    expect(a.length).toBe(b.length);
    let max = 0;
    for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i]! - b[i]!));
    return max;
  };

  it('packs the picture as YCbCr 4:2:0 for VSR and as folded RGB for the debander', async () => {
    const { pipe, layout, runs, run } = await rig(zeros);
    await run();
    const { rgb } = sources[1]!;
    const [pw, ph] = [NET_W / 2, NET_H / 2];
    const vsr = new Int8Array(6 * pw * ph);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        let [cb, cr] = [0, 0];
        for (let k = 0; k < 4; k++) {
          const [r, g, b] = at(rgb, 2 * x + (k & 1), 2 * y + (k >> 1)) as [number, number, number];
          const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          vsr[(k * ph + y) * pw + x] = toInt8(luma);
          cb += (b - luma) / 1.8556 / 4;
          cr += (r - luma) / 1.5748 / 4;
        }
        vsr[(4 * ph + y) * pw + x] = Math.round(255 * cb);
        vsr[(5 * ph + y) * pw + x] = Math.round(255 * cr);
      }
    }
    const { input, use } = runs[0]!;
    expect(input.length).toBe(inputParts(layout, use).reduce((sum, [start, end]) => sum + end - start, 0));
    // Ties of the last bit may fall either way in f32.
    expect(maxDiff(input.subarray(0, vsr.length), vsr)).toBeLessThanOrEqual(1);
    expect(input.subarray(0, vsr.length).filter((v, i) => v !== vsr[i]).length).toBeLessThan(0.01 * vsr.length);

    expect(use).toMatchObject({ deband: true, flow: false });
    const [dw, dh] = [DEBAND.netW / 2, DEBAND.netH / 2];
    const deband = new Int8Array(12 * dw * dh);
    for (let y = 0; y < 2 * dh; y++) {
      for (let x = 0; x < 2 * dw; x++) {
        const c = at(rgb, Math.floor((x * W) / (2 * dw)), Math.floor((y * H) / (2 * dh)));
        const phase = 2 * (y & 1) + (x & 1);
        c.forEach((v, j) => { deband[((3 * phase + j) * dh + (y >> 1)) * dw + (x >> 1)] = toInt8(v); });
      }
    }
    expect(maxDiff(input.subarray(layout.input.flow), deband)).toBeLessThanOrEqual(1);
    pipe.destroy();
  });

  it('decodes every width of the block code over several messages', async () => {
    const size = { width: 1024, height: 576 };
    const tensors = new Int8Array(size.width * size.height * 6);
    for (let i = 0, seed = 1; i < tensors.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
      // Blocks of 0 to 8 bits in an order that no group repeats.
      const w = ((i >> 5) * 7 + (i >> 14)) % 9;
      tensors[i] = w && (seed >> (32 - w));
    }
    tensors.fill(-1, 32, 64);
    tensors.fill(-128, 64, 96);
    tensors.fill(127, 96, 128);
    const { pipe, layout, run } = await rig((l) => {
      const out = zeros(l);
      out.set(tensors);
      return out;
    }, { trueHdr: false }, 1, size);
    expect(layout.reply.bytes).toBeGreaterThan(6 * CODED_STRIDE);
    await run();
    const { d3 } = (pipe as unknown as { aneBuffers: { d3: GPUBuffer[] } }).aneBuffers;
    const actual = new Int8Array((await readBack(ctx.device, d3[1]!)).slice().buffer, 0, tensors.length);
    expect(maxDiff(actual, tensors)).toBe(0);
    pipe.destroy();
  });

  it('uploads only the outputs of the networks each frame used', async () => {
    let run = 0;
    const tensors = (layout: CompactLayout): Int8Array => {
      const out = zeros(layout);
      out.fill(run, 0, layout.output.flow);
      new Uint16Array(out.buffer, layout.output.flow, (layout.output.deband - layout.output.flow) / 2).fill(halfBits(run));
      out.fill(run % 19, layout.output.deband, layout.output.bytes);
      return out;
    };
    const rigged = await rig(tensors);
    const { layout, pipe } = rigged;
    const { d3 } = (pipe as unknown as { aneBuffers: { d3: GPUBuffer[] } }).aneBuffers;
    const expected = zeros(layout);
    const frame = (flow: boolean, deband: boolean): AneFrameOptions => ({ skipDeband: !deband, ...(flow ? { prev: 0, fps: 30 } : {}) });
    for (const [flow, deband] of [[true, true], [false, false], [true, false], [false, true], [true, true]] as const) {
      // The first result is discarded, as after a seek, and the next one takes its place.
      run++;
      await rigged.run(frame(true, true), true);
      run++;
      await rigged.run(frame(flow, deband), true);
      expect(rigged.runs.at(-1)!.use).toMatchObject({ flow, deband });
      await rigged.present(flow);
      if (flow) await rigged.present();
      const values = tensors(layout);
      const { output } = layout;
      expected.set(values.subarray(0, output.flow));
      if (flow) expected.set(values.subarray(output.flow, output.deband), output.flow);
      if (deband) expected.set(values.subarray(output.deband), output.deband);
      const actual = new Int8Array((await readBack(ctx.device, d3[1]!)).slice().buffer, 0, expected.length);
      expect(maxDiff(actual, expected)).toBe(0);
    }
    pipe.destroy();
  });

  it('adds the 4:2:0 residual to the baseline', async () => {
    const [pw, ph] = [NET_W / 2, NET_H / 2];
    // One smooth function of the output position in every plane.
    const wave = (x: number, y: number, k: number): number => 0.12 * Math.sin((x + 3 * k) / 9) * Math.cos((y - k) / 11);
    const residual = (layout: CompactLayout): Int8Array => {
      const out = zeros(layout);
      for (let y = 0; y < ph; y++) {
        for (let x = 0; x < pw; x++) {
          for (let k = 0; k < 16; k++) out[(k * ph + y) * pw + x] = Math.round(255 * wave(4 * x + (k & 3), 4 * y + (k >> 2), 0));
          for (let k = 0; k < 4; k++) {
            const [cx, cy] = [4 * x + 2 * (k & 1) + 0.5, 4 * y + 2 * (k >> 1) + 0.5];
            out[((16 + k) * ph + y) * pw + x] = Math.round(255 * wave(cx, cy, 1));
            out[((20 + k) * ph + y) * pw + x] = Math.round(255 * wave(cx, cy, 2));
          }
        }
      }
      return out;
    };
    const cfg = { trueHdr: false, vfg: true };
    const flat = await rig(zeros, cfg);
    await flat.run();
    const baseline = await flat.present();
    const full = await rig(residual, cfg);
    await full.run();
    const actual = await full.present();
    const order = ctx.storageFormat === 'bgra8unorm' ? [2, 1, 0] : [0, 1, 2];
    let max = 0;
    // The two border pixels replicate the chroma.
    for (let y = 2; y < 2 * H - 2; y++) {
      for (let x = 2; x < 2 * W - 2; x++) {
        const [l, cb, cr] = [0, 1, 2].map((k) => 255 * wave(x, y, k)) as [number, number, number];
        [l + 1.5748 * cr, l - 0.187324 * cb - 0.468124 * cr, l + 1.8556 * cb].forEach((t, c) => {
          const i = 4 * (y * 2 * W + x) + order[c]!;
          const expected = Math.min(255, Math.max(0, baseline[i]! + t));
          // A baseline at either end was clamped before the residual was added.
          if (baseline[i]! > 0 && baseline[i]! < 255) max = Math.max(max, Math.abs(actual[i]! - expected));
        });
      }
    }
    expect(max).toBeLessThanOrEqual(3);
    flat.pipe.destroy();
    full.pipe.destroy();
  });

  it('turns the debander output into the mask of the GPU debander', async () => {
    const mask = (layout: CompactLayout): Int8Array => {
      const out = zeros(layout);
      for (let i = 0; i < 2 * DEBAND.netW * DEBAND.netH; i++) out[layout.output.deband + i] = (i * 7) % 19;
      return out;
    };
    const { pipe, layout, run, present } = await rig(mask);
    await run();
    await present();
    const hdr = (pipe as unknown as { trueHdrPipe: TrueHdrPipeline }).trueHdrPipe;
    const actual = new Float32Array((await readBack(ctx.device, hdr.maskBuffer()!)).slice().buffer);
    const planes = mask(layout).subarray(layout.output.deband);
    const pixels = DEBAND.netW * DEBAND.netH;
    const expected = new Float32Array(2 * pixels);
    for (let i = 0; i < pixels; i++) {
      const s = planes[i]! / 18;
      if (s > 0.1) expected.set([(s * 2 * W) / DEBAND.netW, planes[pixels + i]! / 15], 2 * i);
    }
    expect(maxDiff(actual.subarray(0, 2 * pixels), expected)).toBeLessThan(1e-5);
    pipe.destroy();
  });

  it('sends the flow inputs with the frame and warps with the returned flow like the GPU', async () => {
    const cfg = { trueHdr: false };
    // Reference: the flow of the GPU network, as the planes the host returns.
    const gpu = await rig(zeros, cfg);
    await gpu.run({ prev: 0, gpuFlow: true });
    expect(gpu.runs[0]!.use?.flow).toBe(false);
    const reference = await gpu.present(true);
    const vfg = (pipe: ComposedPipeline): VfgPipeline => (pipe as unknown as { vfgPipe: VfgPipeline }).vfgPipe;
    const flow = new Uint16Array((await readBack(ctx.device, vfg(gpu.pipe).flowBuffers().flow)).slice().buffer);

    const ane = await rig((layout) => {
      const out = zeros(layout);
      const px = (layout.flow!.width * layout.flow!.height) / 16;
      const planes = new Uint16Array(out.buffer, layout.output.flow, 12 * px);
      for (let i = 0; i < px; i++) for (let k = 0; k < 12; k++) planes[k * px + i] = flow[12 * i + k]!;
      return out;
    }, cfg);
    await ane.run({ prev: 0, fps: 30 });
    const { input, use } = ane.runs[0]!;
    expect(use?.flow).toBe(true);

    const enc = ctx.device.createCommandEncoder();
    vfg(ane.pipe).encodeInputs(enc, sources[0]!.view, sources[1]!.view);
    ctx.device.queue.submit([enc.finish()]);
    const { full, quarter } = vfg(ane.pipe).flowBuffers();
    const check = async (buffer: GPUBuffer, offset: number, px: number): Promise<void> => {
      const pair = new Uint16Array((await readBack(ctx.device, buffer)).slice().buffer);
      const expected = new Int8Array(6 * px);
      for (let i = 0; i < px; i++) for (let k = 0; k < 6; k++) expected[k * px + i] = toInt8(halfFromBits(pair[8 * i + k]!));
      expect(maxDiff(input.subarray(offset, offset + 6 * px), expected)).toBeLessThanOrEqual(1);
    };
    const px = ane.layout.flow!.width * ane.layout.flow!.height;
    await check(quarter, ane.layout.input.flowSmall, px / 16);
    await check(full, ane.layout.input.flow, px);

    expect(maxDiff(await ane.present(true), reference)).toBe(0);
    gpu.pipe.destroy();
    ane.pipe.destroy();
  });

  it('leaves the flow on the GPU when the networks need more than 70 % of the frame time', async () => {
    const slow = await rig(zeros, { trueHdr: false }, 13);
    await slow.run({ prev: 0, fps: 25 }); // 26 of 40 ms
    await slow.run({ prev: 0, fps: 30 }); // 26 of 33 ms
    expect(slow.runs.map((r) => r.use?.flow)).toEqual([true, false]);
    slow.pipe.destroy();
  });
});
