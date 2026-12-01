/**
 * Basic: separable Lanczos-3 for upscaling and exact Catmull-Rom for downscales. The latter
 * resamples the source frame (layout-1 preprocess
 * H(R), H(G), H(B) per tap) straight to the canvas, one dispatch per frame. The same
 * resample kernel template is used by the VSR pipeline for its internal -> target pass.
 */
import { resampleScale } from './geometry';
import { GpuMemoryLedger, UNIFORM_SLOT_BYTES } from './memory';
import { encodeFrameParams, encodeLayerParams, getComputePipeline, LANCZOS_2X_TILE_HEIGHT, type LayerParamsData } from './shader_source';
import type { FrameSource, FrameTarget, OutputKind, SRComputePipeline } from './types';
import { cubicProductTable, cubicWeightTable } from './cubic_weights';
import { lanczos3Taps } from './lanczos_weights';

/** LayerParams of a resample dispatch from a (valid) source of sw x sh. */
export function resampleParams(sw: number, sh: number, stride: number, ow: number, oh: number): LayerParamsData {
  const s = resampleScale(sw, sh, ow, oh);
  return { inW: sw, inH: sh, outW: ow, outH: oh, srcW: sw, srcH: sh, aux0: stride, aux1: stride * sh, f0: s.x, f1: s.y };
}

export function resampleGroups(ow: number, oh: number, ty = 8): [number, number] {
  return [Math.ceil(ow / 32), Math.ceil(oh / ty)];
}

export function sourceResource(src: FrameSource): GPUBindingResource {
  return src.kind === 'texture' ? src.texture : { buffer: src.buffer };
}

export function targetResource(t: FrameTarget): GPUBindingResource {
  return t.kind === 'canvas' ? t.view : { buffer: t.buffer };
}

export interface BasicOptions {
  storageFormat: GPUTextureFormat;
  /** Source variant: 'texture' in production, 'rgba8' for exact testing. */
  source?: 'texture' | 'rgba8';
  output?: OutputKind;
  /** Use Lanczos-3 for upscales. 'generic' selects the arbitrary-ratio kernel for A/B tests. */
  lanczosUpscale?: boolean | 'generic';
  /** Use false to benchmark cubic with the size-independent fraction table. */
  cubicProducts?: boolean;
}

const AXIS_SAMPLE_WORDS = 8;

function lanczosAxes(inWidth: number, inHeight: number, outWidth: number, outHeight: number): ArrayBuffer {
  const data = new ArrayBuffer(4 * AXIS_SAMPLE_WORDS * (outWidth + outHeight));
  const base = new Int32Array(data);
  const weights = new Float32Array(data);
  function fill(input: number, output: number, offset: number): void {
    for (let i = 0; i < output; i++) {
      const center = ((i + 0.5) * input) / output - 0.5;
      const taps = lanczos3Taps(center);
      const at = (offset + i) * AXIS_SAMPLE_WORDS;
      base[at] = taps.first;
      weights.set(taps.weights, at + 1);
    }
  }
  fill(inWidth, outWidth, 0);
  fill(inHeight, outHeight, outWidth);
  return data;
}

export class BasicPipeline implements SRComputePipeline {
  readonly id = 'bicubic-q0';
  private device: GPUDevice | null = null;
  private pipeline: GPUComputePipeline | null = null;
  private ledger = new GpuMemoryLedger();
  private params: GPUBuffer | null = null;
  private weights: GPUBuffer | null = null;
  private filter: 'cubic' | 'cubicProducts' | 'lanczos' | 'lanczos2x' = 'cubic';
  private scale = 0;
  private groups: [number, number] = [0, 0];
  private sharpness = 0.5;
  private readonly source: 'texture' | 'rgba8';
  private readonly output: OutputKind;

  constructor(private readonly options: BasicOptions) {
    this.source = options.source ?? 'texture';
    this.output = options.output ?? 'canvas';
  }

  get scaleFactor(): number {
    return this.scale;
  }

  async initialize(device: GPUDevice, inWidth: number, inHeight: number, outWidth: number, outHeight: number): Promise<void> {
    const params = encodeLayerParams(resampleParams(inWidth, inHeight, inWidth, outWidth, outHeight));
    const lanczos = !!this.options.lanczosUpscale && outWidth >= inWidth && outHeight >= inHeight;
    const lanczos2x = this.options.lanczosUpscale === true && outWidth === 2 * inWidth && outHeight === 2 * inHeight;
    const products = !lanczos && this.options.cubicProducts !== false
      ? cubicProductTable(inWidth, inHeight, outWidth, outHeight)
      : null;
    const pipeline = await getComputePipeline(device, {
      kind: 'resample', source: this.source, output: this.output, storageFormat: this.options.storageFormat,
      lanczos: lanczos || undefined, lanczos2x: lanczos2x || undefined, cubicProducts: products ? true : undefined,
    });
    const filter = lanczos2x ? 'lanczos2x' : lanczos ? 'lanczos' : products ? 'cubicProducts' : 'cubic';
    if (this.device !== device) {
      this.ledger.releaseAll();
      this.weights = null;
      this.device = device;
      this.params = this.ledger.createBuffer(device, {
        label: 'q0-params',
        size: UNIFORM_SLOT_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    } else if (this.weights && this.filter !== filter) {
      this.ledger.release(this.weights);
      this.weights = null;
    }
    this.filter = filter;
    if (!lanczos2x) {
      const weights = lanczos ? lanczosAxes(inWidth, inHeight, outWidth, outHeight) : products ?? cubicWeightTable();
      const allocate = !this.weights || this.weights.size < weights.byteLength;
      if (allocate) {
        if (this.weights) this.ledger.release(this.weights);
        this.weights = this.ledger.createBuffer(device, {
          label: lanczos ? 'q0-lanczos-axes' : 'q0-cubic',
          size: weights.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
      }
      if (lanczos || products || allocate) device.queue.writeBuffer(this.weights!, 0, weights);
    }
    this.pipeline = pipeline;
    this.scale = outWidth / inWidth;
    this.groups = resampleGroups(outWidth, outHeight, lanczos2x ? LANCZOS_2X_TILE_HEIGHT : undefined);
    device.queue.writeBuffer(this.params!, 0, params);
  }

  execute(
    commandEncoder: GPUCommandEncoder,
    externalTexture: GPUExternalTexture,
    targetCanvasView: GPUTextureView,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    this.encodeFrame(commandEncoder, { kind: 'texture', texture: externalTexture }, { kind: 'canvas', view: targetCanvasView }, timestampWrites);
  }

  encodeFrame(encoder: GPUCommandEncoder, source: FrameSource, target: FrameTarget, timestampWrites?: GPUComputePassTimestampWrites): void {
    if (!this.device || !this.pipeline || !this.params) throw new Error('BasicPipeline.execute before initialize');
    if (source.kind !== this.source) throw new Error(`pipeline expects a '${this.source}' source, got '${source.kind}'`);
    if (target.kind !== this.output) throw new Error(`pipeline expects a '${this.output}' target, got '${target.kind}'`);
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.params, offset: 0, size: UNIFORM_SLOT_BYTES } },
      { binding: 1, resource: sourceResource(source) },
      { binding: 2, resource: targetResource(target) },
    ];
    if (this.weights) entries.push({ binding: 3, resource: { buffer: this.weights } });
    const bindGroup = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries });
    const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : {});
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(...this.groups);
    pass.end();
  }

  /** Quality 0 has no learned residual: the setting is validated and kept for reporting. */
  setSharpness(sharpness: number): void {
    encodeFrameParams(sharpness);
    this.sharpness = sharpness;
  }

  get currentSharpness(): number {
    return this.sharpness;
  }

  memoryBytes(): number {
    return this.ledger.totalBytes;
  }

  destroy(): void {
    this.ledger.releaseAll();
    this.device = null;
    this.pipeline = null;
    this.params = null;
    this.weights = null;
  }
}
