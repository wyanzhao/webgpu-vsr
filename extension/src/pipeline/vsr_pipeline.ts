/**
 * RTX VSR folded low/medium network as one WebGPU compute pass per frame
 * (docs/IMPLEMENTATION_NOTES.md sections 3 and 4).
 *
 * Dispatch order: fold(src -> cat0.U) . for l = 0..3 { rbA(cat_l.U -> mid),
 * rbB(mid + cat_l.U -> cat_l.skip, pooled -> cat_{l+1}.U | x4) } . rb4A(x4 -> mid) .
 * rb4B(mid + x4 -> b4) . for L = 3..0 { up(prev -> cat_L.U), tbA(cat_L -> mid),
 * tbB(mid + cat_L -> cat_L.U in place) } . head(cat0.U + src -> canvas | internal) .
 * [resample(internal -> canvas)]. The internal image aliases `mid` (memory.ts).
 */
import { GpuMemoryLedger, INTERNAL_ALIAS, UNIFORM_SLOT_BYTES, planFits, planVsrMemory, vsrDispatchCount, type VsrBufferName, type VsrMemoryPlan } from './memory';
import {
  convChunk,
  convTiling,
  encodeFrameParams,
  encodeLayerParams,
  getComputePipeline,
  resampleParams,
  type ConvSpec,
  type FoldSpec,
  type HeadSpec,
  type LayerParamsData,
  type ResampleSpec,
  type ShaderSpec,
} from './shader_source';
import {
  isUnfoldedModel,
  modelSizeOf,
  type FrameSource,
  type FrameTarget,
  type ModelId,
  type OutputKind,
  type SRComputePipeline,
  type SourceKind,
} from './types';
import { MODEL_CHANNELS, modelInputChannels, type LayerName, type TensorOp, type WeightBundle } from '../weights/types';
import { getCachedWeightBuffer, loadWeightBundle, vec4Offset } from '../weights/loader';
import { cubicProductTable, cubicWeightTable } from './cubic_weights';
import { isDirectOutput, type Size } from './geometry';

/** Optional persistent texture views supplied at initialize() to pre-bake static bind groups. */
export interface VsrPersistentViews {
  /** Persistent rgba16float output view when output === 'fp16-texture'. */
  outputView?: GPUTextureView;
  /** Persistent texture_2d<f32> input views when source === 'texture2d'. */
  inputViews?: readonly GPUTextureView[];
}

export interface VsrPipelineOptions {
  model: ModelId;
  storageFormat: GPUTextureFormat;
  /** Weight bundle, or a loader invoked once on first initialize. */
  weights?: WeightBundle | (() => Promise<WeightBundle>);
  /** Source variant ('texture' in production, 'texture2d' when fed by VFG). */
  source?: SourceKind;
  /** Output variant ('canvas' in production, 'fp16-texture' when feeding TrueHDR, 'buffer' = planar FP16 / packed RGBA8). */
  output?: OutputKind;
  /** Initial sharpness in [0, 1] (default 0.5 for backwards compatibility). */
  sharpness?: number;
  /** Persistent rgba16float output view when output === 'fp16-texture' (can also be supplied to initialize()). */
  outputView?: GPUTextureView;
  /** Persistent texture_2d<f32> input views when source === 'texture2d' (can also be supplied to initialize()). */
  inputViews?: readonly GPUTextureView[];
  /** Use false for an A/B comparison with the standard convolution tiling. */
  compactConvolutions?: boolean;
  /** Use false to benchmark the original folded input and head dispatches. */
  optimizedKernels?: boolean;
  /** Use false to compare zero gain against the full network. */
  bypassZeroGain?: boolean;
  /** Use false to compare resampling against the fraction table. */
  cubicProducts?: boolean;
  /** Optional fast native-FP16 mode (approx. 10-20% faster, visually identical; off by default). */
  fastFp16?: boolean;
  /** Use false for an A/B comparison against the unpacked KRSC dot-product kernels. */
  packedWeights?: boolean;
  /** Compile and allocate only the SR head (+ optional resample), skipping the U-Net body (ANE mode). */
  headOnly?: boolean;
  /** Unfolded ANE mode: head reads planar [12, H0, W0] residual T directly instead of running head convs on cat0. */
  precomputedResidual?: boolean;
  /** Folded ANE mode: head reads planar [K0, H0, W0] d3 directly from residualBuffer (skips unpack and cat0). */
  planarD3?: boolean;
  /**
   * Native ANE mode: head reads the residual of any model as 8-bit YCbCr planes of this size,
   * which is half the size of the network and may exceed half the size of the source.
   */
  compactResidual?: Size;
}

/**
 * Base URL of the bundled weights: the extension origin when running inside Chrome. It is taken from
 * the URL of a file, because `use_dynamic_url` applies only to paths that match the manifest's
 * web-accessible patterns, which the bare directory does not.
 */
export function defaultWeightsBaseUrl(): string {
  const rt = (globalThis as { chrome?: { runtime?: { getURL?: (p: string) => string } } }).chrome?.runtime;
  return rt?.getURL ? new URL('.', rt.getURL('weights/manifest.json')).href : '/weights/';
}

function sourceResource(source: FrameSource): GPUBindingResource {
  if (source.kind === 'texture') return source.texture;
  if (source.kind === 'texture2d') return source.view;
  return { buffer: source.buffer };
}

function targetResource(target: FrameTarget): GPUBindingResource {
  if (target.kind === 'canvas' || target.kind === 'fp16-texture') return target.view;
  return { buffer: target.buffer };
}

export type BufferRef = VsrBufferName | 'weights';

export interface VsrStep {
  label: string;
  spec: ShaderSpec;
  params: LayerParamsData;
  groups: [number, number];
  /** Buffers bound at bindings 1.. for conv steps (weights, src, dst, [pool]). */
  buffers?: BufferRef[];
}

interface CompiledStep extends VsrStep {
  slot: number;
  pipeline: GPUComputePipeline;
  bindGroup?: GPUBindGroup;
}

export class VsrPipeline implements SRComputePipeline {
  readonly id: string;
  readonly scaleFactor = 2;
  readonly model: ModelId;
  private readonly source: SourceKind;
  private readonly output: OutputKind;
  private device: GPUDevice | null = null;
  private initGen = 0;
  private bundle: WeightBundle | null = null;
  private weightLoader: (() => Promise<WeightBundle>) | null;
  private weightBuffer: GPUBuffer | null = null;
  private readonly ledger = new GpuMemoryLedger();
  private buffers = new Map<VsrBufferName, GPUBuffer>();
  private allocated: VsrMemoryPlan | null = null;
  private plan: VsrMemoryPlan | null = null;
  private steps: CompiledStep[] = [];
  private baselineHead: CompiledStep | null = null;
  private sharpness: number;
  private frameUniformSynced = false;
  private foldViewCache = new WeakMap<GPUTextureView, GPUBindGroup>();
  private headViewCache = new WeakMap<GPUTextureView, GPUBindGroup>();
  private headPairCache = new WeakMap<GPUTextureView, WeakMap<GPUTextureView, GPUBindGroup>>();
  private baselineViewCache = new WeakMap<GPUTextureView, GPUBindGroup>();
  private baselinePairCache = new WeakMap<GPUTextureView, WeakMap<GPUTextureView, GPUBindGroup>>();
  private resampleViewCache = new WeakMap<GPUTextureView, GPUBindGroup>();

  constructor(private readonly options: VsrPipelineOptions) {
    this.model = options.model;
    this.id = `rtx-vsr-${options.model}${options.fastFp16 ? '-fp16' : ''}`;
    this.source = options.source ?? 'texture';
    this.output = options.output ?? 'canvas';
    this.sharpness = options.sharpness ?? 0.5;
    if (!(this.sharpness >= 0 && this.sharpness <= 1)) {
      throw new RangeError(`sharpness must be in [0, 1], got ${this.sharpness}`);
    }
    const w = options.weights;
    if (w && typeof w !== 'function') {
      this.bundle = w;
      this.weightLoader = null;
    } else {
      this.weightLoader = w ?? (() => loadWeightBundle(options.model, { baseUrl: defaultWeightsBaseUrl() }));
    }
  }

  /** Dispatch labels in recording order (fold, rb0A, rb0B, ..., head[, resample]). */
  get stepLabels(): string[] {
    return this.steps.map((s) => s.label);
  }

  /** Current memory plan (after initialize). */
  get memoryPlan(): VsrMemoryPlan | null {
    return this.plan;
  }

  get direct(): boolean {
    return this.plan?.direct ?? true;
  }

  /** True when initialize() for this geometry will reuse every existing activation buffer in place. */
  canResizeInPlace(inWidth: number, inHeight: number, outWidth: number, outHeight: number): boolean {
    if (!this.allocated) return false;
    const direct = isDirectOutput(inWidth, inHeight, outWidth, outHeight);
    const products = !direct && this.options.cubicProducts !== false
      ? cubicProductTable(2 * inWidth, 2 * inHeight, outWidth, outHeight)
      : null;
    const next = planVsrMemory(this.model, inWidth, inHeight, outWidth, outHeight, products?.byteLength, {
      headOnly: this.options.headOnly,
      precomputedResidual: this.options.precomputedResidual || !!this.options.compactResidual,
      planarD3: this.options.planarD3,
    });
    return planFits(this.allocated, next);
  }

  async initialize(
    device: GPUDevice,
    inWidth: number,
    inHeight: number,
    outWidth: number,
    outHeight: number,
    views?: VsrPersistentViews,
  ): Promise<void> {
    if (!device.features.has('shader-f16')) throw new Error('RTX VSR requires the shader-f16 feature');
    const gen = ++this.initGen;
    if (this.device !== device) {
      this.releaseGpu();
      this.device = device;
    }
    if (!this.bundle) {
      const loaded = await this.weightLoader!();
      if (gen !== this.initGen) return;
      if (loaded.model !== this.model) throw new Error(`weights are for '${loaded.model}', pipeline is '${this.model}'`);
      this.bundle = loaded;
    }
    const packedWeights = this.options.packedWeights !== false;
    const headOnly = !!this.options.headOnly;
    const compactResidual = this.options.compactResidual;
    const precomputedResidual = !!compactResidual || (!!this.options.precomputedResidual && isUnfoldedModel(this.model));
    const planarD3 = !!this.options.planarD3 && !isUnfoldedModel(this.model);
    if (!precomputedResidual && !this.weightBuffer) {
      this.weightBuffer = getCachedWeightBuffer(device, this.bundle, packedWeights);
    }
    const direct = isDirectOutput(inWidth, inHeight, outWidth, outHeight);
    const products = !direct && this.options.cubicProducts !== false
      ? cubicProductTable(2 * inWidth, 2 * inHeight, outWidth, outHeight)
      : null;
    const plan = planVsrMemory(this.model, inWidth, inHeight, outWidth, outHeight, products?.byteLength, {
      headOnly,
      precomputedResidual,
      planarD3,
    });
    if (!this.allocated || !planFits(this.allocated, plan)) {
      this.ledger.releaseAll();
      this.buffers.clear();
      for (const b of plan.buffers) {
        const usage =
          b.name === 'params' || b.name === 'frame'
            ? GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
            : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const buffer = this.ledger.createBuffer(device, { label: `vsr-${b.name}`, size: b.bytes, usage });
        this.buffers.set(b.name, buffer);
      }
      this.allocated = plan;
      this.frameUniformSynced = false;
    }
    if (!direct) device.queue.writeBuffer(this.buffer('cubic'), 0, products ?? cubicWeightTable());
    this.plan = plan;
    this.clearViewCaches();
    const steps = buildVsrProgram(
      this.model,
      plan,
      (l, k, o) => this.offset(l, k, o),
      this.source,
      this.output,
      this.options.storageFormat,
      this.options.compactConvolutions,
      !!products,
      this.options.optimizedKernels,
      this.options.fastFp16,
      packedWeights,
      headOnly,
      precomputedResidual,
      planarD3,
      compactResidual,
    );
    const headSlot = steps.length - (plan.direct ? 1 : 2);
    const head = steps[headSlot];
    const unfolded = isUnfoldedModel(this.model) || !!compactResidual;
    const baselineSpec: HeadSpec | null = this.options.bypassZeroGain !== false && head.spec.kind === 'head'
      ? { ...head.spec, k0: 0, featStride: 0, htx: 8, hty: 8, baselineOnly: true, precomputedT: undefined, compactT: undefined, planarD3: undefined }
      : null;
    const baselineTile = unfolded ? 8 : 16;
    const baselineGroups: [number, number] = [Math.ceil(inWidth / baselineTile), Math.ceil(inHeight / baselineTile)];
    device.pushErrorScope('validation');
    let initialized = false;
    let scopeError: GPUError | null;
    try {
      const [pipelines, baseline] = await Promise.all([
        Promise.all(steps.map((s) => getComputePipeline(device, s.spec))),
        baselineSpec && getComputePipeline(device, baselineSpec),
      ]);
      if (gen !== this.initGen) return;
      this.baselineHead = baseline && baselineSpec ? { ...head, spec: baselineSpec, groups: baselineGroups, slot: headSlot, pipeline: baseline } : null;
      const params = this.buffers.get('params')!;
      this.steps = steps.map((s, i) => {
        device.queue.writeBuffer(params, i * UNIFORM_SLOT_BYTES, encodeLayerParams(s.params));
        const compiled: CompiledStep = { ...s, slot: i, pipeline: pipelines[i] };
        if (s.buffers) {
          compiled.bindGroup = device.createBindGroup({
            label: s.label,
            layout: pipelines[i].getBindGroupLayout(0),
            entries: [this.paramsEntry(i), ...s.buffers.map((name, j) => ({ binding: j + 1, resource: { buffer: this.buffer(name) } }))],
          });
        }
        return compiled;
      });
      const frame = this.buffers.get('frame')!;
      if (!this.frameUniformSynced) {
        device.queue.writeBuffer(frame, 0, encodeFrameParams(this.sharpness));
        this.frameUniformSynced = true;
      }
      this.prebakePersistentViews(views?.outputView ?? this.options.outputView, views?.inputViews ?? this.options.inputViews, frame);
      initialized = true;
    } finally {
      const scope = device.popErrorScope();
      // Cleanup must not replace the original compilation or binding error.
      scopeError = await (initialized ? scope : scope.catch(() => null));
    }
    if (scopeError) throw new Error(`VSR pipeline initialisation failed: ${scopeError.message}`);
  }

  execute(
    commandEncoder: GPUCommandEncoder,
    externalTexture: GPUExternalTexture,
    targetCanvasView: GPUTextureView,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    this.encodeFrame(commandEncoder, { kind: 'texture', texture: externalTexture }, { kind: 'canvas', view: targetCanvasView }, timestampWrites);
  }

  /**
   * Record the whole network into one compute pass. `stopAfter` ends the pass
   * after the named dispatch (see stepLabels) to inspect
   * intermediate activations; `startAt` begins it at the named dispatch (the Neural Engine
   * backend runs 'fold' and, after the network, 'head' onwards).
   */
  encodeFrame(
    encoder: GPUCommandEncoder,
    source: FrameSource,
    target: FrameTarget,
    timestampWrites?: GPUComputePassTimestampWrites,
    stopAfter?: string,
    startAt?: string,
    residualBuffer?: GPUBuffer,
  ): void {
    const device = this.device;
    if (!device || !this.plan || !this.steps.length) throw new Error('VsrPipeline.execute before initialize');
    if (source.kind !== this.source) throw new Error(`pipeline expects a '${this.source}' source, got '${source.kind}'`);
    if (target.kind !== this.output) throw new Error(`pipeline expects a '${this.output}' target, got '${target.kind}'`);
    const frame = this.buffers.get('frame')!;
    const pass = encoder.beginComputePass(timestampWrites ? { label: this.id, timestampWrites } : { label: this.id });
    if (stopAfter !== undefined && !this.steps.some((s) => s.label === stopAfter)) throw new Error(`no dispatch named ${stopAfter}`);
    const first = startAt === undefined ? 0 : this.steps.findIndex((s) => s.label === startAt);
    if (first < 0) throw new Error(`no dispatch named ${startAt}`);
    // The head is the only consumer of the neural feature maps. Zero gain uses
    // the exact source baseline and, if needed, the same final resample dispatch.
    const baseline = this.sharpness === 0 && stopAfter === undefined ? this.baselineHead : null;
    for (let i = Math.max(baseline?.slot ?? 0, first); i < this.steps.length; i++) {
      const step = i === baseline?.slot ? baseline : this.steps[i];
      const bindGroup = step.bindGroup ?? this.frameBindGroup(step, source, target, frame, residualBuffer);
      pass.setPipeline(step.pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(step.groups[0], step.groups[1]);
      if (step.label === stopAfter) break;
    }
    pass.end();
  }

  /** Record each dispatch in its own compute pass with a timestamp pair (profiling only). */
  encodeProfiledFrame(
    encoder: GPUCommandEncoder,
    source: FrameSource,
    target: FrameTarget,
    querySet: GPUQuerySet,
  ): void {
    const device = this.device;
    if (!device || !this.plan || !this.steps.length) throw new Error('VsrPipeline.encodeProfiledFrame before initialize');
    const frame = this.buffers.get('frame')!;
    for (let i = 0; i < this.steps.length; i++) {
      const step = this.steps[i];
      const bindGroup = step.bindGroup ?? this.frameBindGroup(step, source, target, frame);
      const pass = encoder.beginComputePass({
        label: step.label,
        timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 },
      });
      pass.setPipeline(step.pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(step.groups[0], step.groups[1]);
      pass.end();
    }
  }

  setSharpness(sharpness: number): void {
    const data = encodeFrameParams(sharpness);
    if (sharpness === this.sharpness) return;
    this.sharpness = sharpness;
    const frame = this.buffers.get('frame');
    // Writes and draws are ordered on the queue. The session encodes and submits each
    // frame synchronously, well before another settings callback can change the gain.
    if (this.device && frame) {
      this.device.queue.writeBuffer(frame, 0, data);
      this.frameUniformSynced = true;
    } else {
      this.frameUniformSynced = false;
    }
  }

  memoryBytes(): number {
    return this.ledger.totalBytes + (this.weightBuffer?.size ?? 0);
  }

  /** Per-allocation breakdown (labels and bytes). */
  memoryBreakdown(): { label: string; bytes: number }[] {
    const weights = this.weightBuffer ? [{ label: `weights-${this.model}`, bytes: this.weightBuffer.size }] : [];
    return [...weights, ...this.ledger.breakdown()];
  }

  /** The buffer holding the internal planar FP16 image (resample mode only). */
  internalBuffer(): GPUBuffer | null {
    return this.plan && !this.plan.direct ? (this.buffers.get(INTERNAL_ALIAS) ?? null) : null;
  }

  /** Read access to an activation buffer (testing and diagnostics). */
  activationBuffer(name: VsrBufferName): GPUBuffer | null {
    return this.buffers.get(name) ?? null;
  }

  /** The loaded weight bundle (after initialize). */
  weightBundle(): WeightBundle | null {
    return this.bundle;
  }

  /**
   * Neural Engine backend: the fold dispatch alone (source -> U-half of cat0), recorded in its own
   * compute pass. The network then runs outside WebGPU and the frame resumes with
   * encodeFrame(..., startAt 'head').
   */
  encodeFold(encoder: GPUCommandEncoder, source: FrameSource): void {
    const device = this.device;
    if (!device || !this.plan || !this.steps.length) throw new Error('VsrPipeline.encodeFold before initialize');
    if (source.kind !== this.source) throw new Error(`pipeline expects a '${this.source}' source, got '${source.kind}'`);
    const step = this.steps[0];
    if (step.spec.kind !== 'fold') throw new Error('internal: the first dispatch is not the fold');
    const frame = this.buffers.get('frame')!;
    const bindGroup = step.bindGroup ?? this.frameBindGroup(step, source, { kind: 'buffer', buffer: this.buffer('cat0') }, frame);
    const pass = encoder.beginComputePass({ label: `${this.id}-fold` });
    pass.setPipeline(step.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(step.groups[0], step.groups[1]);
    pass.end();
  }

  /** True while zero gain bypasses the network (the head uses only the source baseline). */
  get bypassesNetwork(): boolean {
    return this.sharpness === 0 && this.baselineHead !== null;
  }

  /** Read access to the shared cached weight buffer (testing and diagnostics). */
  weightGpuBuffer(): GPUBuffer | null {
    return this.weightBuffer;
  }

  destroy(): void {
    this.initGen++;
    this.releaseGpu();
    this.device = null;
  }

  private releaseGpu(): void {
    this.ledger.releaseAll();
    // Weight buffers are cached per GPUDevice in weights/loader.ts and shared across pipelines.
    this.weightBuffer = null;
    this.buffers.clear();
    this.allocated = null;
    this.plan = null;
    this.steps = [];
    this.baselineHead = null;
    this.frameUniformSynced = false;
    this.clearViewCaches();
  }

  private clearViewCaches(): void {
    this.foldViewCache = new WeakMap();
    this.headViewCache = new WeakMap();
    this.headPairCache = new WeakMap();
    this.baselineViewCache = new WeakMap();
    this.baselinePairCache = new WeakMap();
    this.resampleViewCache = new WeakMap();
  }

  private prebakePersistentViews(
    outputView: GPUTextureView | undefined,
    inputViews: readonly GPUTextureView[] | undefined,
    frame: GPUBuffer,
  ): void {
    const plan = this.plan;
    if (!plan) return;
    if (this.output === 'fp16-texture' && outputView && !plan.direct) {
      const resample = this.steps[this.steps.length - 1];
      if (resample && resample.spec.kind === 'resample') {
        this.resampleViewCache.set(outputView, this.buildBindGroup(resample, { kind: 'texture2d', view: outputView }, { kind: 'fp16-texture', view: outputView }, frame));
      }
    }
    if (this.source === 'texture2d' && inputViews && inputViews.length > 0) {
      const fold = this.steps[0];
      const head = this.steps[this.steps.length - (plan.direct ? 1 : 2)];
      for (const inView of inputViews) {
        const src: FrameSource = { kind: 'texture2d', view: inView };
        if (fold && fold.spec.kind === 'fold') {
          this.foldViewCache.set(inView, this.buildBindGroup(fold, src, { kind: 'buffer', buffer: this.buffer('cat0') }, frame));
        }
        if (!plan.direct && head && head.spec.kind === 'head') {
          const dummyTarget: FrameTarget = { kind: 'buffer', buffer: this.buffer(INTERNAL_ALIAS) };
          if (!head.spec.precomputedT && !head.spec.planarD3) {
            this.headViewCache.set(inView, this.buildBindGroup(head, src, dummyTarget, frame));
          }
          if (this.baselineHead) {
            this.baselineViewCache.set(inView, this.buildBindGroup(this.baselineHead, src, dummyTarget, frame));
          }
        } else if (plan.direct && this.output === 'fp16-texture' && outputView && head && head.spec.kind === 'head') {
          const dst: FrameTarget = { kind: 'fp16-texture', view: outputView };
          if (!head.spec.precomputedT && !head.spec.planarD3) {
            this.setPairCache(this.headPairCache, inView, outputView, this.buildBindGroup(head, src, dst, frame));
          }
          if (this.baselineHead) {
            this.setPairCache(this.baselinePairCache, inView, outputView, this.buildBindGroup(this.baselineHead, src, dst, frame));
          }
        }
      }
    }
  }

  private setPairCache(
    outer: WeakMap<GPUTextureView, WeakMap<GPUTextureView, GPUBindGroup>>,
    inView: GPUTextureView,
    outView: GPUTextureView,
    bg: GPUBindGroup,
  ): void {
    let inner = outer.get(inView);
    if (!inner) {
      inner = new WeakMap();
      outer.set(inView, inner);
    }
    inner.set(outView, bg);
  }

  private buffer(name: BufferRef): GPUBuffer {
    const b = name === 'weights' ? this.weightBuffer : this.buffers.get(name);
    if (!b) throw new Error(`buffer ${name} is not allocated`);
    return b;
  }

  private paramsEntry(slot: number): GPUBindGroupEntry {
    return { binding: 0, resource: { buffer: this.buffer('params'), offset: slot * UNIFORM_SLOT_BYTES, size: UNIFORM_SLOT_BYTES } };
  }

  private frameBindGroup(
    step: CompiledStep,
    source: FrameSource,
    target: FrameTarget,
    frame: GPUBuffer,
    residualBuffer?: GPUBuffer,
  ): GPUBindGroup {
    const kind = step.spec.kind;
    if (kind === 'fold' && source.kind === 'texture2d') {
      let bg = this.foldViewCache.get(source.view);
      if (!bg) {
        bg = this.buildBindGroup(step, source, target, frame);
        this.foldViewCache.set(source.view, bg);
      }
      return bg;
    }
    if (kind === 'head' && source.kind === 'texture2d' && !step.spec.precomputedT && !step.spec.planarD3) {
      const isBase = !!step.spec.baselineOnly;
      if (!this.plan!.direct) {
        const cache = isBase ? this.baselineViewCache : this.headViewCache;
        let bg = cache.get(source.view);
        if (!bg) {
          bg = this.buildBindGroup(step, source, target, frame);
          cache.set(source.view, bg);
        }
        return bg;
      }
      if (target.kind === 'fp16-texture') {
        const outer = isBase ? this.baselinePairCache : this.headPairCache;
        let bg = outer.get(source.view)?.get(target.view);
        if (!bg) {
          bg = this.buildBindGroup(step, source, target, frame);
          this.setPairCache(outer, source.view, target.view, bg);
        }
        return bg;
      }
    }
    if (kind === 'resample' && target.kind === 'fp16-texture') {
      let bg = this.resampleViewCache.get(target.view);
      if (!bg) {
        bg = this.buildBindGroup(step, source, target, frame);
        this.resampleViewCache.set(target.view, bg);
      }
      return bg;
    }
    return this.buildBindGroup(step, source, target, frame, residualBuffer);
  }

  private buildBindGroup(
    step: CompiledStep,
    source: FrameSource,
    target: FrameTarget,
    frame: GPUBuffer,
    residualBuffer?: GPUBuffer,
  ): GPUBindGroup {
    const device = this.device!;
    const entries: GPUBindGroupEntry[] = [this.paramsEntry(step.slot)];
    const kind = step.spec.kind;
    if (kind === 'fold') {
      entries.push({ binding: 1, resource: { buffer: this.buffer('cat0') } }, { binding: 2, resource: sourceResource(source) });
    } else if (kind === 'head') {
      const out: GPUBindingResource = this.plan!.direct ? targetResource(target) : { buffer: this.buffer(INTERNAL_ALIAS) };
      if (!step.spec.baselineOnly) {
        if (step.spec.precomputedT) {
          if (!residualBuffer) throw new Error('VsrPipeline: precomputedT head requires a residualBuffer');
          entries.push(
            { binding: 1, resource: { buffer: frame } },
            { binding: 3, resource: { buffer: residualBuffer } },
          );
        } else if (step.spec.planarD3) {
          if (!residualBuffer) throw new Error('VsrPipeline: planarD3 head requires a residualBuffer');
          entries.push(
            { binding: 1, resource: { buffer: frame } },
            { binding: 2, resource: { buffer: this.buffer('weights') } },
            { binding: 3, resource: { buffer: residualBuffer } },
          );
        } else {
          entries.push(
            { binding: 1, resource: { buffer: frame } },
            { binding: 2, resource: { buffer: this.buffer('weights') } },
            { binding: 3, resource: { buffer: this.buffer('cat0') } },
          );
        }
      }
      entries.push({ binding: 4, resource: sourceResource(source) }, { binding: 5, resource: out });
    } else if (kind === 'resample') {
      entries.push(
        { binding: 1, resource: { buffer: this.buffer(INTERNAL_ALIAS) } },
        { binding: 2, resource: targetResource(target) },
        { binding: 3, resource: { buffer: this.buffer('cubic') } },
      );
    } else {
      throw new Error(`step ${step.label} has no static bind group`);
    }
    return device.createBindGroup({ label: step.label, layout: step.pipeline.getBindGroupLayout(0), entries });
  }

  private offset(layer: LayerName, kind: 'weight' | 'bias', op: TensorOp): number {
    return vec4Offset(this.bundle!.tensor(layer, kind, op));
  }
}

/** Tensor offset (vec4<f16> units) lookup used to fill the dispatch parameters. */
export type TensorOffsetFn = (layer: LayerName, kind: 'weight' | 'bias', op: TensorOp) => number;

/**
 * The complete per-frame dispatch program for a memory plan: shader specialisation,
 * uniform parameters, workgroup counts and buffer bindings of every dispatch, in order.
 */
export function buildVsrProgram(
  model: ModelId,
  plan: VsrMemoryPlan,
  offsetOf: TensorOffsetFn,
  source: SourceKind,
  output: OutputKind,
  storageFormat: GPUTextureFormat,
  allowCompact = true,
  cubicProducts = false,
  optimizedKernels = true,
  fastFp16 = false,
  packedWeights = true,
  headOnly = false,
  precomputedResidual = false,
  planarD3 = false,
  compactResidual?: Size,
): VsrStep[] {
  const K = MODEL_CHANNELS[model];
  const unfolded = isUnfoldedModel(model);
  const L = plan.levels;
  const cs = plan.catStride;
  const xs = plan.x4b4Stride;
  const W = plan.input.width;
  const H = plan.input.height;
  const steps: VsrStep[] = [];
  const catName = (l: number) => `cat${l}` as VsrBufferName;
  const compactModel = allowCompact ? model : undefined;
  const conv = (
    label: string,
    spec: Omit<ConvSpec, 'kind' | 'kb' | 'tx' | 'ty' | 'cch'>,
    inLevel: number,
    outLevel: number,
    layer: LayerName,
    op3: TensorOp,
    buffers: BufferRef[],
  ) => {
    const t = convTiling(spec.k, spec.proj?.cin ?? 0, L[outLevel].width * L[outLevel].height, compactModel, fastFp16, packedWeights, spec.upsample);
    const tileIn = spec.upsample ? { w: t.tx / 2, h: t.ty / 2 } : { w: t.tx, h: t.ty };
    const full: ConvSpec = {
      kind: 'conv',
      ...spec,
      upsampleCse: spec.upsample && t.kb <= 8 ? true : undefined,
      fastFp16: fastFp16 || undefined,
      packedWeights: packedWeights || undefined,
      ...t,
      cch: convChunk(spec.cin, tileIn.w, tileIn.h, packedWeights ? 6144 : 16384),
    };
    const params: LayerParamsData = {
      inW: L[inLevel].width,
      inH: L[inLevel].height,
      outW: L[outLevel].width,
      outH: L[outLevel].height,
      w3: offsetOf(layer, 'weight', op3),
      b3: offsetOf(layer, 'bias', op3),
      w1: spec.proj ? offsetOf(layer, 'weight', '1x1') : 0,
    };
    steps.push({
      label,
      spec: full,
      params,
      groups: [Math.ceil(L[outLevel].width / t.tx), Math.ceil(L[outLevel].height / t.ty)],
      buffers: ['weights', ...buffers],
    });
  };

  if (!headOnly) {
    // The diagnostic half4 source can supply all four lanes; unfolded high has 8 input channels (RGB + 5 zeros).
    const foldedRgb = !unfolded && optimizedKernels && source !== 'half4';
    const fold: FoldSpec = { kind: 'fold', source, catStride: cs[0], unfolded: unfolded || undefined };
    steps.push({
      label: 'fold',
      spec: fold,
      params: { outW: L[0].width, outH: L[0].height, srcW: W, srcH: H },
      groups: [Math.ceil(L[0].width / 16), Math.ceil(L[0].height / 16)],
    });

    for (let i = 0; i < 4; i++) {
      const layer = `rb${i}` as LayerName;
      const cin = i === 0 ? modelInputChannels(model) : K[i - 1];
      conv(`${layer}A`, { cin, inStride: cs[i], inOffset: 0, k: K[i], outStride: K[i], outOffset: 0, upsample: false, foldedRgb: i === 0 && foldedRgb ? 'input' : undefined }, i, i, layer, '3x3_0', [
        catName(i),
        'mid',
      ]);
      const poolStride = i < 3 ? cs[i + 1] : xs;
      conv(
        `${layer}B`,
        {
          cin: K[i],
          inStride: K[i],
          inOffset: 0,
          k: K[i],
          outStride: cs[i],
          outOffset: K[i],
          upsample: false,
          proj: { cin, offset: 0 },
          foldedRgb: i === 0 && foldedRgb ? 'projection' : undefined,
          pool: { stride: poolStride, offset: 0 },
        },
        i,
        i,
        layer,
        '3x3_1',
        ['mid', catName(i), i < 3 ? catName(i + 1) : 'x4b4'],
      );
    }
    conv('rb4A', { cin: K[3], inStride: xs, inOffset: 0, k: K[4], outStride: K[4], outOffset: 0, upsample: false }, 4, 4, 'rb4', '3x3_0', [
      'x4b4',
      'mid',
    ]);
    conv(
      'rb4B',
      { cin: K[4], inStride: K[4], inOffset: 0, k: K[4], outStride: xs, outOffset: K[3], upsample: false, proj: { cin: K[3], offset: 0 } },
      4,
      4,
      'rb4',
      '3x3_1',
      ['mid', 'x4b4'],
    );
    for (let j = 0; j < 4; j++) {
      const lv = 3 - j;
      const layer = `tb${j}` as LayerName;
      const prev = j === 0 ? { buf: 'x4b4' as VsrBufferName, stride: xs, off: K[3], ch: K[4] } : { buf: catName(lv + 1), stride: cs[lv + 1], off: 0, ch: K[lv + 1] };
      conv(
        `${layer}U`,
        { cin: prev.ch, inStride: prev.stride, inOffset: prev.off, k: K[lv], outStride: cs[lv], outOffset: 0, upsample: true },
        lv + 1,
        lv,
        layer,
        '3x3_u',
        [prev.buf, catName(lv)],
      );
      conv(`${layer}A`, { cin: 2 * K[lv], inStride: cs[lv], inOffset: 0, k: K[lv], outStride: K[lv], outOffset: 0, upsample: false }, lv, lv, layer, '3x3_0', [
        catName(lv),
        'mid',
      ]);
      conv(
        `${layer}B`,
        { cin: K[lv], inStride: K[lv], inOffset: 0, k: K[lv], outStride: cs[lv], outOffset: 0, upsample: false, proj: { cin: 2 * K[lv], offset: 0 } },
        lv,
        lv,
        layer,
        '3x3_1',
        ['mid', catName(lv)],
      );
    }
  }
  const headOutput: OutputKind = plan.direct ? output : 'buffer';
  const usePrecomputedT = !!compactResidual || (unfolded && precomputedResidual);
  const unfoldedHead = unfolded || !!compactResidual;
  const usePlanarD3 = !unfolded && planarD3;
  const headHtx = unfoldedHead ? 8 : optimizedKernels ? (packedWeights || modelSizeOf(model) === 'low' ? 8 : 4) : 8;
  const headHty = unfoldedHead ? 8 : optimizedKernels ? 4 : 8;
  const head: HeadSpec = {
    kind: 'head',
    k0: usePrecomputedT ? 0 : K[0],
    featStride: usePrecomputedT ? 0 : cs[0],
    htx: headHtx,
    hty: headHty,
    unfolded: unfoldedHead || undefined,
    precomputedT: usePrecomputedT || undefined,
    compactT: compactResidual ? true : undefined,
    planarD3: usePlanarD3 || undefined,
    source,
    output: headOutput,
    storageFormat,
    optimized: unfoldedHead ? undefined : optimizedKernels,
    fastFp16: fastFp16 || undefined,
    packedWeights: usePrecomputedT ? undefined : packedWeights || undefined,
  };
  steps.push({
    label: 'head',
    spec: head,
    params: {
      inW: compactResidual?.width ?? L[0].width,
      inH: compactResidual?.height ?? L[0].height,
      outW: 2 * W,
      outH: 2 * H,
      w3: usePrecomputedT ? 0 : offsetOf('sr', 'weight', '3x3'),
      b3: usePrecomputedT ? 0 : offsetOf('sr', 'bias', '3x3'),
      w1: usePrecomputedT ? 0 : offsetOf('sr', 'weight', '1x1'),
      b1: usePrecomputedT ? 0 : offsetOf('sr', 'bias', '1x1'),
      srcW: W,
      srcH: H,
    },
    groups: unfoldedHead
      ? [Math.ceil(W / headHtx), Math.ceil(H / headHty)]
      : optimizedKernels
        ? [Math.ceil(W / (2 * headHtx)), Math.ceil(H / (2 * headHty))]
        : [L[0].width / 8, L[0].height / 8],
  });
  if (!plan.direct) {
    const spec: ResampleSpec = { kind: 'resample', output, storageFormat, cubicProducts: cubicProducts || undefined };
    const ow = plan.output.width;
    const oh = plan.output.height;
    steps.push({ label: 'resample', spec, params: resampleParams(2 * W, 2 * H, ow, oh), groups: [Math.ceil(ow / 32), Math.ceil(oh / 8)] });
  }
  const expectedCount = headOnly ? (plan.direct ? 1 : 2) : vsrDispatchCount(plan.direct);
  if (steps.length !== expectedCount) {
    throw new Error(`internal: unexpected dispatch count ${steps.length}`);
  }
  return steps;
}
