/**
 * Apple Neural Engine backend for the VSR network through WebNN (Chrome, Core ML backend).
 *
 * Maximises Neural Engine utilisation within Chrome's WebNN Core ML limits:
 *  - Strips always-zero input channels (16 -> 12 for folded low/medium, 8 -> 3 for unfolded high),
 *    which is bit-identical and cuts host/ANE input bandwidth by 25%-62.5%.
 *  - Outputs d3 (16/32 ch at W/2 x H/2) for folded low/medium, and fuses the sr_2x head +
 *    sigmoid(2*z) onto the ANE for unfolded high (12 ch residual T at W x H instead of 32 ch d3,
 *    cutting output bandwidth by 2.67x and speeding up pure ANE compute).
 *  - Runs a two- or three-slot tensor ring on one high-performance 'npu' MLContext with synchronous zero-copy
 *    writeTensor and BYOB readTensor (writing directly into caller-owned mapped GPU upload buffers)
 *    so GPU fold/map, ANE compute, and upload/present overlap.
 *
 * Chrome only routes `deviceType: 'npu'` to the Neural Engine when
 * chrome://flags/#webnn-coreml-explicit-gpu-or-npu is enabled; {@link probeNeuralEngine} checks
 * this once per page lifetime.
 */
import { isUnfoldedModel, type AnePrecision, type ModelId } from './types';
import { MODEL_CHANNELS, UNFOLDED_HEAD_OUT, type LayerName, type TensorOp, type WeightBundle } from '../weights/types';
import type { Size } from './geometry';

// ---- minimal WebNN typings (not part of lib.dom) -------------------------------------------

type MLOperandDataType = 'float16' | 'float32';

export interface MLOperandDescriptorLike {
  dataType: MLOperandDataType;
  shape: number[];
}

export interface MLTensorDescriptorLike extends MLOperandDescriptorLike {
  readable?: boolean;
  writable?: boolean;
}

export type MLOperandLike = object;
export type MLGraphLike = object;

export interface MLTensorLike {
  destroy(): void;
}

export interface MLContextOptionsLike {
  deviceType: 'npu' | 'gpu' | 'cpu';
  powerPreference?: 'default' | 'high-performance' | 'low-power';
}

export interface MLContextLike {
  createTensor(descriptor: MLTensorDescriptorLike): Promise<MLTensorLike>;
  writeTensor(tensor: MLTensorLike, data: ArrayBufferView | ArrayBuffer): void;
  readTensor(tensor: MLTensorLike, outputData?: ArrayBufferView): Promise<ArrayBuffer | undefined>;
  dispatch(graph: MLGraphLike, inputs: Record<string, MLTensorLike>, outputs: Record<string, MLTensorLike>): void;
  destroy?(): void;
  readonly lost?: Promise<unknown>;
}

export interface MLGraphBuilderLike {
  input(name: string, descriptor: MLOperandDescriptorLike): MLOperandLike;
  constant(descriptor: MLOperandDescriptorLike, data: ArrayBufferView): MLOperandLike;
  conv2d(input: MLOperandLike, filter: MLOperandLike, options?: { padding?: number[]; bias?: MLOperandLike }): MLOperandLike;
  elu(input: MLOperandLike, options?: { alpha?: number }): MLOperandLike;
  add(a: MLOperandLike, b: MLOperandLike): MLOperandLike;
  mul?(a: MLOperandLike, b: MLOperandLike): MLOperandLike;
  sigmoid?(input: MLOperandLike): MLOperandLike;
  averagePool2d(input: MLOperandLike, options?: { windowDimensions?: number[]; strides?: number[] }): MLOperandLike;
  resample2d(input: MLOperandLike, options?: { mode?: 'nearest-neighbor' | 'linear'; scales?: number[]; axes?: number[] }): MLOperandLike;
  concat(inputs: MLOperandLike[], axis: number): MLOperandLike;
  build(outputs: Record<string, MLOperandLike>): Promise<MLGraphLike>;
}

export interface WebNnApi {
  createContext(options: MLContextOptionsLike): Promise<MLContextLike>;
  createGraphBuilder(context: MLContextLike): MLGraphBuilderLike;
}

/** The page's WebNN entry points, or null when WebNN is not exposed (Safari, flag off). */
export function getWebNnApi(scope: unknown = globalThis): WebNnApi | null {
  const g = scope as {
    navigator?: { ml?: { createContext?: (o: unknown) => Promise<MLContextLike> } };
    MLGraphBuilder?: new (ctx: MLContextLike) => MLGraphBuilderLike;
  };
  const ml = g.navigator?.ml;
  const Builder = g.MLGraphBuilder;
  if (!ml || typeof ml.createContext !== 'function' || typeof Builder !== 'function') return null;
  return {
    createContext: (options) => ml.createContext!(options),
    createGraphBuilder: (context) => new Builder(context),
  };
}

// ---- Neural Engine selection probe ------------------------------------------------------------

export type NeuralEngineProbe =
  /** 'npu' runs with different compute units than 'gpu' (the explicit-NPU flag is on). */
  | 'neural-engine'
  /** 'npu' and 'gpu' produce identical results: Core ML picks the device (flag off). */
  | 'not-selected'
  /** Chrome compiled the 'npu' graph for other devices only, in practice the CPU. */
  | 'not-placed';

/** The devices Chrome reports for a compiled graph; undefined where it does not report them. */
function graphDevices(graph: MLGraphLike): readonly string[] | undefined {
  return (graph as { devices?: readonly string[] }).devices;
}

/**
 * True when the browser reports a placement without the NPU. Sandboxed Chrome 159 compiles every
 * 'npu' graph for the CPU, where Medium takes over ten times as long as on the Neural Engine.
 */
function missesNpu(graph: MLGraphLike): boolean {
  const devices = graphDevices(graph);
  return !!devices && devices.length > 0 && !Array.from(devices).includes('npu');
}

const NOT_PLACED = 'Chrome did not compile the network for the NPU; install the Core ML host or use WebGPU';

/** Shape of the probe graph: large enough that Core ML keeps it off the CPU. */
const PROBE_SHAPE = [1, 32, 96, 96];

/** Deterministic FP16 bit patterns in roughly [-0.5, 0.5] (xorshift). */
function probeHalves(count: number, seed: number): Uint16Array {
  const out = new Uint16Array(count);
  let s = seed >>> 0 || 1;
  for (let i = 0; i < count; i++) {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    // sign | exponent 12..13 (0.03..0.5) | mantissa
    const sign = (s & 1) << 15;
    const exp = 12 + ((s >>> 1) & 1);
    out[i] = sign | (exp << 10) | ((s >>> 2) & 0x3ff);
  }
  return out;
}

/** The probe graph's output, or null when an 'npu' graph was not placed on the NPU. */
async function runProbe(api: WebNnApi, deviceType: 'npu' | 'gpu'): Promise<Uint16Array | null> {
  const ctx = await api.createContext({ deviceType });
  try {
    const [, C, H, W] = PROBE_SHAPE;
    const b = api.createGraphBuilder(ctx);
    const x = b.input('x', { dataType: 'float16', shape: PROBE_SHAPE });
    const w0 = b.constant({ dataType: 'float16', shape: [C, C, 3, 3] }, probeHalves(C * C * 9, 0x9e3779b9));
    const w1 = b.constant({ dataType: 'float16', shape: [C, C, 3, 3] }, probeHalves(C * C * 9, 0x85ebca6b));
    const h = b.elu(b.conv2d(x, w0, { padding: [1, 1, 1, 1] }), { alpha: 1 });
    const graph = await b.build({ y: b.conv2d(h, w1, { padding: [1, 1, 1, 1] }) });
    if (deviceType === 'npu' && missesNpu(graph)) return null;
    const n = C * H * W;
    const inT = await ctx.createTensor({ dataType: 'float16', shape: PROBE_SHAPE, writable: true });
    const outT = await ctx.createTensor({ dataType: 'float16', shape: PROBE_SHAPE, readable: true });
    ctx.writeTensor(inT, probeHalves(n, 0xc2b2ae35));
    ctx.dispatch(graph, { x: inT }, { y: outT });
    const raw = await ctx.readTensor(outT);
    const result = new Uint16Array(raw ?? new ArrayBuffer(0));
    inT.destroy();
    outT.destroy();
    return result;
  } finally {
    ctx.destroy?.();
  }
}

/** Decides whether 'npu' reaches the Neural Engine (see the module comment). */
export async function probeNeuralEngine(api: WebNnApi): Promise<NeuralEngineProbe> {
  const npu = await runProbe(api, 'npu');
  // CPU results differ from GPU results too, so the comparison below cannot detect this case.
  if (!npu) return 'not-placed';
  const gpu = (await runProbe(api, 'gpu'))!;
  if (npu.length !== gpu.length) return 'neural-engine';
  for (let i = 0; i < npu.length; i++) if (npu[i] !== gpu[i]) return 'neural-engine';
  return 'not-selected';
}

// ---- the U-Net body (+ sr_2x head for unfolded high) ------------------------------------------

/** Optimal WebNN tensor-ring depth on Apple Silicon ANE (saturates the full GPU<->ANE bridge). */
export const ANE_PIPELINE_DEPTH = 3;

/** Active input channel indices after stripping always-zero alpha/padding lanes. */
export const ANE_FOLDED_STRIP_CHANNELS: readonly number[] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];
export const ANE_UNFOLDED_STRIP_CHANNELS: readonly number[] = [0, 1, 2];

/**
 * 'd3': decoder features (FP16). 'residual': the head's residual T of High (FP16).
 * 'compact': the 8-bit messages of the native host, see {@link CompactLayout}.
 */
export type AneOutputKind = 'd3' | 'residual' | 'compact';

/** One network of the native host: the size it was asked for or runs at, and its weight digest. */
export interface CompactPart extends Size {
  digest: string;
}

/** What the native host may run for one source: VSR at `source` size and the other networks. */
export interface CompactRequest {
  source: Size;
  /** Of the VSR network. */
  precision: AnePrecision;
  flow?: CompactPart;
  deband?: CompactPart;
}

/** Optional networks of one frame. VSR always runs. */
export interface CompactUse {
  flow?: boolean;
  deband?: boolean;
}

/**
 * Tensors of one frame, which cross the process boundary in a single 8-bit message each way.
 * Every tensor is planar and starts at the byte offset given here; see tools/export_host.py for
 * their contents. A network that is not installed has a null size and no tensors.
 */
export interface CompactLayout {
  /** Size of the VSR network. A smaller source is padded into it by replication. */
  vsr: Size;
  flow: Size | null;
  deband: Size | null;
  input: { vsr: number; flow: number; flowSmall: number; deband: number; bytes: number };
  output: { vsr: number; flow: number; deband: number; bytes: number };
  /**
   * Buffer that a frame's reply is received in. The VSR output arrives in the block code of
   * native-benchmark/Host/pack.h: every {@link CODED_SEGMENT} bytes of the tensor are one message,
   * and message i starts at i * {@link CODED_STRIDE}. The other outputs follow as they are.
   */
  reply: { flow: number; deband: number; bytes: number };
  /** Time of one prediction of each network, measured by the host. */
  ms: { vsr: number; flow: number; deband: number };
}

/** Version of the messages between extension and host. Change it together with Setup.version in Host/main.swift. */
export const HOST_PROTOCOL = 2;

/** Bytes of the VSR output that one coded message holds, and the most it can take: 12 more per 512. */
export const CODED_SEGMENT = 512 * 1024;
export const CODED_STRIDE = CODED_SEGMENT + (CODED_SEGMENT / 512) * 12;

export function compactLayout(
  vsr: Size,
  flow: Size | null,
  deband: Size | null,
  ms: CompactLayout['ms'] = { vsr: 0, flow: 0, deband: 0 },
): CompactLayout {
  const px = (s: Size | null): number => (s ? s.width * s.height : 0);
  const [v, f, d] = [px(vsr), px(flow), px(deband)];
  const inFlow = (v / 4) * 6;
  const inSmall = inFlow + f * 6;
  const inDeband = inSmall + (f / 16) * 6;
  const outFlow = (v / 4) * 24;
  const outDeband = outFlow + (f / 16) * 12 * 2;
  const coded = Math.ceil(outFlow / CODED_SEGMENT) * CODED_STRIDE;
  return {
    vsr, flow, deband, ms,
    input: { vsr: 0, flow: inFlow, flowSmall: inSmall, deband: inDeband, bytes: inDeband + d * 3 },
    output: { vsr: 0, flow: outFlow, deband: outDeband, bytes: outDeband + d * 2 },
    reply: { flow: coded, deband: coded + outDeband - outFlow, bytes: coded + outDeband - outFlow + d * 2 },
  };
}

/** Byte ranges of {@link CompactLayout.input} that a frame needs, in the order of the message. */
export function inputParts({ input }: CompactLayout, use?: CompactUse): [start: number, end: number][] {
  const parts: [number, number][] = [[input.vsr, input.flow]];
  if (use?.flow) parts.push([input.flow, input.deband]);
  if (use?.deband) parts.push([input.deband, input.bytes]);
  return parts;
}

export function aneStripChannels(model: ModelId): readonly number[] {
  return isUnfoldedModel(model) ? ANE_UNFOLDED_STRIP_CHANNELS : ANE_FOLDED_STRIP_CHANNELS;
}

/** Planar FP16 channels sent to the ANE for `model` (12 folded, 3 unfolded high). */
export function aneInputChannels(model: ModelId): number {
  return aneStripChannels(model).length;
}

/** What the ANE graph outputs: decoder features `d3` (low/medium) or precomputed `T` residual (high). */
export function aneOutputKind(model: ModelId): AneOutputKind {
  return isUnfoldedModel(model) ? 'residual' : 'd3';
}

/** Planar FP16 channels returned from the ANE for `model` (K0 for low/medium, 12 for high). */
export function aneOutputChannels(model: ModelId): number {
  return isUnfoldedModel(model) ? UNFOLDED_HEAD_OUT : MODEL_CHANNELS[model][0];
}

/** The Neural Engine is unusable for this page or configuration; the caller handles the selection policy. */
export class AneUnavailableError extends Error {
  constructor(readonly reason: string) {
    super(`Neural Engine unavailable: ${reason}`);
    this.name = 'AneUnavailableError';
  }
}

/** A compiled ANE network for one level-0 size. */
export interface AneNetwork {
  readonly native?: boolean;
  readonly graphDevices?: readonly string[];
  readonly level0: Size;
  /** Input planar channels expected in x0 (defaults to 12 folded / 3 unfolded when omitted). */
  readonly inputChannels?: number;
  /** Output planar channels returned (K0 for d3, 12 for residual T). */
  readonly outputChannels: number;
  /** Output tensor semantics (defaults to 'd3' when omitted). */
  readonly outputKind?: AneOutputKind;
  /**
   * Tensor layout of a 'compact' network. Its run() takes the inputs of the networks in use without
   * a gap and fills a {@link CompactLayout.reply}.
   */
  readonly compact?: CompactLayout;
  /** Number of concurrent in-flight slots supported (3 for pipelined WebNN ring, 1 for simple mocks). */
  readonly maxConcurrency?: number;
  /** True when run() consumes x0 synchronously before returning its Promise (allows zero-copy unmap). */
  readonly synchronousWrite?: boolean;
  /**
   * x0 (planar NCHW FP16) -> output (planar NCHW FP16). `slot` selects the ring slot
   * (0..maxConcurrency-1). When `outputTarget` is supplied and BYOB readTensor is supported,
   * writes directly into `outputTarget` (e.g. a mapped GPUBuffer upload view) and returns it.
   * `use` selects the optional networks of a 'compact' message. The outputs of the others are left as they are.
   */
  run(
    x0: ArrayBufferView | ArrayBuffer,
    slot?: number,
    outputTarget?: ArrayBufferView,
    use?: CompactUse,
  ): Promise<ArrayBufferView | ArrayBuffer>;
  destroy(): void;
}

/** `compact` describes the source for backends that take 8-bit messages. The others ignore it. */
export type AneNetworkFactory = (
  bundle: WeightBundle,
  level0: Size,
  depth?: 2 | 3,
  compact?: CompactRequest,
) => Promise<AneNetwork>;

/** KRSC (bundle layout) -> OIHW (WebNN's default filter layout), as raw FP16 bits. */
export function krscToOihw(data: Float16Array | Uint16Array, k: number, r: number, s: number, c: number): Uint16Array {
  const src = data instanceof Uint16Array ? data : new Uint16Array(data.buffer, data.byteOffset, data.length);
  if (src.length !== k * r * s * c) throw new Error(`weight has ${src.length} elements, expected ${k * r * s * c}`);
  const out = new Uint16Array(src.length);
  for (let o = 0; o < k; o++) {
    for (let y = 0; y < r; y++) {
      for (let x = 0; x < s; x++) {
        const from = ((o * r + y) * s + x) * c;
        for (let i = 0; i < c; i++) out[((o * c + i) * r + y) * s + x] = src[from + i];
      }
    }
  }
  return out;
}

/** KRSC -> OIHW keeping only `keepChannels` along the input-channel axis (drops always-zero lanes). */
export function krscToOihwSliced(
  data: Float16Array | Uint16Array,
  k: number,
  r: number,
  s: number,
  c: number,
  keepChannels: readonly number[],
): Uint16Array {
  const src = data instanceof Uint16Array ? data : new Uint16Array(data.buffer, data.byteOffset, data.length);
  if (src.length !== k * r * s * c) throw new Error(`weight has ${src.length} elements, expected ${k * r * s * c}`);
  const outC = keepChannels.length;
  const out = new Uint16Array(k * outC * r * s);
  for (let o = 0; o < k; o++) {
    for (let y = 0; y < r; y++) {
      for (let x = 0; x < s; x++) {
        const from = ((o * r + y) * s + x) * c;
        for (let ci = 0; ci < outC; ci++) {
          out[((o * outC + ci) * r + y) * s + x] = src[from + keepChannels[ci]];
        }
      }
    }
  }
  return out;
}

function halves(data: Float16Array): Uint16Array {
  return new Uint16Array(data.buffer, data.byteOffset, data.length).slice();
}

/** IEEE 754 binary16 bit pattern for exact constant 2.0h (used in T = sigmoid(2*z)). */
const FP16_TWO = 0x4000;

export interface BuiltUnetGraph {
  input: MLOperandLike;
  /** Output operand: d3 for folded low/medium, or residual T = sigmoid(2*z) for unfolded high. */
  d3: MLOperandLike;
  outputName: 'd3' | 'residual';
  outputKind: AneOutputKind;
  inputChannels: number;
  outputChannels: number;
}

/**
 * Builds the ANE WebNN graph from a weight bundle:
 *  - Input x0 has always-zero channels stripped (12 ch folded, 3 ch unfolded high).
 *  - Body: 5 RBs, 4 average pools, 4 TBs (same topology as VsrPipeline).
 *  - Output: d3 for folded low/medium; sr_2x head + sigmoid(2*z) residual T (12 ch) for unfolded high.
 */
export function buildUnetGraph(b: MLGraphBuilderLike, bundle: WeightBundle, level0: Size): BuiltUnetGraph {
  const strip = aneStripChannels(bundle.model);
  const unfolded = isUnfoldedModel(bundle.model);

  const conv = (
    x: MLOperandLike,
    layer: LayerName,
    op: TensorOp,
    elu: boolean,
    bias: boolean,
    keepChannels?: readonly number[],
  ): MLOperandLike => {
    const w = bundle.tensor(layer, 'weight', op);
    const [k, r, s, c] = w.shape;
    const outC = keepChannels ? keepChannels.length : c;
    const weightData = keepChannels ? krscToOihwSliced(w.data, k, r, s, c, keepChannels) : krscToOihw(w.data, k, r, s, c);
    const filter = b.constant({ dataType: 'float16', shape: [k, outC, r, s] }, weightData);
    const p = (r - 1) / 2;
    const options: { padding: number[]; bias?: MLOperandLike } = { padding: [p, p, p, p] };
    if (bias) options.bias = b.constant({ dataType: 'float16', shape: [k] }, halves(bundle.tensor(layer, 'bias', op).data));
    const y = b.conv2d(x, filter, options);
    return elu ? b.elu(y, { alpha: 1 }) : y;
  };
  // Like the WebGPU kernels, the graph does not apply the 1x1 projection bias (stored as zero).
  const rb = (x: MLOperandLike, layer: LayerName, keepChannels?: readonly number[]): MLOperandLike =>
    b.add(
      conv(conv(x, layer, '3x3_0', true, true, keepChannels), layer, '3x3_1', true, true),
      conv(x, layer, '1x1', false, false, keepChannels),
    );

  const input = b.input('x0', { dataType: 'float16', shape: [1, strip.length, level0.height, level0.width] });
  let x = input;
  const skips: MLOperandLike[] = [];
  for (let i = 0; i < 4; i++) {
    const s = rb(x, `rb${i}` as LayerName, i === 0 ? strip : undefined);
    skips.push(s);
    x = b.averagePool2d(s, { windowDimensions: [2, 2], strides: [2, 2] });
  }
  let d = rb(x, 'rb4');
  for (let j = 0; j < 4; j++) {
    const layer = `tb${j}` as LayerName;
    const up = conv(b.resample2d(d, { mode: 'nearest-neighbor', scales: [2, 2], axes: [2, 3] }), layer, '3x3_u', true, true);
    d = rb(b.concat([up, skips[3 - j]], 1), layer);
  }

  if (unfolded) {
    if (typeof b.mul !== 'function' || typeof b.sigmoid !== 'function') {
      throw new AneUnavailableError('WebNN builder lacks mul/sigmoid required for unfolded high head');
    }
    const h = conv(d, 'sr', '3x3', true, true);
    const z = conv(h, 'sr', '1x1', false, true);
    const two = b.constant({ dataType: 'float16', shape: [1] }, new Uint16Array([FP16_TWO]));
    const residual = b.sigmoid(b.mul(z, two));
    return {
      input,
      d3: residual,
      outputName: 'residual',
      outputKind: 'residual',
      inputChannels: strip.length,
      outputChannels: UNFOLDED_HEAD_OUT,
    };
  }

  return {
    input,
    d3: d,
    outputName: 'd3',
    outputKind: 'd3',
    inputChannels: strip.length,
    outputChannels: MODEL_CHANNELS[bundle.model][0],
  };
}

interface RingSlot {
  inputs: { x0: MLTensorLike };
  outputs: Record<string, MLTensorLike>;
  outT: MLTensorLike;
  outBytes: number;
  outBuf?: Uint8Array;
}

class WebNnUnet implements AneNetwork {
  get graphDevices(): readonly string[] | undefined {
    return graphDevices(this.graph);
  }

  readonly maxConcurrency: number;
  readonly synchronousWrite = true;
  private lostReason: string | null = null;
  private destroyed = false;
  private useByob = true;

  constructor(
    readonly level0: Size,
    readonly inputChannels: number,
    readonly outputChannels: number,
    readonly outputKind: AneOutputKind,
    private readonly ctx: MLContextLike,
    private readonly graph: MLGraphLike,
    private readonly slots: readonly RingSlot[],
  ) {
    this.maxConcurrency = slots.length;
    void ctx.lost?.then(
      (info) => {
        this.lostReason = (info as { message?: string } | undefined)?.message || 'WebNN context lost';
      },
      () => {
        this.lostReason = 'WebNN context lost';
      },
    );
  }

  run(
    x0: ArrayBufferView | ArrayBuffer,
    slot = 0,
    outputTarget?: ArrayBufferView,
  ): Promise<ArrayBufferView | ArrayBuffer> {
    if (this.destroyed) return Promise.reject(new Error('AneNetwork.run after destroy'));
    if (this.lostReason) return Promise.reject(new AneUnavailableError(this.lostReason));
    const s = this.slots[slot];
    if (!s) return Promise.reject(new RangeError('Invalid ANE tensor slot'));
    // Write + dispatch execute synchronously so callers can unmap staging buffers immediately.
    this.ctx.writeTensor(s.inputs.x0, x0);
    this.ctx.dispatch(this.graph, s.inputs, s.outputs);
    return this.readSlot(s, outputTarget);
  }

  private async readSlot(s: RingSlot, outputTarget?: ArrayBufferView): Promise<ArrayBufferView | ArrayBuffer> {
    const target = outputTarget ?? (s.outBuf ??= new Uint8Array(s.outBytes));
    if (this.useByob) {
      try {
        const res = await this.ctx.readTensor(s.outT, target);
        return res instanceof ArrayBuffer ? res : target;
      } catch (err) {
        if (err instanceof TypeError) {
          this.useByob = false;
        } else {
          throw err;
        }
      }
    }
    const res = await this.ctx.readTensor(s.outT);
    return res ?? target;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    try {
      for (const s of this.slots) {
        s.inputs.x0.destroy();
        s.outT.destroy();
      }
      this.ctx.destroy?.();
    } catch {
      // the context is already gone
    }
  }
}

/** Compiles the ANE graph for `level0` on a high-performance 'npu' context with a bounded tensor ring. */
export async function createWebNnUnet(api: WebNnApi, bundle: WeightBundle, level0: Size, depth: 2 | 3 = ANE_PIPELINE_DEPTH): Promise<AneNetwork> {
  const ctx = await api.createContext({ deviceType: 'npu', powerPreference: 'high-performance' });
  const allocated: MLTensorLike[] = [];
  try {
    const b = api.createGraphBuilder(ctx);
    const built = buildUnetGraph(b, bundle, level0);
    const graph = await b.build({ [built.outputName]: built.d3 });
    if (missesNpu(graph)) throw new AneUnavailableError(NOT_PLACED);
    const input: MLTensorDescriptorLike = {
      dataType: 'float16', shape: [1, built.inputChannels, level0.height, level0.width], writable: true,
    };
    const output: MLTensorDescriptorLike = {
      dataType: 'float16', shape: [1, built.outputChannels, level0.height, level0.width], readable: true,
    };
    const outBytes = built.outputChannels * level0.height * level0.width * 2;
    // Issue independent allocations together. Wait for all outcomes so a late
    // success after a sibling failure is still released with this context.
    const results = await Promise.allSettled(Array.from({ length: 2 * depth }, async (_, i) => {
      allocated[i] = await ctx.createTensor(i % 2 ? output : input);
    }));
    for (const result of results) if (result.status === 'rejected') throw result.reason;
    const slots: RingSlot[] = Array.from({ length: depth }, (_, i) => {
      const outT = allocated[2 * i + 1];
      return { inputs: { x0: allocated[2 * i] }, outputs: { [built.outputName]: outT }, outT, outBytes };
    });
    return new WebNnUnet(
      level0,
      built.inputChannels,
      built.outputChannels,
      built.outputKind,
      ctx,
      graph,
      slots,
    );
  } catch (err) {
    for (const tensor of allocated) {
      try {
        tensor?.destroy();
      } catch {
        // A lost device can invalidate the tensors before teardown.
      }
    }
    ctx.destroy?.();
    throw err;
  }
}

let probeCache: Promise<NeuralEngineProbe> | null = null;

/**
 * The production factory: null when WebNN is not exposed. The Neural Engine probe runs once per
 * content-script lifetime; when 'npu' does not reach the Neural Engine every create() rejects with
 * {@link AneUnavailableError} so the session can apply its selection policy.
 */
export function defaultAneNetworkFactory(scope: unknown = globalThis): AneNetworkFactory | null {
  const api = getWebNnApi(scope);
  if (!api) return null;
  return async (bundle, level0, depth) => {
    if (!probeCache) {
      probeCache = probeNeuralEngine(api);
      probeCache.catch(() => {
        probeCache = null;
      });
    }
    let probe: NeuralEngineProbe;
    try {
      probe = await probeCache;
    } catch (err) {
      throw new AneUnavailableError(`WebNN probe failed (${err instanceof Error ? err.message : String(err)})`);
    }
    if (probe === 'not-placed') throw new AneUnavailableError(NOT_PLACED);
    if (probe !== 'neural-engine') throw new AneUnavailableError('npu not selected (enable chrome://flags/#webnn-coreml-explicit-gpu-or-npu)');
    try {
      return await createWebNnUnet(api, bundle, level0, depth);
    } catch (err) {
      if (err instanceof AneUnavailableError) throw err;
      throw new AneUnavailableError(`WebNN graph build failed (${err instanceof Error ? err.message : String(err)})`);
    }
  };
}

/** Test hook: forget the cached probe verdict. */
export function resetNeuralEngineProbeForTests(): void {
  probeCache = null;
}
