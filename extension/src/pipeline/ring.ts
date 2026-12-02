/**
 * Triple-buffered frame ring (docs/IMPLEMENTATION_NOTES.md section 4).
 *
 * When timestamp-query is available, each of the 3 slots owns a `2 * stageCount`-entry
 * query set, a resolve buffer and a MAP_READ readback buffer (optionally extended by
 * 4 trailing bytes to piggyback a GPU-resident `shotCutBuf` u32 with zero extra sync).
 * acquire() returns null when every slot is in flight: the caller drops that frame (the
 * ring counts it), so the GPU never has more than 3 frames queued. Activations are not
 * triplicated: the queue serialises submissions, so one activation pool is correct.
 */
import { GpuMemoryLedger } from './memory';
import type { FrameTiming } from './types';

export const RING_SLOTS = 3;
const STAGE_TIMESTAMP_BYTES = 16;
const SHOT_CUT_BYTES = 4;

export interface FrameSlot {
  readonly index: number;
  /** Pass timestamp writes for stage 0 (begin -> 0, end -> 1) when timestamps are available. */
  readonly timestampWrites?: GPUComputePassTimestampWrites;
  /** Per-stage pass timestamp writes (stage s: begin -> 2*s, end -> 2*s+1) when timestamps are available. */
  readonly stageTimestampWrites?: readonly GPUComputePassTimestampWrites[];
  /** Retrieve timestamp writes for a given stage index (0 .. stageCount - 1), or undefined when timestamps are off. */
  timestampWritesFor(stageIndex: number): GPUComputePassTimestampWrites | undefined;
}

export interface EncodeResolveOptions {
  /** Optional 4-byte GPU storage buffer (u32) copied into the slot's readback buffer at offset stageCount * 16. */
  shotCutBuffer?: GPUBuffer;
  /**
   * Stage indices that actually wrote timestamps during this frame's passes.
   * When omitted, every stage `0 .. stageCount - 1` is treated as written.
   */
  writtenStages?: readonly number[];
}

export interface SlotReadback {
  /** Total GPU time in ms summed across written stages, or null if no valid timestamp pair resolved. */
  totalMs: number | null;
  /** Per-stage GPU durations in ms (length === stageCount) when timestamps resolved. */
  stageMs?: number[];
  /** Scene-cut flag decoded from the piggybacked 4-byte GPU buffer (`u32 !== 0`), if resolved. */
  shotCut?: boolean;
}

interface SlotState extends FrameSlot {
  querySet?: GPUQuerySet;
  resolveBuffer?: GPUBuffer;
  readbackBuffer?: GPUBuffer;
  inFlight: boolean;
  resolved: boolean;
  shotCutResolved: boolean;
  writtenStages: Set<number> | null;
}

export interface FrameRingOptions {
  slots?: number;
  /** Number of timestamped pipeline stages per slot (default 1; preserves 16 B timestamp layout). */
  stageCount?: number;
  /** Reserve 4 trailing bytes in each slot's readback buffer for GPU shotCutBuf piggyback (default false). */
  shotCutReadback?: boolean;
  /** Clock for CPU fallback timing (injectable). */
  now?: () => number;
}

export class FrameRing {
  private readonly slots: SlotState[] = [];
  private readonly ledger = new GpuMemoryLedger();
  private readonly now: () => number;
  readonly stageCount: number;
  readonly shotCutReadback: boolean;
  private readonly timestampBytes: number;
  private dropped = 0;
  private submittedFrames = 0;
  private destroyed = false;

  constructor(
    private readonly device: GPUDevice,
    readonly useTimestamps: boolean,
    options: FrameRingOptions = {},
  ) {
    this.now = options.now ?? (() => performance.now());
    const n = options.slots ?? RING_SLOTS;
    const stageCount = options.stageCount ?? 1;
    if (!Number.isInteger(stageCount) || stageCount < 1) {
      throw new RangeError(`stageCount must be a positive integer, got ${stageCount}`);
    }
    this.stageCount = stageCount;
    this.shotCutReadback = options.shotCutReadback ?? false;
    this.timestampBytes = useTimestamps ? stageCount * STAGE_TIMESTAMP_BYTES : 0;
    const readbackBytes = this.timestampBytes + (this.shotCutReadback ? SHOT_CUT_BYTES : 0);

    for (let i = 0; i < n; i++) {
      let stageWrites: readonly GPUComputePassTimestampWrites[] | undefined;
      const slot: SlotState = {
        index: i,
        inFlight: false,
        resolved: false,
        shotCutResolved: false,
        writtenStages: null,
        timestampWritesFor(stageIndex: number): GPUComputePassTimestampWrites | undefined {
          if (!Number.isInteger(stageIndex) || stageIndex < 0 || stageIndex >= stageCount) {
            throw new RangeError(`stageIndex ${stageIndex} out of range [0, ${stageCount})`);
          }
          return stageWrites?.[stageIndex];
        },
      };
      if (useTimestamps) {
        const querySet = this.ledger.createQuerySet(device, {
          label: `ring-${i}-ts`,
          type: 'timestamp',
          count: 2 * stageCount,
        });
        slot.querySet = querySet;
        slot.resolveBuffer = this.ledger.createBuffer(device, {
          label: `ring-${i}-resolve`,
          size: this.timestampBytes,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        stageWrites = Array.from({ length: stageCount }, (_, s) => ({
          querySet,
          beginningOfPassWriteIndex: 2 * s,
          endOfPassWriteIndex: 2 * s + 1,
        }));
        (slot as { stageTimestampWrites?: readonly GPUComputePassTimestampWrites[] }).stageTimestampWrites = stageWrites;
        (slot as { timestampWrites?: GPUComputePassTimestampWrites }).timestampWrites = stageWrites[0];
      }
      if (readbackBytes > 0) {
        slot.readbackBuffer = this.ledger.createBuffer(device, {
          label: `ring-${i}-readback`,
          size: readbackBytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }
      this.slots.push(slot);
    }
  }

  get size(): number {
    return this.slots.length;
  }

  get inFlight(): number {
    return this.slots.filter((s) => s.inFlight).length;
  }

  get droppedFrames(): number {
    return this.dropped;
  }

  get completedFrames(): number {
    return this.submittedFrames;
  }

  /** A free slot, or null (frame dropped and counted) when all slots are in flight. */
  acquire(): FrameSlot | null {
    if (this.destroyed) throw new Error('FrameRing used after destroy()');
    const slot = this.slots.find((s) => !s.inFlight);
    if (!slot) {
      this.dropped++;
      return null;
    }
    slot.inFlight = true;
    slot.resolved = false;
    slot.shotCutResolved = false;
    slot.writtenStages = null;
    return slot;
  }

  /**
   * Record the timestamp resolve + readback copy (call after the compute pass(es) end),
   * and optionally piggyback a 4-byte `shotCutBuffer` copy into the same readback buffer.
   */
  encodeResolve(encoder: GPUCommandEncoder, handle: FrameSlot, options?: EncodeResolveOptions): void {
    const slot = this.state(handle);
    let written: Set<number> | null = null;
    if (options?.writtenStages !== undefined) {
      written = new Set<number>();
      for (const s of options.writtenStages) {
        if (!Number.isInteger(s) || s < 0 || s >= this.stageCount) {
          throw new RangeError(`written stage ${s} out of range [0, ${this.stageCount})`);
        }
        written.add(s);
      }
    }
    if (slot.querySet && slot.resolveBuffer && slot.readbackBuffer && (written === null || written.size > 0)) {
      encoder.resolveQuerySet(slot.querySet, 0, 2 * this.stageCount, slot.resolveBuffer, 0);
      encoder.copyBufferToBuffer(slot.resolveBuffer, 0, slot.readbackBuffer, 0, this.timestampBytes);
      slot.resolved = true;
      slot.writtenStages = written;
    }
    if (options?.shotCutBuffer) {
      if (!this.shotCutReadback || !slot.readbackBuffer) {
        throw new Error('FrameRing was not constructed with shotCutReadback: true');
      }
      encoder.copyBufferToBuffer(options.shotCutBuffer, 0, slot.readbackBuffer, this.timestampBytes, SHOT_CUT_BYTES);
      slot.shotCutResolved = true;
    }
  }

  /**
   * Map and decode the slot's readback buffer (call after `queue.onSubmittedWorkDone()`).
   * Returns `{ totalMs, stageMs?, shotCut? }`.
   */
  async resolveSlot(handle: FrameSlot): Promise<SlotReadback> {
    const slot = this.state(handle);
    if ((!slot.resolved && !slot.shotCutResolved) || !slot.readbackBuffer) {
      return { totalMs: null };
    }
    await slot.readbackBuffer.mapAsync(GPUMapMode.READ);
    let copy: ArrayBuffer;
    try {
      copy = slot.readbackBuffer.getMappedRange().slice(0);
    } finally {
      slot.readbackBuffer.unmap();
    }
    let totalMs: number | null = null;
    let stageMs: number[] | undefined;
    if (slot.resolved && this.timestampBytes > 0) {
      const ts = new BigUint64Array(copy, 0, 2 * this.stageCount);
      const stages = new Array<number>(this.stageCount).fill(0);
      let sumMs = 0;
      let anyValid = false;
      for (let s = 0; s < this.stageCount; s++) {
        if (slot.writtenStages && !slot.writtenStages.has(s)) continue;
        const begin = ts[2 * s];
        const end = ts[2 * s + 1];
        if (end > begin) {
          const ns = Number(end - begin);
          if (Number.isFinite(ns)) {
            const ms = ns / 1e6;
            stages[s] = ms;
            sumMs += ms;
            anyValid = true;
          }
        }
      }
      if (anyValid) {
        totalMs = sumMs;
        stageMs = stages;
      }
    }
    const result: SlotReadback = { totalMs };
    if (stageMs !== undefined) result.stageMs = stageMs;
    if (slot.shotCutResolved) {
      const flag = new Uint32Array(copy, this.timestampBytes, 1)[0];
      result.shotCut = flag !== 0;
    }
    return result;
  }

  /**
   * Submit the frame's command buffers and resolve with its timing once the GPU finished;
   * the slot becomes free at that point.
   */
  async submit(handle: FrameSlot, commandBuffers: GPUCommandBuffer[]): Promise<FrameTiming> {
    const slot = this.state(handle);
    if (!slot.inFlight) throw new Error(`ring slot ${slot.index} was not acquired`);
    const t0 = this.now();
    try {
      this.device.queue.submit(commandBuffers);
      await this.device.queue.onSubmittedWorkDone();
      const cpuMs = this.now() - t0;
      let timing: FrameTiming = { gpuTimeMs: cpuMs, timingSource: 'cpu', latencyMs: cpuMs };
      if (slot.resolved || slot.shotCutResolved) {
        const rb = await this.resolveSlot(handle);
        if (rb.totalMs !== null) {
          timing = { gpuTimeMs: rb.totalMs, timingSource: 'timestamp', latencyMs: cpuMs };
          if (this.stageCount > 1 && rb.stageMs) timing.stageMs = rb.stageMs;
        }
        if (rb.shotCut !== undefined) timing.shotCut = rb.shotCut;
      }
      this.submittedFrames++;
      return timing;
    } finally {
      slot.inFlight = false;
      slot.resolved = false;
      slot.shotCutResolved = false;
      slot.writtenStages = null;
    }
  }

  /** Release a slot that was acquired but never submitted (e.g. encoding failed). */
  abandon(handle: FrameSlot): void {
    const slot = this.state(handle);
    slot.inFlight = false;
    slot.resolved = false;
    slot.shotCutResolved = false;
    slot.writtenStages = null;
  }

  memoryBytes(): number {
    return this.ledger.totalBytes;
  }

  destroy(): void {
    this.destroyed = true;
    this.ledger.releaseAll();
    this.slots.length = 0;
  }

  private state(handle: FrameSlot): SlotState {
    const slot = this.slots[handle.index];
    if (!slot || slot !== handle) throw new Error('foreign frame slot');
    return slot;
  }
}
