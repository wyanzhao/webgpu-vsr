/** The native Core ML transport, with fakes for the service worker port and the relay frame. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { connectCoreML } from '../../src/pipeline/native_ane';
import type { AneNetwork, CompactRequest } from '../../src/pipeline/ane_backend';
import type { WeightBundle } from '../../src/weights/types';

const bundle = { model: 'streaming-low', manifest: { bundle_sha256: 'd'.repeat(64) } } as unknown as WeightBundle;
const request: CompactRequest = {
  source: { width: 60, height: 34 },
  flow: { width: 32, height: 32, digest: 'f'.repeat(64) },
  deband: { width: 32, height: 16, digest: 'b'.repeat(64) },
};
/** Tensors of the 64x64 network that the host picks for a 60x34 source, then flow and debander. */
const VSR_OUT = 32 * 32 * 24;
const FLOW_OUT = 8 * 8 * 12 * 2;
const DEBAND_OUT = 32 * 16 * 2;
const OUT = VSR_OUT + FLOW_OUT + DEBAND_OUT;
const IN = 32 * 32 * 6 + 32 * 32 * 6 + 8 * 8 * 6 + 32 * 16 * 3;
const HEADER = 256;

describe('connectCoreML', () => {
  let setup: Record<string, unknown>;
  let relay: MessagePort;
  let requests: { slot: number; input: ArrayBuffer }[];
  let disconnect: ReturnType<typeof vi.fn>;
  let net: AneNetwork;
  let connect: (parts: unknown) => Promise<AneNetwork>;
  const ALL = [[64, 64, 3], [32, 32, 5], [32, 16, 1]];

  beforeEach(async () => {
    let parts: unknown;
    requests = [];
    disconnect = vi.fn();
    let onMessage!: (msg: unknown) => void;
    vi.stubGlobal('chrome', {
      runtime: {
        id: 'x',
        getURL: (path: string) => path,
        connect: () => ({
          onDisconnect: { addListener: () => {} },
          onMessage: { addListener: (f: typeof onMessage) => { onMessage = f; } },
          postMessage: (msg: Record<string, unknown>) => { setup = msg; onMessage({ ticket: 't', parts }); },
          disconnect,
        }),
      },
    });
    let load!: () => void;
    const frame = {
      style: {}, setAttribute: () => {}, remove: () => {},
      addEventListener: (_: string, f: () => void) => { load = f; },
      contentWindow: {
        postMessage: (_ticket: string, _origin: string, [port]: MessagePort[]) => {
          relay = port!;
          relay.onmessage = ({ data }) => requests.push(data);
          relay.postMessage('ready');
        },
      },
    };
    vi.stubGlobal('document', { createElement: () => frame, documentElement: { appendChild: () => load() } });
    connect = (reply) => {
      parts = reply;
      return connectCoreML(bundle, request);
    };
    net = await connect(ALL);
  });
  afterEach(() => {
    net.destroy();
    relay.close();
    vi.unstubAllGlobals();
  });

  /** A frame with the VSR output only, which leaves the rest of the target untouched. */
  const output = (seed: number) => Uint8Array.from({ length: VSR_OUT }, (_, i) => (i * 7 + seed) & 255);
  const answer = (slot: number, bytes: Uint8Array, cuts: number[] = []) => {
    const edges = [0, ...cuts, bytes.length];
    for (let i = 1; i < edges.length; i++) {
      const data = bytes.slice(edges[i - 1], edges[i]).buffer;
      relay.postMessage({ slot, data }, [data]);
    }
  };

  it('asks for the networks, takes the sizes the host picked, and reports their times', async () => {
    expect(setup.parts).toEqual([
      { model: 'streaming-low', width: 60, height: 34, digest: 'd'.repeat(64) },
      { model: 'flow', ...request.flow },
      { model: 'deband', ...request.deband },
    ]);
    expect(net).toMatchObject({ native: true, outputKind: 'compact', level0: { width: 32, height: 32 } });
    expect(net.compact!.ms).toEqual({ vsr: 3, flow: 5, deband: 1 });
    expect(net.compact!.input.bytes).toBe(IN);
    expect(net.compact!.output).toEqual({ vsr: 0, flow: VSR_OUT, deband: VSR_OUT + FLOW_OUT, bytes: OUT });

    const partial = await connect([[64, 64, 3], null, null]);
    expect(partial.compact).toMatchObject({ flow: null, deband: null, input: { bytes: 32 * 32 * 6 }, output: { bytes: VSR_OUT } });
    await expect(partial.run(new Uint8Array(32 * 32 * 6), 0, undefined, { flow: true })).rejects.toThrow('Invalid Core ML request');
    partial.destroy();
  });

  it.each([
    ['no VSR network', [null, [32, 32, 5], null]],
    ['a VSR network smaller than the source', [[32, 32, 3], null, null]],
    ['another flow size', [[64, 64, 3], [64, 32, 5], null]],
    ['no list', undefined],
  ])('rejects a host that answers with %s', async (_, parts) => {
    await expect(connect(parts)).rejects.toThrow('Bad Core ML endpoint');
  });

  it('marks the requested networks in the header and writes each output to its place', async () => {
    const target = new Uint8Array(OUT).fill(9);
    const run = net.run(new Uint8Array(IN).fill(4), 0, target, { deband: true });
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    const sent = new Uint8Array(requests[0]!.input);
    expect(sent.length).toBe(HEADER + IN);
    expect([...sent.subarray(0, 4)]).toEqual([1, 0, 1, 0]);
    expect(sent.subarray(HEADER).every((v) => v === 4)).toBe(true);
    answer(0, new Uint8Array(VSR_OUT).fill(1));
    answer(0, new Uint8Array(DEBAND_OUT).fill(3), [100]);
    await run;
    expect(target.subarray(0, VSR_OUT).every((v) => v === 1)).toBe(true);
    expect(target.subarray(VSR_OUT, VSR_OUT + FLOW_OUT).every((v) => v === 9)).toBe(true);
    expect(target.subarray(VSR_OUT + FLOW_OUT).every((v) => v === 3)).toBe(true);
  });

  it('requests divided outputs and assembles interleaved parts in the caller buffers', async () => {
    expect(setup.chunk).toBeGreaterThanOrEqual(65536);
    const targets = [new Uint8Array(OUT), new Uint8Array(OUT)];
    const runs = targets.map((t, slot) => net.run(new Uint8Array(IN).fill(slot + 1), slot, t));
    await vi.waitFor(() => expect(requests).toHaveLength(2));
    expect(new Uint8Array(requests[1]!.input).subarray(HEADER)).toEqual(new Uint8Array(IN).fill(2));

    const part = (slot: number, bytes: Uint8Array) => relay.postMessage({ slot, data: bytes.slice().buffer });
    const [a, b] = [output(1), output(2)];
    part(0, a.subarray(0, 1000));
    part(1, b.subarray(0, 3001));
    part(0, a.subarray(1000));
    part(1, b.subarray(3001));
    // The same objects come back, so the pipeline can tell that its mapped range was filled.
    expect(await runs[0]).toBe(targets[0]);
    expect(await runs[1]).toBe(targets[1]);
    expect(targets.map((t) => t.subarray(0, VSR_OUT))).toEqual([a, b]);

    // The slot is free again.
    const again = net.run(new Uint8Array(IN), 0, targets[0]);
    answer(0, b, [1, 4096]);
    await again;
    expect(targets[0]!.subarray(0, VSR_OUT)).toEqual(b);
  });

  it('fails only the frame whose mapped buffer was released and drains its remaining parts', async () => {
    const target = new Uint8Array(OUT);
    const run = net.run(new Uint8Array(IN), 0, target);
    structuredClone(target.buffer, { transfer: [target.buffer] });
    answer(0, output(1), [2048]);
    await expect(run).rejects.toThrow('output buffer was released');
    const next = net.run(new Uint8Array(IN), 0, new Uint8Array(OUT));
    answer(0, output(2), [2048]);
    expect((await next as Uint8Array).subarray(0, VSR_OUT)).toEqual(output(2));
    expect(disconnect).not.toHaveBeenCalled();
  });

  it('disconnects when the host sends more than the output', async () => {
    const run = net.run(new Uint8Array(IN), 0, new Uint8Array(OUT));
    answer(0, new Uint8Array(VSR_OUT + 2), [VSR_OUT - 2]);
    await expect(run).rejects.toThrow('Core ML disconnected');
    expect(disconnect).toHaveBeenCalled();
    await expect(net.run(new Uint8Array(IN))).rejects.toThrow('Invalid Core ML request');
  });

  it('accepts a whole output from a host that ignores the chunk size', async () => {
    const run = net.run(new Uint8Array(IN));
    answer(0, output(3));
    expect((await run as Uint8Array).subarray(0, VSR_OUT)).toEqual(output(3));
  });
});
