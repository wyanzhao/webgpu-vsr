/** The native Core ML transport, with fakes for the service worker port and the relay frame. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { connectCoreML } from '../../src/pipeline/native_ane';
import { CODED_SEGMENT, CODED_STRIDE, HOST_PROTOCOL, type AneNetwork, type CompactRequest } from '../../src/pipeline/ane_backend';
import type { AnePrecision } from '../../src/pipeline/types';
import type { WeightBundle } from '../../src/weights/types';

const bundle = { model: 'streaming-low', manifest: { bundle_sha256: 'd'.repeat(64) } } as unknown as WeightBundle;
const request: CompactRequest = {
  source: { width: 60, height: 34 },
  precision: 'int8',
  flow: { width: 32, height: 32, digest: 'f'.repeat(64) },
  deband: { width: 32, height: 16, digest: 'b'.repeat(64) },
};
/** Tensors of the 64x64 network that the host picks for a 60x34 source, then flow and debander. */
const VSR_OUT = 32 * 32 * 24;
const FLOW_OUT = 8 * 8 * 12 * 2;
const DEBAND_OUT = 32 * 16 * 2;
/** The VSR output takes one coded message, whose place in the reply has a fixed size. */
const REPLY = CODED_STRIDE + FLOW_OUT + DEBAND_OUT;
const IN = 32 * 32 * 6;
const DEBAND_IN = 32 * 16 * 3;
const ALL_IN = IN + 32 * 32 * 6 + 8 * 8 * 6 + DEBAND_IN;
const HEADER = 256;

describe('connectCoreML', () => {
  let setup: Record<string, unknown>;
  let relay: MessagePort;
  let requests: { slot: number; input: ArrayBuffer }[];
  let disconnect: ReturnType<typeof vi.fn>;
  let net: AneNetwork;
  let connect: (parts: unknown, version?: number, precision?: AnePrecision, error?: string) => Promise<AneNetwork>;
  const ALL = [[64, 64, 3], [32, 32, 5], [32, 16, 1]];

  beforeEach(async () => {
    let parts: unknown;
    let version: number | undefined;
    let failure: string | undefined;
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
          postMessage: (msg: Record<string, unknown>) => { setup = msg; onMessage(failure ? { error: failure } : { ticket: 't', version, parts }); },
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
    connect = (reply, hostVersion = HOST_PROTOCOL, precision = 'int8', error) => {
      parts = reply;
      version = hostVersion;
      failure = error;
      return connectCoreML(bundle, { ...request, precision });
    };
    net = await connect(ALL);
  });
  afterEach(() => {
    net.destroy();
    relay.close();
    vi.unstubAllGlobals();
  });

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
    expect(net.compact!.input.bytes).toBe(ALL_IN);
    expect(net.compact!.output).toEqual({ vsr: 0, flow: VSR_OUT, deband: VSR_OUT + FLOW_OUT, bytes: VSR_OUT + FLOW_OUT + DEBAND_OUT });
    expect(net.compact!.reply).toEqual({ flow: CODED_STRIDE, deband: CODED_STRIDE + FLOW_OUT, bytes: REPLY });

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

  it('asks for the FP16 network and says what to do if the host has none', async () => {
    const fp16 = await connect(ALL, HOST_PROTOCOL, 'fp16');
    expect((setup.parts as { model: string }[]).map((part) => part.model)).toEqual(['streaming-low-fp16', 'flow', 'deband']);
    fp16.destroy();
    // A host from before the FP16 networks does not know the name.
    for (const error of ['model not installed', 'bad configuration']) {
      await expect(connect(ALL, HOST_PROTOCOL, 'fp16', error)).rejects.toThrow('FP16 networks not installed');
      await expect(connect(ALL, HOST_PROTOCOL, 'int8', error)).rejects.toThrow(error);
    }
    // High has FP16 networks for small sources only.
    const high = { ...bundle, model: 'high' } as WeightBundle;
    const at = (width: number, height: number) => connectCoreML(high, { ...request, precision: 'fp16', source: { width, height } });
    await expect(at(1920, 1080)).rejects.toThrow('up to 720p');
    await expect(at(1280, 720)).rejects.toThrow('not installed');
  });

  it('refuses a host with other messages before any frame is sent', async () => {
    expect(setup.version).toBe(HOST_PROTOCOL);
    await expect(connect(ALL, HOST_PROTOCOL - 1)).rejects.toThrow('out of date');
  });

  it('marks the requested networks in the header and writes each output to its place', async () => {
    const target = new Uint8Array(REPLY).fill(9);
    const run = net.run(new Uint8Array(IN + DEBAND_IN).fill(4), 0, target, { deband: true });
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    const sent = new Uint8Array(requests[0]!.input);
    expect(sent.length).toBe(HEADER + IN + DEBAND_IN);
    expect([...sent.subarray(0, 4)]).toEqual([1, 0, 1, 0]);
    expect(sent.subarray(HEADER).every((v) => v === 4)).toBe(true);
    answer(0, new Uint8Array(1000).fill(1));
    answer(0, new Uint8Array(DEBAND_OUT).fill(3), [100]);
    await run;
    expect(target.subarray(0, 1000).every((v) => v === 1)).toBe(true);
    expect(target.subarray(1000, CODED_STRIDE + FLOW_OUT).every((v) => v === 9)).toBe(true);
    expect(target.subarray(CODED_STRIDE + FLOW_OUT).every((v) => v === 3)).toBe(true);
  });

  it('divides large inputs and keeps their order', async () => {
    const large = await connect([[1024, 576, 3], null, null]);
    requests = [];
    const input = Uint8Array.from({ length: 1024 * 576 * 1.5 }, (_, i) => (i * 7 + (i >> 9)) & 255);
    void large.run(input, 2).catch(() => {});
    await vi.waitFor(() => expect(requests.reduce((sum, { input: part }) => sum + part.byteLength, 0)).toBe(HEADER + input.length));
    expect(requests.length).toBeGreaterThan(2);
    const sent = new Uint8Array(await new Blob(requests.map((r) => r.input)).arrayBuffer());
    expect(Buffer.compare(sent.subarray(HEADER), input)).toBe(0);
    large.destroy();
  });

  it('puts every coded message at its place and assembles interleaved frames in the caller buffers', async () => {
    expect(setup.chunk).toBeGreaterThanOrEqual(65536);
    const large = await connect([[1024, 576, 3], null, [32, 16, 1]]);
    const segments = Math.ceil(1024 * 576 * 6 / CODED_SEGMENT);
    const bytes = segments * CODED_STRIDE + DEBAND_OUT;
    const targets = [new Uint8Array(bytes), new Uint8Array(bytes)];
    const input = new Uint8Array(1024 * 576 * 1.5 + DEBAND_IN);
    const runs = targets.map((t, slot) => large.run(input, slot, t, { deband: true }));
    for (let i = 0; i < segments; i++) for (const slot of [0, 1]) answer(slot, new Uint8Array(100 + i).fill(10 * slot + i + 1));
    for (const slot of [1, 0]) answer(slot, new Uint8Array(DEBAND_OUT).fill(99 + slot), [1, 700]);
    // The same objects come back, so the pipeline can tell that its mapped range was filled.
    expect(await runs[0]).toBe(targets[0]);
    expect(await runs[1]).toBe(targets[1]);
    targets.forEach((t, slot) => {
      for (let i = 0; i < segments; i++) {
        const at = i * CODED_STRIDE;
        expect([t[at], t[at + 99 + i], t[at + 100 + i]]).toEqual([10 * slot + i + 1, 10 * slot + i + 1, 0]);
      }
      expect(t.subarray(segments * CODED_STRIDE).every((v) => v === 99 + slot)).toBe(true);
    });
    // The slot is free again.
    const again = large.run(input.subarray(DEBAND_IN), 0, targets[0]);
    for (let i = 0; i < segments; i++) answer(0, new Uint8Array(8).fill(77));
    await again;
    expect(targets[0]![0]).toBe(77);
    large.destroy();
  });

  it('fails only the frame whose mapped buffer was released and drains its remaining parts', async () => {
    const target = new Uint8Array(REPLY);
    const use = { deband: true };
    const run = net.run(new Uint8Array(IN + DEBAND_IN), 0, target, use);
    structuredClone(target.buffer, { transfer: [target.buffer] });
    answer(0, new Uint8Array(500));
    answer(0, new Uint8Array(DEBAND_OUT), [100]);
    await expect(run).rejects.toThrow('output buffer was released');
    const next = net.run(new Uint8Array(IN), 0, new Uint8Array(REPLY));
    answer(0, new Uint8Array(500).fill(5));
    expect((await next as Uint8Array).subarray(0, 500).every((v) => v === 5)).toBe(true);
    expect(disconnect).not.toHaveBeenCalled();
  });

  it.each([
    ['a coded message', [CODED_STRIDE + 4]],
    ['another output', [100, DEBAND_OUT + 2]],
  ])('disconnects when the host sends too much for %s', async (_, sizes) => {
    const run = net.run(new Uint8Array(IN + DEBAND_IN), 0, new Uint8Array(REPLY), { deband: true });
    for (const n of sizes) answer(0, new Uint8Array(n));
    await expect(run).rejects.toThrow('Core ML disconnected');
    expect(disconnect).toHaveBeenCalled();
    await expect(net.run(new Uint8Array(IN))).rejects.toThrow('Invalid Core ML request');
  });
});
