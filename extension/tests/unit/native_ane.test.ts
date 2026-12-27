/** The native Core ML transport, with fakes for the service worker port and the relay frame. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { connectCoreML } from '../../src/pipeline/native_ane';
import type { AneNetwork } from '../../src/pipeline/ane_backend';
import type { WeightBundle } from '../../src/weights/types';

const level0 = { width: 16, height: 16 };
const bundle = { model: 'streaming-low', manifest: { bundle_sha256: 'd'.repeat(64) } } as unknown as WeightBundle;
const IN = 16 * 16 * 24;
const OUT = 16 * 16 * 16 * 2;

describe('connectCoreML', () => {
  let setup: Record<string, unknown>;
  let relay: MessagePort;
  let requests: { slot: number; input: ArrayBuffer }[];
  let disconnect: ReturnType<typeof vi.fn>;
  let net: AneNetwork;

  beforeEach(async () => {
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
          postMessage: (msg: Record<string, unknown>) => { setup = msg; onMessage({ ticket: 't' }); },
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
    net = await connectCoreML(bundle, level0);
  });
  afterEach(() => {
    net.destroy();
    relay.close();
    vi.unstubAllGlobals();
  });

  const output = (seed: number) => Uint8Array.from({ length: OUT }, (_, i) => (i * 7 + seed) & 255);
  const answer = (slot: number, bytes: Uint8Array, cuts: number[] = []) => {
    const edges = [0, ...cuts, bytes.length];
    for (let i = 1; i < edges.length; i++) {
      const data = bytes.slice(edges[i - 1], edges[i]).buffer;
      relay.postMessage({ slot, data }, [data]);
    }
  };

  it('requests divided outputs and assembles interleaved parts in the caller buffers', async () => {
    expect(setup.chunk).toBeGreaterThanOrEqual(65536);
    const targets = [new Uint8Array(OUT), new Uint8Array(OUT)];
    const runs = targets.map((t, slot) => net.run(new Uint8Array(IN).fill(slot + 1), slot, t));
    await vi.waitFor(() => expect(requests).toHaveLength(2));
    expect(new Uint8Array(requests[1]!.input)).toEqual(new Uint8Array(IN).fill(2));

    const part = (slot: number, bytes: Uint8Array) => relay.postMessage({ slot, data: bytes.slice().buffer });
    const [a, b] = [output(1), output(2)];
    part(0, a.subarray(0, 1000));
    part(1, b.subarray(0, 3001));
    part(0, a.subarray(1000));
    part(1, b.subarray(3001));
    // The same objects come back, so the pipeline can tell that its mapped range was filled.
    expect(await runs[0]).toBe(targets[0]);
    expect(await runs[1]).toBe(targets[1]);
    expect(targets).toEqual([a, b]);

    // The slot is free again.
    const again = net.run(new Uint8Array(IN), 0, targets[0]);
    answer(0, b, [1, 4096]);
    await again;
    expect(targets[0]).toEqual(b);
  });

  it('fails only the frame whose mapped buffer was released and drains its remaining parts', async () => {
    const target = new Uint8Array(OUT);
    const run = net.run(new Uint8Array(IN), 0, target);
    structuredClone(target.buffer, { transfer: [target.buffer] });
    answer(0, output(1), [2048]);
    await expect(run).rejects.toThrow('output buffer was released');
    const next = net.run(new Uint8Array(IN), 0, new Uint8Array(OUT));
    answer(0, output(2), [2048]);
    expect(await next).toEqual(output(2));
    expect(disconnect).not.toHaveBeenCalled();
  });

  it('disconnects when the host sends more than one output', async () => {
    const run = net.run(new Uint8Array(IN), 0, new Uint8Array(OUT));
    answer(0, new Uint8Array(OUT + 2), [OUT - 2]);
    await expect(run).rejects.toThrow('Core ML disconnected');
    expect(disconnect).toHaveBeenCalled();
    await expect(net.run(new Uint8Array(IN))).rejects.toThrow('Invalid Core ML request');
  });

  it('accepts a whole output from a host that ignores the chunk size', async () => {
    const run = net.run(new Uint8Array(IN));
    answer(0, output(3));
    expect(new Uint8Array((await run as Uint8Array).buffer)).toEqual(output(3));
  });
});
