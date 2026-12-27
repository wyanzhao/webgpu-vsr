import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { POLL_INTERVAL_MS, type DiscoveryEnvironment } from '../../src/content/discovery';
import { ContentLoader } from '../../src/content/loader';

const makeVideo = (): object => ({
  nodeType: 1, localName: 'video', isConnected: true, parentElement: {}, currentSrc: '', srcObject: null,
  getAttribute: () => null, matches: () => false, getElementsByTagName: () => [], shadowRoot: null,
});

function harness(isTopFrame = true) {
  const videos: object[] = [];
  const hosts: object[] = [];
  let mutate: (records: MutationRecord[]) => void = () => undefined;
  const disconnect = vi.fn();
  const env: DiscoveryEnvironment = {
    root: { querySelectorAll: (s: string) => (s === 'video' ? videos : hosts) } as unknown as Document,
    observeTarget: {} as Node,
    createMutationObserver: (cb) => {
      mutate = cb;
      return { observe: () => undefined, disconnect };
    },
    setTimeout: (fn, ms) => setTimeout(fn, ms),
    clearTimeout: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
    setInterval: (fn, ms) => setInterval(fn, ms),
    clearInterval: (h) => clearInterval(h as ReturnType<typeof setInterval>),
    addWindowListener: () => undefined,
    removeWindowListener: () => undefined,
  };
  const send = vi.fn(async (_message: { type: string }): Promise<unknown> => ({ type: 'ACK' }));
  const context = { alive: true };
  const location = { hostname: 'a.com', href: 'https://a.com/' };
  const loader = new ContentLoader({ isTopFrame, send, getLocation: () => location, isContextAlive: () => context.alive, env });
  return {
    videos, hosts, send, context, location, loader, disconnect,
    insert: (video: object) => {
      videos.push(video);
      mutate([{ type: 'childList', addedNodes: [video], removedNodes: [] } as unknown as MutationRecord]);
    },
    types: () => send.mock.calls.map(([m]) => m.type),
  };
}

const settle = () => vi.advanceTimersByTimeAsync(0);

describe('ContentLoader', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('loads the content script once for an existing video, then stops', async () => {
    const h = harness();
    h.videos.push(makeVideo(), makeVideo());
    h.loader.start();
    await vi.advanceTimersByTimeAsync(3 * POLL_INTERVAL_MS);
    expect(h.types()).toEqual(['LOAD_CONTENT_SCRIPT']);
    expect(h.loader.isRunning).toBe(false);
    expect(h.disconnect).toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('reports an empty top frame once per URL and loads nothing without a video', async () => {
    const h = harness();
    h.loader.start();
    await vi.advanceTimersByTimeAsync(3 * POLL_INTERVAL_MS);
    expect(h.send.mock.calls).toEqual([[{ type: 'TELEMETRY_UPDATE', host: 'a.com', url: 'https://a.com/', videos: [] }]]);
    h.location.href = 'https://a.com/next';
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    h.loader.resendReport();
    await settle();
    expect(h.types()).toEqual(['TELEMETRY_UPDATE', 'TELEMETRY_UPDATE', 'TELEMETRY_UPDATE']);
  });

  it('stays silent in a sub-frame until a video is inserted', async () => {
    const h = harness(false);
    h.loader.start();
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    expect(h.send).not.toHaveBeenCalled();
    h.insert(makeVideo());
    await settle();
    expect(h.types()).toEqual(['LOAD_CONTENT_SCRIPT']);
  });

  it('finds a video inside an open shadow root', async () => {
    const h = harness(false);
    h.loader.start();
    const root = { host: { isConnected: true }, querySelectorAll: (s: string) => (s === 'video' ? [makeVideo()] : []) };
    h.hosts.push({ shadowRoot: root });
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    expect(h.types()).toEqual(['LOAD_CONTENT_SCRIPT']);
  });

  it.each([
    ['a rejected message', () => Promise.reject(new Error('Could not establish connection'))],
    ['an ERROR response', () => Promise.resolve({ type: 'ERROR', error: 'injection failed' })],
    ['no response', () => Promise.resolve(undefined)],
  ])('retries after %s', async (_name, reply) => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const h = harness();
    h.send.mockImplementationOnce(reply);
    h.videos.push(makeVideo());
    h.loader.start();
    await settle();
    expect(h.loader.isRunning).toBe(true);
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    expect(h.types()).toEqual(['LOAD_CONTENT_SCRIPT', 'LOAD_CONTENT_SCRIPT']);
    expect(h.loader.isRunning).toBe(false);
  });

  it('stops when a request finds the extension context invalidated', async () => {
    const h = harness();
    h.send.mockRejectedValueOnce(new Error('Extension context invalidated.'));
    h.videos.push(makeVideo());
    h.loader.start();
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    expect(h.types()).toEqual(['LOAD_CONTENT_SCRIPT']);
    expect(h.loader.isRunning).toBe(false);
  });

  it('stops when the extension context is gone', async () => {
    const h = harness();
    h.loader.start();
    await settle();
    h.context.alive = false;
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    expect(h.loader.isRunning).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });
});
