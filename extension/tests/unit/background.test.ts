/** The service worker's routing, with a fake chrome whose web-accessible files have a dynamic origin. */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { defaultWeightsBaseUrl } from '../../src/pipeline/vsr_pipeline';
import { defaultSettings } from '../../src/shared/settings';

const ORIGIN = 'chrome-extension://static-id/';
const DYNAMIC_ORIGIN = 'chrome-extension://per-session-id/';
/** As in Chrome: only a path that matches a `use_dynamic_url` pattern gets the dynamic origin. */
const getURL = (path: string): string =>
  (/^weights\/.+\.(bin|json)$|^sites\/.+\.json$|^relay\.html$/.test(path) ? DYNAMIC_ORIGIN : ORIGIN) + path;

type Listener = (...args: never[]) => unknown;

function event() {
  const listeners: Listener[] = [];
  return { addListener: (f: Listener) => void listeners.push(f), fire: (...args: unknown[]) => listeners.map((f) => f(...(args as never[]))) };
}

describe('service worker', () => {
  const runtime = { onMessage: event(), onConnect: event(), onInstalled: event(), onStartup: event() };
  const onChanged = event();
  const host = { onMessage: event(), onDisconnect: event(), postMessage: vi.fn(), disconnect: vi.fn() };
  const tabs = { query: vi.fn(async () => [{ id: 7, url: 'https://a.com/' }]), sendMessage: vi.fn(), onRemoved: event(), onUpdated: event() };
  const action = { setBadgeText: vi.fn(async () => undefined), setBadgeBackgroundColor: vi.fn(async () => undefined) };

  beforeEach(async () => {
    vi.resetModules();
    vi.stubGlobal('chrome', {
      runtime: { id: 'static-id', getURL, connectNative: () => host, ...runtime },
      storage: { onChanged, session: { get: async () => ({}) }, local: { get: async () => ({}) } },
      tabs, action,
    });
    await import('../../src/background/index');
  });
  afterEach(() => vi.unstubAllGlobals());

  it('redeems a Core ML ticket once, and only for the relay frame of the same tab', () => {
    const client = { name: 'vsr-coreml', sender: { id: 'static-id', tab: { id: 7 } }, onMessage: event(), onDisconnect: event(), postMessage: vi.fn(), disconnect: vi.fn() };
    runtime.onConnect.fire(client);
    const endpoint = { port: 1234, token: 'secret', version: 2, parts: [] };
    host.onMessage.fire(endpoint);
    const { ticket } = client.postMessage.mock.calls[0]![0] as { ticket: string };
    expect(client.postMessage).toHaveBeenCalledWith({ ticket, version: 2, parts: [] });

    const claim = (url: string, tab: number) => {
      const reply = vi.fn();
      runtime.onMessage.fire({ type: 'CLAIM_VSR_SESSION', ticket }, { id: 'static-id', url, tab: { id: tab } }, reply);
      return reply.mock.calls[0]?.[0] as unknown;
    };
    expect(claim('https://a.com/relay.html', 7)).not.toEqual(endpoint);
    expect(claim(`${ORIGIN}relay.html`, 8)).toBeUndefined();
    expect(claim(`${ORIGIN}relay.html`, 7)).toEqual(endpoint);
    expect(claim(`${ORIGIN}relay.html`, 7)).toBeUndefined();
  });

  it('updates the badges after a settings change without messaging every tab', async () => {
    onChanged.fire({ settings: { newValue: { ...defaultSettings(), enabled: false } } }, 'local');
    await vi.waitFor(() => expect(action.setBadgeText).toHaveBeenCalledWith({ tabId: 7, text: 'OFF' }));
    expect(tabs.sendMessage).not.toHaveBeenCalled();
  });

  it('loads weights from the dynamic origin', () => {
    expect(defaultWeightsBaseUrl()).toBe(`${DYNAMIC_ORIGIN}weights/`);
  });
});

describe('manifest', () => {
  const manifest = JSON.parse(readFileSync(resolve(import.meta.dirname, '../../manifest.json'), 'utf8'));

  it('asks only for the permissions the extension needs', () => {
    expect(manifest.permissions).toEqual(['storage', 'scripting', 'nativeMessaging']);
  });

  it('keeps web-accessible files off the static extension origin', () => {
    for (const entry of manifest.web_accessible_resources) expect(entry.use_dynamic_url).toBe(true);
  });
});
