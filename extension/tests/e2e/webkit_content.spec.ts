/**
 * The Safari build (dist-safari) on Playwright's WebKit: the WebGPU implementation, layout engine
 * and media stack Safari ships. Playwright cannot load a Safari Web Extension, so the built
 * background.js and content.js run in the test page against a minimal in-page `chrome.*` shim
 * (shared storage areas, runtime/tabs messaging between the two scripts). This covers discovery,
 * the eligibility gate, the WebGPU session, the overlay's picture swap and the off switch on
 * WebKit; the extension packaging itself (manifest, permissions, isolated world) needs Safari.
 *
 * Runs only with PW_BROWSER=webkit after `npm run build:safari` (see `npm run test:e2e:safari`).
 */
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test, webkit, type BrowserContext, type Page } from '@playwright/test';
import { GPU_BROWSER, SAFARI_DIST_DIR, TEST_ORIGIN, expect, serveStatic } from './fixtures';
import { LUMA_HELPER, correlation, pictureHidden, playerPage, servePage } from './session_helpers';
import type { SessionTelemetry, VideoReport } from '../../src/shared/messages';

const EXTENSION_ID = 'webgpu-vsr-webkit-test';
const TAB_ID = 1;

/**
 * In-page stand-in for the Safari extension APIs the scripts use. Each script gets its own
 * `chrome` object (swapped in before it is evaluated) so runtime messages from the content
 * script reach the background's listeners and tabs messages reach the content script's.
 */
const CHROME_SHIM = `
(() => {
  const BASE = location.origin + '/dist-safari/';
  const stores = { local: {}, session: {} };
  const changeListeners = [];
  const listeners = { background: [], content: [] };
  const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));
  const event = (list) => ({
    addListener: (f) => list.push(f),
    removeListener: (f) => { const i = list.indexOf(f); if (i >= 0) list.splice(i, 1); },
    hasListener: (f) => list.includes(f),
  });
  const notify = (changes, areaName) => {
    if (Object.keys(changes).length === 0) return;
    for (const l of [...changeListeners]) setTimeout(() => l(clone(changes), areaName));
  };
  const area = (name) => ({
    async get(keys) {
      const s = stores[name];
      if (keys === null || keys === undefined) return clone(s);
      const list = typeof keys === 'string' ? [keys] : Array.isArray(keys) ? keys : Object.keys(keys);
      const out = {};
      for (const k of list) {
        if (k in s) out[k] = clone(s[k]);
        else if (!Array.isArray(keys) && typeof keys === 'object') out[k] = clone(keys[k]);
      }
      return out;
    },
    async set(items) {
      const changes = {};
      for (const [k, v] of Object.entries(items)) {
        changes[k] = { oldValue: clone(stores[name][k]), newValue: clone(v) };
        stores[name][k] = clone(v);
      }
      notify(changes, name);
    },
    async remove(keys) {
      const changes = {};
      for (const k of typeof keys === 'string' ? [keys] : keys) {
        if (!(k in stores[name])) continue;
        changes[k] = { oldValue: clone(stores[name][k]) };
        delete stores[name][k];
      }
      notify(changes, name);
    },
  });
  const deliver = (targets, message, sender) =>
    new Promise((resolve, reject) => {
      if (targets.length === 0) {
        reject(new Error('Could not establish connection. Receiving end does not exist.'));
        return;
      }
      let done = false;
      let pending = false;
      const sendResponse = (r) => { if (!done) { done = true; resolve(clone(r)); } };
      for (const l of [...targets]) if (l(clone(message), sender, sendResponse) === true) pending = true;
      if (!pending && !done) resolve(undefined);
    });
  const tab = () => ({ id: ${TAB_ID}, url: location.href, active: true });
  const make = (context) => ({
    runtime: {
      id: '${EXTENSION_ID}',
      getURL: (path) => BASE + String(path).replace(/^\\//, ''),
      getManifest: () => ({ version: 'webkit-test' }),
      sendMessage: (message) =>
        deliver(listeners.background, message, context === 'content'
          ? { id: '${EXTENSION_ID}', tab: tab(), frameId: 0, url: location.href }
          : { id: '${EXTENSION_ID}', url: BASE + 'popup.html' }),
      onMessage: event(listeners[context]),
      onInstalled: event([]),
      onStartup: event([]),
    },
    storage: { local: area('local'), session: area('session'), onChanged: event(changeListeners) },
    tabs: {
      query: async () => [tab()],
      get: async () => tab(),
      sendMessage: (_tabId, message) => deliver(listeners.content, message, { id: '${EXTENSION_ID}' }),
      onRemoved: event([]),
      onUpdated: event([]),
    },
    action: { setBadgeText: async () => {}, setBadgeBackgroundColor: async () => {} },
  });
  window.__webgpuVsrShim = { background: make('background'), content: make('content'), stores };
})();
`;

/** Loads dist-safari's background.js, then content.js (as Safari does at document_idle). */
async function injectExtension(page: Page): Promise<void> {
  await page.evaluate(CHROME_SHIM);
  await page.evaluate(() => {
    (globalThis as unknown as { chrome: unknown }).chrome = (window as unknown as { __webgpuVsrShim: { background: unknown } }).__webgpuVsrShim.background;
  });
  await page.addScriptTag({ url: `${TEST_ORIGIN}/dist-safari/background.js` });
  await page.evaluate(() => {
    (globalThis as unknown as { chrome: unknown }).chrome = (window as unknown as { __webgpuVsrShim: { content: unknown } }).__webgpuVsrShim.content;
  });
  await page.addScriptTag({ url: `${TEST_ORIGIN}/dist-safari/content.js` });
}

async function videoReports(page: Page): Promise<VideoReport[]> {
  return page.evaluate((key) => {
    const stored = (window as unknown as { __webgpuVsrShim: { stores: { session: Record<string, { videos: VideoReport[] }> } } }).__webgpuVsrShim.stores.session[key];
    return stored?.videos ?? [];
  }, `tab:${TAB_ID}:frame:0`);
}

async function waitForTelemetry(page: Page, accept: (t: SessionTelemetry) => boolean): Promise<SessionTelemetry> {
  let found: SessionTelemetry | null = null;
  await expect
    .poll(
      async () => {
        const [v] = await videoReports(page);
        if (v?.state === 'active' && v.telemetry && accept(v.telemetry)) found = v.telemetry;
        return found !== null ? 'active' : JSON.stringify(v ?? null);
      },
      { timeout: 30000, intervals: [200] },
    )
    .toBe('active');
  return found as unknown as SessionTelemetry;
}

async function patchSettings(page: Page, patch: Record<string, unknown>): Promise<void> {
  await page.evaluate(async (p) => {
    const chrome = (window as unknown as { __webgpuVsrShim: { background: typeof globalThis.chrome } }).__webgpuVsrShim.background;
    const { settings } = await chrome.storage.local.get('settings');
    await chrome.storage.local.set({ settings: { ...(settings as Record<string, unknown> | undefined), ...p } });
  }, patch);
}

interface LumaStats {
  cells: number[];
  mean: number;
  std: number;
}

test.describe('Safari build on WebKit', () => {
  test.skip(GPU_BROWSER !== 'webkit', 'set PW_BROWSER=webkit (npm run test:e2e:safari)');
  test.skip(!existsSync(join(SAFARI_DIST_DIR, 'content.js')), 'run `npm run build:safari` first');

  let context: BrowserContext;
  let userDataDir: string;
  test.beforeEach(async () => {
    userDataDir = mkdtempSync(join(tmpdir(), 'webgpu-vsr-webkit-'));
    context = await webkit.launchPersistentContext(userDataDir, { headless: true, viewport: { width: 1600, height: 1000 } });
    await serveStatic(context);
  });
  test.afterEach(async () => {
    await context.close();
    rmSync(userDataDir, { recursive: true, force: true });
  });

  test('upscales a playing video under its controls, both tiers, and the off switch restores it', async () => {
    const url = await servePage(context, 'webkit', playerPage([{ id: 'a', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true }]));
    const page = await context.newPage();
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    await page.goto(url);
    await page.evaluate(LUMA_HELPER);
    await page.waitForFunction(() => document.querySelector('video')!.readyState >= 2);
    const pageStyle = await page.evaluate(() => document.querySelector('video')!.style.cssText);
    await injectExtension(page);

    const t = await waitForTelemetry(page, (tel) => tel.presentedFrames > 0);
    expect([t.activeModel, t.inputWidth, t.inputHeight, t.outputWidth, t.outputHeight]).toEqual(['rtx-vsr-streaming-low', 960, 540, 1200, 675]);
    await expect.poll(() => pictureHidden(page)).toBe(true);
    const dom = await page.evaluate(() => {
      const v = document.querySelector('video')!;
      const c = v.previousElementSibling as HTMLCanvasElement;
      const cr = c.getBoundingClientRect();
      const vr = v.getBoundingClientRect();
      return { cls: c.className, backing: [c.width, c.height], dx: cr.left - vr.left, dy: cr.top - vr.top, w: cr.width, h: cr.height };
    });
    expect(dom.cls).toBe('webgpu-vsr-canvas');
    expect(dom.backing).toEqual([1200, 675]);
    expect([dom.dx, dom.dy, dom.w, dom.h].map((x) => Math.round(x * 10) / 10)).toEqual([0, 112.5, 1200, 675]);

    // Paused frame: the canvas holds the upscaled picture of the frame the video shows.
    await page.evaluate(() => document.querySelector('video')!.pause());
    await page.evaluate(
      () =>
        new Promise<void>((resolve) => {
          const v = document.querySelector('video')!;
          v.addEventListener('seeked', () => resolve(), { once: true });
          v.currentTime = 2.0;
        }),
    );
    await expect.poll(() => pictureHidden(page)).toBe(true);
    const lumas = async (): Promise<{ canvas: LumaStats; video: LumaStats }> =>
      page.evaluate(async () => {
        const luma = (window as unknown as { __webgpuVsrLuma: (s: CanvasImageSource, w: number, h: number, gx: number, gy: number) => LumaStats }).__webgpuVsrLuma;
        const c = document.querySelector('canvas.webgpu-vsr-canvas') as HTMLCanvasElement;
        const img = new Image();
        img.src = c.toDataURL('image/png');
        await img.decode();
        return { canvas: luma(img, 1200, 675, 32, 18), video: luma(document.querySelector('video')!, 1200, 675, 32, 18) };
      });
    await expect.poll(async () => (await lumas()).canvas.std, { timeout: 5000 }).toBeGreaterThan(20);
    const { canvas, video } = await lumas();
    expect(Math.abs(canvas.mean - video.mean)).toBeLessThan(4);
    expect(correlation(canvas.cells, video.cells)).toBeGreaterThan(0.995);

    // Medium tier, then the off switch.
    await page.evaluate(() => void document.querySelector('video')!.play());
    await patchSettings(page, { qualityLevel: 2 });
    const m = await waitForTelemetry(page, (tel) => tel.activeModel === 'rtx-vsr-streaming-medium' && tel.presentedFrames > 0);
    console.log(`[webkit] medium ${m.inputWidth}x${m.inputHeight}->${m.outputWidth}x${m.outputHeight}: GPU ${m.gpuTimeMeanMs.toFixed(2)} ms mean (${m.timingSource}), ${m.fps.toFixed(1)} fps`);
    await patchSettings(page, { enabled: false });
    await expect.poll(() => pictureHidden(page)).toBe(false);
    await expect.poll(() => page.evaluate(() => document.querySelector('canvas.webgpu-vsr-canvas') === null)).toBe(true);
    // The page's own inline style is restored property for property (CSSOM writes re-serialise
    // the attribute text, in Chrome as in WebKit, so the normalised cssText is compared).
    expect(await page.evaluate(() => document.querySelector('video')!.style.cssText)).toBe(pageStyle);
    await expect.poll(async () => (await videoReports(page))[0]?.reason).toBe('extension-disabled');

    expect(errors).toEqual([]);
  });

  test('TrueHDR + VFG active rendering, live slider updates, and exact off-switch rollback on WebKit', async () => {
    const url = await servePage(
      context,
      'webkit-truehdr-vfg',
      playerPage([{ id: 'a', width: 960, height: 540, clip: 'clip_540p30.webm', loop: true, videoStyle: 'object-position: 25% 75%;' }]),
    );
    const page = await context.newPage();
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    // Ensure (dynamic-range: high) matches in headless WebKit so TrueHDR activates on the 1:1 player.
    await page.addInitScript(() => {
      const orig = window.matchMedia.bind(window);
      window.matchMedia = (q: string) =>
        q.includes('dynamic-range') && q.includes('high')
          ? ({
              matches: true,
              media: q,
              onchange: null,
              addListener() {},
              removeListener() {},
              addEventListener() {},
              removeEventListener() {},
              dispatchEvent: () => false,
            } as unknown as MediaQueryList)
          : orig(q);
    });
    await page.goto(url);
    await page.waitForFunction(() => document.querySelector('video')!.readyState >= 2);
    const pageStyle = await page.evaluate(() => document.querySelector('video')!.style.cssText);
    await injectExtension(page);

    // At 1:1 (960x540), default VSR-only is ineligible (no-upscale-needed).
    await expect.poll(async () => (await videoReports(page))[0]?.reason, { timeout: 15000 }).toBe('no-upscale-needed');

    // Enabling TrueHDR + VFG bypasses the 1.15x upscale threshold and activates on WebKit WebGPU!
    await patchSettings(page, {
      vsrEnabled: false,
      trueHdrEnabled: true,
      trueHdrLuminance: 800,
      trueHdrDebanding: true,
      vfgEnabled: true,
      vfgShotCutDetection: true,
      hudEnabled: true,
    });
    const t = await waitForTelemetry(
      page,
      (tel) => tel.presentedFrames >= 3 && tel.activeStages?.trueHdr === true && tel.dynamicRange === 'hdr-edr',
    );
    expect(t.inputWidth).toBe(960);
    expect(t.inputHeight).toBe(540);
    expect(t.hdrPeakNits).toBe(800);
    await expect.poll(() => pictureHidden(page)).toBe(true);
    await expect
      .poll(() =>
        page.evaluate(() => {
          const panel = document.querySelector('.webgpu-vsr-hud')?.shadowRoot?.querySelector('.panel');
          return panel ? getComputedStyle(panel).visibility : null;
        }),
      )
      .toBe('visible');

    // Live TrueHDR slider update does not rebuild the pipeline (pipelineInits stays constant)
    const initsBefore = t.pipelineInits;
    await patchSettings(page, { trueHdrLuminance: 1200, trueHdrContrast: 130, trueHdrDebanding: false });
    const t2 = await waitForTelemetry(
      page,
      (tel) => tel.presentedFrames > t.presentedFrames && tel.hdrPeakNits === 1200 && tel.activeStages?.deband === false,
    );
    expect(t2.pipelineInits).toBe(initsBefore);
    console.log(
      `[webkit-truehdr-vfg] ${t2.inputWidth}x${t2.inputHeight}->${t2.outputWidth}x${t2.outputHeight} model=${t2.activeModel} ` +
        `vfg=${t2.activeStages?.vfg} hdr=${t2.hdrPeakNits}nit GPU=${t2.gpuTimeMeanMs.toFixed(2)}ms fps=${t2.fps.toFixed(1)}`,
    );

    // Off switch removes canvas + HUD and restores exact inline style
    await patchSettings(page, { enabled: false });
    await expect.poll(() => pictureHidden(page)).toBe(false);
    await expect.poll(() => page.evaluate(() => document.querySelector('canvas.webgpu-vsr-canvas') === null)).toBe(true);
    await expect.poll(() => page.evaluate(() => document.querySelector('.webgpu-vsr-hud') === null)).toBe(true);
    expect(await page.evaluate(() => document.querySelector('video')!.style.cssText)).toBe(pageStyle);
    await expect.poll(async () => (await videoReports(page))[0]?.reason).toBe('extension-disabled');

    expect(errors).toEqual([]);
  });
});
