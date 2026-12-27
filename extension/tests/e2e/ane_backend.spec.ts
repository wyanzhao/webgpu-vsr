/**
 * End-to-end tests for the experimental Chrome WebNN Apple Neural Engine (ANE) VSR backend:
 *  - With WebMachineLearningNeuralNetwork + WebNNCoreMLExplicitGPUOrNPU enabled:
 *    - popup shows the Neural Engine toggle enabled and persists vsrOnAne=true;
 *    - low and medium models execute on the real Apple Neural Engine (vsrBackend === 'ane',
 *      aneMs > 0, HUD shows [VSR (ANE requested)]), with zero VideoFrame leaks (created === closed, maxOpen === 0);
 *    - enabling VFG keeps VSR on the Neural Engine while running VFG 2x on GPU (vsrBackend === 'ane',
 *      activeStages.vfg === 'active', HUD shows [VFG 2× · VSR (ANE requested)]), with no fallback to WebGPU.
 *  - With only WebMachineLearningNeuralNetwork (explicit-NPU flag off):
 *    - the Neural Engine probe detects that 'npu' did not reach the ANE and falls back cleanly
 *      to WebGPU with aneFallback pointing at chrome://flags/#webnn-coreml-explicit-gpu-or-npu.
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, test, type BrowserContext, type Page } from '@playwright/test';
import { DIST_DIR, TEST_ORIGIN, expect, serveStatic } from './fixtures';
import {
  COUNT_VIDEO_FRAMES,
  LUMA_HELPER,
  correlation,
  openPageWithExtensionWorld,
  patchSettings,
  pictureHidden,
  playerPage,
  servePage,
  serviceWorker,
  tabIdFor,
  waitForTelemetry,
} from './session_helpers';

/** Crash handlers of Chrome for Testing, which detach from the browser that starts them. */
const crashHandlers = (): number[] =>
  spawnSync('pgrep', ['-f', 'Chrome for Testing.*chrome_crashpad_handler']).stdout.toString().split('\n').filter(Boolean).map(Number);

async function launchWithFeatures(features: string): Promise<{ context: BrowserContext; close: () => Promise<void> }> {
  const dir = mkdtempSync(join(tmpdir(), 'webgpu-vsr-ane-e2e-'));
  const others = new Set(crashHandlers());
  const context = await chromium.launchPersistentContext(dir, {
    channel: 'chromium',
    headless: true,
    args: [
      `--disable-extensions-except=${DIST_DIR}`,
      `--load-extension=${DIST_DIR}`,
      '--enable-unsafe-webgpu',
      `--enable-features=WebGPU,${features}`,
      '--ignore-gpu-blocklist',
    ],
  });
  const handlers = crashHandlers().filter((pid) => !others.has(pid));
  const close = async (): Promise<void> => {
    // After Neural Engine use the crash handler sometimes outlives the browser. Playwright then
    // waits for its pipes until the test times out.
    const timer = setTimeout(() => {
      for (const pid of crashHandlers()) if (handlers.includes(pid)) process.kill(pid);
    }, 5000);
    await context.close();
    clearTimeout(timer);
    rmSync(dir, { recursive: true, force: true });
  };
  await serveStatic(context);
  return { context, close };
}

async function readHudLines(page: Page): Promise<string[] | null> {
  return page.evaluate(() => {
    const panel = document.querySelector('.webgpu-vsr-hud')?.shadowRoot?.querySelector('.panel');
    if (!panel || getComputedStyle(panel).visibility !== 'visible') return null;
    return Array.from(panel.querySelectorAll('div')).map((d) => d.textContent ?? '');
  });
}

test.describe('WebNN Apple Neural Engine backend end-to-end', () => {
  test.setTimeout(120000);

  test('runs VSR on the Neural Engine (alone and with GPU VFG 2x) with zero VideoFrame leaks and HUD readout', async () => {
    const { context, close } = await launchWithFeatures('WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU');
    try {
      const worker = await serviceWorker(context);
      const extensionId = new URL(worker.url()).host;

      // Popup shows the Neural Engine toggle enabled when WebNN is exposed and persists it.
      const popup = await context.newPage();
      await popup.goto(`chrome-extension://${extensionId}/popup.html`);
      await expect(popup.locator('body')).toHaveAttribute('data-ready', 'true');
      await expect(popup.locator('#ane-row')).toBeVisible();
      await expect(popup.locator('#vsr-on-ane')).toBeEnabled();
      await expect(popup.locator('#ane-flags-row')).toBeHidden();
      await popup.locator('#vsr-on-ane').click();
      await expect.poll(async () => ((await worker.evaluate(async () => (await chrome.storage.local.get('settings')).settings)) as { vsrOnAne: boolean }).vsrOnAne).toBe(true);
      await popup.close();

      await patchSettings(worker, { vsrEnabled: true, vsrOnAne: true, qualityLevel: 1, hudEnabled: false, vfgEnabled: false, trueHdrEnabled: false });
      const url = await servePage(
        context,
        'ane-play',
        playerPage([{ id: 'p1', width: 1200, height: 675, clip: 'clip_540p30.webm', loop: true }]),
      );
      await context.addInitScript(LUMA_HELPER);
      const { page, errors, inExtension } = await openPageWithExtensionWorld(context, url);
      await inExtension(COUNT_VIDEO_FRAMES);
      const tabId = await tabIdFor(worker, url);

      // Low model activates on ANE and presents real frames.
      const tLow = await waitForTelemetry(
        worker,
        tabId,
        (t) => t.presentedFrames >= 5 && t.vsrBackend === 'ane' && (t.aneMs ?? 0) > 0,
        45000,
      );
      expect(tLow.activeModel).toMatch(/-ane$/);
      expect(tLow.aneFallback).toBeUndefined();
      expect(tLow.webnnMs).toBeGreaterThan(0);
      expect(tLow.mapMs).toBeGreaterThanOrEqual(0);
      await expect.poll(() => pictureHidden(page)).toBe(true);

      // Composited ANE canvas picture closely correlates with the native video frame.
      await page.evaluate(() => document.querySelector('video')!.pause());
      await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > tLow.presentedFrames && t.vsrBackend === 'ane', 15000);
      const box = await page.evaluate(() => {
        const r = document.querySelector('#p1')!.getBoundingClientRect();
        return { x: r.left, y: r.top, width: r.width, height: r.height };
      });
      const png = await page.screenshot({ clip: box });
      const corr = await page.evaluate(async (dataUrl) => {
        const luma = (window as unknown as { __webgpuVsrLuma: (s: CanvasImageSource, w: number, h: number, gx: number, gy: number) => { cells: number[]; std: number } }).__webgpuVsrLuma;
        const img = new Image();
        img.src = dataUrl;
        await img.decode();
        const v = luma(document.querySelector('video')!, 160, 90, 16, 9);
        const c = luma(img, 160, 90, 16, 9);
        return { vStd: v.std, cStd: c.std, vCells: v.cells, cCells: c.cells };
      }, `data:image/png;base64,${png.toString('base64')}`);
      expect(corr.cStd).toBeGreaterThan(5);
      expect(correlation(corr.vCells, corr.cCells)).toBeGreaterThan(0.97);

      // Enable HUD and resume playback: HUD shows [VSR (ANE requested)] and ANE stage timing.
      await patchSettings(worker, { hudEnabled: true });
      await page.evaluate(() => document.querySelector('video')!.play());

      // HUD shows [VSR (ANE requested)] and ANE stage timing.
      await expect
        .poll(async () => (await readHudLines(page))?.[0] ?? '', { timeout: 10000 })
        .toContain('[VSR (ANE requested)]');
      const hud = await readHudLines(page);
      expect(hud?.[4]).toMatch(/Stage ANE \d+\.\d+ · VSR \d+\.\d+ ms/);

      // Auto selects ANE for Medium even with the manual switch off.
      await patchSettings(worker, { qualityLevel: 2, autoAne: true, vsrOnAne: false });
      const tMed = await waitForTelemetry(
        worker,
        tabId,
        (t) => t.activeModel.includes('medium') && t.vsrBackend === 'ane' && t.presentedFrames > tLow.presentedFrames + 2,
        45000,
      );
      expect(tMed.activeModel).toMatch(/medium.*-ane$/);

      // High model (unfolded sr_2x + precomputed residual T) also runs on ANE.
      await patchSettings(worker, { qualityLevel: 3, autoAne: false, vsrOnAne: true });
      const tHigh = await waitForTelemetry(
        worker,
        tabId,
        (t) => t.activeModel === 'rtx-vsr-high-ane' && t.vsrBackend === 'ane' && (t.aneMs ?? 0) > 0 && t.presentedFrames > tMed.presentedFrames + 3,
        45000,
      );
      expect(tHigh.aneFallback).toBeUndefined();

      // Verify High ANE visual picture correlation with native video (with HUD hidden so it doesn't occlude cells).
      await patchSettings(worker, { hudEnabled: false });
      await page.evaluate(() => document.querySelector('video')!.pause());
      await waitForTelemetry(worker, tabId, (t) => t.activeModel === 'rtx-vsr-high-ane' && t.presentedFrames > tHigh.presentedFrames, 15000);
      await expect.poll(() => readHudLines(page)).toBeNull();
      const pngHigh = await page.screenshot({ clip: box });
      const corrHigh = await page.evaluate(async (dataUrl) => {
        const luma = (window as unknown as { __webgpuVsrLuma: (s: CanvasImageSource, w: number, h: number, gx: number, gy: number) => { cells: number[]; std: number } }).__webgpuVsrLuma;
        const img = new Image();
        img.src = dataUrl;
        await img.decode();
        const v = luma(document.querySelector('video')!, 160, 90, 16, 9);
        const c = luma(img, 160, 90, 16, 9);
        return { vStd: v.std, cStd: c.std, vCells: v.cells, cCells: c.cells };
      }, `data:image/png;base64,${pngHigh.toString('base64')}`);
      expect(corrHigh.cStd).toBeGreaterThan(5);
      expect(correlation(corrHigh.vCells, corrHigh.cCells)).toBeGreaterThan(0.97);
      await patchSettings(worker, { hudEnabled: true });
      await page.evaluate(() => document.querySelector('video')!.play());

      // Enabling VFG keeps VSR (low & high) on ANE while running VFG 2x on GPU (no fallback to all-WebGPU).
      await patchSettings(worker, { qualityLevel: 3, vfgEnabled: true });
      const tHighVfg = await waitForTelemetry(
        worker,
        tabId,
        (t) =>
          t.activeModel === 'rtx-vsr-high-ane' &&
          t.vsrBackend === 'ane' &&
          t.activeStages?.vfg === 'active' &&
          (t.aneMs ?? 0) > 0 &&
          (t.stageMs?.vfg ?? 0) > 0 &&
          t.presentedFrames > tHigh.presentedFrames + 8,
        45000,
      );
      expect(tHighVfg.aneFallback).toBeUndefined();

      await patchSettings(worker, { qualityLevel: 1, vfgEnabled: true });
      const tVfg = await waitForTelemetry(
        worker,
        tabId,
        (t) =>
          t.activeModel.includes('low') &&
          t.vsrBackend === 'ane' &&
          t.activeStages?.vfg === 'active' &&
          (t.aneMs ?? 0) > 0 &&
          (t.stageMs?.vfg ?? 0) > 0 &&
          t.presentedFrames > tHighVfg.presentedFrames + 10,
        45000,
      );
      expect(tVfg.activeModel).toMatch(/-ane$/);
      expect(tVfg.aneFallback).toBeUndefined();
      await expect
        .poll(async () => (await readHudLines(page))?.[0] ?? '', { timeout: 10000 })
        .toContain('[VFG 2× · VSR (ANE requested)]');
      const vfgHud = await readHudLines(page);
      expect(vfgHud?.[4]).toMatch(/Stage VFG \d+\.\d+ · ANE \d+\.\d+ · VSR \d+\.\d+ ms/);

      // Popup reflects hybrid ANE + GPU Frame Gen status.
      const vfgPopup = await context.newPage();
      await vfgPopup.goto(`chrome-extension://${extensionId}/popup.html?tabId=${tabId}`);
      await expect(vfgPopup.locator('body')).toHaveAttribute('data-ready', 'true');
      await expect(vfgPopup.locator('#ane-sub')).toContainText('WebNN reports NPU · hardware unverified · GPU Frame Gen');
      await vfgPopup.close();

      // Turning VFG back off continues cleanly on ANE.
      await patchSettings(worker, { vfgEnabled: false });
      const tBack = await waitForTelemetry(
        worker,
        tabId,
        (t) => t.vsrBackend === 'ane' && t.activeStages?.vfg === 'off' && t.presentedFrames > tVfg.presentedFrames + 3,
        30000,
      );
      expect(tBack.vsrBackend).toBe('ane');
      expect(tBack.aneFallback).toBeUndefined();

      // Zero VideoFrame leaks across the entire run (maxOpen === 0 when constructing a new frame).
      const vf = await inExtension<{ created: number; closed: number; maxOpen: number }>('globalThis.__webgpuVsrFrames');
      expect(vf).toBeDefined();
      expect(vf.created).toBeGreaterThan(0);
      expect(vf.closed).toBe(vf.created);
      expect(vf.maxOpen).toBe(0);
      expect(errors).toEqual([]);
    } finally {
      await close();
    }
  });

  test('falls back cleanly to WebGPU when explicit-NPU flag is missing', async () => {
    const { context, close } = await launchWithFeatures('WebMachineLearningNeuralNetwork');
    try {
      const worker = await serviceWorker(context);
      await patchSettings(worker, { vsrEnabled: true, autoAne: true, qualityLevel: 2, vfgEnabled: false, trueHdrEnabled: false });
      const url = await servePage(
        context,
        'ane-fallback',
        playerPage([{ id: 'p1', width: 1200, height: 675, clip: 'clip_540p30.webm', loop: true }]),
      );
      const { page, errors } = await openPageWithExtensionWorld(context, url);
      const tabId = await tabIdFor(worker, url);

      // Probe sees 'npu' == 'gpu' and falls back to WebGPU with a clear fallback hint.
      const t = await waitForTelemetry(
        worker,
        tabId,
        (tel) => tel.presentedFrames >= 3 && tel.vsrBackend === 'webgpu' && typeof tel.aneFallback === 'string',
        30000,
      );
      expect(t.aneFallback).toContain('webnn-coreml-explicit-gpu-or-npu');
      await expect.poll(() => pictureHidden(page)).toBe(true);

      // Popup reflects the fallback reason and surfaces the flags shortcut button.
      const extensionId = new URL(worker.url()).host;
      const popup = await context.newPage();
      await popup.goto(`chrome-extension://${extensionId}/popup.html?tabId=${tabId}`);
      await expect(popup.locator('body')).toHaveAttribute('data-ready', 'true');
      await expect(popup.locator('#ane-sub')).toContainText('webnn-coreml-explicit-gpu-or-npu');
      await expect(popup.locator('#ane-flags-row')).toBeVisible();
      expect(errors).toEqual([]);
    } finally {
      await close();
    }
  });
});

// Keep TEST_ORIGIN referenced to document the origin used by servePage.
void TEST_ORIGIN;
