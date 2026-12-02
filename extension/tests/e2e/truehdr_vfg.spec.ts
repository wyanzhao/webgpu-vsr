/**
 * End-to-end tests for NVIDIA TrueHDR 1.3 + Video Frame Generation (FGX_Small 2x) +
 * VSR composition in the real MV3 extension:
 *  - All 8 (VSR x TrueHDR x VFG) combinations + 1:1 no-upscale-needed bypass
 *  - Live TrueHDR slider updates without pipeline rebuilds
 *  - Zero VideoFrame leaks (created === closed, maxOpen === 0) under VFG 2x
 *  - 6-line HUD readout (stages, EDR P3 peak nits, per-stage GPU ms, 2x FPS)
 *  - SDR-display fallback (sdr-display vs graceful VSR-only degradation)
 *  - Native HDR (PQ/HLG) rejection even when TrueHDR + VFG are enabled
 *  - Seek spam, pause/resume, resize, and off-switch exact inline-style restoration
 *
 * When QA_SCREENSHOT_DIR is set, also captures visual QA screenshots of the expanded
 * popup UI and the live 6-line HUD overlay.
 */
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, test as base, type BrowserContext, type Page } from '@playwright/test';
import { DIST_DIR, GPU_ARGS, extensionTest, expect, serveStatic } from './fixtures';
import {
  COUNT_VIDEO_FRAMES,
  onlyVideo,
  openPageWithExtensionWorld,
  patchSettings,
  pictureHidden,
  playerPage,
  servePage,
  serviceWorker,
  tabIdFor,
  waitForTelemetry,
} from './session_helpers';

/** Persistent Chromium context with native HDR display headroom (`(dynamic-range: high)` === true). */
const hdrTest = base.extend<{ hdrContext: BrowserContext }>({
  // eslint-disable-next-line no-empty-pattern
  hdrContext: async ({}, use) => {
    const dir = mkdtempSync(join(tmpdir(), 'webgpu-vsr-hdr-e2e-'));
    const context = await chromium.launchPersistentContext(dir, {
      channel: 'chromium',
      headless: true,
      args: [`--disable-extensions-except=${DIST_DIR}`, `--load-extension=${DIST_DIR}`, ...GPU_ARGS, '--force-color-profile=hdr10'],
    });
    await serveStatic(context);
    try {
      await use(context);
    } finally {
      await context.close();
      rmSync(dir, { recursive: true, force: true });
    }
  },
});

async function readHudLines(page: Page): Promise<string[] | null> {
  return page.evaluate(() => {
    const panel = document.querySelector('.webgpu-vsr-hud')?.shadowRoot?.querySelector('.panel');
    if (!panel || getComputedStyle(panel).visibility !== 'visible') return null;
    return Array.from(panel.querySelectorAll('div')).map((d) => d.textContent ?? '');
  });
}

async function waitForIneligibleReason(
  worker: Awaited<ReturnType<typeof serviceWorker>>,
  tabId: number,
  reason: string,
  timeout = 15000,
): Promise<void> {
  await expect
    .poll(
      async () => {
        const v = await onlyVideo(worker, tabId);
        return v?.state === 'ineligible' ? v.reason : `${v?.state ?? 'none'}:${v?.reason ?? ''}`;
      },
      { timeout, intervals: [100] },
    )
    .toBe(reason);
}

hdrTest.describe('TrueHDR + VFG + VSR end-to-end (HDR display)', () => {
  hdrTest.setTimeout(120000);

  hdrTest('all 8 (VSR x TrueHDR x VFG) combinations, 1:1 bypass, and live TrueHDR sliders', async ({ hdrContext: context }) => {
    const worker = await serviceWorker(context);
    const url = await servePage(
      context,
      'combos-upscale',
      playerPage([{ id: 'p1', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true }]),
    );
    const { page, errors } = await openPageWithExtensionWorld(context, url);
    expect(await page.evaluate(() => window.matchMedia('(dynamic-range: high)').matches)).toBe(true);
    const tabId = await tabIdFor(worker, url);

    // 0. (F, F, F) -> ineligible: no-features-enabled
    await patchSettings(worker, { vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: false });
    await waitForIneligibleReason(worker, tabId, 'no-features-enabled');
    await expect.poll(() => pictureHidden(page)).toBe(false);
    await expect.poll(() => page.evaluate(() => document.querySelector('canvas.webgpu-vsr-canvas') === null)).toBe(true);

    // 1. (T, F, F) -> VSR only (SDR)
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: false, qualityLevel: 1 });
    const t1 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 2 && t.activeStages?.vsr === true && t.activeStages.trueHdr === false && t.activeStages.vfg === 'off',
    );
    expect(t1.dynamicRange).toBe('sdr');
    expect(t1.outputWidth).toBe(1200);

    // 2. (F, T, F) -> TrueHDR only (HDR EDR)
    await patchSettings(worker, { vsrEnabled: false, trueHdrEnabled: true, vfgEnabled: false, trueHdrLuminance: 650, trueHdrDebanding: true });
    const t2 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 2 && t.activeStages?.vsr === false && t.activeStages.trueHdr === true && t.activeStages.vfg === 'off',
    );
    expect(t2.dynamicRange).toBe('hdr-edr');
    expect(t2.hdrPeakNits).toBe(650);

    // Live TrueHDR slider update does NOT rebuild the pipeline (pipelineInits unchanged)
    const initsBefore = t2.pipelineInits;
    await patchSettings(worker, { trueHdrLuminance: 1000, trueHdrContrast: 120, trueHdrSaturation: 115, trueHdrDebanding: false });
    const t2Live = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames > t2.presentedFrames && t.hdrPeakNits === 1000 && t.activeStages?.deband === false,
    );
    expect(t2Live.pipelineInits).toBe(initsBefore);

    // 3. (F, F, T) -> VFG only (SDR, 2x)
    await patchSettings(worker, { vsrEnabled: false, trueHdrEnabled: false, vfgEnabled: true });
    const t3 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 4 && t.activeStages?.vsr === false && t.activeStages.trueHdr === false && t.activeStages.vfg !== 'off',
    );
    expect(t3.dynamicRange).toBe('sdr');

    // 4. (T, T, F) -> VSR + TrueHDR (HDR EDR)
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: false, trueHdrLuminance: 650, trueHdrDebanding: true });
    const t4 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 2 && t.activeStages?.vsr === true && t.activeStages.trueHdr === true && t.activeStages.vfg === 'off',
    );
    expect(t4.dynamicRange).toBe('hdr-edr');
    expect(t4.outputWidth).toBe(1200);

    // 5. (T, F, T) -> VSR + VFG (SDR)
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: true });
    const t5 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 4 && t.activeStages?.vsr === true && t.activeStages.trueHdr === false && t.activeStages.vfg !== 'off',
    );
    expect(t5.dynamicRange).toBe('sdr');

    // 6. (F, T, T) -> TrueHDR + VFG (HDR EDR)
    await patchSettings(worker, { vsrEnabled: false, trueHdrEnabled: true, vfgEnabled: true });
    const t6 = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 4 && t.activeStages?.vsr === false && t.activeStages.trueHdr === true && t.activeStages.vfg !== 'off',
    );
    expect(t6.dynamicRange).toBe('hdr-edr');

    // 7. (T, T, T) -> Full Stack: VFG + VSR + TrueHDR (HDR EDR)
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true, hudEnabled: true });
    const t7 = await waitForTelemetry(
      worker,
      tabId,
      (t) =>
        t.presentedFrames >= 6 &&
        t.activeStages?.vsr === true &&
        t.activeStages.trueHdr === true &&
        t.activeStages.vfg !== 'off',
    );
    expect(t7.dynamicRange).toBe('hdr-edr');
    expect(t7.outputWidth).toBe(1200);
    await expect.poll(() => pictureHidden(page)).toBe(true);

    // Optional visual QA screenshots (Popup + 6-line HUD) when QA_SCREENSHOT_DIR is set
    const shotDir = process.env.QA_SCREENSHOT_DIR;
    if (shotDir) {
      await expect.poll(() => readHudLines(page)).not.toBeNull();
      await page.waitForTimeout(400);
      await page.screenshot({ path: join(shotDir, 'qa-hud-full-stack.png'), clip: { x: 0, y: 0, width: 1200, height: 675 } });

      const extId = new URL(worker.url()).host;
      const popup = await context.newPage();
      await popup.setViewportSize({ width: 620, height: 640 });
      await popup.goto(`chrome-extension://${extId}/popup.html?tabId=${tabId}`);
      await expect(popup.locator('body')).toHaveAttribute('data-ready', 'true');
      await popup.locator('summary.tuning-summary').click();
      await popup.waitForTimeout(250);
      await popup.screenshot({ path: join(shotDir, 'qa-popup-all-cards.png'), fullPage: true });
      await popup.close();
    }

    await page.close();

    // 1:1 bypass check (960x540 player for 960x540 clip -> VSR alone rejected, TrueHDR/VFG activate)
    const url1to1 = await servePage(
      context,
      'combos-1to1',
      playerPage([{ id: 'p1', width: 960, height: 540, clip: 'clip_540p30.webm', loop: true }]),
    );
    const { page: page1, errors: errors1 } = await openPageWithExtensionWorld(context, url1to1);
    const tabId1 = await tabIdFor(worker, url1to1);

    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: false, vfgEnabled: false, hudEnabled: false });
    await waitForIneligibleReason(worker, tabId1, 'no-upscale-needed');

    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true });
    const t1to1 = await waitForTelemetry(
      worker,
      tabId1,
      (t) => t.presentedFrames >= 4 && t.activeStages?.vsr === false && t.activeStages.trueHdr === true && t.activeStages.vfg !== 'off',
    );
    expect(t1to1.inputWidth).toBe(960);
    expect(t1to1.outputWidth).toBe(960);

    await page1.close();
    expect(errors).toEqual([]);
    expect(errors1).toEqual([]);
  });

  hdrTest('zero VideoFrame leaks (maxOpen === 0, created === closed) and 6-line HUD under VFG + VSR + TrueHDR', async ({ hdrContext: context }) => {
    const worker = await serviceWorker(context);
    await patchSettings(worker, {
      enabled: true,
      vsrEnabled: true,
      trueHdrEnabled: true,
      trueHdrLuminance: 650,
      trueHdrDebanding: true,
      vfgEnabled: true,
      vfgShotCutDetection: true,
      hudEnabled: true,
    });
    const url = await servePage(
      context,
      'vfg-frame-hygiene',
      playerPage([{ id: 'p1', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true }]),
    );
    const { page, errors, inExtension } = await openPageWithExtensionWorld(context, url);
    await inExtension(COUNT_VIDEO_FRAMES);
    const tabId = await tabIdFor(worker, url);

    const t = await waitForTelemetry(
      worker,
      tabId,
      (tel) => tel.presentedFrames >= 25 && tel.activeStages?.trueHdr === true && tel.activeStages.vsr === true,
    );
    expect(t.dynamicRange).toBe('hdr-edr');

    // Verify 6-line HUD displays stages, EDR P3, and per-stage timings
    await expect.poll(() => readHudLines(page)).not.toBeNull();
    const hudLines = (await readHudLines(page))!;
    expect(hudLines).toHaveLength(6);
    expect(hudLines[0]).toContain('ACTIVE');
    expect(hudLines[0]).toContain('VSR');
    expect(hudLines[0]).toContain('HDR');
    expect(hudLines[1]).toContain('EDR P3');
    expect(hudLines[4]).toContain('Stage');

    // Every single VideoFrame created by the session must be closed synchronously (maxOpen === 0)
    const frameStats = await inExtension<{ created: number; closed: number; maxOpen: number }>('globalThis.__webgpuVsrFrames');
    console.log(
      `[vfg-hygiene] VideoFrames created=${frameStats.created} closed=${frameStats.closed} maxOpen=${frameStats.maxOpen} ` +
        `presented=${t.presentedFrames} vfg=${t.activeStages?.vfg}`,
    );
    expect(frameStats.created).toBeGreaterThanOrEqual(8);
    expect(frameStats.created - frameStats.closed).toBe(0);
    expect(frameStats.maxOpen).toBe(0);

    expect(errors).toEqual([]);
  });

  hdrTest('native HDR (PQ) video stays ineligible (reason: hdr) even when TrueHDR + VFG + VSR are enabled', async ({ hdrContext: context }) => {
    const worker = await serviceWorker(context);
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: true });
    const urlHdr = await servePage(
      context,
      'native-hdr-gate',
      playerPage([{ id: 'p1', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true }]),
    );
    const { page: pageHdr, errors: errorsHdr, inExtension: inExtHdr } = await openPageWithExtensionWorld(context, urlHdr);
    await inExtHdr(`(() => {
      const Orig = globalThis.VideoFrame;
      globalThis.VideoFrame = class extends Orig {
        get colorSpace() {
          return { primaries: 'bt2020', transfer: 'pq', matrix: 'bt2020-ncl', fullRange: false };
        }
      };
      return true;
    })()`);
    await pageHdr.evaluate(() => {
      const v = document.querySelector('video')!;
      v.src = '/media/clip_540p30.webm?hdr-probe=1';
      v.load();
      void v.play();
    });
    const tabIdHdr = await tabIdFor(worker, urlHdr);
    await waitForIneligibleReason(worker, tabIdHdr, 'hdr');
    const repHdr = await onlyVideo(worker, tabIdHdr);
    expect(repHdr?.point).toBe(6);
    await expect.poll(() => pictureHidden(pageHdr)).toBe(false);
    expect(errorsHdr).toEqual([]);
  });

  hdrTest('VFG + TrueHDR + VSR stability under seek spam, pause/resume, resize, and off-switch style restoration', async ({ hdrContext: context }) => {
    const worker = await serviceWorker(context);
    await patchSettings(worker, {
      enabled: true,
      vsrEnabled: true,
      trueHdrEnabled: true,
      vfgEnabled: true,
      hudEnabled: true,
    });
    const url = await servePage(
      context,
      'vfg-stress',
      playerPage([{ id: 'p1', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true, videoStyle: 'object-position: 30% 70%;' }]),
    );
    const { page, errors, inExtension } = await openPageWithExtensionWorld(context, url);
    await inExtension(COUNT_VIDEO_FRAMES);
    const tabId = await tabIdFor(worker, url);

    await waitForTelemetry(worker, tabId, (t) => t.presentedFrames >= 5 && t.activeStages?.trueHdr === true);

    // Seek spam (resets VFG history cleanly without stalling or leaking VideoFrames)
    for (const ts of [0.5, 2.2, 1.1, 3.0, 0.3]) {
      await page.evaluate((time) => {
        document.querySelector('video')!.currentTime = time;
      }, ts);
      await page.waitForTimeout(80);
    }

    // Pause -> resume
    await page.evaluate(() => document.querySelector('video')!.pause());
    await page.waitForTimeout(200);
    await page.evaluate(() => void document.querySelector('video')!.play());

    // Resize container (triggers clean in-place or re-allocated pipeline resize)
    await page.evaluate(() => {
      const p = document.getElementById('p1')!;
      p.style.width = '1440px';
      p.style.height = '810px';
    });
    const afterResize = await waitForTelemetry(worker, tabId, (t) => t.outputWidth === 1440 && t.presentedFrames >= 10);
    expect(afterResize.dynamicRange).toBe('hdr-edr');

    // Off switch restores native video inline style verbatim and removes overlay + HUD
    await patchSettings(worker, { enabled: false });
    await expect.poll(() => pictureHidden(page)).toBe(false);
    await expect.poll(() => page.evaluate(() => document.querySelector('canvas.webgpu-vsr-canvas') === null)).toBe(true);
    await expect.poll(() => page.evaluate(() => document.querySelector('.webgpu-vsr-hud') === null)).toBe(true);
    const restoredObjectPosition = await page.evaluate(() => document.querySelector('video')!.style.getPropertyValue('object-position'));
    expect(restoredObjectPosition).toBe('30% 70%');

    const frameStats = await inExtension<{ created: number; closed: number; maxOpen: number }>('globalThis.__webgpuVsrFrames');
    expect(frameStats.created - frameStats.closed).toBe(0);
    expect(frameStats.maxOpen).toBe(0);
    expect(errors).toEqual([]);
  });
});

extensionTest.describe('TrueHDR SDR-display fallback', () => {
  extensionTest('SDR display rejects TrueHDR-only (sdr-display) and degrades VSR+TrueHDR to SDR', async ({ context }) => {
    const worker = await serviceWorker(context);
    const url = await servePage(
      context,
      'sdr-display-gate',
      playerPage([{ id: 'p1', width: 1200, height: 900, clip: 'clip_540p30.webm', loop: true }]),
    );
    const { page, errors } = await openPageWithExtensionWorld(context, url);
    expect(await page.evaluate(() => window.matchMedia('(dynamic-range: high)').matches)).toBe(false);
    const tabId = await tabIdFor(worker, url);

    // 1. SDR display + TrueHDR-only -> ineligible: sdr-display (point 6)
    await patchSettings(worker, { vsrEnabled: false, trueHdrEnabled: true, vfgEnabled: false });
    await waitForIneligibleReason(worker, tabId, 'sdr-display');
    const repSdr = await onlyVideo(worker, tabId);
    expect(repSdr?.point).toBe(6);

    // 2. SDR display + (VSR + TrueHDR) -> gracefully degrades to VSR-only in SDR mode
    await patchSettings(worker, { vsrEnabled: true, trueHdrEnabled: true, vfgEnabled: false });
    const tDegraded = await waitForTelemetry(
      worker,
      tabId,
      (t) => t.presentedFrames >= 2 && t.activeStages?.vsr === true && t.activeStages.trueHdr === false,
    );
    expect(tDegraded.dynamicRange).toBe('sdr');
    expect(errors).toEqual([]);
  });
});
