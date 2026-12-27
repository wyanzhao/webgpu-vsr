/**
 * Playback stability: paced 720p60 playback keeps the user's selected tier (Low and Medium),
 * survives main-thread stalls, and keeps a 60 fps clip playing with every VideoFrame closed.
 */
import { extensionTest as test, expect } from './fixtures';
import {
  COUNT_VIDEO_FRAMES,
  onlyVideo,
  openPage,
  openPageWithExtensionWorld,
  patchSettings,
  pictureHidden,
  playerPage,
  servePage,
  serviceWorker,
  tabIdFor,
  waitForTelemetry,
} from './session_helpers';

test.describe('playback stability', () => {
  test('paced 720p60 playback keeps Low and Medium active', async ({ context }) => {
    test.setTimeout(120000);
    const worker = await serviceWorker(context);
    for (const [level, model] of [
      [1, 'rtx-vsr-streaming-low'],
      [2, 'rtx-vsr-streaming-medium'],
    ] as const) {
      await patchSettings(worker, { qualityLevel: level });
      const url = await servePage(context, `paced-${level}`, playerPage([{ id: 'a', width: 1600, height: 900, clip: 'clip_720p60.webm', loop: true }]));
      const { page, errors } = await openPage(context, url);
      const tabId = await tabIdFor(worker, url);
      const start = await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > 30);
      expect([start.activeModel, start.outputWidth, start.outputHeight]).toEqual([model, 1600, 900]);
      const t0 = Date.now();
      await page.waitForTimeout(12000);
      const end = await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > start.presentedFrames + 300);
      const seconds = (Date.now() - t0) / 1000;
      console.log(`[paced] ${model} 1280x720@60 -> 1600x900: GPU mean ${end.gpuTimeMeanMs} ms p95 ${end.gpuTimeP95Ms} ms, ${end.fps} fps`);
      expect([end.activeModel, end.pipelineInits]).toEqual([model, 1]);
      // Frames kept being presented throughout (headless Chromium's callback cadence itself varies
      // between about 46 and 60 fps on this clip, with or without GPU work).
      expect(end.presentedFrames - start.presentedFrames).toBeGreaterThan(40 * (seconds - 2));
      expect(errors).toEqual([]);
      await page.close();
    }
  });

  test('main-thread stalls of 400 ms keep Medium active', async ({ context }) => {
    const worker = await serviceWorker(context);
    await patchSettings(worker, { qualityLevel: 2 });
    const url = await servePage(context, 'stalls', playerPage([{ id: 'a', width: 1280, height: 720, clip: 'clip_540p30.webm', loop: true }]));
    const { page, errors } = await openPage(context, url);
    const tabId = await tabIdFor(worker, url);
    await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > 30 && t.activeModel === 'rtx-vsr-streaming-medium');
    for (let i = 0; i < 4; i++) {
      // page jank: the main thread (shared with the content script) is blocked while frames are in flight
      await page.evaluate(() => {
        const t = performance.now();
        while (performance.now() - t < 400) {
          // busy
        }
      });
      await page.waitForTimeout(1500);
    }
    const end = await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > 60);
    expect([end.activeModel, end.pipelineInits]).toEqual(['rtx-vsr-streaming-medium', 1]);
    expect(errors).toEqual([]);
  });

  test('a 60 fps clip keeps playing for more than 5 s with every VideoFrame closed', async ({ context }) => {
    const worker = await serviceWorker(context);
    // Use Low to exercise the model pipeline at 60 fps.
    await patchSettings(worker, { qualityLevel: 1 });
    const url = await servePage(context, 'leak', playerPage([{ id: 'a', width: 1600, height: 900, clip: 'clip_720p60.webm', loop: true }]));
    const { page, errors, inExtension } = await openPageWithExtensionWorld(context, url);
    const tabId = await tabIdFor(worker, url);
    const decoded = () => page.evaluate(() => document.querySelector('video')!.getVideoPlaybackQuality().totalVideoFrames);
    const start = await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > 30);
    // Count the session's VideoFrames from here on (the content script's own VideoFrame global).
    expect(await inExtension<boolean>(COUNT_VIDEO_FRAMES)).toBe(true);
    const decodedStart = await decoded();
    const t0 = Date.now();
    await page.waitForTimeout(6000);
    const end = await waitForTelemetry(worker, tabId, (t) => t.presentedFrames > start.presentedFrames);
    const seconds = (Date.now() - t0) / 1000;
    const decodedEnd = await decoded();
    // Every frame the loop created was closed before its callback returned. (A missing close()
    // does not reliably stall this Chromium build's playback; it is detected here directly.)
    type FrameStats = { created: number; closed: number; maxOpen: number };
    const frames = await inExtension<FrameStats>('({ ...globalThis.__webgpuVsrFrames })');
    expect(frames.created).toBeGreaterThan(50 * (seconds - 1));
    expect(frames.created - frames.closed).toBe(0);
    expect(frames.maxOpen).toBe(0);
    // Decoding and presentation keep the clip's 60 fps cadence throughout.
    expect(decodedEnd - decodedStart).toBeGreaterThan(50 * seconds);
    // Service-worker telemetry is up to ~1 s old at either end.
    expect(end.presentedFrames - start.presentedFrames).toBeGreaterThan(50 * (seconds - 2));
    expect(end.fps).toBeGreaterThan(50);
    expect([end.activeModel, end.pipelineInits]).toEqual(['rtx-vsr-streaming-low', 1]);
    expect((await onlyVideo(worker, tabId))?.state).toBe('active');
    expect(errors).toEqual([]);
  });
});

test('2× keeps Medium locked and holds the native picture until Option Shift B is released', async ({ context }) => {
  const worker = await serviceWorker(context);
  await patchSettings(worker, { qualityLevel: 2, qualityLock: true, vfgEnabled: true });
  const url = await servePage(context, 'double-rate', playerPage([
    { id: 'double', width: 1440, height: 810, clip: 'clip_540p30.webm', loop: true },
  ]));
  const { page, errors } = await openPage(context, url);
  const tabId = await tabIdFor(worker, url);
  await page.evaluate(() => { document.querySelector('video')!.playbackRate = 2; });
  const t = await waitForTelemetry(worker, tabId, s => s.playbackRate === 2 && !!s.displayHz && s.presentedFrames > 35);
  expect(t.activeModel).toContain('medium');
  expect(t.queueP95Ms).toBeGreaterThan(0);
  expect(t.realP95Ms).toBeGreaterThan(0);
  expect(t.droppedFrames).toBe(t.aneDrops! + t.callbackDrops! + t.ringDrops!);
  await expect.poll(() => pictureHidden(page)).toBe(true);
  await page.keyboard.down('Alt');
  await page.keyboard.down('Shift');
  await page.keyboard.down('KeyB');
  await expect.poll(() => pictureHidden(page)).toBe(false);
  await page.waitForTimeout(150);
  expect(await pictureHidden(page)).toBe(false);
  await page.keyboard.up('KeyB');
  await page.keyboard.up('Shift');
  await page.keyboard.up('Alt');
  await expect.poll(() => pictureHidden(page)).toBe(true);
  expect(errors).toEqual([]);
  await patchSettings(worker, { vfgEnabled: false });
  await waitForTelemetry(worker, tabId, v => v.activeStages?.vfg === 'off' && v.pipelineInits > 1);
  await page.evaluate(() => document.querySelector('video')!.pause());
  const strip = () => page.screenshot({ clip: { x: 719, y: 0, width: 1, height: 810 } });
  await page.waitForTimeout(250);
  const normal = await strip();
  await page.keyboard.down('Alt');
  await page.keyboard.down('Shift');
  await page.keyboard.down('KeyS');
  await expect.poll(async () => (await strip()).equals(normal)).toBe(false);
  expect(await pictureHidden(page)).toBe(true);
  await page.keyboard.up('KeyS');
  await expect.poll(async () => (await strip()).equals(normal)).toBe(true);
  await page.keyboard.press('KeyH');
  await expect(page.locator('.webgpu-vsr-hud .panel')).toBeVisible();
  await page.keyboard.up('Shift');
  await page.keyboard.up('Alt');
  expect(errors).toEqual([]);
  console.log('[2x]', JSON.stringify(t));
});
