// Real-site playback check (docs/VALIDATION.md, "Method"): loads the built extension unpacked
// into installed, branded Google Chrome, opens each URL, optionally enters a player layout, plays
// for a while and prints the extension's own per-video reports from the service worker.
//
//   npm run build
//   node scripts/real_site_check.mjs [--seconds N] [--quality 1|2|3] [--rate N] [--ane|--native] [--loop] [--headless] [--dpr N]
//                                    [--yt-quality hd720|hd1080|...] URL[#layout] ...
//
// --dpr sets the device scale factor (with a 1600x900 viewport; default: the real window).
// --yt-quality pins the YouTube player's source quality through its player API.
// layout: `theater` or `fullscreen` (YouTube keyboard shortcuts t / f), default the page's own.
// Needs a desktop session and network access; branded Chrome ignores --load-extension, so the
// extension is loaded through the CDP command Extensions.loadUnpacked.
import { chromium } from '@playwright/test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { registerTestHost } from './host_profile.mjs';

const DIST = process.env.VSR_TEST_DIST || resolve(import.meta.dirname, '../dist');
const LOG_PREFIX = '[webgpu-vsr]';
const args = process.argv.slice(2);
let seconds = 20;
let quality = null;
let rate = null;
let ane = false;
let native = false;
let loop = false;
let headless = false;
let dpr = null;
let ytQuality = null;
const urls = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--seconds') seconds = Number(args[++i]);
  else if (args[i] === '--native') native = true;
  else if (args[i] === '--loop') loop = true;
  else if (args[i] === '--ane') ane = true;
  else if (args[i] === '--rate') rate = Number(args[++i]);
  else if (args[i] === '--quality') quality = Number(args[++i]);
  else if (args[i] === '--headless') headless = true;
  else if (args[i] === '--dpr') dpr = Number(args[++i]);
  else if (args[i] === '--yt-quality') ytQuality = args[++i];
  else urls.push(args[i]);
}
if ((ane && native) || (rate !== null && !(rate >= 0.25 && rate <= 4)) || urls.length === 0 || !(seconds > 0) || (quality !== null && ![1, 2, 3].includes(quality))) {
  console.error('usage: node scripts/real_site_check.mjs [--seconds N] [--quality 1|2|3] [--rate N] [--ane|--native] [--loop] [--headless] URL[#theater|#fullscreen] ...');
  process.exit(2);
}

const uhd = process.env.VSR_4K === '1';
const physical = uhd && !headless;
const origin = Number(process.env.VSR_SCREEN_X ?? 0);
if (!Number.isInteger(origin)) throw Error('Invalid display origin');
const profile = mkdtempSync(join(tmpdir(), 'webgpu-vsr-site-'));
const context = await chromium.launchPersistentContext(profile, {
  chromiumSandbox: true,
  ...(process.env.VSR_CHROME ? { executablePath: process.env.VSR_CHROME } : { channel: 'chrome' }),
  headless,
  ignoreDefaultArgs: ['--disable-extensions'],
  ...(!physical && dpr ? { viewport: uhd ? { width: 1920, height: 1080 } : { width: 1600, height: 900 }, deviceScaleFactor: dpr } : { viewport: null }),
  args: [...(ane ? ['--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU'] : []),
    '--enable-unsafe-extension-debugging', '--autoplay-policy=no-user-gesture-required', ...(physical ? ['--kiosk', `--window-position=${origin},0`, '--window-size=1920,1080'] : ['--window-size=1600,1000'])],
});
try {
  const cdp = await context.browser()?.newBrowserCDPSession();
  if (!cdp) throw new Error('no browser CDP session');
  console.log((await cdp.send('Browser.getVersion')).product, 'GPU sandbox', (await cdp.send('SystemInfo.getInfo')).gpu.auxAttributes.sandboxed);
  const { id } = await cdp.send('Extensions.loadUnpacked', { path: DIST });
  registerTestHost(profile,id);
  // The worker may start before or after loadUnpacked returns; poll instead of awaiting the event.
  let worker;
  for (let i = 0; i < 300 && !worker; i++) {
    worker = context.serviceWorkers().find((w) => w.url().includes(id));
    if (!worker) await new Promise((r) => setTimeout(r, 100));
  }
  if (!worker) throw new Error(`service worker of extension ${id} did not start`);
  if (quality !== null || ane || native) {
    await worker.evaluate(async ({ q, useAne, enabled }) => {
      const { settings } = await chrome.storage.local.get('settings');
      await chrome.storage.local.set({ settings: { ...settings, enabled, qualityLevel: q ?? settings.qualityLevel, vsrOnAne: useAne, autoAne: false, qualityLock: true } });
    }, { q: quality, useAne: ane, enabled: !native });
  }
  for (const entry of urls) {
    const [url, layout] = entry.split('#');
    const page = await context.newPage();
    // The session's own warnings name every tier change and its cause.
    const events = [];
    page.on('console', (m) => { if (m.text().startsWith(LOG_PREFIX) || m.text().includes('WebSocket connection')) events.push(m.text()); });
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    // The player may live in a cross-origin iframe; use the first frame that has a <video>.
    let frame = null;
    for (let i = 0; i < 60 && !frame; i++) {
      for (const f of page.frames()) {
        if (await f.locator('video').count().catch(() => 0)) { frame = f; break; }
      }
      if (!frame) await page.waitForTimeout(500);
    }
    if (!frame) {
      console.log(`\n${entry}: no <video> found`);
      await page.close();
      continue;
    }
    await page.waitForTimeout(3000);
    // Consent dialogs and paused autoplay differ per site; start playback through the element.
    await frame.evaluate(() => { const v = document.querySelector('video'); if (v) { v.muted = true; v.play().catch(() => {}); } });
    // Click-to-play players (no media loaded yet): click the middle of the player once.
    await page.waitForTimeout(1000);
    if (await frame.evaluate(() => (document.querySelector('video')?.readyState ?? 0) === 0)) {
      const box = await frame.locator('video').first().boundingBox();
      if (box) await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      await page.waitForTimeout(2000);
    }
    const checkPlayer = uhd && layout === 'fullscreen';
    if (checkPlayer) {
      await page.waitForFunction(() => {
        const player = document.querySelector('#movie_player');
        return player && !player.classList.contains('ad-showing') &&
          player.getVideoData?.().video_id === new URL(location.href).searchParams.get('v');
      }, undefined, { timeout: 65000 });
    }
    if (ytQuality) {
      await page.evaluate((q) => {
        const player = document.getElementById('movie_player');
        player?.setPlaybackQualityRange?.(q, q);
      }, ytQuality);
    }
    if (checkPlayer) {
      await page.bringToFront();
      await page.waitForTimeout(1200);
      await page.evaluate(async () => {
        const player = document.querySelector('#movie_player');
        if (!player) throw Error('4K mode requires the YouTube player');
        if (!document.fullscreenElement) await player.requestFullscreen();
      }).catch(async () => {
        // Some builds require activation directly on the player control.
        if (!await page.evaluate(() => !!document.fullscreenElement)) {
          await page.locator('#movie_player .ytp-fullscreen-button').first().click({timeout: 4000});
        }
      });
      await page.waitForFunction(() => !!document.fullscreenElement, undefined, { timeout: 5000 });
    } else if (layout === 'theater' || layout === 'fullscreen') {
      // Raw mouse move: player overlays would fail Playwright's hover actionability checks.
      const box = await frame.locator('video').first().boundingBox();
      if (box) await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.keyboard.press(layout === 'theater' ? 't' : 'f');
    }
    if (loop) await frame.evaluate(() => {
      const v = document.querySelector('video');
      if (!v || !Number.isFinite(v.duration) || v.duration <= 0) throw Error('Looping requires a finite video');
      v.loop = true;
    });
    if (rate !== null) {
      await frame.evaluate(r => {
        const video = document.querySelector('video');
        if (video) video.playbackRate = r;
      }, rate);
    }
    if (rate !== null) await page.waitForTimeout(5000);
    const validatePlayer = async () => {
      if (!checkPlayer) return;
      const info = await page.evaluate(() => {
        const p = document.querySelector('#movie_player');
        return [p?.getVideoData?.().video_id, p?.classList.contains('ad-showing'), p?.getPlaybackQuality?.(),
          p?.getCurrentTime?.(), !!document.fullscreenElement];
      });
      if (physical) {
        const geometry = await page.evaluate(() => {
          const box = document.querySelector('video').getBoundingClientRect();
          return [screenX, screenY, innerWidth, innerHeight, box.x, box.y, box.width, box.height].map(v => Math.round(v * devicePixelRatio));
        });
        if (geometry.slice(2).join() !== '3840,2160,0,0,3840,2160') throw Error('Video does not fill physical 4K viewport: ' + geometry);
        console.log('Physical viewport and player', geometry);
      }
      console.log('YouTube ID, ad, quality, time, fullscreen', info);
      if (info[0] !== new URL(url).searchParams.get('v') || info[1] || (ytQuality && info[2] !== ytQuality) || !info[4]) {
        throw Error('Invalid player state during 4K sample');
      }
    };
    await validatePlayer();
    const baseline = await worker.evaluate(async () => chrome.storage.session.get(null));
    const callbacks = await frame.evaluateHandle(allowLoop => {
      const v = document.querySelector('video');
      const sample = {
        video: v, src: v.currentSrc, quality: v.getVideoPlaybackQuality(), mediaStart: v.currentTime,
        duration: v.duration, laps: 0, previous: v.currentTime, invalid: false,
        count: 0, gaps: 0, last: 0, started: performance.now(), handle: 0,
      };
      sample.checkTime = () => {
        const current = v.currentTime;
        if (current + 0.1 < sample.previous) {
          if (allowLoop && v.loop && sample.previous >= sample.duration - 1 && current < 1) sample.laps++;
          else sample.invalid = true;
        }
        sample.previous = current;
      };
      v.addEventListener('timeupdate', sample.checkTime);
      const observe = (_, meta) => {
        if (sample.last) sample.gaps += Math.max(0, meta.presentedFrames - sample.last - 1);
        sample.last = meta.presentedFrames;
        sample.count++;
        sample.handle = v.requestVideoFrameCallback(observe);
      };
      sample.handle = v.requestVideoFrameCallback(observe);
      return sample;
    }, loop);
    // Sample the reports every 5 s so tier changes and a player that stops early stay visible.
    const timeline = [];
    let last = '';
    const recent = new Map(Object.entries(baseline));
    for (let t = 0; t < seconds; t += 5) {
      await page.waitForTimeout(Math.min(5, seconds - t) * 1000);
      await validatePlayer();
      const snapshot = await worker.evaluate(async () => chrome.storage.session.get(null));
      const snap = Object.values(snapshot);
      for (const [key, report] of Object.entries(snapshot)) {
        const prior = recent.get(key);
        for (const v of report?.videos ?? []) {
          const a = prior?.videos?.find(x => x.id === v.id)?.telemetry;
          const b = v.telemetry;
          if (!b?.refreshTicks || !a?.refreshTicks) continue;
          const ms = b.refreshElapsedMs - a.refreshElapsedMs;
          const n = b.refreshSubmits - a.refreshSubmits;
          const ticks = b.refreshTicks - a.refreshTicks;
          console.log('interval', Math.min(t + 5, seconds), b.aneExecution, b.outputWidth, b.outputHeight,
            ms > 0 ? (1000*n/ms).toFixed(2) : 'stalled', 'fps', n, '/', ticks, 'refresh callbacks', ms, 'ms');
        }
        recent.set(key, report);
      }
      const line = snap.filter((r) => r && Array.isArray(r.videos)).flatMap((r) => r.videos)
        .map((v) => `${v.state}${v.reason ? `(${v.reason})` : ''}${v.telemetry ? ` ${v.telemetry.activeModel}` : ''}`).join(' | ');
      if (line !== last) timeline.push(`${Math.min(t + 5, seconds)} s: ${line}`);
      last = line;
    }
    const observed = await callbacks.evaluate(sample => {
      const v = sample.video;
      v.cancelVideoFrameCallback(sample.handle);
      v.removeEventListener('timeupdate', sample.checkTime);
      sample.checkTime();
      if (v !== document.querySelector('video') || v.currentSrc !== sample.src ||
          sample.invalid || (!sample.laps && v.currentTime < sample.mediaStart) || !v.videoWidth) return null;
      const q = v.getVideoPlaybackQuality();
      const elapsed = (performance.now() - sample.started) / 1000;
      if (q.totalVideoFrames < sample.quality.totalVideoFrames ||
          q.droppedVideoFrames < sample.quality.droppedVideoFrames) return null;
      return { fps: sample.count / elapsed, gaps: sample.gaps,
        total: q.totalVideoFrames - sample.quality.totalVideoFrames,
        dropped: q.droppedVideoFrames - sample.quality.droppedVideoFrames,
        laps: sample.laps,
        mediaRate: (v.currentTime - sample.mediaStart + (sample.laps ? sample.laps * sample.duration : 0)) / elapsed };

    });
    await callbacks.dispose();
    if (!observed) {
      console.warn(`${entry}: invalid measurement (video changed or playback counters reset)`);
      process.exitCode = 1;
      await page.close();
      continue;
    }
    if (loop) console.log('Complete-to-start transitions', observed.laps);
    console.log(`rVFC ${observed.fps.toFixed(1)} fps, callback gaps ${observed.gaps}, player drops ${observed.dropped}/${observed.total}, effective rate ${observed.mediaRate.toFixed(2)}x`);
    if (rate && Math.abs(observed.mediaRate - rate) > 0.02) {
      console.warn('Invalid playback rate during sample');
      process.exitCode = 1;
    }
    if (process.env.SITE_CHECK_SCREENSHOT) await page.screenshot({ path: process.env.SITE_CHECK_SCREENSHOT });
    const dpr = await page.evaluate(() => window.devicePixelRatio);
    const media = await frame.evaluate(() => [...document.querySelectorAll('video')].map((v) => `${v.videoWidth}x${v.videoHeight} ${v.playbackRate}x readyState ${v.readyState} ${v.paused ? 'paused' : 'playing'}`));
    const reports = await worker.evaluate(async () => Object.values(await chrome.storage.session.get(null)));
    console.log(`\n${entry} (devicePixelRatio ${dpr}; video ${media.join(', ')})`);
    for (const frame of reports.filter((r) => r && Array.isArray(r.videos))) {
      for (const v of frame.videos) {
        const t = v.telemetry;
        const line = [
          `  ${frame.host} ${v.id}: ${v.state}${v.reason ? ` (${v.reason})` : ''}`,
          `source ${v.sourceWidth}x${v.sourceHeight}`,
          `target ${v.targetWidth}x${v.targetHeight}`,
        ];
        if (t) {
          const prior = Object.values(baseline).find(r => r.host === frame.host && r.url === frame.url && r.frameId === frame.frameId);
          const prev = prior?.videos?.find(x => x.id === v.id)?.telemetry;
          const elapsed = (frame.updatedAt - prior?.updatedAt) / 1000;
          if (prev && elapsed > 0 && t.presentedFrames >= prev.presentedFrames) {
            if (!t.refreshTicks) line.push(`window ${((t.presentedFrames - prev.presentedFrames) / elapsed).toFixed(1)} fps`);
            line.push(
              ...['callbackDrops', 'ringDrops', 'aneDrops'].map(k => `${k} +${t[k] - prev[k]}`));
          }
          if (t.refreshElapsedMs > prev?.refreshElapsedMs) {
            const n = t.refreshSubmits - prev.refreshSubmits;
            line.push(`refresh submissions ${n}/${t.refreshTicks - prev.refreshTicks} (${(1000*n/(t.refreshElapsedMs-prev.refreshElapsedMs)).toFixed(2)} fps)`);
          }
          if (t.aneExecution) line.push(t.aneExecution);
          if (t.aneFallback) line.push(`ANE unavailable (${t.aneFallback})`);
          if (t.webnnMs) line.push(`map ${t.mapMs} ms, WebNN ${t.webnnMs} ms, depth ${t.aneDepth ?? "-"}`);
          line.push(`${t.activeModel} ${t.inputWidth}x${t.inputHeight} -> ${t.outputWidth}x${t.outputHeight}`,
            `${t.fps.toFixed(1)} fps`, `GPU ${t.gpuTimeMeanMs.toFixed(1)} ms mean (${t.timingSource})`,
            `real p95 ${t.realP95Ms ?? '-'} ms`, `refresh ${t.displayHz ?? '-'} Hz`, `${t.droppedFrames} dropped`, `${t.presentedFrames} presented`);
        }
        if (v.error) line.push(`error ${v.error}`);
        console.log(line.join(', '));
      }
    }
    for (const t of timeline) console.log(`  timeline ${t}`);
    for (const e of events) console.log(`  console: ${e}`);
    await page.close();
  }
} finally {
  await context.close();
  rmSync(profile, { recursive: true, force: true });
}
