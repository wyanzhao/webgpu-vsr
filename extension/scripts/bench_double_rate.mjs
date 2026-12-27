/**
 * Run after npm run build. Generates a temporary 1080p30 VP9 signal with ffmpeg.
 * Each backend gets its own tab and fresh session. No outside network or user profile.
 */
import { chromium } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { registerTestHost } from './host_profile.mjs';

const dir = mkdtempSync(join(tmpdir(), 'vsr-double-'));
const dist = resolve(process.env.VSR_DIST || 'dist');
const origin = 'http://localhost:4173';
const branded = process.env.PW_CHANNEL === 'chrome';
let context;
try {
  const clip = join(dir, 'signal.webm');
  execFileSync('ffmpeg', ['-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=30:duration=20',
    '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-threads', '4', '-b:v', '2200k', clip]);
  const bytes = readFileSync(clip);
  context = await chromium.launchPersistentContext(dir, {
    chromiumSandbox: true,
    channel: branded ? 'chrome' : 'chromium', headless: true,
    ...(branded ? { ignoreDefaultArgs: ['--disable-extensions'] } : {}),
    viewport: { width: 3840, height: 2160 },
    args: [...(branded ? ['--enable-unsafe-extension-debugging'] : ['--disable-extensions-except=' + dist, '--load-extension=' + dist]),
      '--enable-unsafe-webgpu',
      '--enable-features=WebGPU,WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU', '--ignore-gpu-blocklist'],
  });
  if (branded) {
    const cdp = await context.browser().newBrowserCDPSession();
    const {id} = await cdp.send('Extensions.loadUnpacked', { path: dist }); registerTestHost(dir,id);
  }
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.protocol === 'chrome-extension:') return route.continue();
    if (url.origin !== origin) return route.abort();
    if (url.pathname === '/signal.webm') return route.fulfill({ contentType: 'video/webm', body: bytes });
    return route.fulfill({ contentType: 'text/html', body:
      '<!doctype html><body style="margin:0"><div style="position:relative;width:3840px;height:2160px">' +
      '<video style="display:block;width:100%;height:100%" muted autoplay loop src="/signal.webm"></video></div>' });
  });
  const worker = context.serviceWorkers()[0] ?? await context.waitForEvent('serviceworker');
  for (const backend of (process.env.VSR_CASES || 'gpu,ane').split(',')) {
    if (!['ane', 'gpu'].includes(backend)) throw new Error('Use gpu or ane');
    const ane = backend === 'ane';
    await worker.evaluate(async enabled => {
      const { settings } = await chrome.storage.local.get('settings');
      await chrome.storage.local.set({ settings: { ...settings, qualityLevel: 2, qualityLock: true,
        fastFp16: false, vfgEnabled: false, trueHdrEnabled: false, vsrOnAne: enabled, autoAne: false } });
    }, ane);
    const page = await context.newPage();
    const url = origin + '/' + backend;
    await page.goto(url);
    await page.locator('video').evaluate(v => { v.playbackRate = 2; });
    const id = await worker.evaluate(async u => (await chrome.tabs.query({})).find(t => t.url === u)?.id, url);
    const read = () => worker.evaluate(async tab => {
      const key = 'tab:' + tab + ':frame:0';
      const frame = (await chrome.storage.session.get(key))[key];
      const v = frame?.videos?.[0];
      return v && { ...v, telemetry: v.telemetry && { ...v.telemetry, at: frame.updatedAt } };
    }, id);
    let start;
    for (let i = 0; i < 200; i++) {
      await sleep(100);
      start = (await read())?.telemetry;
      if (start?.presentedFrames >= 90 || (i >= 55 && start?.presentedFrames >= 12)) break;
    }
    if (!(start?.presentedFrames >= 12) || start.vsrBackend !== (ane ? 'ane' : 'webgpu') ||
        start.outputWidth !== 3840 || start.inputWidth !== 1920 || !start.activeModel.includes('medium')) {
      throw new Error(JSON.stringify(await read()));
    }
    // Sample distinct reports. Paired frame counts exclude compilation and clip startup.
    const samples = [];
    const deadline = performance.now() + 12000;
    let last = -1;
    while (performance.now() < deadline) {
      const t = (await read())?.telemetry;
      if (t && t.presentedFrames !== last) {
        samples.push(t);
        last = t.presentedFrames;
      }
      await sleep(50);
    }
    if (samples.length < 4) throw new Error('Too few reports');
    const first = samples[0], end = samples.at(-1);
    const seconds = (end.at - first.at) / 1000;
    if (!(seconds > 0) || samples.some(t => t.activeModel !== first.activeModel ||
      t.inputWidth !== 1920 || t.outputHeight !== 2160 || t.playbackRate !== 2)) throw Error('Unstable input or backend');
    console.log(JSON.stringify({ backend, seconds, fps: (end.presentedFrames - first.presentedFrames) / seconds,
      drops: end.droppedFrames - first.droppedFrames, reports: samples.length, last: end }));
    if (process.env.VSR_POPUP) {
      const popup = await context.newPage();
      await popup.emulateMedia({ colorScheme: 'dark' });
      await popup.setViewportSize({ width: 600, height: 580 });
      await popup.goto('chrome-extension://' + new URL(worker.url()).host + '/popup.html?tabId=' + id);
      await popup.waitForSelector('body[data-ready=true]');
      await popup.screenshot({ path: process.env.VSR_POPUP + '-' + backend + '.png', fullPage: true });
      await popup.close();
    }
    await page.close();
  }
} finally {
  await context?.close();
  rmSync(dir, { recursive: true, force: true });
}
