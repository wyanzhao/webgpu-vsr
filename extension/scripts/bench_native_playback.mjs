// Real playback through the native Core ML host in the installed Chrome, after npm run build.
// Playwright cannot measure this path: it subscribes to network events, so Chrome also sends every
// tensor to it as base64. This script speaks CDP itself and never enables the network domain.
//   VSR_HOST     other host binary, with its models next to it
//   VSR_RATE     playback rate of the 1080p30 clip (default 2)
//   VSR_SECONDS  measured time (default 10)
import { execFileSync, spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { registerTestHost } from './host_profile.mjs';

process.env.VSR_NATIVE = '1';
const rate = Number(process.env.VSR_RATE || 2);
const seconds = Number(process.env.VSR_SECONDS || 10);
const dir = mkdtempSync(join(tmpdir(), 'vsr-native-'));
let chrome, server;
try {
  const clip = join(dir, 'signal.webm');
  execFileSync('ffmpeg', ['-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=30:duration=20',
    '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-threads', '4', '-b:v', '2200k', clip]);
  const bytes = readFileSync(clip);
  server = createServer((req, res) => {
    if (req.url !== '/signal.webm') {
      res.writeHead(200, { 'Content-Type': 'text/html' }).end('<!doctype html><body style="margin:0">' +
        '<div style="position:relative;width:3840px;height:2160px"><video style="display:block;width:100%;height:100%" ' +
        `muted autoplay loop src="/signal.webm"></video></div><script>const v=document.querySelector("video");v.defaultPlaybackRate=v.playbackRate=${rate}</script>`);
      return;
    }
    const [, from, to] = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? '') ?? [];
    const start = Number(from ?? 0), end = to ? Number(to) : bytes.length - 1;
    res.writeHead(from === undefined ? 200 : 206, { 'Content-Type': 'video/webm', 'Accept-Ranges': 'bytes',
      'Content-Length': end - start + 1, ...(from === undefined ? {} : { 'Content-Range': `bytes ${start}-${end}/${bytes.length}` }) });
    res.end(bytes.subarray(start, end + 1));
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/`;

  chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless', '--no-first-run',
    '--user-data-dir=' + dir, '--remote-debugging-pipe', '--enable-unsafe-extension-debugging', '--mute-audio',
    '--autoplay-policy=no-user-gesture-required', '--window-size=3840,2160', '--force-device-scale-factor=1', 'about:blank'],
  { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
  const waiting = new Map();
  let next = 0, text = '';
  chrome.stdio[4].on('data', chunk => {
    const parts = (text + chunk).split('\0');
    text = parts.pop();
    for (const part of parts) {
      const reply = JSON.parse(part);
      const job = waiting.get(reply.id);
      waiting.delete(reply.id);
      if (reply.error) job?.reject(Error(reply.error.message));
      else job?.resolve(reply.result);
    }
  });
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error(method + ' timed out')), 15000);
    waiting.set(++next, { resolve: v => { clearTimeout(timer); resolve(v); }, reject });
    chrome.stdio[3].write(JSON.stringify({ id: next, method, params, sessionId }) + '\0');
  });

  const { id } = await send('Extensions.loadUnpacked', { path: resolve(process.env.VSR_DIST || 'dist') });
  registerTestHost(dir, id);
  let worker;
  for (let i = 0; i < 50 && !worker; i++) {
    await sleep(100);
    worker = (await send('Target.getTargets')).targetInfos.find(t => t.type === 'service_worker' && t.url.includes(id));
  }
  const { sessionId } = await send('Target.attachToTarget', { targetId: worker.targetId, flatten: true });
  const evaluate = async expression => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId);
    if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description);
    return r.result.value;
  };
  await sleep(500);
  await evaluate(`(async () => { const { settings } = await chrome.storage.local.get('settings');
    await chrome.storage.local.set({ settings: { ...settings, qualityLevel: 2, qualityLock: true, fastFp16: false,
      vfgEnabled: false, trueHdrEnabled: false, vsrOnAne: true, autoAne: false } }); })()`);
  await send('Target.createTarget', { url });
  const read = () => evaluate(`(async () => { const tab = (await chrome.tabs.query({})).find(t => t.url === '${url}');
    const key = 'tab:' + tab?.id + ':frame:0'; const frame = (await chrome.storage.session.get(key))[key];
    const v = frame?.videos?.[0]; return v ? { at: frame.updatedAt, error: v.error, state: v.state, ...v.telemetry } : null; })()`);

  let first;
  for (let i = 0; i < 150; i++) {
    await sleep(100);
    first = await read();
    if (first?.presentedFrames >= 90) break;
  }
  if (!(first?.presentedFrames >= 90) || first.aneExecution !== 'native' || first.outputWidth !== 3840 || first.playbackRate !== rate) {
    throw Error('No native playback: ' + JSON.stringify(first));
  }
  const reports = [first];
  const stop = performance.now() + seconds * 1000;
  while (performance.now() < stop) {
    await sleep(100);
    const t = await read();
    if (t.presentedFrames !== reports.at(-1).presentedFrames) reports.push(t);
  }
  const last = reports.at(-1);
  const mean = key => reports.reduce((sum, t) => sum + t[key], 0) / reports.length;
  console.log(JSON.stringify({ rate, model: last.activeModel, fps: (last.presentedFrames - first.presentedFrames) / (last.at - first.at) * 1000,
    aneDrops: last.aneDrops - first.aneDrops, ringDrops: last.ringDrops - first.ringDrops, callbackDrops: last.callbackDrops - first.callbackDrops,
    hostRoundTripMs: mean('webnnMs'), mapMs: mean('mapMs'), aneP95Ms: mean('aneP95Ms'), realP95Ms: mean('realP95Ms') },
  (_, v) => typeof v === 'number' ? +v.toFixed(1) : v));
} finally {
  server?.close();
  server?.closeAllConnections();
  if (chrome && chrome.exitCode === null && !chrome.signalCode) {
    const closed = new Promise(r => chrome.once('exit', r));
    chrome.kill();
    await closed;
  }
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
