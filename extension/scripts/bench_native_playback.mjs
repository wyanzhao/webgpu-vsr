// Real playback through the native Core ML host in the installed Chrome, after npm run build.
// Playwright cannot measure this path: it subscribes to network events, so Chrome also sends every
// tensor to it as base64. This script speaks CDP itself and never enables the network domain.
//   VSR_HOST     other host binary, with its models next to it
//   VSR_CASES    comma-separated WIDTHxHEIGHT@FPSxRATE list (default 1920x1080@30x2)
//   VSR_QUALITY  1 for Low, 2 for Medium (default)
//   VSR_PRECISION  int8 (default) or fp16 networks
//   VSR_SECONDS  measured time per case (default 10)
//   VSR_VFG=1    with 2x frame generation
//   VSR_HDR=1    with Auto HDR, in a forced HDR color profile
//   VSR_GPU=1    WebGPU instead of the host, for comparison
//   VSR_POWER    playback-power binary (native-benchmark/tools/playback_power.m), adds cpuW and gpuW
// The clips fill a 3840x2160 viewport, so the output is limited to twice the source size.
import { execFile, execFileSync, spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { promisify } from 'node:util';
import { registerTestHost } from './host_profile.mjs';

process.env.VSR_NATIVE = '1';
const flag = name => process.env[name] === '1';
const quality = Number(process.env.VSR_QUALITY || 2);
const cases = (process.env.VSR_CASES || '1920x1080@30x2').split(',').map(name => {
  const [, width, height, fps, rate] = /^(\d+)x(\d+)@(\d+)x([\d.]+)$/.exec(name).map(Number);
  return { name, width, height, fps, rate, clip: `/${width}x${height}-${fps}.webm` };
});
const seconds = Number(process.env.VSR_SECONDS || 10);
/** Mean power of the process tree and the GPU during the measured time. */
const readPower = async (root) => {
  const all = execFileSync('ps', ['-Ao', 'pid=,ppid=']).toString().trim().split('\n').map(l => l.trim().split(/\s+/).map(Number));
  const tree = [root];
  for (const parent of tree) for (const [pid, ppid] of all) if (ppid === parent) tree.push(pid);
  const { stdout } = await promisify(execFile)(process.env.VSR_POWER, [seconds, ...tree].map(String));
  return JSON.parse(stdout);
};
const dir = mkdtempSync(join(tmpdir(), 'vsr-native-'));
let chrome, server;
try {
  const clips = new Map();
  for (const c of cases) {
    if (clips.has(c.clip)) continue;
    const file = join(dir, c.clip.slice(1));
    execFileSync('ffmpeg', ['-loglevel', 'error', '-f', 'lavfi', '-i', `testsrc2=size=${c.width}x${c.height}:rate=${c.fps}:duration=12`,
      '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-row-mt', '1', '-threads', '8', '-b:v', '2200k', file]);
    clips.set(c.clip, readFileSync(file));
  }
  server = createServer((req, res) => {
    const bytes = clips.get(req.url);
    if (!bytes) {
      const { clip, rate } = cases[Number(req.url.slice(1))] ?? {};
      res.writeHead(200, { 'Content-Type': 'text/html' }).end('<!doctype html><body style="margin:0">' +
        '<div style="position:relative;width:3840px;height:2160px"><video style="display:block;width:100%;height:100%;object-fit:contain" ' +
        `muted autoplay loop src="${clip}"></video></div><script>const v=document.querySelector("video");v.defaultPlaybackRate=v.playbackRate=${rate}</script>`);
      return;
    }
    const [, from, to] = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? '') ?? [];
    const start = Number(from ?? 0), end = to ? Number(to) : bytes.length - 1;
    res.writeHead(from === undefined ? 200 : 206, { 'Content-Type': 'video/webm', 'Accept-Ranges': 'bytes',
      'Content-Length': end - start + 1, ...(from === undefined ? {} : { 'Content-Range': `bytes ${start}-${end}/${bytes.length}` }) });
    res.end(bytes.subarray(start, end + 1));
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const origin = `http://127.0.0.1:${server.address().port}/`;

  chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless', '--no-first-run',
    '--user-data-dir=' + dir, '--remote-debugging-pipe', '--enable-unsafe-extension-debugging', '--mute-audio',
    '--autoplay-policy=no-user-gesture-required', '--window-size=3840,2160', '--force-device-scale-factor=1',
    // The headless display is SDR, which suspends Auto HDR.
    ...(flag('VSR_HDR') ? ['--force-color-profile=scrgb-linear'] : []), 'about:blank'],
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
    await chrome.storage.local.set({ settings: { ...settings, qualityLevel: ${quality}, qualityLock: true, fastFp16: false,
      vfgEnabled: ${flag('VSR_VFG')}, trueHdrEnabled: ${flag('VSR_HDR')}, vsrOnAne: ${!flag('VSR_GPU')}, anePrecision: '${process.env.VSR_PRECISION || 'int8'}', autoAne: false } }); })()`);
  for (const [index, { name, fps, rate }] of cases.entries()) {
    const url = origin + index;
    const { targetId } = await send('Target.createTarget', { url });
    const opened = performance.now();
    const read = () => evaluate(`(async () => { const tab = (await chrome.tabs.query({})).find(t => t.url === '${url}');
      const key = 'tab:' + tab?.id + ':frame:0'; const frame = (await chrome.storage.session.get(key))[key];
      const v = frame?.videos?.[0]; return v ? { at: frame.updatedAt, error: v.error, state: v.state, reason: v.reasonText, ...v.telemetry } : null; })()`);

    // Skip model loading and the start of the clip.
    let first, startMs;
    for (let i = 0; i < 120; i++) {
      await sleep(100);
      first = await read();
      if (first?.presentedFrames > 0) startMs ??= performance.now() - opened;
      if (first?.presentedFrames >= fps * rate || first?.error) break;
    }
    if (!(first?.presentedFrames > 0) || first.error || (!flag('VSR_GPU') && first.aneExecution !== 'native') || first.playbackRate !== rate) {
      console.log(JSON.stringify({ case: name, failed: first?.error ?? first?.reason ?? first?.aneExecution ?? 'no report' }));
      await send('Target.closeTarget', { targetId });
      continue;
    }
    const power = process.env.VSR_POWER ? readPower(chrome.pid) : {};
    const reports = [first];
    const stop = performance.now() + seconds * 1000;
    while (performance.now() < stop) {
      await sleep(100);
      const t = await read();
      if (t.presentedFrames !== reports.at(-1).presentedFrames) reports.push(t);
    }
    const last = reports.at(-1);
    const watts = await power;
    const mean = key => reports.reduce((sum, t) => sum + (t[key] ?? NaN), 0) / reports.length;
    console.log(JSON.stringify({ case: name, model: last.activeModel.replace('rtx-vsr-', ''), out: `${last.outputWidth}x${last.outputHeight}`, startMs,
      wanted: fps * rate * (last.activeStages?.vfg === 'active' ? 2 : 1), vfg: last.activeStages?.vfg, aneFlow: last.aneFlow, ...watts, fps: (last.presentedFrames - first.presentedFrames) / (last.at - first.at) * 1000,
      aneDrops: last.aneDrops - first.aneDrops, ringDrops: last.ringDrops - first.ringDrops, callbackDrops: last.callbackDrops - first.callbackDrops,
      hostRoundTripMs: mean('webnnMs'), mapMs: mean('mapMs'), aneP95Ms: mean('aneP95Ms'), realP95Ms: mean('realP95Ms'), queueP95Ms: mean('queueP95Ms') },
    (_, v) => typeof v === 'number' ? +v.toFixed(2) : v));
    await send('Target.closeTarget', { targetId });
    await sleep(300);
  }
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
