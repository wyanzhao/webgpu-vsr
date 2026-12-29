// Socket round trips of a 1080p frame through the native host, from a page without the extension or
// the GPU. VSR_HOST selects another host binary with its models next to it, VSR_PRECISION=fp16 the
// FP16 form of the VSR network.
import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const digest = (file) => JSON.parse(readFileSync(`public/weights/${file}.json`)).bundle_sha256;
const parts = [
  { model: `streaming-medium${process.env.VSR_PRECISION === 'fp16' ? '-fp16' : ''}`, width: 1920, height: 1088, digest: digest('streaming-medium_manifest') },
  { model: 'flow', width: 960, height: 544, digest: digest('vfg-small') },
  { model: 'deband', width: 960, height: 544, digest: digest('truehdr-deband') },
];
// Bytes in and out of each part, see tools/export_host.py.
const bytes = parts.map(({ width: w, height: h }, i) => [
  [w * h * 1.5, w * h * 6],
  [w * h * 6.375, w * h * 1.5],
  [w * h * 3, w * h * 2],
][i]);
const host = spawn(process.env.VSR_HOST || '../native-benchmark/build/host/metal-vsr-host', [], { stdio: ['pipe', 'pipe', 'inherit'] });
const payload = Buffer.from(JSON.stringify({ version: 2, parts, chunk: 512 << 10 }));
const header = Buffer.alloc(4);
header.writeUInt32LE(payload.length);
host.stdin.write(Buffer.concat([header, payload]));
const setup = await new Promise((resolve, reject) => {
  let data = Buffer.alloc(0);
  host.stdout.on('data', (chunk) => {
    data = Buffer.concat([data, chunk]);
    if (data.length >= 4 && data.length >= 4 + data.readUInt32LE()) resolve(JSON.parse(data.subarray(4).toString()));
  });
  host.once('exit', () => reject(Error('Host failed')));
});
if (setup.error || setup.parts.some((part) => !part)) throw Error(setup.error ?? 'Run make host-models first');
console.log('Prediction ms:', Object.fromEntries(parts.map((part, i) => [part.model, setup.parts[i][2]])));
const benchmark = async ({ port, token, bytes }) => {
  const HEADER = 256;
  const SEGMENT = 512 << 10, INPUT_CHUNK = 256 << 10;
  const sockets = await Promise.all([0, 1, 2].map(() => new Promise((resolve, reject) => {
    const ws = new WebSocket('ws://127.0.0.1:' + port + '/');
    ws.binaryType = 'arraybuffer';
    ws.onerror = reject;
    ws.onopen = () => ws.send(token);
    ws.onmessage = () => {
      const messages = [], waiting = [];
      ws.onmessage = ({ data }) => { if (waiting.length) waiting.shift()(data); else messages.push(data); };
      const receive = async () => messages.shift() ?? new Promise((r) => { waiting.push(r); });
      resolve({ ws, receive });
    };
  })));
  const results = [];
  for (const used of [[0], [0, 2], [0, 1, 2]]) {
    const input = new Uint8Array(HEADER + used.reduce((sum, i) => sum + bytes[i][0], 0));
    // Waves with noise. The outputs of a flat picture would be coded in far fewer bytes than those of a real one.
    for (let i = HEADER, seed = 1; i < input.length; i++) {
      seed = Math.imul(seed, 1664525) + 1013904223 | 0;
      input[i] = 40 * Math.sin(i / 25) + (seed >> 28);
    }
    for (const i of used) input[i] = 1;
    // The VSR output arrives as one coded message per segment, the others as they are.
    const segments = Math.ceil(bytes[0][1] / SEGMENT);
    const rest = used.slice(1).reduce((sum, i) => sum + bytes[i][1], 0);
    for (const depth of [1, 2, 3]) {
      const times = [];
      let coded = 0;
      const run = async ({ ws, receive }, n) => {
        for (let i = 0; i < n; i++) {
          const t = performance.now();
          for (let at = 0; at < input.length; at += INPUT_CHUNK) ws.send(input.subarray(at, at + INPUT_CHUNK));
          for (let k = 0; k < segments; k++) {
            const { byteLength } = await receive();
            coded += byteLength;
          }
          for (let left = rest; left > 0;) left -= (await receive()).byteLength;
          times.push(performance.now() - t);
        }
      };
      const batch = (n) => Promise.all(sockets.slice(0, depth).map((socket) => run(socket, n / depth)));
      await batch(6);
      times.length = 0;
      const start = performance.now();
      await batch(60);
      results.push({ networks: used.map((i) => ['vsr', 'flow', 'deband'][i]).join('+'), inFlight: depth,
        msPerFrame: +((performance.now() - start) / 60).toFixed(1), codedMB: +(coded / 66e6).toFixed(1), medianMs: +times.sort((a, b) => a - b)[30].toFixed(1) });
    }
  }
  return results;
};
const profile = mkdtempSync(join(tmpdir(), 'vsr-bench-'));
let done;
const result = new Promise((resolve) => {
  done = resolve;
});
const path = '/' + crypto.randomUUID();
let served = false;
const local = createServer((req, res) => {
  if (req.url !== path || req.headers.host !== '127.0.0.1:' + local.address().port) {
    res.writeHead(404).end();
    return;
  }
  if (req.method === 'POST' && served && req.headers.origin === 'http://' + req.headers.host) {
    let text = '';
    req.on('data', (s) => (text += s));
    req.on('end', () => {
      res.end();
      done(JSON.parse(text));
    });
  } else if (!served && req.method === 'GET') {
    served = true;
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Content-Type', 'text/html');
    res.end(
      `<script>(${benchmark})(${JSON.stringify({ ...setup, bytes })}).then(x=>fetch(location.pathname,{method:'POST',body:JSON.stringify(x)}))</script>`,
    );
  } else res.writeHead(403).end();
});
await new Promise((resolve) => local.listen(0, '127.0.0.1', resolve));
const browser = spawn(
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless', '--no-first-run', '--user-data-dir=' + profile, 'http://127.0.0.1:' + local.address().port + path],
  { stdio: 'ignore' },
);
try {
  console.table(
    await Promise.race([result, new Promise((_, reject) => setTimeout(() => reject(Error('timeout')), 45000).unref())]),
  );
} finally {
  host.stdin.end();
  local.close();
  if (browser.exitCode === null && !browser.signalCode) {
    const closed = new Promise((resolve) => browser.once('exit', resolve));
    browser.kill();
    await closed;
  }
  rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
}
