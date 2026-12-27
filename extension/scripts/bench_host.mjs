import { spawn } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const model = 'streaming-medium';
const width = 960,
  height = 544;
const digest = JSON.parse(readFileSync('public/weights/' + model + '_manifest.json')).bundle_sha256;
const host = spawn(process.env.VSR_HOST || '../native-benchmark/build/host/metal-vsr-host', [], { stdio: ['pipe', 'pipe', 'inherit'] });
const payload = Buffer.from(JSON.stringify({ model, width, height, digest }));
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
const benchmark = async ({ port, token, width, height }) => {
  const input = new Uint16Array(width * height * 12).fill(0x3400);
  const sockets = await Promise.all(
    [0, 1, 2, 3, 4, 5].map(
      () =>
        new Promise((resolve, reject) => {
          const ws = new WebSocket('ws://127.0.0.1:' + port + '/');
          ws.binaryType = 'arraybuffer';
          ws.onerror = reject;
          ws.onopen = () => ws.send(token);
          ws.onmessage = () => resolve(ws);
        }),
    ),
  );
  const results = [];
  for (const depth of [1, 2, 3, 4, 5, 6]) {
    const times = [];
    const run = async (ws, n) => {
      for (let i = 0; i < n; i++) {
        const t = performance.now();
        const bytes = await new Promise((resolve, reject) => {
          ws.onclose = () => reject(Error('Disconnected'));
          ws.onmessage = (e) => resolve(e.data);
          ws.send(input);
        });
        if (bytes.byteLength !== width * height * 64) throw Error('Wrong result length');
        times.push(performance.now() - t);
      }
    };
    const batch = (n) => Promise.all(sockets.slice(0, depth).map((ws) => run(ws, n / depth)));
    await batch(6);
    times.length = 0;
    const start = performance.now();
    await batch(60);
    results.push({ depth, ms: (performance.now() - start) / 60, median: times.sort((a, b) => a - b)[30] });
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
      `<script>(${benchmark})(${JSON.stringify({ ...setup, width, height })}).then(x=>fetch(location.pathname,{method:'POST',body:JSON.stringify(x)}))</script>`,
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
