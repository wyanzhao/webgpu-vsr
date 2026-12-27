// Drives the built host over raw TCP to check its WebSocket framing, its limits and its tensors.
// `node Host/test_host.mjs --reference OTHER_HOST` also compares the output bytes of two builds.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { connect } from 'node:net';
import { fileURLToPath } from 'node:url';

const root = new URL('../..', import.meta.url);
const model = 'streaming-low';
// 432 columns are 864 bytes, which an IOSurface pads. 320 columns are contiguous.
const sizes = [[320, 192], [432, 240]];
const digest = JSON.parse(readFileSync(new URL(`extension/public/weights/${model}_manifest.json`, root))).bundle_sha256;

async function launch(path, width, height, chunk) {
  const child = spawn(path, [], { stdio: ['pipe', 'pipe', 'inherit'] });
  const body = Buffer.from(JSON.stringify({ model, width, height, digest, chunk }));
  const size = Buffer.alloc(4);
  size.writeUInt32LE(body.length);
  child.stdin.write(Buffer.concat([size, body]));
  const reply = await new Promise((resolve, reject) => {
    child.stdout.once('data', d => resolve(JSON.parse(d.subarray(4))));
    child.once('exit', () => reject(Error('host exited')));
  });
  assert.ok(reply.port, reply.error);
  return { ...reply, stop: () => child.stdin.end(), exited: new Promise(r => child.once('exit', r)) };
}

function frame(payload, { opcode = 2, fin = true, masked = true } = {}) {
  const n = payload.length;
  const head = Buffer.alloc(n < 126 ? 2 : n < 65536 ? 4 : 10);
  head[0] = (fin ? 128 : 0) | opcode;
  head[1] = (masked ? 128 : 0) | (n < 126 ? n : n < 65536 ? 126 : 127);
  if (head.length === 4) head.writeUInt16BE(n, 2);
  if (head.length === 10) head.writeBigUInt64BE(BigInt(n), 2);
  if (!masked) return Buffer.concat([head, payload]);
  const mask = randomBytes(4);
  const body = Buffer.from(payload);
  for (let i = 0; i < n; i++) body[i] ^= mask[i & 3];
  return Buffer.concat([head, mask, body]);
}

/** A socket whose reads wait for an exact byte count and reject once the host closes it. */
class Client {
  data = [];
  size = 0;
  closed = false;
  constructor(port) {
    this.socket = connect(port, '127.0.0.1');
    this.socket.on('data', d => { this.data.push(d); this.size += d.length; this.wake?.(); });
    this.socket.on('error', () => {});
    this.socket.on('close', () => { this.closed = true; this.wake?.(); });
  }
  async read(n) {
    while (this.size < n) {
      if (this.closed) throw Error('closed');
      await new Promise(r => { this.wake = r; });
    }
    const all = Buffer.concat(this.data);
    this.data = [all.subarray(n)];
    this.size -= n;
    return all.subarray(0, n);
  }
  async message() {
    const head = await this.read(2);
    let n = head[1];
    if (n === 126) n = (await this.read(2)).readUInt16BE();
    else if (n === 127) n = Number((await this.read(8)).readBigUInt64BE());
    return { opcode: head[0] & 15, payload: await this.read(n) };
  }
  async open(token) {
    const key = randomBytes(16).toString('base64');
    this.socket.write(`GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`);
    let text = '';
    while (!text.endsWith('\r\n\r\n')) text += (await this.read(1)).toString();
    const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    assert.match(text, /^HTTP\/1\.1 101 /);
    assert.ok(text.includes(`Sec-WebSocket-Accept: ${accept}\r\n`));
    this.socket.write(frame(Buffer.from(token), { opcode: 1 }));
    return this;
  }
  async ready(token) {
    await this.open(token);
    assert.deepEqual([...(await this.message()).payload], [1]);
    return this;
  }
  async run(input) {
    this.socket.write(frame(input));
    return (await this.message()).payload;
  }
}
const refused = client => assert.rejects(client.message(), /closed/);

async function check(path, width, height, reference) {
  const host = await launch(path, width, height);
  const inputs = [1, 2, 3].map(seed => {
    const x = new Uint16Array(width * height * 12);
    for (let i = 0; i < x.length; i++) x[i] = 0x3000 + ((i * 2654435761 * seed) >>> 21);
    return Buffer.from(x.buffer);
  });
  const clients = await Promise.all(inputs.map(() => new Client(host.port).ready(host.token)));
  const [client] = clients;

  const expected = [];
  for (const x of inputs) expected.push(await client.run(x));
  for (const y of expected) assert.equal(y.length, width * height * 32);
  assert.ok(!expected[0].equals(expected[1]) && !expected[1].equals(expected[2]));

  // Concurrent connections never see each other's tensors.
  for (let round = 0; round < 4; round++) {
    const got = await Promise.all(clients.map((c, i) => c.run(inputs[(i + round) % 3])));
    got.forEach((y, i) => assert.ok(y.equals(expected[(i + round) % 3]), 'concurrent output differs'));
  }

  // Fragments of awkward sizes, with a ping between them.
  const cuts = [0, 1, 70, 65_607, 65_607, 400_001, inputs[1].length];
  for (let i = 1; i < cuts.length; i++) {
    client.socket.write(frame(inputs[1].subarray(cuts[i - 1], cuts[i]), { opcode: i === 1 ? 2 : 0, fin: i === cuts.length - 1 }));
    if (i === 3) client.socket.write(frame(Buffer.from('hi'), { opcode: 9 }));
  }
  const pong = await client.message();
  assert.deepEqual([pong.opcode, pong.payload.toString()], [10, 'hi']);
  assert.ok((await client.message()).payload.equals(expected[1]), 'fragmented output differs');

  await refused(await new Client(host.port).open('x'.repeat(host.token.length)));
  await refused(await new Client(host.port).open('short'));
  for (const bad of [
    frame(inputs[0], { masked: false }),
    frame(inputs[0].subarray(2)),
    frame(Buffer.concat([inputs[0], Buffer.alloc(2)])),
    frame(inputs[0], { opcode: 0 }),
  ]) {
    const c = await new Client(host.port).ready(host.token);
    c.socket.write(bad);
    await refused(c);
  }

  // Trickled bytes do not extend the time allowed before authentication.
  const slow = new Client(host.port);
  const start = performance.now();
  const drip = setInterval(() => slow.socket.write('G'), 500);
  await assert.rejects(slow.read(1), /closed/);
  clearInterval(drip);
  assert.ok(performance.now() - start < 5500);

  assert.ok((await client.run(inputs[0])).equals(expected[0]), 'host unusable after rejected clients');

  // A requested message size divides the output, also inside a padded row.
  const limit = 65_538;
  const divided = await launch(path, width, height, limit);
  const parts = await new Client(divided.port).ready(divided.token);
  for (const i of [0, 1]) {
    parts.socket.write(frame(inputs[i]));
    const got = [];
    for (let left = expected[i].length; left > 0; left -= got.at(-1).length) {
      got.push((await parts.message()).payload);
      assert.equal(got.at(-1).length, Math.min(left, limit));
    }
    assert.ok(Buffer.concat(got).equals(expected[i]), 'divided output differs');
  }
  divided.stop();
  await divided.exited;

  if (reference) {
    const other = await launch(reference, width, height);
    const c = await new Client(other.port).ready(other.token);
    for (const [i, x] of inputs.entries()) assert.ok((await c.run(x)).equals(expected[i]), 'output differs from the reference host');
    c.socket.destroy();
    other.stop();
    await other.exited;
  }
  host.stop();
  await host.exited;
  console.log(`${width}x${height} ok${reference ? ', matches the reference' : ''}`);
}

const at = process.argv.indexOf('--reference');
const reference = at > 0 ? process.argv[at + 1] : undefined;
const path = process.env.VSR_HOST ?? fileURLToPath(new URL('native-benchmark/build/host/metal-vsr-host', root));
await Promise.all(sizes.map(([w, h]) => check(path, w, h, reference)));
process.exit(0);
