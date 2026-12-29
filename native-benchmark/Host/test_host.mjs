// Drives the built host over raw TCP to check its WebSocket framing, its limits and its tensors.
// `node Host/test_host.mjs --reference OTHER_HOST` also compares the output bytes of two builds.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { connect } from 'node:net';
import { fileURLToPath } from 'node:url';

const root = new URL('../..', import.meta.url);
const HEADER = 256;
const digest = file => JSON.parse(readFileSync(new URL(`extension/public/weights/${file}.json`, root))).bundle_sha256;
const vsr = (width, height) => ({ model: 'streaming-low', width, height, digest: digest('streaming-low_manifest') });
const flow = { model: 'flow', width: 640, height: 368, digest: digest('vfg-small') };
const deband = { model: 'deband', width: 960, height: 544, digest: digest('truehdr-deband') };

async function launch(path, parts, chunk, version = 2) {
  const child = spawn(path, [], { stdio: ['pipe', 'pipe', 'inherit'] });
  const body = Buffer.from(JSON.stringify({ version, parts, chunk }));
  const size = Buffer.alloc(4);
  size.writeUInt32LE(body.length);
  child.stdin.write(Buffer.concat([size, body]));
  const reply = await new Promise((resolve, reject) => {
    child.stdout.once('data', d => resolve(JSON.parse(d.subarray(4))));
    child.once('exit', () => reject(Error('host exited')));
  });
  if (reply.error) return reply;
  assert.equal(reply.version, 2);
  for (const part of reply.parts) if (part) assert.ok(part.pop() > 0);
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

const SEGMENT = 512 * 1024;
/** Decodes one message of the block code in pack.h. */
function decode(message, bytes) {
  const groups = bytes / 512, words = new DataView(message.buffer, message.byteOffset, message.length);
  const out = Buffer.alloc(bytes);
  for (let g = 0; g < groups; g++) {
    let p = 12 * groups + 4 * words.getUint32(12 * g, true);
    for (let b = 0; b < 16; b++) {
      const w = (words.getUint32(12 * g + 4 + 4 * (b >> 3), true) >>> (4 * (b & 7))) & 15;
      assert.ok(w <= 8);
      for (let i = 0; i < 32; i++) {
        // Value i is byte i % 4 of word i / 4. Fields of 4, 2 and 1 bits interleave 2, 4 and 8 words.
        const word = i >> 2, byte = i & 3;
        let v = 0, at = p, shift = 0;
        if (w === 8) v = message[at + i];
        else {
          if (w & 4) { v = (message[at + 4 * (word >> 1) + byte] >> (4 * (word & 1))) & 15; at += 16; shift = 4; }
          if (w & 2) { v |= ((message[at + 4 * (word >> 2) + byte] >> (2 * (word & 3))) & 3) << shift; at += 8; shift += 2; }
          if (w & 1) v |= ((message[at + byte] >> word) & 1) << shift;
        }
        out[(16 * g + b) * 32 + i] = v - (w ? 1 << (w - 1) : 0);
      }
      p += 4 * w;
    }
    if (g === groups - 1) assert.equal(p, message.length);
  }
  return out;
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
  /** The VSR output, which arrives as coded segments. */
  async residual(bytes) {
    return (await this.coded(bytes))();
  }
  /** Receives the same output and returns its decoder, which is slow. */
  async coded(bytes) {
    const messages = [];
    for (let left = bytes; left > 0; left -= SEGMENT) messages.push((await this.message()).payload);
    return () => Buffer.concat(messages.map((m, i) => decode(m, Math.min(bytes - i * SEGMENT, SEGMENT))));
  }
  async run(input) {
    this.socket.write(frame(input));
    return this.residual((input.length - HEADER) * 4);
  }
}
const refused = client => assert.rejects(client.message(), /closed/);

/** One frame message with `flags` for its parts and deterministic tensors that differ by seed. */
function message(bytes, flags, seed) {
  const x = Buffer.alloc(HEADER + bytes);
  for (let i = HEADER; i < x.length; i++) x[i] = Math.imul(i, 2654435761 * seed) >>> 27;
  flags.forEach((on, i) => { x[i] = on; });
  return x;
}

async function check(path, width, height, reference) {
  const parts = [vsr(width, height)];
  const host = await launch(path, parts);
  assert.deepEqual(host.parts, [[width, height]]);
  const plane = width * height / 4;
  const inputs = [1, 2, 3].map(seed => message(plane * 6, [1], seed));
  const clients = await Promise.all(inputs.map(() => new Client(host.port).ready(host.token)));
  const [client] = clients;

  const expected = [];
  for (const x of inputs) expected.push(await client.run(x));
  for (const y of expected) assert.equal(y.length, plane * 24);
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
  assert.ok((await client.residual(plane * 24)).equals(expected[1]), 'fragmented output differs');
  // Messages of any size.
  for (let i = 1; i < cuts.length; i++) client.socket.write(frame(inputs[1].subarray(cuts[i - 1], cuts[i])));
  assert.ok((await client.residual(plane * 24)).equals(expected[1]), 'divided output differs');

  await refused(await new Client(host.port).open('x'.repeat(host.token.length)));
  await refused(await new Client(host.port).open('short'));
  for (const bad of [
    frame(inputs[0], { masked: false }),
    frame(Buffer.concat([inputs[0], Buffer.alloc(2)])),
    frame(inputs[0], { opcode: 0 }),
    frame(message(plane * 6, [0], 1)),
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

  if (reference) {
    const other = await launch(reference, parts);
    const c = await new Client(other.port).ready(other.token);
    for (const [i, x] of inputs.entries()) {
      const y = await c.run(x);
      assert.ok(y.equals(expected[i]), 'output differs from the reference host');
    }
    c.socket.destroy();
    other.stop();
    await other.exited;
  }
  host.stop();
  await host.exited;
  console.log(`${width}x${height} ok${reference ? ', matches the reference' : ''}`);
}

/** Networks of one frame run in order, and only those the frame asks for. */
async function checkParts(path) {
  const limit = 65_538;
  const host = await launch(path, [vsr(600, 330), flow, deband], limit);
  // The source is padded up to the smallest network that contains it.
  assert.deepEqual(host.parts.slice(1), [[640, 368], [960, 544]]);
  const [w, h] = host.parts[0];
  assert.ok(w >= 600 && h >= 330 && w * h <= 640 * 384);
  const sizes = [w * h / 4 * 24, 160 * 92 * 12 * 2, 960 * 544 * 2];
  // A frame holds the inputs of the networks it uses.
  const bytes = [w * h / 4 * 6, 640 * 368 * 6 + 160 * 92 * 6, 480 * 272 * 12];
  const whole = message(bytes[0] + bytes[1] + bytes[2], [1, 1, 1], 1);
  const input = flags => {
    const parts = [Buffer.from([...flags, ...Array(HEADER - 3).fill(0)])];
    let at = HEADER;
    bytes.forEach((n, i) => { if (flags[i]) parts.push(whole.subarray(at, at + n)); at += n; });
    return frame(Buffer.concat(parts));
  };
  /** The other outputs arrive in messages of the requested size, also inside a padded row. */
  const plain = async (c, size) => {
    const parts = [];
    for (let left = size; left > 0; left -= parts.at(-1).length) {
      parts.push((await c.message()).payload);
      assert.equal(parts.at(-1).length, Math.min(left, limit));
    }
    return Buffer.concat(parts);
  };
  const client = await new Client(host.port).ready(host.token);
  const run = async flags => {
    client.socket.write(input(flags));
    const out = [];
    for (const [i, on] of flags.entries()) if (on) out[i] = i ? await plain(client, sizes[i]) : await client.residual(sizes[0]);
    return out;
  };
  const all = await run([1, 1, 1]);
  assert.ok((await run([1, 0, 0]))[0].equals(all[0]));
  assert.ok((await run([1, 0, 1]))[2].equals(all[2]));
  assert.ok((await run([1, 1, 0]))[1].equals(all[1]));

  // Two frames do not take turns between their networks: one has all its outputs before the other
  // has its second.
  const pair = [client, await new Client(host.port).ready(host.token)];
  for (let round = 0; round < 8; round++) {
    const order = [], outputs = [];
    for (const c of pair) c.socket.write(input([1, 1, 1]));
    await Promise.all(pair.map(async (c, i) => {
      for (const [k, y] of all.entries()) {
        const got = k ? await plain(c, sizes[k]) : await c.coded(sizes[0]);
        order.push(i);
        outputs.push([got, y]);
      }
    }));
    for (const [got, y] of outputs) assert.ok((typeof got === 'function' ? got() : got).equals(y), 'concurrent output differs');
    const last = order.at(-1);
    assert.ok(order.lastIndexOf(1 - last) < order.indexOf(last, order.indexOf(last) + 1), `frames took turns: ${order}`);
  }

  // A client that stops in the middle of a frame does not hold up the others.
  const [stalled, other] = pair;
  const part = Buffer.concat([Buffer.from([1, 1, 0, ...Array(HEADER - 3).fill(0)]), whole.subarray(HEADER, HEADER + bytes[0] + 1000)]);
  stalled.socket.write(frame(part));
  await stalled.residual(sizes[0]);
  other.socket.write(input([1, 0, 0]));
  const late = setTimeout(() => { throw Error('a stalled client blocks the host'); }, 4000);
  assert.ok((await other.residual(sizes[0])).equals(all[0]));
  clearTimeout(late);
  await refused(stalled);

  // Clients that reset their connection while the host answers do not end it.
  for (let round = 0; round < 60; round++) {
    await Promise.all([0, 1, 2, 3].map(() => new Promise(done => {
      const socket = connect(host.port, '127.0.0.1', () => {
        socket.write(`GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${randomBytes(16).toString('base64')}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
          () => socket.resetAndDestroy());
      });
      socket.on('error', () => {});
      socket.on('close', done);
    })));
  }
  other.socket.write(input([1, 0, 0]));
  assert.ok((await other.residual(sizes[0])).equals(all[0]), 'host unusable after reset connections');
  host.stop();
  assert.equal(await host.exited, 0);

  // The FP16 form of a network has the same tensors. Its picture is close, but not equal.
  const fp16 = await launch(path, [{ ...vsr(600, 330), model: 'streaming-low-fp16' }]);
  assert.deepEqual(fp16.parts[0], [w, h]);
  const exact = await new Client(fp16.port).ready(fp16.token);
  exact.socket.write(input([1, 0, 0]));
  const original = await exact.residual(sizes[0]);
  const difference = original.reduce((sum, v, i) => sum + Math.abs((v << 24 >> 24) - (all[0][i] << 24 >> 24)), 0) / original.length;
  assert.ok(difference > 0 && difference < 4, `INT8 and FP16 differ by ${difference} on average`);
  fp16.stop();
  await fp16.exited;

  // Only the first network is required.
  const partial = await launch(path, [vsr(640, 360), { ...flow, width: 16 }]);
  assert.equal(partial.parts[1], null);
  partial.stop();
  await partial.exited;
  assert.equal((await launch(path, [vsr(4096, 4096)])).error, 'model not installed');
  assert.equal((await launch(path, [{ ...vsr(640, 360), model: '../x' }])).error, 'bad configuration');
  for (const version of [1, null]) assert.match((await launch(path, [vsr(640, 360)], undefined, version)).error, /differ/);
  console.log('several networks ok');
}

const at = process.argv.indexOf('--reference');
const reference = at > 0 ? process.argv[at + 1] : undefined;
const path = process.env.VSR_HOST ?? fileURLToPath(new URL('native-benchmark/build/host/metal-vsr-host', root));
// 432 columns are padded by an IOSurface, 320 are contiguous.
await Promise.all([check(path, 640, 384, reference), check(path, 864, 480, reference)]);
await checkParts(path);
process.exit(0);
