// Measure the actual WebNN round trip for prospective ANE cuts. No GPU staging,
// shader work or layout conversion is included in the timed region.
import { chromium } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const api = await build({
  entryPoints: ['src/pipeline/ane_backend.ts'], write: false, bundle: true,
  format: 'iife', globalName: 'ane', platform: 'browser',
});
const browser = await chromium.launchPersistentContext('', { chromiumSandbox: true, channel: 'chromium', headless: true, args: [
  '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=WebGPU,WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU',
] });
try {
  const page = await browser.newPage();
  await page.route('http://localhost:4173/**', route => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (!name) return route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>WebNN</title>' });
    if (!/^(truehdr-deband|vfg-small)\.(bin|json)$/.test(name)) return route.abort();
    return route.fulfill({ body: readFileSync(resolve('public/weights', name)) });
  });
  await page.goto('http://localhost:4173/');
  await page.addScriptTag({ content: api.outputFiles[0].text });
  const device = await page.evaluate(() => ane.probeNeuralEngine(ane.getWebNnApi()));
  if (device !== 'neural-engine') throw new Error('Explicit NPU probe failed: ' + device);
  for (const model of ['truehdr-deband', 'vfg-small']) {
    const stats = await page.evaluate(async name => {
      const data = await (await fetch(name + '.bin')).arrayBuffer();
      const params = Object.values((await (await fetch(name + '.json')).json()).tensors);
      const hdr = name === 'truehdr-deband';
      if (!hdr) params.sort((a, b) => a.c_index - b.c_index);
      const ctx = await navigator.ml.createContext({ deviceType: 'npu', powerPreference: 'high-performance' });
      try {
        const b = new MLGraphBuilder(ctx);
        const desc = shape => ({ shape, dataType: 'float16' });
        const tensor = (t, shape = t.logical_shape) => {
          let values = new Uint16Array(data, t.offset, t.size / 2);
          if (t.physical_layout === 'KRSC') {
            const [k, c, h, w] = shape;
            values = ane.krscToOihw(values, k, h, w, c);
          }
          return b.constant(desc(shape), values);
        };
        const shape = hdr ? [1, 16, 272, 480] : [1, 6, 544, 960];
        let x = b.input('x', desc(shape));
        const outputs = {};
        for (let i = 0; i < (hdr ? 4 : 8); i++) {
          const j = i * (hdr ? 2 : 3);
          const w = params[j];
          const stride = !hdr && (i === 2 || i === 5) ? 2 : 1;
          if (hdr && i >= 2) x = b.resample2d(x, { mode: 'nearest-neighbor', scales: [2, 2], axes: [2, 3] });
          const pad = Math.floor(w.logical_shape[2] / 2);
          x = b.conv2d(x, tensor(w), { bias: tensor(params[j + 1]), padding: Array(4).fill(pad), strides: [stride, stride] });
          if (hdr) {
            x = i === 3 ? b.relu(x) : b.leakyRelu(x, { alpha: 0.1 });
            if (i === 0) x = b.maxPool2d(x, { windowDimensions: [2, 2], strides: [2, 2] });
            if (i === 3) outputs.maskLogits = x;
          } else {
            x = b.prelu(x, tensor(params[j + 2], [1, w.logical_shape[0], 1, 1]));
            if ([1, 4, 7].includes(i)) outputs['level' + i] = x;
          }
        }
        const graph = await b.build(outputs);
        const input = await ctx.createTensor({ ...desc(shape), writable: true });
        const out = {}, views = {};
        const count = dims => dims.reduce((a, d) => a * d, 1);
        for (const [key, op] of Object.entries(outputs)) {
          out[key] = await ctx.createTensor({ ...desc(op.shape), readable: true });
          views[key] = new Uint16Array(count(op.shape));
        }
        const pixels = new Uint16Array(count(shape));
        for (let i = 0; i < pixels.length; i++) pixels[i] = hdr && Math.floor(i / (480 * 272)) % 4 === 3 ? 0 : 0x3400 + i % 1024;
        const samples = [];
        for (let i = 0; i < 40; i++) {
          const start = performance.now();
          ctx.writeTensor(input, pixels);
          ctx.dispatch(graph, { x: input }, out);
          await Promise.all(Object.keys(out).map(key => ctx.readTensor(out[key], views[key])));
          if (i >= 10) samples.push(performance.now() - start);
        }
        if (Object.values(views).some(v => !v.some(x => x !== 0) || v.some(x => (x & 0x7c00) === 0x7c00))) {
          throw new Error('Invalid output tensor');
        }
        samples.sort((a, b) => a - b);
        return { inputBytes: pixels.byteLength, outputBytes: Object.values(views).reduce((sum, v) => sum + v.byteLength, 0),
          medianMs: (samples[14] + samples[15]) / 2, p95Ms: samples[28] };
      } finally {
        ctx.destroy();
      }
    }, model);
    console.log(model, stats);
  }
} finally {
  await browser.close();
}
