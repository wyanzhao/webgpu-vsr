// Local, headless pipeline benchmark. No video, animation clock or display capture.
// Optionally compare against a second, local copy of the extension's src directory.
import { chromium } from '@playwright/test';
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const sources = { current: resolve('src') };
if (process.env.VSR_BASELINE_SRC) sources.baseline = resolve(process.env.VSR_BASELINE_SRC);
const browser = await chromium.launchPersistentContext('', {
  headless: true,
  chromiumSandbox: true,
  ...(process.env.VSR_CHROME ? { executablePath: process.env.VSR_CHROME } : { channel: 'chrome' }),
  args: ['--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU'],
});
try {
  await browser.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== 'http://localhost:4173') return route.abort();
    if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: '<title>Offline VSR</title>' });
    if (!/^\/streaming-medium(_manifest\.json|\.bin)$/.test(url.pathname)) return route.abort();
    return route.fulfill({ body: readFileSync('public/weights' + url.pathname) });
  });
  const page = await browser.newPage();
  await page.goto('http://localhost:4173/');
  for (const [name, dir] of Object.entries(sources)) {
    const bundle = await build({
      stdin: { resolveDir: dir, contents: `
        export { ComposedPipeline } from './pipeline/composed_pipeline';
        export { createGpuContext, configureCanvas } from './pipeline/device';
        export { createWebNnUnet, getWebNnApi } from './pipeline/ane_backend';
        export { loadWeightBundle } from './weights/loader';` },
      loader: { '.wgsl': 'text' }, write: false, bundle: true, format: 'iife', globalName: name,
    });
    await page.addScriptTag({ content: bundle.outputFiles[0].text });
  }
  console.log('Chrome', browser.browser().version());
  const report = await page.evaluate(async ({ compare, paced, limitStorage }) => {
    const gpu = await current.createGpuContext(navigator.gpu);
    const { device, storageFormat } = gpu;
    const faults = [];
    device.addEventListener('uncapturederror', e => faults.push(e.error.message));
    device.pushErrorScope('validation');
    const inputs = [];
    for (let k = 0; k < 3; k++) {
      const texture = device.createTexture({ size: [1920, 1080], format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      const data = new Float16Array(1920 * 1080 * 4);
      for (let y = 0; y < 1080; y++) for (let x = 0; x < 1920; x++) {
        const pos = (1920 * y + x) * 4;
        for (let c = 0; c < 3; c++) data[pos + c] = k === 0 ? ((x + y + c * 173) % 1024) / 1024 :
          k === 1 ? ((x >> 3) ^ (y >> 3) ^ c) & 1 : ((x * 73 + y * 37 + c * 13 + x * y) % 251) / 250;
        data[pos + 3] = 1;
      }
      device.queue.writeTexture({ texture }, data, { bytesPerRow: 15360 }, [1920, 1080]);
      inputs.push(texture);
    }
    const views = inputs.map(t => t.createView());
    const surface = new OffscreenCanvas(3840, 2160);
    const output = surface.getContext('webgpu');
    current.configureCanvas(output, gpu, 'sdr', GPUTextureUsage.COPY_DST);
    const screen = new OffscreenCanvas(3840, 2160);
    const renderer = screen.getContext('bitmaprenderer');
    const read = new OffscreenCanvas(3840, 2160).getContext('2d', { willReadFrequently: true });
    const make = async api => {
      const pipe = new api.ComposedPipeline({
        vsr: true, vsrModel: 'streaming-medium', vsrSharpness: 0.25, vsrFastFp16: false,
        vsrWeights: await api.loadWeightBundle('streaming-medium', { baseUrl: '/' }),
        trueHdr: false, vfg: false, paceAne: true, directSource: 'texture2d',
        aneNetwork: (bundle, size, depth) => api.createWebNnUnet(api.getWebNnApi(), bundle, size, depth),
      });
      await pipe.initialize(gpu, 1920, 1080, 3840, 2160);
      if (pipe.aneMaxConcurrency() !== 3 || !pipe.aneTimings().devices?.includes('npu')) throw Error('Expected 3 slots and NPU');
      return pipe;
    };
    const pipes = { current: await make(current) };
    if (compare) pipes.baseline = await make(baseline);
    const now = () => performance.now();
    const run = async (pipe, slot, scene, onSubmitted) => {
      const start = now();
      const ingest = device.createCommandEncoder();
      pipe.aneIngest(ingest, views[scene], slot);
      pipe.aneEncodeFoldPack(ingest, slot, slot);
      device.queue.submit([ingest.finish()]);
      await pipe.aneRunNetwork(slot, slot, true, true);
      const network = now();
      const head = device.createCommandEncoder();
      pipe.aneEncodePresent(head, slot, output.getCurrentTexture().createView(), undefined, slot);
      device.queue.submit([head.finish()]);
      pipe.anePresented(slot);
      const done = device.queue.onSubmittedWorkDone();
      renderer.transferFromImageBitmap(surface.transferToImageBitmap());
      onSubmitted?.();
      await done;
      return [network - start, now() - start];
    };
    const checks = [];
    for (const scene of [0, 1, 2]) {
      const capture = async pipe => {
        await run(pipe, scene, scene);
        read.drawImage(screen, 0, 0);
        const pixels = read.getImageData(0, 0, 3840, 2160).data;
        if (!pixels.some((v, i) => i % 4 !== 3 && v)) throw Error('Empty output');
        return pixels;
      };
      const a = await capture(pipes.baseline ?? pipes.current);
      const b = await capture(pipes.current);
      let changed = 0;
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) changed++;
      if (changed) throw Error('Pixel mismatch: ' + changed);
      checks.push({ scene, components: a.length, changed });
    }
    const results = [];
    const batch = async (name, depth) => {
      const pipe = pipes[name];
      const loop = (n, samples) => Promise.all(Array.from({ length: depth }, async (_, slot) => {
        for (let i = 0; i < n / depth; i++) samples.push(await run(pipe, slot, (slot + i) % 3));
      }));
      await loop(12, []);
      const samples = [];
      const start = now();
      await loop(60, samples);
      const frameMs = (now() - start) / samples.length;
      const q = (i, p) => samples.map(row => row[i]).sort((a, b) => a - b)[Math.ceil(samples.length * p) - 1];
      const times = pipe.aneTimings();
      results.push({ name, depth, frameMs, mapMean: times.mapMs, webnnMean: times.webnnMs,
        throughNetworkP50: q(0, 0.5), totalP50: q(1, 0.5), totalP95: q(1, 0.95) });
    };
    // Timer-driven arrivals isolate the compute budget from decoding and vsync.
    // Measure against intended arrival times, including any delay in waking JS.
    const pacedBatch = async (name, depth) => {
      const pipe = pipes[name];
      for (let i = 0; i < 12; i++) await run(pipe, i % depth, i % 3);
      // Separate dispatch budget from physical storage. Retain the output slot
      // through GPU completion, with a single replaceable input while busy.
      const slots = limitStorage ? depth : pipe.aneMaxConcurrency();
      const free = Array.from({ length: slots }, (_, i) => i);
      const samples = [];
      const work = [];
      const count = 180;
      const start = now();
      const interval = 1000 / 60;
      let pending, active = 0;
      const pump = () => {
        if (!pending || active >= depth || !free.length) return;
        const slot = free.shift();
        const { target, scene, late } = pending;
        pending = undefined;
        active++;
        const release = () => { active--; pump(); };
        work.push(run(pipe, slot, scene, limitStorage ? undefined : release).then(([, latency]) => {
          samples.push({ late, latency, elapsed: now() - target });
          free.push(slot);
          if (limitStorage) active--;
          pump();
        }));
      };
      for (let i = 0; i < count; i++) {
        const target = start + i * interval;
        while (now() < target) await new Promise(r => setTimeout(r, Math.max(1, target - now())));
        if (limitStorage && !free.length) continue;
        pending = { target, scene: i % 3, late: now() - target };
        pump();
      }
      // Jobs that finish while draining may admit the last waiting input.
      for (let i = 0; i < work.length; i++) await work[i];
      const q = (key, p) => samples.map(row => row[key]).sort((a, b) => a - b)[Math.ceil(samples.length * p) - 1];
      results.push({ name, depth, slots, arrivals: count, submitted: samples.length,
        wakeP95: q('late', 0.95), totalP50: q('latency', 0.5), totalP95: q('latency', 0.95),
        outsideTwoIntervals: count - samples.filter(s => s.elapsed <= interval * 2).length });
    };
    const order = paced ? (compare ? [['baseline', 3], ['current', 2]] : [['current', 2]]) :
      (compare ? [['baseline', 3], ['current', 2], ['baseline', 2], ['current', 1], ['baseline', 1]] :
        [['current', 1], ['current', 2], ['current', 3]]);
    for (const [name, depth] of [...order, ...order.toReversed()]) {
      await (paced ? pacedBatch : batch)(name, depth);
    }
    const error = await device.popErrorScope();
    if (error || faults.length) throw Error(error?.message ?? faults.join(', '));
    for (const pipe of Object.values(pipes)) pipe.destroy();
    for (const texture of inputs) texture.destroy();
    output.unconfigure();
    device.destroy();
    return { storageFormat, compare, checks, results };
  }, { compare: !!sources.baseline, paced: process.argv.includes('--pace60'), limitStorage: process.argv.includes('--limit-storage') });
  console.log(JSON.stringify(report, (_, v) => typeof v === 'number' ? +v.toFixed(3) : v, 2));
} finally {
  await browser.close();
}
