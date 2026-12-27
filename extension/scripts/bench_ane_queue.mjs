// Local Streaming Medium 1080p: separate WebNN submission cost from asynchronous completion.
import { chromium } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';

const bundle = await build({ stdin: { contents: `
  export * from './src/pipeline/ane_backend.ts';
  export {loadWeightBundle} from './src/weights/loader.ts';
`, resolveDir: process.cwd() }, write: false, bundle: true, format: 'iife', globalName: 'bench' });
const browser = await chromium.launchPersistentContext('', { chromiumSandbox: true, ...(process.env.VSR_CHROME ? {executablePath: process.env.VSR_CHROME} : {channel: 'chrome'}), headless: true,
  args: ['--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU'] });
try {
  const page = await browser.newPage();
  await page.route('**/*', route => {
    const file = new URL(route.request().url()).pathname.slice(1);
    if (!file) return route.fulfill({ contentType: 'text/html', body: '<title>ANE</title>' });
    if (!/^streaming-medium(_manifest\.json|\.bin)$/.test(file)) return route.abort();
    return route.fulfill({ body: readFileSync('public/weights/' + file) });
  });
  await page.goto('http://localhost:4173/');
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  const {results: result, devices, readMs} = await page.evaluate(async separate => {
    const api = bench.getWebNnApi();
    if (await bench.probeNeuralEngine(api) !== 'neural-engine') throw Error('NPU probe failed');
    const weights = await bench.loadWeightBundle('streaming-medium', { baseUrl: '/' });
    const make = async () => {
      const ctx = await api.createContext({ deviceType: 'npu', powerPreference: 'high-performance' });
      const b = api.createGraphBuilder(ctx);
      const { d3 } = bench.buildUnetGraph(b, weights, { width: 960, height: 544 });
      return { ctx, graph: await b.build({ d3 }) };
    };
    const shared = await make();
    const desc = c => ({ dataType: 'float16', shape: [1, c, 544, 960] });
    const input = new Uint16Array(960 * 544 * 12);
    for (let i = 0; i < input.length; i++) input[i] = 0x3000 + i % 1024;
    const slots = [];
    for (let i = 0; i < 3; i++) {
      const { ctx, graph } = separate && i > 0 ? await make() : shared;
      slots.push({
        ctx, graph,
        x0: await ctx.createTensor({ ...desc(12), writable: true }),
        d3: await ctx.createTensor({ ...desc(32), readable: true }),
        out: new Uint16Array(960 * 544 * 32),
      });
    }
    const now = () => performance.now();
    const results = [];
    const ref = slots[0];
    ref.ctx.writeTensor(ref.x0, input);
    ref.ctx.dispatch(ref.graph, {x0: ref.x0}, {d3: ref.d3});
    const expected = new Uint16Array(await ref.ctx.readTensor(ref.d3));
    const reads = [];
    for (let i = 0; i < 40; i++) {
      const start = now();
      await ref.ctx.readTensor(ref.d3, ref.out);
      reads.push(now() - start);
    }
    const devices = Array.from(shared.graph.devices ?? []);
    for (const depth of [1, 2, 3, 3, 2, 1]) {
      const times = [];
      const run = async (slot, count) => {
        const { ctx, graph, x0, d3, out } = slot;
        for (let i = 0; i < count; i++) {
          const start = now();
          ctx.writeTensor(x0, input);
          const sent = now();
          ctx.dispatch(graph, { x0 }, { d3 });
          const queued = now();
          await ctx.readTensor(d3, out);
          times.push([sent - start, queued - sent, now() - queued, now() - start]);
        }
      };
      const batch = n => Promise.all(slots.slice(0, depth).map(s => run(s, n / depth)));
      await batch(6);
      times.length = 0;
      const start = now();
      await batch(60);
      const ms = (now() - start) / times.length;
      const q = (k, p = 0.5) => times.map(row => row[k]).sort((a,b) => a-b)[Math.ceil(times.length*p)-1];
      for (const slot of slots.slice(0, depth)) {
        if (slot.out.some((v,i) => v !== expected[i])) throw Error('Reference output mismatch');
      }
      results.push({ depth, ms, write: q(0), dispatch: q(1), waitAndRead: q(2), median: q(3), p95: q(3, 0.95) });
    }
    if (!slots[0].out.some(v => v !== 0) || slots.some(s => s.out.some((v,i) => v !== slots[0].out[i]))) throw Error('Output mismatch');
    for (const ctx of new Set(slots.map(s => s.ctx))) ctx.destroy();
    return {results, devices, readMs: reads.sort((a,b) => a-b)[19]};
  }, process.argv.includes('--separate'));
  console.log(browser.browser().version(), devices, {readMs});
  console.table(result.map(r => Object.fromEntries(Object.entries(r).map(([k,v]) => [k,+v.toFixed(2)]))));
} finally {
  await browser.close();
}
