// Compare identical 1080p frames at two WebNN cuts with the actual SDR GPU head.
import { chromium } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';

const bundle = await build({
  stdin: {
    contents: `
  export {VsrPipeline} from "./src/pipeline/vsr_pipeline.ts"; export * from './src/pipeline/ane_backend.ts';
  export {default as bridge} from './src/shaders/ane_bridge.wgsl';
  export {default as common} from './src/shaders/common.wgsl';
  export {loadWeightBundle} from './src/weights/loader.ts';
`,
    resolveDir: process.cwd(),
  },
  loader: { '.wgsl': 'text' },
  write: false,
  bundle: true,
  format: 'iife',
  globalName: 'bench',
});
const browser = await chromium.launchPersistentContext('', {
  chromiumSandbox: true,
  ...(process.env.VSR_CHROME ? { executablePath: process.env.VSR_CHROME } : { channel: 'chrome' }),
  headless: true,
  args: ['--enable-features=WebMachineLearningNeuralNetwork,WebNNCoreMLExplicitGPUOrNPU'],
});
try {
  const page = await browser.newPage();
  await page.route('**/*', (route) => {
    const file = new URL(route.request().url()).pathname.slice(1);
    if (!file) return route.fulfill({ contentType: 'text/html', body: '<title>ANE</title>' });
    if (process.env.VSR_QUALITY_DIR && /^scene0[1-3]\.png$/.test(file))
      return route.fulfill({
        contentType: 'image/png',
        body: readFileSync(process.env.VSR_QUALITY_DIR + '/ref/' + file),
      });
    if (!/^streaming-medium(_manifest\.json|\.bin)$/.test(file)) return route.abort();
    return route.fulfill({ body: readFileSync('public/weights/' + file) });
  });
  await page.goto('http://localhost:4173/');
  await page.addScriptTag({ content: bundle.outputFiles[0].text });
  page.on('console', (m) => {
    if (m.type() === 'error') console.error(m.text());
  });
  const report = await page.evaluate(async ({ useScenes, checkDisplay }) => {
    const api = bench.getWebNnApi();
    const ctx = await api.createContext({ deviceType: 'npu', powerPreference: 'high-performance' });
    const weights = await bench.loadWeightBundle('streaming-medium', { baseUrl: '/' });
    const adapter = await navigator.gpu.requestAdapter();
    const format = checkDisplay && adapter.features.has('bgra8unorm-storage') ? 'bgra8unorm' : 'rgba8unorm';
    const requiredFeatures = ['shader-f16'];
    if (format === 'bgra8unorm') requiredFeatures.push('bgra8unorm-storage');
    const gpu = await adapter.requestDevice({ requiredFeatures });
    gpu.pushErrorScope('validation');
    const src = gpu.createTexture({ size: [1920, 1080], format: 'rgba16float', usage: 6 });
    const dst = gpu.createTexture({ size: [3840, 2160], format, usage: 11 });
    const source = { kind: 'texture2d', view: src.createView() };
    const target = { kind: 'canvas', view: dst.createView() };
    const bytes = 3840 * 2160 * 4;
    const pixels = gpu.createBuffer({ size: bytes, usage: 9 });
    const make = async (early, direct = false, fence = false, both = false) => {
      const builder = api.createGraphBuilder(ctx);
      // The fourth upsample consumes tb2. Keep the builder and the weights unchanged.
      let count = 0,
        tb2;
      let poolIndex = 0;
      const b = new Proxy(builder, {
        get(obj, key) {
          if (both && key === 'averagePool2d')
            return (x, options) =>
              ++poolIndex === 1
                ? obj.input('x1', { dataType: 'float16', shape: [1, 32, 272, 480] })
                : obj.averagePool2d(x, options);
          if (key === 'resample2d')
            return (x, options) => {
              if (++count === 4) tb2 = x;
              return obj.resample2d(x, options);
            };
          const value = obj[key];
          return typeof value === 'function' ? value.bind(obj) : value;
        },
      });
      const { d3 } = bench.buildUnetGraph(b, weights, { width: 960, height: 544 });
      if (count !== 4 || !tb2) throw Error('Unexpected decoder');
      const done = fence ? await ctx.createTensor({ dataType: 'float16', shape: [1, 1, 1, 1], readable: true }) : null;
      const graph = await builder.build({
        ...(fence ? { done: builder.slice(d3, [0, 0, 0, 0], [1, 1, 1, 1]) } : {}),
        features: early ? tb2 : direct ? builder.reshape(d3, [1, 1, 4080, 4096]) : d3,
      });
      if (!graph.devices?.includes('npu')) throw Error('No NPU');
      const shape = early ? [1, 64, 272, 480] : [1, 32, 544, 960];
      const x0 = await ctx.createTensor({
        dataType: 'float16',
        shape: both ? [1, 32, 272, 480] : [1, 12, 544, 960],
        writable: true,
      });
      const features = direct
        ? await ctx.createExportableTensor({ dataType: 'float16', shape: [1, 1, 4080, 4096] }, gpu)
        : await ctx.createTensor({ dataType: 'float16', shape, readable: true });
      const size = shape.reduce((a, b) => a * b, 2);
      const data = gpu.createBuffer({ size, usage: 136 });
      const staging = gpu.createBuffer({ size, usage: 6, mappedAtCreation: true });
      const pipe = new bench.VsrPipeline({
        model: 'streaming-medium',
        weights,
        source: 'texture2d',
        output: 'canvas',
        storageFormat: format,
        sharpness: 0.25,
        headOnly: !early,
        planarD3: !early,
      });
      await pipe.initialize(gpu, 1920, 1080, 3840, 2160);
      let unpack, group;
      if (early) {
        if (pipe.memoryPlan.catStride[1] !== 128) throw Error('Unexpected cat1 stride');
        unpack = await gpu.createComputePipelineAsync({
          layout: 'auto',
          compute: {
            entryPoint: 'main',
            module: gpu.createShaderModule({
              code: `
            enable f16;
            @group(0) @binding(0) var<storage,read> planar: array<f16>;
            @group(0) @binding(1) var<storage,read_write> cat: array<f16>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
              for(var c=0u;c<64u;c++){cat[id.x*128u+c]=planar[c*130560u+id.x];}
            }`,
            }),
          },
        });
        group = gpu.createBindGroup({
          layout: unpack.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: data } },
            { binding: 1, resource: { buffer: pipe.buffer('cat1') } },
          ],
        });
      }
      const inBytes = both ? 32 * 130560 * 2 : 12 * 544 * 960 * 2;
      const packed = gpu.createBuffer({ size: inBytes, usage: 132 });
      const rb = gpu.createBuffer({ size: inBytes, usage: 9 });
      let pack, packGroup;
      if (both) {
        pack = await gpu.createComputePipelineAsync({
          layout: 'auto',
          compute: {
            entryPoint: 'main',
            module: gpu.createShaderModule({
              code: `
            enable f16;
            @group(0) @binding(0) var<storage,read> cat: array<f16>;
            @group(0) @binding(1) var<storage,read_write> planar: array<f16>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
              for(var c=0u;c<32u;c++){planar[c*130560u+id.x]=cat[id.x*128u+c];}
            }`,
            }),
          },
        });
        packGroup = gpu.createBindGroup({
          layout: pack.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pipe.buffer('cat1') } },
            { binding: 1, resource: { buffer: packed } },
          ],
        });
      } else {
        const params = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        gpu.queue.writeBuffer(params, 0, new Uint32Array([960, 544, 1920, 1080]));
        pack = await gpu.createComputePipelineAsync({
          layout: 'auto',
          compute: {
            entryPoint: 'fold_pack_folded',
            module: gpu.createShaderModule({ code: ['enable f16;', bench.common, bench.bridge].join('\n') }),
          },
        });
        packGroup = gpu.createBindGroup({
          layout: pack.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: params } },
            { binding: 1, resource: source.view },
            { binding: 2, resource: { buffer: packed } },
          ],
        });
      }
      // Compare the original 4K head texture to the visible canvas after ownership
      // transfer. Run the same shader twice on one prediction, before reusing d3.
      const display = checkDisplay ? document.createElement('canvas') : null;
      const surface = checkDisplay ? new OffscreenCanvas(3840, 2160) : null;
      const canvas = surface?.getContext('webgpu');
      if (display) {
        display.width = 3840;
        display.height = 2160;
        canvas.configure({
          device: gpu, format, alphaMode: 'opaque',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
        });
      }
      const times = [];
      async function run(input, check) {
        if (check) {
          const clear = gpu.createCommandEncoder();
          const fill = gpu.createBuffer({ size: bytes, usage: 4 });
          clear.copyBufferToTexture({ buffer: fill, bytesPerRow: 15360 }, { texture: dst }, [3840, 2160]);
          gpu.queue.submit([clear.finish()]);
          fill.destroy();
        }
        const t = performance.now();
        {
          const pre = gpu.createCommandEncoder();
          if (both) pipe.encodeFrame(pre, source, target, undefined, 'rb0B');
          const pass = pre.beginComputePass();
          pass.setPipeline(pack);
          pass.setBindGroup(0, packGroup);
          if (both) pass.dispatchWorkgroups(2040);
          else pass.dispatchWorkgroups(60, 34);
          pass.end();
          pre.copyBufferToBuffer(packed, 0, rb, 0, inBytes);
          gpu.queue.submit([pre.finish()]);
          await rb.mapAsync(1);
          const mapped = rb.getMappedRange();
          if (check && !both && new Float16Array(mapped).some((x, i) => x !== input[i])) throw Error('Input mismatch');
          ctx.writeTensor(x0, new Uint8Array(mapped));
          rb.unmap();
        }
        ctx.dispatch(graph, both ? { x1: x0 } : { x0 }, done ? { features, done } : { features });
        if (done) await ctx.readTensor(done);
        const exported = direct ? await ctx.exportToGPU(features) : null;
        if (!direct) await ctx.readTensor(features, new Uint8Array(staging.getMappedRange()));
        const inference = performance.now() - t;
        if (!direct) staging.unmap();
        const enc = gpu.createCommandEncoder();
        if (!direct) enc.copyBufferToBuffer(staging, 0, data, 0, size);
        if (early) {
          // Recreate the missing full-resolution skip from the original GPU source.
          if (!both) pipe.encodeFrame(enc, source, target, undefined, 'rb0B');
          const pass = enc.beginComputePass();
          pass.setPipeline(unpack);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(2040);
          pass.end();
          pipe.encodeFrame(enc, source, target, undefined, undefined, 'tb3U');
        } else pipe.encodeFrame(enc, source, target, undefined, undefined, 'head', exported ?? data);
        if (check) enc.copyTextureToBuffer({ texture: dst }, { buffer: pixels, bytesPerRow: 15360 }, [3840, 2160]);
        gpu.queue.submit([enc.finish()]);
        if (display) {
          const draw = gpu.createCommandEncoder();
          const view = canvas.getCurrentTexture().createView();
          pipe.encodeFrame(draw, source, { kind: 'canvas', view }, undefined, undefined, 'head', data);
          gpu.queue.submit([draw.finish()]);
          display.getContext('bitmaprenderer').transferFromImageBitmap(surface.transferToImageBitmap());
        }
        exported?.destroy();
        await Promise.all([direct ? null : staging.mapAsync(2), gpu.queue.onSubmittedWorkDone()]);
        if (!check) {
          times.push([inference, performance.now() - t]);
          return;
        }
        await pixels.mapAsync(1);
        const copy = new Uint8Array(pixels.getMappedRange().slice(0));
        pixels.unmap();
        if (copy[3] !== 255) throw Error('SDR output not written');
        if (display) {
          const ctx2d = new OffscreenCanvas(3840, 2160).getContext('2d', { willReadFrequently: true });
          ctx2d.drawImage(display, 0, 0);
          const image = ctx2d.getImageData(0, 0, 3840, 2160).data;
          let changed = 0, maxDelta = 0;
          for (let i = 0; i < copy.length; i++) {
            const sourceIndex = format === 'bgra8unorm' && !(i & 1) ? i ^ 2 : i;
            const delta = Math.abs(copy[sourceIndex] - image[i]);
            if (delta) changed++;
            maxDelta = Math.max(maxDelta, delta);
          }
          if (changed) throw Error('Display mismatch: ' + changed + ' components, peak ' + maxDelta);
          return { format, compared: copy.length, changed, maxDelta };
        }
        return copy;
      }
      return {
        run,
        summary() {
          const q = (k, p) => times.map((x) => x[k]).sort((a, b) => a - b)[Math.ceil(p * times.length) - 1];
          return {
            inputBytes: inBytes,
            outputBytes: size,
            handoffMedian: q(0, 0.5),
            totalMedian: q(1, 0.5),
            totalP95: q(1, 0.95),
          };
        },
      };
    };
    const base = await make(false),
      split = !checkDisplay && await make(true),
      direct = !checkDisplay && await make(false, true),
      fenced = !checkDisplay && await make(false, true, true);
    const both = !checkDisplay && await make(true, false, false, true);
    const reference = new bench.VsrPipeline({
      model: 'streaming-medium',
      weights,
      source: 'texture2d',
      output: 'canvas',
      storageFormat: format,
      sharpness: 0.25,
    });
    if (!checkDisplay) await reference.initialize(gpu, 1920, 1080, 3840, 2160);
    const rgba = new Float16Array(1920 * 1080 * 4);
    const input = new Float16Array(12 * 544 * 960);
    const checks = [];
    for (let scene = 0; scene < (useScenes ? 6 : 3); scene++) {
      for (let y = 0; y < 1080; y++)
        for (let x = 0; x < 1920; x++) {
          const i = (y * 1920 + x) * 4;
          for (let c = 0; c < 3; c++)
            rgba[i + c] =
              scene === 0
                ? ((x + y + c * 173) % 1024) / 1024
                : scene === 1
                  ? ((x >> 3) ^ (y >> 3) ^ c) & 1
                  : ((x * 73 + y * 37 + c * 13 + x * y) % 251) / 250;
          rgba[i + 3] = 1;
        }
      if (scene >= 3) {
        const img = await createImageBitmap(await (await fetch('/scene0' + (scene - 2) + '.png')).blob());
        if (img.width !== 1920 || img.height !== 1080) throw Error('Expected 1080p fixture');
        const canvas = new OffscreenCanvas(1920, 1080).getContext('2d');
        canvas.drawImage(img, 0, 0);
        img.close();
        const data = canvas.getImageData(0, 0, 1920, 1080).data;
        for (let j = 0; j < data.length; j++) rgba[j] = data[j] / 255;
      }
      gpu.queue.writeTexture({ texture: src }, rgba, { bytesPerRow: 15360 }, [1920, 1080]);
      for (let y = 0; y < 1088; y++)
        for (let x = 0; x < 1920; x++)
          for (let c = 0; c < 3; c++)
            input[(((y % 2) * 2 + (x % 2)) * 3 + c) * 544 * 960 + (y >> 1) * 960 + (x >> 1)] =
              2 * rgba[(Math.min(y, 1079) * 1920 + x) * 4 + c] - 1;
      if (checkDisplay) {
        checks.push({ scene, ...await base.run(input, true) });
        continue;
      }
      const a = await base.run(input, true),
        b = await split.run(input, true);
      const dual = await both.run(input, true);
      const same = await direct.run(input, true);
      if (same.some((v, i) => v !== a[i])) throw Error('GPU export mismatch');
      const sync = await fenced.run(input, true);
      if (sync.some((v, i) => v !== a[i])) throw Error('Fenced export mismatch');
      const enc = gpu.createCommandEncoder();
      reference.encodeFrame(enc, source, target);
      enc.copyTextureToBuffer({ texture: dst }, { buffer: pixels, bytesPerRow: 15360 }, [3840, 2160]);
      gpu.queue.submit([enc.finish()]);
      await pixels.mapAsync(1);
      const ref = new Uint8Array(pixels.getMappedRange());
      let bothError = 0,
        bothPeak = 0,
        baseError = 0,
        splitError = 0;
      let peak = 0,
        sum = 0,
        changed = 0;
      for (let i = 0; i < a.length; i++) {
        bothError += (ref[i] - dual[i]) ** 2;
        bothPeak = Math.max(bothPeak, Math.abs(a[i] - dual[i]));
        baseError += (ref[i] - a[i]) ** 2;
        splitError += (ref[i] - b[i]) ** 2;
        const d = Math.abs(a[i] - b[i]);
        peak = Math.max(peak, d);
        sum += d * d;
        if (d) changed++;
      }
      if (!a.some((v, i) => i % 4 !== 3 && v)) throw Error('Empty reference');
      pixels.unmap();
      checks.push({
        scene,
        bothError,
        bothPeak,
        baseError,
        splitError,
        peak,
        changed,
        rmse: Math.sqrt(sum / (3840 * 2160 * 3)),
      });
      for (let i = 0; i < 12; i++) {
        await (i % 2 ? base : split).run(input, false);
        await direct.run(input, false);
        await fenced.run(input, false);
        await both.run(input, false);
        await (i % 2 ? split : base).run(input, false);
      }
    }
    const err = await gpu.popErrorScope();
    if (err) throw Error(err.message);
    ctx.destroy();
    gpu.destroy();
    if (checkDisplay) return { checks };
    return {
      both: both.summary(),
      base: base.summary(),
      split: split.summary(),
      direct: direct.summary(),
      fenced: fenced.summary(),
      checks,
    };
  }, { useScenes: !!process.env.VSR_QUALITY_DIR, checkDisplay: process.env.VSR_CHECK_DISPLAY === '1' });
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
