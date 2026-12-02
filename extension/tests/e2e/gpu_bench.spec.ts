/**
 * Production-path GPU benchmarks (VideoFrame -> importExternalTexture -> pipeline -> canvas,
 * 3 frames in flight through the FrameRing), timed with WebGPU timestamp queries.
 * Chromium is launched with WebGPU developer features so timestamps are not quantised to
 * 100 us. Results are printed as `[bench]` lines and recorded in docs/BENCHMARKS.md.
 * PW_BROWSER=webkit runs it on Playwright's WebKit (Safari's WebGPU implementation).
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, test as base, webkit, type BrowserContext, type Page } from '@playwright/test';
import { GPU_ARGS, GPU_BROWSER, TEST_ORIGIN, expect, serveStatic } from './fixtures';
import { call, openHarness } from '../harness/client';
import type { BenchArgs, BenchSuiteCaseArgs } from '../harness/harness';
import type { ModelId } from '../../src/pipeline/types';

const test = base.extend<{ benchContext: BrowserContext; benchPage: Page }>({
  // eslint-disable-next-line no-empty-pattern
  benchContext: async ({}, use) => {
    const dir = mkdtempSync(join(tmpdir(), 'vsr-bench-'));
    const context =
      GPU_BROWSER === 'webkit'
        ? await webkit.launchPersistentContext(dir, { headless: true })
        : await chromium.launchPersistentContext(dir, {
            channel: process.env.PW_CHANNEL ?? 'chromium',
            headless: true,
            args: [...GPU_ARGS, '--enable-webgpu-developer-features'],
          });
    await serveStatic(context);
    await use(context);
    await context.close();
    rmSync(dir, { recursive: true, force: true });
  },
  benchPage: async ({ benchContext }, use) => {
    const page = await benchContext.newPage();
    page.on('console', (m) => {
      if (m.type() === 'error') console.log(`[page error] ${m.text()}`);
    });
    await use(page);
  },
});

function stats(times: number[]) {
  const s = [...times].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  return { n: s.length, median: q(0.5), p95: q(0.95), min: s[0], max: s[s.length - 1], mean: s.reduce((a, b) => a + b, 0) / s.length };
}

function pairedStats(times: number[]) {
  const before: number[] = [];
  const after: number[] = [];
  const deltas: number[] = [];
  // Consecutive A/B/B/A frames on the same queue.
  for (let i = 0; i < times.length; i += 4) {
    const [a1, b1, b2, a2] = times.slice(i, i + 4);
    before.push(a1, a2);
    after.push(b1, b2);
    deltas.push(100 * (b1 + b2 - a1 - a2) / (a1 + a2));
  }
  return { a: stats(before), b: stats(after), deltas: stats(deltas) };
}

const CASES: { name: string; pipeline: ModelId; w: number; h: number; ow: number; oh: number }[] = [
  { name: 'low 960x540->1920x1080 (direct)', pipeline: 'low', w: 960, h: 540, ow: 1920, oh: 1080 },
  { name: 'medium 960x540->1920x1080 (direct)', pipeline: 'medium', w: 960, h: 540, ow: 1920, oh: 1080 },
  { name: 'low 1280x720->1920x1080 (resample)', pipeline: 'low', w: 1280, h: 720, ow: 1920, oh: 1080 },
  { name: 'medium 1280x720->1920x1080 (resample)', pipeline: 'medium', w: 1280, h: 720, ow: 1920, oh: 1080 },
  { name: 'low 1280x720->2560x1440 (direct)', pipeline: 'low', w: 1280, h: 720, ow: 2560, oh: 1440 },
  { name: 'medium 1280x720->2560x1440 (direct)', pipeline: 'medium', w: 1280, h: 720, ow: 2560, oh: 1440 },
  { name: 'low 1920x1080->3840x2160 (direct)', pipeline: 'low', w: 1920, h: 1080, ow: 3840, oh: 2160 },
  { name: 'medium 1920x1080->3840x2160 (direct)', pipeline: 'medium', w: 1920, h: 1080, ow: 3840, oh: 2160 },
];

async function measureGpu(page: Page, args: BenchArgs) {
  const timings = await call(page, 'bench', args);
  expect(timings.times).toHaveLength(args.frames);
  expect(timings.timingSources).toEqual(['timestamp']);
  return timings;
}

async function compareCubicProducts(page: Page, label: string, args: Omit<BenchArgs, 'frames' | 'warmup'>) {
  const r = await measureGpu(page, { ...args, frames: 120, warmup: 24, compareCubicProducts: true });
  expect(r.comparisonPipelineBytes).toBeLessThan(r.pipelineBytes);
  const { a, b, deltas } = pairedStats(r.times);
  console.log(
    `[bench] ${label}: fraction table ${a.median.toFixed(3)} ms / ${a.p95.toFixed(3)} ms p95, ` +
    `products ${b.median.toFixed(3)} ms / ${b.p95.toFixed(3)} ms p95, paired median change ${deltas.median.toFixed(1)}%, ` +
    `${r.pipelineBytes} -> ${r.comparisonPipelineBytes} bytes`,
  );
}

test.describe('GPU benchmarks (timestamp queries)', () => {
  test.setTimeout(600000);

  test('production path GPU time per frame', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    const info = await call(benchPage, 'info');
    console.log(`[bench] adapter ${info.vendor} ${info.architecture} features=${info.features.join(',')}`);
    const results: Record<string, ReturnType<typeof stats>> = {};
    for (const c of CASES) {
      const r = await measureGpu(benchPage, { pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh, frames: 200, warmup: 40 });
      const s = stats(r.times);
      const completion = stats(r.completionTimes);
      results[c.name] = s;
      console.log(
        `[bench] ${c.name}: median ${s.median.toFixed(3)} ms, p95 ${s.p95.toFixed(3)} ms, min ${s.min.toFixed(3)}, max ${s.max.toFixed(3)} ` +
          `(n=${s.n}, memory ${(r.memoryBytes / 1e6).toFixed(3)} MB = pipeline ${(r.pipelineBytes / 1e6).toFixed(3)} + ring ${(r.ringBytes / 1e6).toFixed(6)}, ` +
          `ring-full waits ${r.waits}, wall ${(r.wallMs / r.frames).toFixed(2)} ms/frame, ` +
          `submit-to-callback ${completion.median.toFixed(2)} ms median / ${completion.p95.toFixed(2)} ms p95)`,
      );
      for (const t of r.times) expect(t).toBeGreaterThan(0);
    }
    // performance target: low 540p -> 1080p well inside the 6.5 ms design budget
    expect(results['low 960x540->1920x1080 (direct)'].median).toBeLessThan(6.5);
  });

  test('production path GPU time per frame (Fast FP16)', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const c of CASES) {
      const r = await measureGpu(benchPage, { pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh, frames: 200, warmup: 40, fastFp16: true });
      const s = stats(r.times);
      const completion = stats(r.completionTimes);
      console.log(
        `[bench-fp16] ${c.name}: median ${s.median.toFixed(3)} ms, p95 ${s.p95.toFixed(3)} ms, min ${s.min.toFixed(3)}, max ${s.max.toFixed(3)} ` +
          `(n=${s.n}, memory ${(r.memoryBytes / 1e6).toFixed(3)} MB, wall ${(r.wallMs / r.frames).toFixed(2)} ms/frame, ` +
          `submit-to-callback ${completion.median.toFixed(2)} ms median / ${completion.p95.toFixed(2)} ms p95)`,
      );
      for (const t of r.times) expect(t).toBeGreaterThan(0);
    }
  });

  test('VSR cubic products A/B', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const c of [CASES[2], CASES[3]]) {
      await compareCubicProducts(benchPage, `${c.name} cubic`, {
        pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh,
      });
    }
  });

  test('Zero residual gain A/B', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const c of [CASES[0], CASES[1], CASES[2], CASES[3]]) {
      const r = await measureGpu(benchPage, {
        pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh,
        frames: 120, warmup: 24, compareZeroGain: true,
      });
      const { a, b, deltas } = pairedStats(r.times);
      console.log(
        `[bench] zero gain ${c.name}: full network ${a.median.toFixed(3)} ms / ${a.p95.toFixed(3)} ms p95, ` +
        `baseline ${b.median.toFixed(3)} ms / ${b.p95.toFixed(3)} ms p95, paired median change ${deltas.median.toFixed(1)}%`,
      );
    }
  });

  test('VSR residual gain quality A/B', async ({ benchPage }) => {
    const dir = process.env.VSR_QUALITY_DIR ?? '';
    test.skip(!dir, 'Set VSR_QUALITY_DIR to the output of tools/make_quality_set.sh');
    await openHarness(benchPage, TEST_ORIGIN);
    const inputWidth = 960;
    const inputHeight = 540;
    const outWidth = 2 * inputWidth;
    const outHeight = 2 * inputHeight;
    const filenames = readdirSync(join(dir, 'ref')).filter((name) => name.endsWith('.png')).sort();
    expect(filenames.length).toBeGreaterThan(0);
    const decode = (path: string) => execFileSync('ffmpeg', [
      '-nostdin', '-loglevel', 'error', '-i', path, '-frames:v', '1', '-pix_fmt', 'rgba', '-f', 'rawvideo', '-',
    ], { maxBuffer: 4 * outWidth * outHeight + 1024 });
    for (const input of ['clean', 'h264']) {
      const scores = { low: [] as number[][], medium: [] as number[][] };
      for (const name of filenames) {
        const rgba = decode(join(dir, input, name)).toString('base64');
        const ref = decode(join(dir, 'ref', name));
        expect(ref.length).toBe(4 * outWidth * outHeight);
        for (const pipeline of ['low', 'medium'] as const) {
          const psnr: number[] = [];
          for (const sharpness of [0.5, 0.25]) {
            const result = await call(benchPage, 'runProduction', {
              pipeline, width: inputWidth, height: inputHeight, outWidth, outHeight, rgba, sharpness,
            });
            const pixels = Buffer.from(result.canvas, 'base64');
            expect(pixels.length).toBe(ref.length);
            let error = 0;
            for (let i = 0; i < ref.length; i += 4) {
              const lumaError = 0.2126 * (pixels[i] - ref[i]) + 0.7152 * (pixels[i + 1] - ref[i + 1]) +
                0.0722 * (pixels[i + 2] - ref[i + 2]);
              error += lumaError * lumaError;
            }
            psnr.push(10 * Math.log10(255 ** 2 * outWidth * outHeight / error));
          }
          scores[pipeline].push(psnr);
        }
      }
      for (const [pipeline, values] of Object.entries(scores)) {
        const a = stats(values.map(([before]) => before)).mean;
        const b = stats(values.map(([, after]) => after)).mean;
        const improved = values.filter(([before, after]) => after > before).length;
        console.log(`[quality] ${pipeline} ${input}: PSNR-Y ${a.toFixed(3)} -> ${b.toFixed(3)} dB, ${improved}/${values.length} frames improved`);
      }
    }
  });

  test('Full enhancement kernel A/B', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const c of [CASES[0], CASES[1], CASES[2], CASES[3], CASES[6], CASES[7]]) {
      const r = await measureGpu(benchPage, {
        pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh,
        frames: 96, warmup: 24, compareKernels: true, sharpness: 0.25,
      });
      const { a, b, deltas } = pairedStats(r.times);
      console.log(
        `[bench] ${c.name} full enhancement: ${a.median.toFixed(3)} -> ${b.median.toFixed(3)} ms median GPU, ` +
        `${a.p95.toFixed(3)} -> ${b.p95.toFixed(3)} ms p95, paired median change ${deltas.median.toFixed(2)}%`,
      );
    }
  });

  test('Convolution tiling A/B', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const pipeline of ['low', 'medium'] as const) {
      for (const [width, height, outWidth, outHeight] of [[1280, 720, 1920, 1080], [960, 540, 1920, 1080], [640, 360, 1280, 720]]) {
        const r = await measureGpu(benchPage, {
          pipeline, width, height, outWidth, outHeight, frames: 120, warmup: 24, compareTilings: true,
        });
        const { a, b, deltas } = pairedStats(r.times);
        console.log(
          `[bench] ${pipeline} ${width}x${height}: standard ${a.median.toFixed(3)} ms, compact ${b.median.toFixed(3)} ms GPU, ` +
          `paired median change ${deltas.median.toFixed(1)}%`,
        );
      }
    }
  });

  test('Packed weights A/B (Exact F32 & Fast FP16)', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const fastFp16 of [false, true]) {
      const mode = fastFp16 ? 'fast-fp16' : 'exact-f32';
      for (const c of [CASES[0], CASES[1], CASES[6], CASES[7]]) {
        const r = await measureGpu(benchPage, {
          pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh,
          frames: 120, warmup: 24, comparePacked: true, fastFp16,
        });
        const { a, b, deltas } = pairedStats(r.times);
        console.log(
          `[bench] ${mode} ${c.name}: unpacked ${a.median.toFixed(3)} ms -> packed ${b.median.toFixed(3)} ms ` +
          `(p95 ${a.p95.toFixed(3)} -> ${b.p95.toFixed(3)}), paired ${deltas.median.toFixed(1)}%`,
        );
      }
    }
  });

  test('Per-dispatch profile', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    for (const cfg of [
      { label: 'low 1080p F32 unpacked', pipeline: 'low' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: false, fastFp16: false },
      { label: 'low 1080p F32 packed', pipeline: 'low' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: true, fastFp16: false },
      { label: 'low 1080p FP16 unpacked', pipeline: 'low' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: false, fastFp16: true },
      { label: 'low 1080p FP16 packed', pipeline: 'low' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: true, fastFp16: true },
      { label: 'medium 1080p F32 unpacked', pipeline: 'medium' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: false, fastFp16: false },
      { label: 'medium 1080p F32 packed', pipeline: 'medium' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: true, fastFp16: false },
      { label: 'medium 1080p FP16 unpacked', pipeline: 'medium' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: false, fastFp16: true },
      { label: 'medium 1080p FP16 packed', pipeline: 'medium' as const, w: 1920, h: 1080, ow: 3840, oh: 2160, packedWeights: true, fastFp16: true },
    ]) {
      const r = await call(benchPage, 'profile', {
        pipeline: cfg.pipeline, width: cfg.w, height: cfg.h, outWidth: cfg.ow, outHeight: cfg.oh,
        packedWeights: cfg.packedWeights, fastFp16: cfg.fastFp16, frames: 20, warmup: 8,
      });
      const meds = r.perStep.map((arr) => stats(arr).median);
      const total = meds.reduce((a, b) => a + b, 0);
      console.log(`[profile] ${cfg.label}: total=${total.toFixed(3)} ms`);
      const parts = r.labels.map((lbl, i) => `${lbl}=${meds[i].toFixed(3)}`);
      console.log(`  ${parts.join(' ')}`);
    }
  });

  test('TrueHDR + VFG + Full Stack M5 Max roofline', async ({ benchPage }) => {
    await openHarness(benchPage, TEST_ORIGIN);
    const info = await call(benchPage, 'info');
    console.log(
      `[bench-suite] adapter=${info.vendor} ${info.architecture} hdrCanvas=${info.supportsHdrCanvas} timestamps=${info.hasTimestamps}`,
    );

    const cases: { name: string; args: BenchSuiteCaseArgs }[] = [
      {
        name: 'TrueHDR (deband OFF) 1920x1080',
        args: { kind: 'truehdr', width: 1920, height: 1080, outWidth: 1920, outHeight: 1080, debanding: false, frames: 200, warmup: 40 },
      },
      {
        name: 'TrueHDR (deband ON)  1920x1080',
        args: { kind: 'truehdr', width: 1920, height: 1080, outWidth: 1920, outHeight: 1080, debanding: true, frames: 200, warmup: 40 },
      },
      {
        name: 'TrueHDR (deband OFF) 3840x2160',
        args: { kind: 'truehdr', width: 3840, height: 2160, outWidth: 3840, outHeight: 2160, debanding: false, frames: 200, warmup: 40 },
      },
      {
        name: 'TrueHDR (deband ON)  3840x2160',
        args: { kind: 'truehdr', width: 3840, height: 2160, outWidth: 3840, outHeight: 2160, debanding: true, frames: 200, warmup: 40 },
      },
      {
        name: 'VFG FGX_Small 1280x720',
        args: { kind: 'vfg', width: 1280, height: 720, outWidth: 1280, outHeight: 720, frames: 200, warmup: 40 },
      },
      {
        name: 'VFG FGX_Small 1920x1080',
        args: { kind: 'vfg', width: 1920, height: 1080, outWidth: 1920, outHeight: 1080, frames: 200, warmup: 40 },
      },
      {
        name: 'Full Stack (VFG+VSR-low+TrueHDR) 720p->1080p Exact F32',
        args: {
          kind: 'composed', vsr: true, trueHdr: true, vfg: true, vsrModel: 'low', vsrFastFp16: false,
          width: 1280, height: 720, outWidth: 1920, outHeight: 1080, debanding: true, frames: 200, warmup: 40,
        },
      },
      {
        name: 'Full Stack (VFG+VSR-low+TrueHDR) 720p->1080p Fast FP16',
        args: {
          kind: 'composed', vsr: true, trueHdr: true, vfg: true, vsrModel: 'low', vsrFastFp16: true,
          width: 1280, height: 720, outWidth: 1920, outHeight: 1080, debanding: true, frames: 200, warmup: 40,
        },
      },
      {
        name: 'Full Stack (VFG+VSR-low+TrueHDR) 1080p->4K Exact F32',
        args: {
          kind: 'composed', vsr: true, trueHdr: true, vfg: true, vsrModel: 'low', vsrFastFp16: false,
          width: 1920, height: 1080, outWidth: 3840, outHeight: 2160, debanding: true, frames: 200, warmup: 40,
        },
      },
      {
        name: 'Full Stack (VFG+VSR-low+TrueHDR) 1080p->4K Fast FP16',
        args: {
          kind: 'composed', vsr: true, trueHdr: true, vfg: true, vsrModel: 'low', vsrFastFp16: true,
          width: 1920, height: 1080, outWidth: 3840, outHeight: 2160, debanding: true, frames: 200, warmup: 40,
        },
      },
    ];

    for (const c of cases) {
      const r = await call(benchPage, 'benchSuiteCase', c.args);
      expect(r.times).toHaveLength(c.args.frames);
      expect(r.timingSources).toEqual(['timestamp']);
      const all = stats(r.times);
      const stageParts: string[] = [];
      if (r.stageVfg.length > 0) stageParts.push(`vfg=${stats(r.stageVfg).median.toFixed(3)}`);
      if (r.stageVsr.length > 0) stageParts.push(`vsr=${stats(r.stageVsr).median.toFixed(3)}`);
      if (r.stageTrueHdr.length > 0) stageParts.push(`hdr=${stats(r.stageTrueHdr).median.toFixed(3)}`);
      const splitInfo =
        r.realTimes.length > 0 && r.interpTimes.length > 0
          ? ` [real=${stats(r.realTimes).median.toFixed(3)} interp=${stats(r.interpTimes).median.toFixed(3)}]`
          : '';
      console.log(
        `[bench-suite] ${c.name}: median ${all.median.toFixed(3)} ms, p95 ${all.p95.toFixed(3)} ms, min ${all.min.toFixed(3)} ms` +
          `${splitInfo} (${stageParts.join(' ')} ms, mem ${(r.memoryBytes / 1e6).toFixed(2)} MB, fmt=${r.canvasFormat})`,
      );
      for (const t of r.times) expect(t).toBeGreaterThan(0);
    }
  });
});
