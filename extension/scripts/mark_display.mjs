// Standalone measurement build. A 128x8 code identifies the source video timestamp
// inside each 4K SDR submission. The shipping build never imports this helper.
import { build } from 'esbuild';
import { cpSync, readFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const mark = `
if (!active.trueHdr && typeof source === 'number' && active.outWidth === 3840 && active.outHeight === 2160) {
  if (this.markerDevice !== device) {
    this.markerDevice = device;
    this.tagBuffer = device.createBuffer({size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    this.marker = device.createComputePipeline({
      layout: 'auto',
      compute: { entryPoint: 'main', module: device.createShaderModule({ code: \`
        @group(0) @binding(0) var dst: texture_storage_2d<\${this.gpu.storageFormat}, write>;
        @group(0) @binding(1) var<uniform> bits: u32;
        @compute @workgroup_size(128) fn main(@builtin(local_invocation_index) i: u32) {
          let c = f32((bits >> (i / 4)) & 1);
          for (var j = 0u; j < 8u; j++) {
            textureStore(dst, vec2u(1856+i,640+j), vec4f(c,c,c,1));
          }
        }\` }) }
    });
  }
  const ms = Math.round(this.stamps[source] / 1000);
  device.queue.writeBuffer(this.tagBuffer, 0, new Uint32Array([0xa5300000 | (ms & 0xfffff)]));
  const tag = encoder.beginComputePass();
  tag.setPipeline(this.marker);
  tag.setBindGroup(0, device.createBindGroup({
    layout: this.marker.getBindGroupLayout(0),
    entries: [{binding: 0, resource: target.createView()}, {binding: 1, resource: {buffer: this.tagBuffer}}],
  }));
  tag.dispatchWorkgroups(1);
  tag.end();
}
`;

const root = resolve(import.meta.dirname, '..');
const dest = mkdtempSync(join(tmpdir(), 'vsr-display-'));
cpSync(join(root, 'dist'), dest, {recursive: true});
await build({
  entryPoints: [join(root, 'src/content/index.ts')], bundle: true, minify: true,
  loader: {'.wgsl': 'text'}, target: 'chrome128', outfile: join(dest, 'content.js'),
  plugins: [{
    name: 'display-probe',
    setup(builder) {
      builder.onLoad({ filter: /content\/session\.ts$/ }, ({ path }) => {
        const input = "this.sourceTimes[target] = now;\n      ane.ingest(";
        const output = 'ring.encodeResolve(encoder, slot, { writtenStages: [STAGE_VSR] });';
        const original = readFileSync(path, 'utf8');
        if ([input, output].some(part => original.split(part).length !== 2)) throw Error('Check probe injection points');
        return {
          contents: original.replace(input, '(this.stamps ??= [])[target] = frame.timestamp;' + input)
            .replace(output, mark + output),
          loader: 'ts',
        };
      });
    },
  }],
});
console.log(dest);
