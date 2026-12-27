/**
 * WGSL shader specialization for NVIDIA FGX_Small (VFG).
 *
 * Prepends `enable f16;`, injects specialization constants, and resolves
 * `#if FLAG` directives using the repo's shared `preprocess()` helper.
 * Every kernel respects Chrome + Safari cross-browser WebGPU limits:
 *   <= 8 storage buffers, <= 4 storage textures, <= 16 KB workgroup memory.
 */

import downscaleWgsl from '../shaders/vfg_downscale.wgsl';
import convWgsl from '../shaders/vfg_conv.wgsl';
import convFusedWgsl from '../shaders/vfg_conv_fused.wgsl';
import attnWgsl from '../shaders/vfg_attn.wgsl';
import ffnWgsl from '../shaders/vfg_ffn.wgsl';
import d2sWgsl from '../shaders/vfg_d2s.wgsl';
import uncertaintyWgsl from '../shaders/vfg_uncertainty.wgsl';
import warpWgsl from '../shaders/vfg_warp.wgsl';
import { preprocess } from './shader_source';

export interface VfgConvSpec {
  cIn4: number;
  cOut4: number;
  stride: 1 | 2;
  hasPrelu: boolean;
}

export interface VfgConvLayout {
  tileW: number;
  tileH: number;
  k4Chunk: number;
  haloW: number;
  haloH: number;
  wgMemBytes: number;
}

/**
 * Choose workgroup tile size for 3x3 conv so input halo fits comfortably
 * inside <= 12 KB of Apple Silicon workgroup memory for high occupancy.
 */
export function selectVfgConvLayout(spec: VfgConvSpec): VfgConvLayout {
  let tileW = 8;
  let tileH = 8;
  let haloW = tileW * spec.stride + 2;
  let haloH = tileH * spec.stride + 2;
  let wgMemBytes = haloW * haloH * spec.cIn4 * 8;
  if (wgMemBytes > 12_288) {
    tileW = 4;
    tileH = 4;
    haloW = tileW * spec.stride + 2;
    haloH = tileH * spec.stride + 2;
    wgMemBytes = haloW * haloH * spec.cIn4 * 8;
  }
  const k4Chunk = Math.min(spec.cOut4, 4);
  return { tileW, tileH, k4Chunk, haloW, haloH, wgMemBytes };
}

function u32Consts(consts: Record<string, number>): string {
  return Object.entries(consts)
    .map(([k, v]) => `const ${k}: u32 = ${v}u;`)
    .join('\n');
}

export function buildVfgDownscaleShader(): string {
  return `enable f16;\n${downscaleWgsl}`;
}

export function buildVfgConvShader(spec: VfgConvSpec): { code: string; layout: VfgConvLayout } {
  const layout = selectVfgConvLayout(spec);
  const header = [
    'enable f16;',
    u32Consts({
      C_IN_4: spec.cIn4,
      C_OUT_4: spec.cOut4,
      STRIDE: spec.stride,
      TILE_W: layout.tileW,
      TILE_H: layout.tileH,
      K4_CHUNK: layout.k4Chunk,
      HALO_W: layout.haloW,
      HALO_H: layout.haloH,
    }),
  ].join('\n');
  const body = preprocess(convWgsl, { HAS_PRELU: spec.hasPrelu });
  return { code: `${header}\n${body}`, layout };
}

export function buildVfgConvFusedShader(): string {
  return `enable f16;\n${convFusedWgsl}`;
}

export function buildVfgAttnShader(dim: 64 | 128): string {
  const numHeads = dim === 64 ? 2 : 4;
  const header = [
    'enable f16;',
    u32Consts({
      DIM: dim,
      DIM4: dim / 4,
      NUM_HEADS: numHeads,
      HEAD_GROUPS: numHeads / 2,
    }),
  ].join('\n');
  return `${header}\n${attnWgsl}`;
}

export function buildVfgFfnShader(dim: 64 | 128): string {
  const dim4 = dim / 4;
  const hidden4 = dim; // 4 * dim / 4
  const header = [
    'enable f16;',
    u32Consts({
      DIM: dim,
      DIM4: dim4,
      HIDDEN4: hidden4,
      O4_PER_T: dim4 / 8,
    }),
  ].join('\n');
  return `${header}\n${ffnWgsl}`;
}

export function buildVfgD2sShader(): string {
  return `enable f16;\n${d2sWgsl}`;
}

export function buildVfgUncertaintyShader(): string {
  return `enable f16;\n${uncertaintyWgsl}`;
}

/** `format` is the storage format of the warped picture. */
export function buildVfgWarpShader(format: GPUTextureFormat = 'rgba16float'): string {
  return `enable f16;\n${warpWgsl.replace('FORMAT', format)}`;
}
