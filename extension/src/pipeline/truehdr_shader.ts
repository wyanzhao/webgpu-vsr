/**
 * WGSL specialisation and assembly for the NVIDIA TrueHDR 1.3 compute shaders:
 *   - 540p Flatten_DLDebander CNN (5 stages: preprocess, conv0+pool, conv1, conv2, conv3+post)
 *   - Fused 16-tap polar-jittered bilateral deband + DRTM + BT.2020->Display-P3 extended sRGB
 *
 * Every stage respects cross-browser WebGPU hardware limits:
 *   - <= 8 storage buffers per stage (max 4 in buffer-test mode, 3 in canvas production mode)
 *   - <= 4 storage textures per stage (max 1)
 *   - <= 16 KB workgroup shared memory per stage (max 9,856 B)
 */
import commonWgsl from '../shaders/common.wgsl';
import debanderWgsl from '../shaders/truehdr_debander.wgsl';
import drtmWgsl from '../shaders/truehdr_drtm.wgsl';
import { preprocess } from './shader_source';

export type TrueHdrSourceKind = 'texture' | 'texture2d';
export type TrueHdrOutputKind = 'canvas' | 'buffer';

export type TrueHdrDebandStage = 'preprocess' | 'conv0_pool' | 'conv1' | 'conv2' | 'conv3_post';

export type TrueHdrShaderSpec =
  | { kind: 'deband_preprocess'; source: TrueHdrSourceKind }
  | { kind: 'deband_cnn'; stage: Exclude<TrueHdrDebandStage, 'preprocess'> }
  | { kind: 'drtm'; source: TrueHdrSourceKind; output: TrueHdrOutputKind; deband: boolean };

function trueHdrSourceSnippet(source: TrueHdrSourceKind, binding: number): string {
  if (source === 'texture') {
    return `@group(0) @binding(${binding}) var SRC_TEX: texture_external;
fn src_rgb(x: i32, y: i32) -> vec3<f32> {
  return textureLoad(SRC_TEX, vec2<i32>(x, y)).rgb;
}`;
  }
  return `@group(0) @binding(${binding}) var SRC_TEX2D: texture_2d<f32>;
fn src_rgb(x: i32, y: i32) -> vec3<f32> {
  return textureLoad(SRC_TEX2D, vec2<i32>(x, y), 0).rgb;
}`;
}

export function trueHdrShaderKey(spec: TrueHdrShaderSpec): string {
  switch (spec.kind) {
    case 'deband_preprocess':
      return `truehdr-preprocess:${spec.source}`;
    case 'deband_cnn':
      return `truehdr-${spec.stage}`;
    case 'drtm':
      return `truehdr-drtm:${spec.source}:${spec.output}:${spec.deband ? 'deband' : 'nodeband'}`;
  }
}

export function buildTrueHdrShader(spec: TrueHdrShaderSpec): string {
  switch (spec.kind) {
    case 'deband_preprocess':
      return [
        'enable f16;',
        commonWgsl,
        trueHdrSourceSnippet(spec.source, 1),
        preprocess(debanderWgsl, {
          STAGE_PREPROCESS: true,
          STAGE_CONV0_POOL: false,
          STAGE_CONV1: false,
          STAGE_CONV2: false,
          STAGE_CONV3_POST: false,
        }),
      ].join('\n\n');

    case 'deband_cnn':
      return [
        'enable f16;',
        commonWgsl,
        preprocess(debanderWgsl, {
          STAGE_PREPROCESS: false,
          STAGE_CONV0_POOL: spec.stage === 'conv0_pool',
          STAGE_CONV1: spec.stage === 'conv1',
          STAGE_CONV2: spec.stage === 'conv2',
          STAGE_CONV3_POST: spec.stage === 'conv3_post',
        }),
      ].join('\n\n');

    case 'drtm':
      // DRTM runs purely in f32 (no f16 storage needed), keeping it compatible even without f16
      // when debanding is off, and avoiding any extra extension requirement.
      return [
        trueHdrSourceSnippet(spec.source, 1),
        preprocess(drtmWgsl, {
          OUT_CANVAS: spec.output === 'canvas',
          DEBAND: spec.deband,
        }),
      ].join('\n\n');
  }
}
