"""Exports the Core ML networks of the host from the weights bundled with the extension.

Every network takes and returns 8-bit tensors, so that little data crosses the process boundary:

    vsr     [1, 6, H/2, W/2]   4 luma phases, Cb and Cr of the source   int8 = 255 v - 128 (luma),
            [1, 24, H/2, W/2]  residual of the 2x picture: 16 luma phases,     255 v (chroma)
                               4 Cb and 4 Cr phases at half resolution
    deband  [1, 12, h/2, w/2]  folded RGB of the 540-line picture       int8 = 255 v - 128
            [1, 2, h, w]       radius * 18 and weight * 15 of the TrueHDR debander
    flow    [1, 6, h, w]       previous and current RGB of the 540-line picture, 255 v - 128
            [1, 6, h/4, w/4]   the same pair at the flow resolution
            [1, 12, h/4, w/4]  FP16 flows and blend logits of FGX_Small

W x H is the source size rounded up to 32. The host pads a smaller source into the smallest
installed network that contains it. YCbCr is BT.709 full range and only a transport format.

    make host-models                     every size below
    make host-models ARGS="--sizes 1920x1080 --models streaming-medium --parts vsr"
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/host'
WEIGHTS = ROOT.parent / 'extension/public/weights'
# Part of every file name. Change it together with FORMAT in Host/main.swift.
FORMAT = 'c2'
MODELS = ['streaming-low', 'streaming-medium', 'low', 'medium', 'highbitrate-low', 'highbitrate-medium', 'high']
# 16:9, 4:3, 2.35:1, 2:1 and vertical sources of the sizes video sites serve.
SIZES = ['640x360', '854x480', '960x540', '1280x720', '1920x1080',
         '480x360', '640x480', '960x720', '1440x1080',
         '1280x544', '1920x816', '1280x640', '1920x960',
         '360x640', '480x854', '720x1280', '1080x1920']
# High needs more than a 30 fps frame time above this many pixels.
HIGH_LIMIT = 1280 * 736
DEBAND_SIZES = ['960x544', '736x544', '1280x544', '1088x544', '544x960']
FLOW_SIZES = ['960x544', '864x480', '640x368', '720x544', '544x960']
half = np.float16

KR, KB = .2126, .0722
KG = 1 - KR - KB
TO_YCC = np.array([[KR, KG, KB],
                   [-KR / (2 * (1 - KB)), -KG / (2 * (1 - KB)), .5],
                   [.5, -KG / (2 * (1 - KR)), -KB / (2 * (1 - KR))]])
TO_RGB = np.linalg.inv(TO_YCC)


class Bundle:
    def __init__(self, manifest, data):
        self.info = json.loads((WEIGHTS / manifest).read_text())
        self.data = (WEIGHTS / data).read_bytes()
        self.digest = hashlib.sha256(self.data).hexdigest()
        if self.digest != self.info.get('bundle_sha256', self.digest):
            raise ValueError(f'{data} does not match its manifest')

    def read(self, t, shape):
        a = np.frombuffer(self.data, '<f2', t['size'] // 2, t['offset']).reshape(t[shape])
        if not np.isfinite(a).all():
            raise ValueError('non-finite weights')
        return a


def convert(program, outputs):
    return ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                      minimum_deployment_target=ct.target.macOS26, skip_model_load=True,
                      outputs=[ct.TensorType(name=name, dtype=dtype) for name, dtype in outputs])


def program(*shapes):
    specs = [mb.TensorSpec(shape=s, dtype=types.int8) for s in shapes]
    return mb.program(input_specs=specs, opset_version=ct.target.macOS26)


def pad(n):
    return dict(pad_type='custom', pad=[n] * 4)


# --- VSR -----------------------------------------------------------------------------------------

def vsr(bundle, width, height):
    info = bundle.info
    tensors = {(t['layer'], t['kind'], t['op']): t for t in info['tensors'].values()}
    unfolded = info['model'] == 'high'
    h, w = height // 2, width // 2

    def conv(x, layer, op, elu=True, bias=True, channels=None):
        weight = bundle.read(tensors[layer, 'weight', op], 'physical_shape').transpose(0, 3, 1, 2)
        if channels:
            weight = weight[:, channels]
        extra = {'bias': bundle.read(tensors[layer, 'bias', op], 'physical_shape').reshape(-1)} if bias else {}
        y = mb.conv(x=x, weight=np.ascontiguousarray(weight), **pad(weight.shape[2] // 2), **extra)
        return mb.elu(x=y, alpha=1.0) if elu else y

    def block(x, layer, channels=None):
        y = conv(conv(x, layer, '3x3_0', channels=channels), layer, '3x3_1')
        return mb.add(x=y, y=conv(x, layer, '1x1', elu=False, bias=False, channels=channels))

    @program((1, 6, h, w))
    def net(ycc):
        # RGB in [-1, 1]: interleaved per phase for the folded models, per colour for High.
        weight, offset = np.zeros((12, 6, 1, 1)), np.zeros(12)
        for phase in range(4):
            for c in range(3):
                k = c * 4 + phase if unfolded else phase * 3 + c
                weight[k, phase] = TO_RGB[c, 0] * 2 / 255
                weight[k, 4:, 0, 0] = TO_RGB[c, 1:] * 2 / 255
                offset[k] = TO_RGB[c, 0] * 2 * 128 / 255 - 1
        x = mb.dequantize(input=ycc, scale=half(1))
        x = mb.conv(x=x, weight=weight.astype(half), bias=offset.astype(half))
        if unfolded:
            x = mb.pixel_shuffle(x=x, upscale_factor=2)
        # The fourth channel of each source pixel is always zero.
        first = [0, 1, 2] if unfolded else [i for i in range(16) if i % 4 != 3]
        skips = []
        for i in range(4):
            skips.append(block(x, f'rb{i}', first if i == 0 else None))
            x = mb.avg_pool(x=skips[-1], kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
        x = block(x, 'rb4')
        for j in range(4):
            x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
            x = block(mb.concat(values=[conv(x, f'tb{j}', '3x3_u'), skips[3 - j]], axis=1), f'tb{j}')
        # The head adds T - 0.5 = tanh(z) / 2 to the baseline.
        x = mb.tanh(x=conv(conv(x, 'sr', '3x3'), 'sr', '1x1', elu=False))
        if unfolded:
            x = mb.pixel_unshuffle(x=x, downscale_factor=np.uint32(2))

        def index(c, y, x):
            return (c * 4 + (y & 1) * 2 + (x & 1)) * 4 + (y >> 1) * 2 + (x >> 1) if unfolded else c * 16 + y * 4 + x
        weight = np.zeros((24, 48, 1, 1))
        for y4 in range(4):
            for x4 in range(4):
                for c in range(3):
                    k = index(c, y4, x4)
                    weight[y4 * 4 + x4, k] = TO_YCC[0, c]
                    for a in (1, 2):
                        weight[12 + a * 4 + (y4 >> 1) * 2 + (x4 >> 1), k] = TO_YCC[a, c] / 4
        x = mb.conv(x=x, weight=(weight * 127.5).astype(half))
        return mb.quantize(input=x, scale=half(1), output_dtype='int8', name='residual')

    return convert(net, [('residual', np.int8)])


# --- TrueHDR debander ----------------------------------------------------------------------------

def deband(bundle, width, height):
    params = {(t['layer'], t['kind']): bundle.read(t, 'physical_shape')
              for t in bundle.info['tensors'].values() if t.get('kind') in ('weight', 'bias')}

    @program((1, 12, height // 2, width // 2))
    def net(rgb):
        x = mb.dequantize(input=rgb, scale=half(1))
        x = mb.add(x=mb.mul(x=x, y=half(1 / 255)), y=half(128 / 255))
        for i in range(4):
            if i >= 2:
                x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
            weight = params[f'conv{i}', 'weight'].transpose(0, 3, 1, 2)
            if i == 0:
                weight = weight[:, [c for c in range(16) if c % 4 != 3]]
            x = mb.conv(x=x, weight=np.ascontiguousarray(weight), bias=params[f'conv{i}', 'bias'], pad_type='same')
            if i < 3:
                x = mb.leaky_relu(x=x, alpha=half(.1))
            if i == 0:
                x = mb.max_pool(x=x, kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
        x = mb.clip(x=x, alpha=half(0), beta=half(1))
        # Thermometer code: the radius counts levels 1 to 7, the weight counts all eight.
        weight = np.zeros((2, 8, 1, 1), half)
        weight[0, 1:] = 18
        weight[1] = 15
        return mb.quantize(input=mb.conv(x=x, weight=weight), scale=half(1), output_dtype='int8', name='mask')

    return convert(net, [('mask', np.int8)])


# --- FGX_Small -----------------------------------------------------------------------------------

def flow(bundle, width, height):
    def tensor(name):
        return bundle.read(bundle.info['tensors'][name], 'logical_shape')

    def conv(x, name, stride=1, padding=1, prelu=None):
        y = mb.conv(x=x, weight=tensor(name + '_weight'), bias=tensor(name + '_bias'), strides=[stride] * 2, **pad(padding))
        return mb.prelu(x=y, alpha=tensor(prelu + '_weight')) if prelu else y

    def linear(x, name):
        weight = tensor(name + '_weight')
        return mb.conv(x=x, weight=weight.reshape(*weight.shape, 1, 1), bias=tensor(name + '_bias'))

    def norm_linear(x, norm, name, dim, bias=True, gain=1):
        # RMS norm and a projection, whose weights contain those of the norm and the output gain.
        # The sum of squares is taken at 1/16 scale to stay inside FP16.
        x = mb.mul(x=x, y=half(1 / 16))
        total = mb.reduce_sum(x=mb.mul(x=x, y=x), axes=[1], keep_dims=True)
        x = mb.mul(x=x, y=mb.rsqrt(x=total, epsilon=half(2 ** -21)))
        weight = tensor(name + '_weight').astype(np.float32) * tensor(norm + '_weight').astype(np.float32) * np.sqrt(dim) * gain
        extra = {'bias': tensor(name + '_bias')} if bias else {}
        return mb.conv(x=x, weight=weight.astype(half).reshape(*weight.shape, 1, 1), **extra)

    def attention_block(x, h, w, dim, heads, shift, name):
        padded_h, padded_w = ((n + 2 * shift + 7) // 8 * 8 for n in (h, w))
        rows, columns = padded_h // 8, padded_w // 8
        n = rows * columns
        crop = shift > 0 or (padded_h, padded_w) != (h, w)
        y = x
        if crop:
            y = mb.pad(x=x, pad=[shift, padded_h - h - shift, shift, padded_w - w - shift], mode='replicate')

        # The network's exponential is 2^(32 u (c - u^2)) with linear segments between powers of two.
        # Softmax of the smooth curve gives the same picture in fewer operations. In units of
        # v = k u with k^3 = 32 ln 2 it is v (c k^2 - v^2). Queries and keys carry half of the scale each.
        k = np.cbrt(32 * np.log(2))
        scale = 0.097223173358222 / np.sqrt(32) * k
        limit = half(.55615234375 * k)
        gain = np.repeat([np.sqrt(scale), np.sqrt(scale), 1], dim).reshape(-1, 1)
        y = norm_linear(y, name + '_window_norm_norm', name + '_window_attention_to_qkv', dim, bias=False, gain=gain)

        # [1, windows, 64 tokens, channels]. On the Neural Engine these two transposes and one small
        # product per head take a third less time than pixel_unshuffle and one product of all heads.
        y = mb.transpose(x=mb.reshape(x=y, shape=[3 * dim * rows, 8, columns, 8]), perm=[0, 2, 1, 3])
        y = mb.transpose(x=mb.reshape(x=y, shape=[1, 3 * dim, n, 64]), perm=[0, 2, 3, 1])
        qkv = mb.split(x=y, num_splits=3 * heads, axis=3)
        position = tensor(name + '_window_attention_pos_embedding').astype(np.float32) * .5 * np.sqrt(32) * scale
        position = position.astype(half).reshape(heads, 1, 1, 64, 64)
        out = []
        for q, key, value, offset in zip(qkv[:heads], qkv[heads:2 * heads], qkv[2 * heads:], position):
            v = mb.clip(x=mb.add(x=mb.matmul(x=q, y=key, transpose_y=True), y=offset), alpha=-limit, beta=limit)
            scores = mb.mul(x=v, y=mb.sub(x=half(.92724609375 * k * k), y=mb.mul(x=v, y=v)))
            out.append(mb.matmul(x=mb.softmax(x=scores, axis=-1), y=value))
        y = mb.reshape(x=mb.concat(values=out, axis=3), shape=[rows, columns, 8, 8 * dim])
        y = mb.reshape(x=mb.transpose(x=y, perm=[0, 2, 1, 3]), shape=[1, padded_h, padded_w, dim])
        y = linear(mb.transpose(x=y, perm=[0, 3, 1, 2]), name + '_window_attention_to_out')
        if crop:
            y = mb.slice_by_index(x=y, begin=[0, 0, shift, shift], end=[1, dim, shift + h, shift + w])
        x = mb.add(x=y, y=x)

        y = norm_linear(x, name + '_ff_norm_norm', name + '_feed_forward_net_0', dim)
        u = mb.clip(x=y, alpha=half(-2), beta=half(2))
        gate = mb.mul(x=u, y=mb.sub(x=half(.412109375), y=mb.mul(x=mb.abs(x=u), y=half(.0810546875))))
        y = mb.mul(x=y, y=mb.add(x=gate, y=half(.5)))
        return mb.add(x=linear(y, name + '_feed_forward_net_2'), y=x)

    def dilated(x, channels, first, dilations, unit):
        # The Neural Engine takes neither stride 8 nor a dilated stride 4. Taps at 2 unit i +- d
        # are taps of a 3x3 kernel with stride 2 on the unit x unit unshuffled map.
        weight = np.zeros((8 * len(dilations), channels * unit * unit, 3, 3), half)
        bias = np.concatenate([tensor(f'{BONE}patch_embed4_layers_{first + i}_bias') for i in range(len(dilations))])
        for i, d in enumerate(dilations):
            source = tensor(f'{BONE}patch_embed4_layers_{first + i}_weight')
            for r in range(3):
                for c in range(3):
                    y, x_ = (r - 1) * d, (c - 1) * d
                    for k in range(channels):
                        weight[i * 8:i * 8 + 8, k * unit * unit + (y % unit) * unit + x_ % unit, y // unit + 1, x_ // unit + 1] = source[:, k, r, c]
        return mb.conv(x=mb.pixel_unshuffle(x=x, downscale_factor=np.uint32(unit)), weight=weight, bias=bias, strides=[2, 2], **pad(1))

    BONE = 'feature_bone_'
    h, w = height, width

    @program((1, 6, h, w), (1, 6, h // 4, w // 4))
    def net(pair, small):
        def unit(x):
            return mb.dequantize(input=x, scale=half(1 / 255), zero_point=np.int8(-128))
        x, levels = unit(pair), []
        for level in (1, 2, 3):
            if level > 1:
                x = conv(x, f'{BONE}patch_embed{level}_0', stride=2, prelu=f'{BONE}patch_embed{level}_1')
            for i in (0, 2):
                x = conv(x, f'{BONE}block{level}_conv_{i}', prelu=f'{BONE}block{level}_conv_{i + 1}')
            levels.append(x)
        x = mb.concat(values=[conv(levels[2], f'{BONE}patch_embed4_layers_0', stride=2),
                              dilated(levels[1], 16, 1, (1, 2), 2),
                              dilated(levels[0], 8, 3, (1, 2, 3, 4), 4)], axis=1)
        x = conv(x, f'{BONE}patch_embed4_proj', padding=0)
        for i in range(4):
            x = attention_block(x, h // 8, w // 8, 64, 2, i % 2 * 4, f'{BONE}block4_block_{i}')
        x = conv(x, f'{BONE}patch_embed5_proj', stride=2)
        for i in range(4):
            x = attention_block(x, h // 16, w // 16, 128, 4, i % 2 * 4, f'{BONE}block5_block_{i}')
        # The network's 4x depth-to-space interleaves its bits. Sort them for pixel_shuffle.
        order = np.zeros((128, 128, 1, 1), half)
        for c in range(128):
            y, x_ = (c & 8) >> 3 | c & 2, (c & 4) >> 2 | (c & 1) << 1
            order[(c >> 4) * 16 + y * 4 + x_, c] = 1
        x = mb.pixel_shuffle(x=mb.conv(x=x, weight=order), upscale_factor=4)
        time = mb.fill(shape=[1, 1, h // 4, w // 4], value=half(.5))
        x = mb.concat(values=[x, unit(small), time], axis=1)
        x = conv(x, 'block_0_conv_0_0', prelu='block_0_conv_0_1')
        x = conv(x, 'block_0_conv_1_0', prelu='block_0_conv_1_1')
        return mb.identity(x=conv(x, 'block_0_conv_2_0'), name='flow')

    return convert(net, [('flow', half)])


# -------------------------------------------------------------------------------------------------

PARTS = {
    'vsr': (vsr, lambda name: (f'{name}_manifest.json', f'{name}.bin')),
    'deband': (deband, lambda name: ('truehdr-deband.json', 'truehdr-deband.bin')),
    'flow': (flow, lambda name: ('vfg-small.json', 'vfg-small.bin')),
}


def export(job):
    part, name, width, height = job
    build, files = PARTS[part]
    bundle = Bundle(*files(name))
    stem = f'{FORMAT}-{name}_{width}x{height}_{bundle.digest}'
    if (OUT / f'{stem}.mlmodelc').is_dir():
        return f'{stem} is up to date'
    package = OUT / f'{stem}.mlpackage'
    build(bundle, width, height).save(str(package))
    subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(package), str(OUT)], check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(package)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', default=','.join(SIZES), help='source sizes of the VSR networks')
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--parts', default='vsr,deband,flow')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    parts = args.parts.split(',')
    jobs = []
    if 'vsr' in parts:
        for name in args.models.split(','):
            for size in args.sizes.split(','):
                width, height = ((int(n) + 31) // 32 * 32 for n in size.split('x'))
                if name != 'high' or width * height <= HIGH_LIMIT:
                    jobs.append(('vsr', name, width, height))
    for part, sizes in (('deband', DEBAND_SIZES), ('flow', FLOW_SIZES)):
        if part in parts:
            jobs += [(part, part, *map(int, size.split('x'))) for size in sizes]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(export, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
