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
    make host-models ARGS="--precisions int8"       without the FP16 form of the VSR networks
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
INT8 = ROOT / 'Host/int8'
# Part of every file name. Change it together with FORMAT in Host/main.swift.
FORMAT = 'c3'
MODELS = ['streaming-low', 'streaming-medium', 'low', 'medium', 'highbitrate-low', 'highbitrate-medium', 'high']
# 16:9, 4:3, 2.35:1, 2:1 and vertical sources of the sizes video sites serve.
SIZES = ['640x360', '854x480', '960x540', '1280x720', '1920x1080',
         '480x360', '640x480', '960x720', '1440x1080',
         '1280x544', '1920x816', '1280x640', '1920x960',
         '360x640', '480x854', '720x1280', '1080x1920']
# Above this many pixels High with FP16 is too slow for 30 fps and takes minutes to specialize.
# HIGH_FP16_PIXELS in native_ane.ts repeats the limit for its error text.
HIGH_FP16_LIMIT = 1280 * 736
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

def vsr_fp16(bundle, width, height):
    """The network of the bundle as it is, in FP16."""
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


def vsr_int8(bundle, width, height):
    """The network with 8-bit weights and activations, which takes about half of the FP16 time.
    tools/int8/train_int8.py fits its parameters to the FP16 network. The first block, the head and the
    terms of all additions stay in FP16: that costs a fifth of the time and takes away a third of the error.

    These rules keep the Neural Engine on its fast path:
      - one scale for both inputs and the output of a concatenation
      - zero point 0 for tensors that are upsampled, whose scale is repeated after it
      - the last upsampling is a convolution with a pixel shuffle
      - no tensor is quantised with two scales, because the compiler gives both results the first one
    """
    model = bundle.info['model']
    unfolded = model == 'high'
    z = dict(np.load(INT8 / f'{model}.npz'))
    if str(z['bundle']) != bundle.digest:
        raise ValueError(f'the 8-bit parameters of {model} belong to another bundle')
    h, w = height // 2, width // 2

    def quantized(x, name):
        if f'as/{name}' not in z:
            return x
        scale, zero = half(z[f'as/{name}']), np.int8(z[f'az/{name}'])
        x = mb.quantize(input=x, scale=scale, zero_point=zero, output_dtype='int8')
        return mb.dequantize(input=x, scale=scale, zero_point=zero)

    def conv(x, layer, op, elu=True):
        key = f'{layer}/weight/{op}'
        if f'f/{key}' in z:
            weight = z[f'f/{key}']
        else:
            weight = mb.constexpr_blockwise_shift_scale(data=z[f'q/{key}'], scale=z[f's/{key}'].reshape(-1, 1, 1, 1))
        bias = f'b/{layer}/bias/{op}'
        y = mb.conv(x=x, weight=weight, **pad(weight.shape[2] // 2), **({'bias': z[bias]} if bias in z else {}))
        return quantized(mb.elu(x=y, alpha=1.0) if elu else y, f'{layer}.{op}')

    def block(x, layer):
        y = conv(conv(x, layer, '3x3_0'), layer, '3x3_1')
        return quantized(mb.add(x=y, y=conv(x, layer, '1x1', elu=False)), f'{layer}.out')

    @program((1, 6, h, w))
    def net(ycc):
        x = mb.dequantize(input=ycc, scale=half(1))
        if unfolded:
            # RGB in [-1, 1] per colour. The first block works on single pixels of the source.
            weight, offset = np.zeros((12, 6, 1, 1)), np.zeros(12)
            for phase in range(4):
                for c in range(3):
                    weight[c * 4 + phase, phase] = TO_RGB[c, 0] * 2 / 255
                    weight[c * 4 + phase, 4:, 0, 0] = TO_RGB[c, 1:] * 2 / 255
                    offset[c * 4 + phase] = TO_RGB[c, 0] * 2 * 128 / 255 - 1
            x = mb.conv(x=x, weight=weight.astype(half), bias=offset.astype(half))
            x = mb.pixel_shuffle(x=x, upscale_factor=2)
        # In the other models the first convolutions contain the colour matrix.
        skips = []
        for i in range(4):
            skips.append(block(x, f'rb{i}'))
            x = mb.avg_pool(x=skips[-1], kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
            x = quantized(x, f'pool{i}')
        x, below = block(x, 'rb4'), 'rb4.out'
        for j in range(4):
            if j == 3:
                x = mb.pixel_shuffle(x=conv(x, 'tb3', '3x3_u4'), upscale_factor=2)
                x = quantized(x, 'tb3.3x3_u4')
            else:
                x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
                x = conv(quantized(x, below), f'tb{j}', '3x3_u')
            x = quantized(mb.concat(values=[x, skips[3 - j]], axis=1), f'cat{j}')
            x, below = block(x, f'tb{j}'), f'tb{j}.out'
        # The head adds tanh(z) / 2 to the baseline. One projection to the 24 output channels replaces
        # the colour mix after tanh, which is nearly linear for these residuals.
        x = conv(x, 'sr', '3x3')
        if unfolded:
            x = mb.pixel_unshuffle(x=x, downscale_factor=np.uint32(2))
        x = mb.tanh(x=conv(x, 'out', '1x1', elu=False))
        return mb.quantize(input=x, scale=half(1 / 127.5), output_dtype='int8', name='residual')

    return convert(net, [('residual', np.int8)])


# --- TrueHDR debander ----------------------------------------------------------------------------

def deband(bundle, width, height):
    params = {(t['layer'], t['kind']): bundle.read(t, 'physical_shape').astype(np.float32)
              for t in bundle.info['tensors'].values() if t.get('kind') in ('weight', 'bias')}

    @program((1, 12, height // 2, width // 2))
    def net(rgb):
        # v * 255 / 256 is exact in FP16, the first weights contain the rest of the scale.
        x = mb.dequantize(input=rgb, scale=half(1 / 256), zero_point=np.int8(-128))
        for i in range(3):
            if i == 2:
                x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
            weight = params[f'conv{i}', 'weight'].transpose(0, 3, 1, 2)
            if i == 0:
                weight = weight[:, [c for c in range(16) if c % 4 != 3]] * (256 / 255)
            x = mb.conv(x=x, weight=np.ascontiguousarray(weight).astype(half), bias=params[f'conv{i}', 'bias'].astype(half), pad_type='same')
            x = mb.leaky_relu(x=x, alpha=half(.1))
            if i == 0:
                x = mb.max_pool(x=x, kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
        # The last upsampling and its convolution as one that returns the four phases of the full resolution.
        source = params['conv3', 'weight'].transpose(0, 3, 1, 2)
        weight = np.zeros((4, 8, 32, 3, 3), np.float32)
        for oy, ox, r, c in np.ndindex(2, 2, 3, 3):
            weight[oy * 2 + ox, :, :, (oy + r - 1) // 2 + 1, (ox + c - 1) // 2 + 1] += source[:, :, r, c]
        x = mb.conv(x=x, weight=weight.reshape(32, 32, 3, 3).astype(half), bias=np.tile(params['conv3', 'bias'], 4).astype(half), **pad(1))
        x = mb.clip(x=x, alpha=half(0), beta=half(1))
        # Thermometer code: the radius counts levels 1 to 7, the weight counts all eight.
        weight = np.zeros((2, 4, 4, 8), half)
        for phase in range(4):
            weight[0, phase, phase, 1:] = 18
            weight[1, phase, phase] = 15
        x = mb.pixel_shuffle(x=mb.conv(x=x, weight=weight.reshape(8, 32, 1, 1)), upscale_factor=2)
        return mb.quantize(input=x, scale=half(1), output_dtype='int8', name='mask')

    return convert(net, [('mask', np.int8)])


# --- FGX_Small -----------------------------------------------------------------------------------

def flow(bundle, width, height):
    def tensor(name):
        return bundle.read(bundle.info['tensors'][name], 'logical_shape')

    def conv(x, weight, bias, stride=1, slope=None):
        # x is a map or a pair of a map and the gains of its channels, which go into the weights.
        # PReLU is max(y, slope y). As an operation of its own it takes longer on the Neural Engine
        # than the convolution, so the convolution returns both arguments. A channel with a slope
        # over 1 is -slope max(-y, -y / slope).
        x, gain = x if isinstance(x, tuple) else (x, np.ones(weight.shape[1]))
        weight, bias = weight * gain[:, None, None], bias.astype(np.float64)
        if slope is not None:
            steep, slope = slope > 1, slope.astype(np.float64)
            sign = np.where(steep, -1, 1)
            both = np.concatenate([sign, np.where(steep, -1 / np.where(steep, slope, 1), slope)])
            weight, bias = np.tile(weight, (2, 1, 1, 1)) * both[:, None, None, None], np.tile(bias, 2) * both
        y = mb.conv(x=x, weight=weight.astype(half), bias=bias.astype(half), strides=[stride] * 2, **pad(weight.shape[2] // 2))
        if slope is None:
            return y
        first, second = mb.split(x=y, num_splits=2, axis=1)
        return mb.maximum(x=first, y=second), np.where(steep, -slope, 1)

    def params(name, prelu=None):
        found = [tensor(name + '_weight'), tensor(name + '_bias')]
        return found + [tensor(prelu + '_weight')] if prelu else found

    def linear(x, name):
        weight = tensor(name + '_weight')
        return mb.conv(x=x, weight=weight.reshape(*weight.shape, 1, 1), bias=tensor(name + '_bias'))

    def normalised(x, dim):
        # x / rms(x) / sqrt(dim) * 16. A convolution adds up the squares faster than reduce_sum, and
        # its scale keeps the sum inside FP16.
        total = mb.conv(x=mb.mul(x=x, y=x), weight=np.full((1, dim, 1, 1), 2 ** -8, half))
        return mb.mul(x=x, y=mb.rsqrt(x=total, epsilon=half(2 ** -21)))

    def attention_block(x, h, w, dim, heads, shift, name):
        # Windows start shift pixels outside the picture and end with the first one that covers it.
        padded_h, padded_w = ((n + shift + 7) // 8 * 8 for n in (h, w))
        rows, columns = padded_h // 8, padded_w // 8
        n = rows * columns
        crop = (padded_h, padded_w) != (h, w)
        y = normalised(x, dim)
        if crop:
            y = mb.pad(x=y, pad=[shift, padded_h - h - shift, shift, padded_w - w - shift], mode='replicate')

        # [1, channels, windows, 64 tokens]. Only the keys need another layout.
        y = mb.transpose(x=mb.reshape(x=y, shape=[dim * rows, 8, columns, 8]), perm=[0, 2, 1, 3])
        y = mb.reshape(x=y, shape=[1, dim, n, 64])
        # Without an operation between the reshape and the convolutions the network takes 1.9 times as long.
        y = mb.mul(x=y, y=half(.5))

        # The network's exponential is 2^(32 u (c - u^2)) with linear segments between powers of two,
        # for |u| up to .55615. A sin(k u) is as close to its exponent (rms .065 for a range of -11 to
        # 11) as the smooth curve and needs no product. Queries and keys carry half of the scale each.
        # The weights reach 2^11, so their sum and the values are scaled by 1/64.
        amplitude, k = 11.037, 2.710
        scale = 0.097223173358222 / np.sqrt(32) * k
        weight = tensor(name + '_window_attention_to_qkv_weight').astype(np.float32) * tensor(name + '_window_norm_norm_weight').astype(np.float32)
        q, key, value = (mb.conv(x=y, weight=(part * np.sqrt(dim) / 8 * gain).astype(half).reshape(dim, dim, 1, 1))
                         for part, gain in zip(np.split(weight, 3), (np.sqrt(scale), np.sqrt(scale), 1 / 64)))
        key = mb.transpose(x=key, perm=[0, 3, 2, 1])
        position = tensor(name + '_window_attention_pos_embedding').astype(np.float32) * .5 * np.sqrt(32) * scale
        position = position.astype(half).reshape(heads, 64, 64).transpose(0, 2, 1)[:, None, :, None, :]
        out = []
        for q, key, value, offset in zip(mb.split(x=q, num_splits=heads, axis=1), mb.split(x=key, num_splits=heads, axis=3),
                                         mb.split(x=value, num_splits=heads, axis=1), position):
            v = mb.add(x=mb.einsum(values=(key, q), equation='nchw,nwhu->nchu'), y=offset)     # [1, keys, windows, queries]
            v = mb.sin(x=mb.clip(x=v, alpha=half(-np.pi / 2), beta=half(np.pi / 2)))
            p = mb.exp2(x=mb.mul(x=v, y=half(amplitude)))
            total = mb.conv(x=p, weight=np.full((1, 64, 1, 1), 1 / 64, half))
            y = mb.einsum(values=(value, p), equation='nchw,nwhu->nchu')
            out.append(mb.mul(x=y, y=mb.inverse(x=total, epsilon=half(1e-5))))
        y = linear(mb.concat(values=out, axis=1), name + '_window_attention_to_out')
        y = mb.transpose(x=mb.reshape(x=y, shape=[dim * rows, columns, 8, 8]), perm=[0, 2, 1, 3])
        y = mb.reshape(x=y, shape=[1, dim, padded_h, padded_w])
        if crop:
            y = mb.slice_by_index(x=y, begin=[0, 0, shift, shift], end=[1, dim, shift + h, shift + w])
        x = mb.add(x=y, y=x)

        weight = tensor(name + '_feed_forward_net_0_weight').astype(np.float32) * tensor(name + '_ff_norm_norm_weight').astype(np.float32)
        y = mb.conv(x=normalised(x, dim), weight=(weight * np.sqrt(dim) / 16).astype(half).reshape(4 * dim, dim, 1, 1),
                    bias=tensor(name + '_feed_forward_net_0_bias'))
        u = mb.clip(x=y, alpha=half(-2), beta=half(2))
        gate = mb.mul(x=u, y=mb.sub(x=half(.412109375), y=mb.mul(x=mb.abs(x=u), y=half(.0810546875))))
        y = mb.mul(x=y, y=mb.add(x=gate, y=half(.5)))
        return mb.add(x=linear(y, name + '_feed_forward_net_2'), y=x)

    def folded(weight, stride):
        # A 3x3 convolution of a picture as one of its 2x2 unshuffled map, with an unshuffled result for stride 1.
        n = 2 // stride
        out = np.zeros((weight.shape[0], n * n, weight.shape[1], 4, 3, 3))
        for oy, ox, r, c in np.ndindex(n, n, 3, 3):
            y, x = stride * oy + r - 1, stride * ox + c - 1
            out[:, oy * n + ox, :, y % 2 * 2 + x % 2, y // 2 + 1, x // 2 + 1] = weight[:, :, r, c]
        return out.reshape(weight.shape[0] * n * n, -1, 3, 3)

    def taps(first, dilations, unit):
        # The dilated 3x3 patch embeddings of one level as one dense kernel, on its unit x unit unshuffled map.
        # The Neural Engine is slow at their strides 4 and 8. Half the stride costs less, the projection skips.
        reach = -(-max(dilations) // unit)
        weights = [tensor(f'{BONE}patch_embed4_layers_{first + i}_weight') for i in range(len(dilations))]
        out = np.zeros((8 * len(dilations), weights[0].shape[1], unit * unit, 2 * reach + 1, 2 * reach + 1))
        for i, d in enumerate(dilations):
            for r, c in np.ndindex(3, 3):
                y, x = (r - 1) * d, (c - 1) * d
                out[i * 8:i * 8 + 8, :, y % unit * unit + x % unit, y // unit + reach, x // unit + reach] = weights[i][:, :, r, c]
        bias = np.concatenate([tensor(f'{BONE}patch_embed4_layers_{first + i}_bias') for i in range(len(dilations))])
        return out.reshape(len(out), -1, *out.shape[3:]), bias

    BONE = 'feature_bone_'
    h, w = height, width

    @program((1, 6, h, w), (1, 6, h // 4, w // 4))
    def net(pair, small):
        def unit(x):
            return mb.dequantize(input=x, scale=half(1 / 255), zero_point=np.int8(-128))
        # Level 1 runs on the 2x2 unshuffled picture.
        x = mb.pixel_unshuffle(x=unit(pair), downscale_factor=np.uint32(2))
        for i in (0, 2):
            weight, bias, slope = params(f'{BONE}block1_conv_{i}', f'{BONE}block1_conv_{i + 1}')
            x = conv(x, folded(weight, 1), np.repeat(bias, 4), slope=np.repeat(slope, 4))
        parts = [conv(x, *taps(3, (1, 2, 3, 4), 2), stride=2)]
        for level in (2, 3):
            weight, bias, slope = params(f'{BONE}patch_embed{level}_0', f'{BONE}patch_embed{level}_1')
            x = conv(x, folded(weight, 2), bias, slope=slope) if level == 2 else conv(x, weight, bias, 2, slope)
            for i in (0, 2):
                weight, bias, slope = params(f'{BONE}block{level}_conv_{i}', f'{BONE}block{level}_conv_{i + 1}')
                x = conv(x, weight, bias, slope=slope)
            if level == 2:
                parts.append(conv(x, *taps(1, (1, 2), 1), stride=2))
        # The patch embedding of level 3 and the projection of all of them in one convolution.
        # Channels: 32 of level 1, 16 of level 2, 32 of level 3. The projection takes 8 of level 3, 16, 32.
        proj, bias = params(f'{BONE}patch_embed4_proj')
        proj, last = proj[:, :, 0, 0].astype(np.float64), params(f'{BONE}patch_embed4_layers_0')
        weight = np.zeros((64, 80, 3, 3))
        weight[:, :32, 1, 1], weight[:, 32:48, 1, 1] = proj[:, 24:], proj[:, 8:24]
        weight[:, 48:] = np.einsum('po,oihw->pihw', proj[:, :8], last[0])
        x, gain = x
        x = conv((mb.concat(values=[*parts, x], axis=1), np.concatenate([np.ones(48), gain])), weight, bias + proj[:, :8] @ last[1], 2)
        for i in range(4):
            x = attention_block(x, h // 8, w // 8, 64, 2, i % 2 * 4, f'{BONE}block4_block_{i}')
        x = conv(x, *params(f'{BONE}patch_embed5_proj'), stride=2)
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
        for i in (0, 1):
            weight, bias, slope = params(f'block_0_conv_{i}_0', f'block_0_conv_{i}_1')
            x = conv(x, weight, bias, slope=slope)
        return mb.identity(x=conv(x, *params('block_0_conv_2_0')), name='flow')

    return convert(net, [('flow', half)])


# -------------------------------------------------------------------------------------------------

PARTS = {
    'vsr-int8': (vsr_int8, lambda name: (f'{name}_manifest.json', f'{name}.bin')),
    'vsr-fp16': (vsr_fp16, lambda name: (f'{name}_manifest.json', f'{name}.bin')),
    'deband': (deband, lambda name: ('truehdr-deband.json', 'truehdr-deband.bin')),
    'flow': (flow, lambda name: ('vfg-small.json', 'vfg-small.bin')),
}


def compile_package(package, compiled):
    """Uses the CoreML framework where coremlcompiler is missing: only the full Xcode includes it."""
    if subprocess.run(['xcrun', '-f', 'coremlcompiler'], capture_output=True).returncode == 0:
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(package), str(compiled.parent)], check=True, stdout=subprocess.DEVNULL)
    else:
        ct.utils.compile_model(str(package), str(compiled))


def export(job):
    part, name, width, height = job
    build, files = PARTS[part]
    bundle = Bundle(*files(name))
    stem = f'{FORMAT}-{name}{"-fp16" * (part == "vsr-fp16")}_{width}x{height}_{bundle.digest}'
    compiled, fitted = OUT / f'{stem}.mlmodelc', INT8 / f'{name}.npz'
    if compiled.is_dir():
        # The name holds the digest of the bundle, but not that of the 8-bit parameters.
        if part != 'vsr-int8' or fitted.stat().st_mtime < compiled.stat().st_mtime:
            return f'{stem} is up to date'
        shutil.rmtree(compiled)
    package = OUT / f'{stem}.mlpackage'
    build(bundle, width, height).save(str(package))
    compile_package(package, compiled)
    shutil.rmtree(package)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', default=','.join(SIZES), help='source sizes of the VSR networks')
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--precisions', default='int8,fp16', help='of the VSR networks')
    parser.add_argument('--parts', default='vsr,deband,flow')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    parts = args.parts.split(',')
    jobs = []
    if 'vsr' in parts:
        for name in args.models.split(','):
            for size in args.sizes.split(','):
                width, height = ((int(n) + 31) // 32 * 32 for n in size.split('x'))
                for precision in args.precisions.split(','):
                    if (name, precision) != ('high', 'fp16') or width * height <= HIGH_FP16_LIMIT:
                        jobs.append((f'vsr-{precision}', name, width, height))
    for part, sizes in (('deband', DEBAND_SIZES), ('flow', FLOW_SIZES)):
        if part in parts:
            jobs += [(part, part, *map(int, size.split('x'))) for size in sizes]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(export, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    main()
