"""The VSR networks in torch, as the Neural Engine computes them, and the pictures they give.

Colours, tensors and layers are those of tools/export_host.py and extension/src/shaders."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
WEIGHTS = HERE.parents[2] / 'extension/public/weights'
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
MODELS = ['streaming-low', 'streaming-medium', 'low', 'medium', 'highbitrate-low', 'highbitrate-medium', 'high']

KR, KB = .2126, .0722
KG = 1 - KR - KB
YCC = np.array([[KR, KG, KB], [-KR / (2 * (1 - KB)), -KG / (2 * (1 - KB)), .5], [.5, -KG / (2 * (1 - KR)), -KB / (2 * (1 - KR))]])
RGB = np.linalg.inv(YCC)


def tensor(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)



def color(high):
    """RGB in [-1, 1] as matrix @ 8-bit input + offset, and the 24 output channels from the picture's 48.

    Low and Medium read the four pixels of a phase block as channels and write 4x4 pixels. High works
    at the source size, so its channels are grouped by colour, then by output pixel, then by phase."""
    to_rgb, offset, to_ycc = np.zeros((12, 6)), np.zeros(12), np.zeros((24, 48))
    for phase in range(4):
        for c in range(3):
            k = c * 4 + phase if high else phase * 3 + c
            to_rgb[k, phase] = RGB[c, 0] * 2 / 255
            to_rgb[k, 4:] = RGB[c, 1:] * 2 / 255
            offset[k] = RGB[c, 0] * 2 * 128 / 255 - 1
    for y, x, c in np.ndindex(4, 4, 3):
        k = (c * 4 + (y & 1) * 2 + (x & 1)) * 4 + (y >> 1) * 2 + (x >> 1) if high else c * 16 + y * 4 + x
        to_ycc[y * 4 + x, k] = YCC[0, c]
        for a in (1, 2):
            to_ycc[12 + a * 4 + (y >> 1) * 2 + (x >> 1), k] = YCC[a, c] / 4
    return to_rgb, offset, to_ycc


COLOR = {high: [tensor(a[:, :, None, None] if a.ndim == 2 else a) for a in color(high)] for high in (False, True)}


def load(model):
    """Weights of a bundle as {(layer, kind, op): OIHW array}, and its digest."""
    info = json.loads((WEIGHTS / f'{model}_manifest.json').read_text())
    data = (WEIGHTS / f'{model}.bin').read_bytes()
    out = {}
    for t in info['tensors'].values():
        a = np.frombuffer(data, '<f2', t['size'] // 2, t['offset']).reshape(t['physical_shape']).astype(np.float32)
        out[t['layer'], t['kind'], t['op']] = a.transpose(0, 3, 1, 2).copy() if t['kind'] == 'weight' else a.reshape(-1).copy()
    for op in ('3x3_0', '1x1'):     # the fourth channel of each source pixel is always zero
        used = [0, 1, 2] if model == 'high' else [i for i in range(16) if i % 4 != 3]
        out['rb0', 'weight', op] = out['rb0', 'weight', op][:, used]
    return out, info['bundle_sha256']


# The Neural Engine computes ELU and tanh with piecewise linear tables. This is their error on an
# M5 Max for x from -8 to 8 in steps of 1/4096, in units of 2^-15.
_table = np.load(HERE / 'activation_error.npz')
ELU_ERROR, TANH_ERROR = (tensor(_table[k] / 32768) for k in ('elu', 'tanh'))


def _error(x, table):
    return table[(x.detach() * 4096 + 32896).round().clamp(0, 65535).long()] * (x.detach().abs() < 8)


def elu(x):
    return F.elu(x) + _error(x, ELU_ERROR)


def tanh(x):
    return torch.tanh(x) + _error(x, TANH_ERROR)


def convolution(weights):
    def conv(x, layer, op):
        w = weights[layer, 'weight', op]
        return F.conv2d(x, w, weights.get((layer, 'bias', op)), padding=w.shape[2] // 2)
    return conv


def network(x, conv, high, quantized=lambda x, name: x, folded=False):
    """The residual before it is rounded to 8 bits. `folded` is the form of the 8-bit network, see vsr_int8() there."""
    to_rgb, offset, to_ycc = COLOR[high]
    def ce(x, layer, op):
        return quantized(elu(conv(x, layer, op)), f'{layer}.{op}')

    def block(x, layer):
        y = ce(ce(x, layer, '3x3_0'), layer, '3x3_1')
        return quantized(y + quantized(conv(x, layer, '1x1'), f'{layer}.1x1'), f'{layer}.out')
    if high or not folded:
        x = F.conv2d(x, to_rgb, offset)
    if high:
        x = F.pixel_shuffle(x, 2)
    skips = []
    for i in range(4):
        skips.append(block(x, f'rb{i}'))
        x = quantized(F.avg_pool2d(skips[-1], 2), f'pool{i}')
    x = block(x, 'rb4')
    for j in range(4):
        if folded and j == 3:
            x = F.pixel_shuffle(ce(x, 'tb3', '3x3_u4'), 2)
        else:
            x = ce(F.interpolate(x, scale_factor=2, mode='nearest'), f'tb{j}', '3x3_u')
        x = block(quantized(torch.cat([x, skips[3 - j]], 1), f'cat{j}'), f'tb{j}')
    x = ce(x, 'sr', '3x3')
    if folded:
        return 127.5 * tanh(conv(F.pixel_unshuffle(x, 2) if high else x, 'out', '1x1'))
    x = tanh(conv(x, 'sr', '1x1'))
    return F.conv2d(F.pixel_unshuffle(x, 2) if high else x, 127.5 * to_ycc)


def to_input(rgb):
    """[n, 3, h, w] picture in 0..255 -> 8-bit network input, padded to a multiple of 32."""
    a = F.pad(rgb, (0, -rgb.shape[3] % 32, 0, -rgb.shape[2] % 32), mode='replicate') / 255
    y = (a * tensor([KR, KG, KB]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    cb, cr = (F.avg_pool2d((a[:, k:k + 1] - y) / (2 * (1 - f)), 2) for k, f in ((2, KB), (0, KR)))
    chroma = torch.round(torch.clamp(torch.cat([cb, cr], 1) * 255, -127, 127))
    return torch.cat([torch.round(F.pixel_unshuffle(y, 2) * 255) - 128, chroma], 1)


def upscale(rgb):
    """The baseline to which the network adds its residual."""
    k = tensor([-0.03515625, 0.26171875, 0.87890625, -0.10546875])

    def axis(a):
        n, c, h, w = a.shape
        p = F.pad(a.reshape(n * c, 1, h, w), (0, 0, 2, 2), mode='replicate')
        even, odd = F.conv2d(p, k.view(1, 1, 4, 1)), F.conv2d(p, k.flip(0).view(1, 1, 4, 1))
        return torch.stack([even[:, :, :h], odd[:, :, 1:h + 1]], 3).reshape(n, c, 2 * h, w)
    return axis(axis(rgb).transpose(2, 3)).transpose(2, 3)


def to_picture(r):
    """[n, 24, h/2, w/2] residual -> [n, 3, 2h, 2w] RGB residual."""
    y = F.pixel_shuffle(r[:, :16], 4)
    m = torch.stack([F.pixel_shuffle(r[:, 16:20], 2)[:, 0], F.pixel_shuffle(r[:, 20:24], 2)[:, 0]], 1)
    p = F.pad(m, (1, 1, 1, 1), mode='replicate')
    n, _, h, w = m.shape
    phases = [(9 * m + 3 * (p[:, :, 2 * dy:h + 2 * dy, 1:-1] + p[:, :, 1:-1, 2 * dx:w + 2 * dx]) + p[:, :, 2 * dy:h + 2 * dy, 2 * dx:w + 2 * dx]) / 16
              for dy in (0, 1) for dx in (0, 1)]
    u = F.pixel_shuffle(torch.stack(phases, 2).reshape(n, 8, h, w), 2)
    cb, cr = u[:, :1], u[:, 1:]
    return torch.cat([y + 2 * (1 - KR) * cr, y - 2 * KB * (1 - KB) / KG * cb - 2 * KR * (1 - KR) / KG * cr, y + 2 * (1 - KB) * cb], 1)


def picture(rgb, residual):
    """The 8-bit picture of the extension for an unrounded residual."""
    r = to_picture(torch.clamp(torch.round(residual), -128, 127))[:, :, :2 * rgb.shape[2], :2 * rgb.shape[3]]
    return torch.round((upscale(rgb) + r).clamp(0, 255))


def psnr(a, b):
    return 10 * float(torch.log10(65025 / ((a - b) ** 2).mean().clamp_min(1e-6)))
