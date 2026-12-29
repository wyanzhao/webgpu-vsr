"""Fits the 8-bit form of the VSR networks to the FP16 networks of the extension.

    uv run --python 3.12 --with torch --with numpy python tools/int8/train_int8.py SET [MODEL ...]

SET is the output of make_training_set.py. Writes Host/int8/<model>.npz for tools/export_host.py:

    q/<layer>/weight/<op>   8-bit weights, s/... their scale per output channel, or f/... FP16 weights
    b/<layer>/bias/<op>     FP16 biases
    as/<tensor>, az/...     scale and zero point of an activation. Tensors without them stay in FP16.
    bundle                  SHA-256 of the FP16 weights

Training starts from the FP16 weights with rounding in the forward pass and changes weights, biases
and scales. It takes about 10 minutes per model on an M5 Max, and longer for High. Results are not bit-reproducible.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from vsr_torch import (DEVICE, HERE, MODELS, color, convolution, load, network, picture, psnr, tensor, to_input, to_picture, upscale)

OUT = HERE.parents[1] / 'Host/int8'
FP16 = ('rb0', 'sr', 'out')
# One scale for both inputs and the output of a concatenation, zero point 0 for tensors that are upsampled.
GROUP = {**{f'rb{3 - j}.out': f'cat{j}' for j in range(4)}, **{f'tb{j}.3x3_u' + '4' * (j == 3): f'cat{j}' for j in range(4)}}
# Results that are added or go to the head keep FP16. This costs a tenth of the time and gains 2 to 4 dB.
FP16_RESULTS = ('3x3_1', '1x1')


def is_quantized(name):
    layer, _, op = name.partition('.')
    return name == 'rb0.out' or layer not in FP16 and op not in FP16_RESULTS and name != 'tb3.out'


SYMMETRIC = ('rb4.out', 'tb0.out', 'tb1.out', 'tb2.out')
CROP = 192


def fold(w, high):
    """The same network with the colour matrix in the first convolutions (not High), one output
    projection, and the last upsampling and its convolution as a convolution with a pixel shuffle."""
    w = dict(w)
    to_rgb, offset, to_ycc = color(high)
    if not high:
        for op in ('3x3_0', '1x1'):
            weight = w['rb0', 'weight', op].astype(np.float64)
            w['rb0', 'bias', op] = w.get(('rb0', 'bias', op), 0) + np.einsum('oihw,i->o', weight, offset)
            w['rb0', 'weight', op] = np.einsum('oihw,ij->ojhw', weight, to_rgb)
    weight, bias = w.pop(('sr', 'weight', '1x1')), w.pop(('sr', 'bias', '1x1'))
    if high:        # the projection reads 2x2 pixels as channels, like pixel_unshuffle
        weight, bias = np.kron(weight[:, :, 0, 0], np.eye(4))[:, :, None, None], np.repeat(bias, 4)
    w['out', 'weight', '1x1'] = np.einsum('po,oihw->pihw', to_ycc, weight)
    w['out', 'bias', '1x1'] = to_ycc @ bias
    source = w.pop(('tb3', 'weight', '3x3_u'))
    n = len(source)
    weight = np.zeros((4 * n, *source.shape[1:]))
    for oy, ox, r, c in np.ndindex(2, 2, 3, 3):
        weight[np.arange(n) * 4 + oy * 2 + ox, :, (oy + r - 1) // 2 + 1, (ox + c - 1) // 2 + 1] += source[:, :, r, c]
    w['tb3', 'weight', '3x3_u4'], w['tb3', 'bias', '3x3_u4'] = weight, np.repeat(w.pop(('tb3', 'bias', '3x3_u')), 4)
    return {k: tensor(v) for k, v in w.items()}


class Pictures:
    """Random crops: network input picture and, where there is one, the original of twice the size."""

    def __init__(self, folder, rng):
        def read(path):
            z = np.load(path)
            return z['x'], z['r']
        with ThreadPoolExecutor(8) as pool:
            self.video, drawn = (list(pool.map(read, sorted(folder.glob(p)))) for p in ('v_*.npz', 'g_*.npz'))
        self.drawn, self.rng = drawn[24:], rng
        self.check = {'drawings': drawn[:24], 'video': self.video[::41]}

    def crop(self, pictures):
        rng = self.rng
        x, original = pictures[rng.integers(len(pictures))]
        top, left = (2 * rng.integers(0, (n - CROP) // 2 + 1) for n in x.shape[:2])
        x = x[top:top + CROP, left:left + CROP].astype(np.float32)
        if original.size:
            r = original[2 * top:2 * (top + CROP), 2 * left:2 * (left + CROP)].astype(np.float32)
        else:
            r = np.full((2 * CROP, 2 * CROP, 3), -1, np.float32)
        if rng.random() < .5: x, r = x[:, ::-1], r[:, ::-1]
        if rng.random() < .5: x, r = x[::-1], r[::-1]
        if rng.random() < .3: x, r = x.transpose(1, 0, 2), r.transpose(1, 0, 2)
        if rng.random() < .3:
            order = rng.permutation(3)
            x, r = x[..., order], r[..., order]
        if rng.random() < .3:
            x = np.clip(np.round((x - 128) * rng.uniform(.4, 1.5) + 128 + rng.uniform(-60, 60)), 0, 255)
            r = np.full_like(r, -1)
        return x.copy(), r.copy()

    def batch(self, n):
        drawn = round(n * .35)
        crops = [self.crop(self.drawn if i < drawn else self.video) for i in range(n)]
        return tuple(np.stack(a) for a in zip(*crops))


def nchw(a):
    return tensor(a).permute(0, 3, 1, 2)


def fake_round(x):
    return x + (torch.round(x) - x).detach()


def initial_scales(w, high, pictures, batch):
    """Scale and zero point of every activation with the smallest squared error on a few batches."""
    seen = {}

    def tap(x, name):
        if is_quantized(name):
            v = x.flatten()
            seen.setdefault(GROUP.get(name, name), []).append(v[torch.randint(len(v), (40000,), device=DEVICE)])
        return x
    with torch.no_grad():
        for _ in range(16):
            network(to_input(nchw(pictures.batch(batch)[0])), convolution(w), high, tap, True)
    out = {}
    for name, v in seen.items():
        v = torch.cat(v)
        low, high, best = float(v.min()), float(v.max()), (np.inf,)
        for a in (1,) if '.3x3' in name else (1, .9, .8, .7, .6, .5, .4):
            for b in np.linspace(.15, 1, 18):
                lo, hi = min(low * a, -1e-3), high * b
                s = max(hi / 127, -lo / 128) if name in SYMMETRIC else (hi - lo) / 255
                z = 0 if name in SYMMETRIC else round(-128 - lo / s)
                error = float((((torch.round(v / s) + z).clamp(-128, 127) - z) * s - v).pow(2).mean())
                best = min(best, (error, s, z))
        out[name] = best[1:]
    return out


def weight_scale(w):
    """Scale of every output channel with the smallest squared error."""
    top = w.abs().flatten(1).max(1)[0].clamp_min(1e-7)
    best, scale = torch.full_like(top, np.inf), top / 127
    for f in np.linspace(.5, 1, 26):
        s = (top * f / 127)
        error = (torch.round(w / s.view(-1, 1, 1, 1)).clamp(-127, 127) * s.view(-1, 1, 1, 1) - w).pow(2).flatten(1).sum(1)
        better = error < best
        best, scale = torch.where(better, error, best), torch.where(better, s, scale)
    return scale


def train(model, pictures, steps, rate, batch=16):
    high = model == 'high'
    original, digest = load(model)
    w = fold(original, high)
    exact = convolution({k: tensor(v) for k, v in original.items()})
    rms = {k: v.pow(2).mean().sqrt() for k, v in w.items()}
    # The parameters: changes of weights and biases in units of their size, logarithms of scales, zero points.
    delta = {k: torch.zeros_like(v).requires_grad_() for k, v in w.items()}
    log_weight = {k: weight_scale(v).log().requires_grad_() for k, v in w.items() if k[1] == 'weight' and k[0] not in FP16}
    found = initial_scales(w, high, pictures, batch)
    log_scale = {n: tensor(np.log(s)).requires_grad_() for n, (s, _) in found.items()}
    zero = {n: tensor(float(z)).requires_grad_() for n, (_, z) in found.items()}

    def current():
        out = {k: v + delta[k] * rms[k] for k, v in w.items()}
        for k, log in log_weight.items():
            s = log.exp().view(-1, 1, 1, 1)
            out[k] = fake_round(out[k] / s).clamp(-127, 127) * s
        return out

    def quantized(x, name):
        name = GROUP.get(name, name)
        if name not in log_scale:
            return x
        s, z = log_scale[name].exp(), 0 if name in SYMMETRIC else fake_round(zero[name]).clamp(-128, 127)
        return ((fake_round(x / s) + z).clamp(-128, 127) - z) * s

    def report(step, seconds):
        with torch.no_grad():
            conv, text = convolution(current()), ''
            for name, check in pictures.check.items():
                scores = []
                for x, _ in check:
                    rgb = nchw(x[None, :352, :640])
                    scores.append(psnr(picture(rgb, network(to_input(rgb), conv, high, quantized, True)), picture(rgb, network(to_input(rgb), exact, high))))
                text += f', {name} to FP16: mean {np.mean(scores):.2f} worst {min(scores):.2f} dB'
        print(f'{model} {step}: {seconds:.0f} s{text}', flush=True)

    groups = ((delta, 1), (log_weight, 1), (log_scale, 2), (zero, 30))
    optimizer = torch.optim.Adam([dict(params=list(p.values()), factor=f) for p, f in groups], lr=rate, betas=(.9, .99))
    start = time.time()
    report(0, 0)
    with ThreadPoolExecutor(1) as pool:
        ready = pool.submit(pictures.batch, batch)
        for i in range(steps):
            for g in optimizer.param_groups:
                g['lr'] = rate * g['factor'] * min(1, (i + 1) / 50) * (.5 + .5 * np.cos(np.pi * i / steps)) + 1e-7
            rgb, target = (nchw(a) for a in ready.result())
            ready = pool.submit(pictures.batch, batch)
            x, base = to_input(rgb), upscale(rgb)
            with torch.no_grad():
                residual = to_picture(network(x, exact, high))
                strength = residual.pow(2).mean((1, 2, 3))
                goal = (base + residual).clamp(-2, 257)
            d = (base + to_picture(network(x, convolution(current()), high, quantized, True))).clamp(-2, 257) - goal
            error, offset = d.pow(2).mean((1, 2, 3)), d.mean((2, 3)).pow(2).mean(1)
            loss = 10 * ((error + 10 * offset) / (strength + 4) ** .7).mean()
            # The residual keeps its strength, so that the picture does not get softer.
            loss = loss + 10 * ((d * residual).mean((1, 2, 3)) / (strength + 1)).mean().abs()
            # On average the picture is no farther from the original than that of the FP16 network.
            known, r = (target[:, :1] >= 0).float().amin((1, 2, 3)), goal - target
            farther = (2 * (d * r).mean((1, 2, 3)) + error) / (r.pow(2).mean((1, 2, 3)) + 2) * known
            loss = loss + 60 * F.relu(farther.sum() / known.sum().clamp_min(1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (i + 1) % 1000 == 0 or i + 1 == steps:
                report(i + 1, time.time() - start)

    out = {'bundle': np.array(digest)}
    with torch.no_grad():
        for k in w:
            value, name = (w[k] + delta[k] * rms[k]).cpu().numpy(), '/'.join(k)
            if k in log_weight:
                scale = log_weight[k].exp().cpu().numpy().astype(np.float16)
                out[f's/{name}'] = scale
                out[f'q/{name}'] = np.clip(np.round(value / scale.astype(np.float32).reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
            else:
                out[f'{"f" if k[1] == "weight" else "b"}/{name}'] = value.astype(np.float16)
        for name in [*log_scale, *GROUP]:
            n = GROUP.get(name, name)
            out[f'as/{name}'] = np.float16(log_scale[n].exp().item())
            out[f'az/{name}'] = np.int8(0 if n in SYMMETRIC else round(np.clip(zero[n].item(), -128, 127)))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f'{model}.npz', **out)


if __name__ == '__main__':
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument('set', type=Path)
    parser.add_argument('models', nargs='*', default=MODELS)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--rate', type=float, default=2e-4)
    args = parser.parse_args()
    torch.manual_seed(0)
    pictures = Pictures(args.set, np.random.default_rng(0))
    for name in args.models:
        train(name, pictures, args.steps, args.rate)
