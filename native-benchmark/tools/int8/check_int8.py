"""Pictures of the installed 8-bit networks against those of the FP16 networks, on the Neural Engine.

    CLIPS="blue_sky_1080p25 rush_hour_1080p25 tractor_1080p25 touchdown_pass_1080p life_1080p30 dinner_1080p30
           factory_1080p30 aspen_1080p red_kayak_1080p speed_bag_1080p snow_mnt_1080p west_wind_easy_1080p" \\
        tools/make_quality_set.sh HELD_OUT 24
    make -C native-benchmark host host-models ARGS="--sizes 960x540"
    uv run --python 3.12 --with torch --with numpy --with pillow python native-benchmark/tools/int8/check_int8.py HELD_OUT

These clips are not in the training set. Prints for each clip the PSNR of the 8-bit picture to the
FP16 picture and how it changes the PSNR to the original.
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vsr_torch import HERE, MODELS, convolution, load, network, picture, psnr, tensor, to_input

HOST = HERE.parents[1] / 'build/host'
FORMAT = re.search(r'format = "(\w+)"', (HERE.parents[1] / 'Host/main.swift').read_text())[1]


def read(path):
    return tensor(np.array(Image.open(path).convert('RGB'))).permute(2, 0, 1)[None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pictures', type=Path)
    parser.add_argument('models', nargs='*', default=MODELS)
    args = parser.parse_args()
    files = sorted((args.pictures / 'h264').glob('*.png'))
    for model in args.models:
        weights, digest = load(model)
        exact = convolution({k: tensor(v) for k, v in weights.items()})
        rows = {}
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            inputs = []
            for path in files:
                x = to_input(read(path))
                inputs.append(f'{folder}/{path.stem}')
                x[0].cpu().numpy().astype(np.int8).tofile(inputs[-1])
            height, width = (2 * n for n in x.shape[2:])
            compiled = HOST / f'{FORMAT}-{model}_{width}x{height}_{digest}.mlmodelc'
            subprocess.run([HOST / 'metal-vsr-host', '--predict', compiled, *inputs], check=True)
            for path, raw in zip(files, inputs):
                rgb, original = read(path), read(args.pictures / 'ref' / path.name)
                residual = tensor(np.fromfile(raw + '.out', np.int8).reshape(1, 24, height // 2, width // 2))
                a, b = picture(rgb, network(to_input(rgb), exact, model == 'high')), picture(rgb, residual)
                rows.setdefault(path.stem.rsplit('_', 1)[0], []).append((psnr(a, b), psnr(b, original) - psnr(a, original), psnr(a, original)))
        table = {clip: np.mean(r, 0) for clip, r in rows.items()}
        means = np.array(list(table.values()))
        print(f'{model}: to FP16 mean {means[:, 0].mean():.2f} worst {means[:, 0].min():.2f} dB, '
              f'to the original mean {means[:, 1].mean():+.3f} worst {means[:, 1].min():+.3f} dB')
        for clip, (near, change, before) in table.items():
            print(f'    {clip:18} {near:6.2f} {change:+7.3f}  (FP16 {before:.2f})')


if __name__ == '__main__':
    main()
