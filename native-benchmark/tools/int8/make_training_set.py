"""Pictures for train_int8.py, from public test clips and drawn graphics.

    uv run --python 3.12 --with numpy --with pillow python tools/int8/make_training_set.py SET

Reads groups of four frames, about 4 GB in total, from the Xiph test media (media.xiph.org), scales
them, encodes them as H.264, VP9 or AV1 at random rates, and keeps the last frame of each group. The
drawings are text, tables, patterns and shapes. SET/*.npz hold x, the input picture, and r, the
original of twice the size or nothing. Needs ffmpeg with libx264, libvpx and SVT-AV1.

These clips are not used here, so that they can judge the result, see check_int8.py: blue_sky,
rush_hour, tractor, touchdown_pass, life, dinner, factory, aspen, red_kayak, speed_bag, snow_mnt,
west_wind_easy.
"""
import argparse
import lzma
import os
import re
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = 'https://media.xiph.org/video/derf/y4m/'
FRAMES = 4
# Groups per clip.
CLIPS = {
    **dict.fromkeys(['crowd_run_1080p50', 'ducks_take_off_1080p50', 'in_to_tree_1080p50', 'old_town_cross_1080p50', 'park_joy_1080p50',
                     'pedestrian_area_1080p25', 'riverbed_1080p25', 'station2_1080p25', 'sunflower_1080p25', 'controlled_burn_1080p',
                     'rush_field_cuts_1080p'], 6),
    'elephants_dream_1080p24': 40, 'sintel_trailer_2k_1080p24': 16,
    **{f'Netflix_{c}_4096x2160_60fps_8bit_420': 3 for c in [
        'Boat', 'BoxingPractice', 'Crosswalk', 'Dancers', 'DrivingPOV', 'FoodMarket', 'RitualDance', 'RollerCoaster', 'Tango',
        'ToddlerFountain', 'TunnelFlag']},
    **dict.fromkeys(['720p50_mobcal_ter', '720p50_parkrun_ter', '720p50_shields_ter', '720p5994_stockholm_ter', 'FourPeople_1280x720_60',
                     'Johnny_1280x720_60', 'vidyo1_720p_60fps', 'crew_4cif', 'harbour_4cif', 'ice_4cif', 'soccer_4cif', 'city_4cif'], 4),
}
MOVIES = ['big_buck_bunny_720p24', 'elephants_dream_720p24', 'sita_sings_the_blues_720p24']     # only as .xz
RGB = 'scale=out_color_matrix=bt709:out_range=full:in_color_matrix=bt709:in_range=tv,format=rgb24'
DRAWINGS = 700


def ffmpeg(*args, data=None):
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', *args], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-300:])
    return r.stdout


def raw(width, height, pixels='yuv420p'):
    return ['-f', 'rawvideo', '-pix_fmt', pixels, '-s', f'{width}x{height}', '-r', '30', '-i', 'pipe:0']


def header(line):
    size = int(re.search(rb' W(\d+)', line)[1]), int(re.search(rb' H(\d+)', line)[1])
    return *size, 'yuv422p' if b'C422' in line else 'yuv420p'


def save(folder, name, frames, width, height, pixels='yuv420p'):
    crop = 'null' if height <= 1080 else 'crop=3840:2160,scale=1920:1080:flags=lanczos' if height > 1088 else f'crop={width}:1080'
    out = ffmpeg(*raw(width, height, pixels), '-vf', crop, '-pix_fmt', 'yuv420p', '-f', 'rawvideo', 'pipe:1', data=frames)
    width, height = (1920, 1080) if height > 1088 else (width, min(height, 1080))
    np.save(folder / f'{name}.npy', np.frombuffer(out, np.uint8).reshape(FRAMES, height * 3 // 2, width))


def fetch(folder, clip, groups):
    """An uncompressed y4m file has frames of one size, so HTTP ranges can read any of them."""
    def read(start, end):
        request = urllib.request.Request(BASE + clip + '.y4m', headers={'Range': f'bytes={start}-{end - 1}'})
        with urllib.request.urlopen(request, timeout=90) as r:
            return r.read(), int(r.headers['Content-Range'].split('/')[1])
    head, total = read(0, 256)
    line = head[:head.index(b'\n') + 1]
    width, height, pixels = header(line)
    size = 6 + width * height * (4 if pixels == 'yuv422p' else 3) // 2
    count = (total - len(line)) // size
    for k in range(groups):
        start = len(line) + int((k + .5) / groups * (count - FRAMES)) * size
        a = np.frombuffer(read(start, start + FRAMES * size)[0], np.uint8).reshape(FRAMES, size)
        save(folder, f'{clip}_{k:02d}', a[:, 6:].tobytes(), width, height, pixels)


def fetch_movie(folder, clip, groups=16, every=110):
    """The first minute, four of every 110 frames, without dark ones."""
    stream, unpack = urllib.request.urlopen(BASE + clip + '.y4m.xz', timeout=90), lzma.LZMADecompressor()
    data, line, i, k, group = b'', None, 0, 0, []
    while k < groups:
        data += unpack.decompress(stream.read(1 << 20))
        if line is None:
            line, data = data[:data.index(b'\n') + 1], data[data.index(b'\n') + 1:]
            width, height, _ = header(line)
            size = 6 + width * height * 3 // 2
        at = 0
        while len(data) - at >= size:
            if i % every >= every - FRAMES:
                group.append(data[at + 6:at + size])
            at, i = at + size, i + 1
            if len(group) == FRAMES:
                if np.frombuffer(group[0], np.uint8)[:width * height].std() > 12:
                    save(folder, f'{clip}_{k:02d}', b''.join(group), width, height)
                    k += 1
                group = []
        data = data[at:]


def encode(rng, frames, width, height, count):
    """Last frame of raw yuv420p after a round trip through a random codec, as RGB."""
    last = ['-vf', f"select='eq(n,{count - 1})'," + RGB, '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
    kind = rng.integers(0, 6)
    if kind == 0:
        out = ffmpeg(*raw(width, height), *last, data=frames)
    else:
        codec = (['libx264', '-preset', 'medium', '-crf', str(rng.integers(18, 36))] if kind < 3 else
                 ['libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '5', '-b:v', '0', '-crf', str(rng.integers(24, 48))] if kind < 5 else
                 ['libsvtav1', '-preset', '8', '-crf', str(rng.integers(24, 50))])
        with tempfile.TemporaryDirectory() as folder:
            path = folder + '/a.mkv'
            ffmpeg(*raw(width, height), '-c:v', *codec, '-pix_fmt', 'yuv420p', path, data=frames)
            out = ffmpeg('-i', path, *last)
    return np.frombuffer(out, np.uint8).reshape(height, width, 3)


def scaled(frames, size, to):
    if size == to:
        return frames
    return ffmpeg(*raw(*size), '-vf', f'scale={to[0]}:{to[1]}:flags=lanczos', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', 'pipe:1', data=frames)


def video(job):
    path, seed = job
    rng, a = np.random.default_rng(seed), np.load(path)
    frames, size = a.tobytes(), (a.shape[2], a.shape[1] * 2 // 3)
    out = path.parent.parent
    for i, factor in enumerate([1, 1, 2 / 3] if size[1] >= 720 else [1, 1]):
        full = tuple(int(n * factor) // 4 * 4 for n in size)
        half = tuple(n // 2 for n in full)
        original = scaled(frames, size, full)
        reference = ffmpeg(*raw(*full), '-vf', f"select='eq(n,{FRAMES - 1})'," + RGB, '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1', data=original)
        np.savez(out / f'v_{path.stem}_{i}.npz', x=encode(rng, scaled(original, full, half), *half, FRAMES),
                 r=np.frombuffer(reference, np.uint8).reshape(full[1], full[0], 3))
    # A source of full size, for which there is no original.
    np.savez(out / f'v_{path.stem}_n.npz', x=encode(rng, frames, *size, FRAMES), r=np.zeros((0, 0, 3), np.uint8))


def latin_fonts():
    found = []
    for path in sorted([*Path('/System/Library/Fonts').glob('*.tt[cf]'), *Path('/System/Library/Fonts/Supplemental').glob('*.ttf')]):
        try:
            font = ImageFont.truetype(str(path), 24)
            missing = bytes(font.getmask('\uffff'))
            if all(bytes(font.getmask(c)) != missing for c in 'aeR5'):
                found.append(str(path))
        except OSError:
            pass
    return found


def drawing(job):
    out, seed, fonts = job
    rng = np.random.default_rng(10 ** 6 + seed)
    words = Path('/usr/share/dict/words').read_text().split()
    W, H = 1280, 768

    def color():
        k = rng.random()
        if k < .45: return tuple(int(v) for v in rng.integers(0, 256, 3))
        if k < .6: return tuple(int(v) for v in rng.choice([0, 255], 3))
        return (int(rng.choice([0, 255, 16, 235, 30, 128, 245])),) * 3

    def font(a, b):
        return ImageFont.truetype(fonts[rng.integers(len(fonts))], int(rng.integers(a, b)))

    def text(n):
        return ' '.join(words[i] if rng.random() < .85 else str(rng.integers(0, 10 ** 5)) for i in rng.integers(0, len(words), n))

    def background():
        if rng.random() < .3:
            g = np.linspace(0, 1, W)[None, :, None] * np.array(color()) + np.linspace(1, 0, H)[:, None, None] * np.array(color())
            return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
        if rng.random() < .3:
            frames = sorted(out.glob('v_*_0.npz'))
            r = np.load(frames[rng.integers(len(frames))])['r']
            if r.shape[0] >= H and r.shape[1] >= W:
                return Image.fromarray(r[:H, :W].copy())
        return Image.new('RGB', (W, H), color())

    im = background()
    d = ImageDraw.Draw(im)
    kind = rng.integers(0, 5)
    if kind == 0:       # a page of text
        y, f, c = 6, font(14, 56), color()
        while y < H:
            d.text((int(rng.integers(0, 60)), y), text(40), font=f, fill=c)
            y += int(f.size * rng.uniform(1.1, 1.6))
            if rng.random() < .1:
                f, c = font(14, 72), color()
    elif kind == 1:     # tables, windows, buttons
        for _ in range(rng.integers(3, 14)):
            x, y, a, b = (int(rng.integers(*r)) for r in ((-40, W), (-40, H), (60, 700), (30, 500)))
            d.rectangle([x, y, x + a, y + b], fill=color(), outline=color(), width=int(rng.integers(1, 4)))
            f, c = font(12, 40), color()
            step = int(f.size * 1.4)
            for r in range(0, b - step, step):
                d.text((x + 6, y + r + 2), text(rng.integers(1, 6)), font=f, fill=c)
                if rng.random() < .5:
                    d.line([x, y + r, x + a, y + r], fill=color(), width=int(rng.integers(1, 3)))
    elif kind == 2:     # patterns of few pixels and blocks of colour
        for _ in range(rng.integers(20, 70)):
            x, y, a, b = (int(rng.integers(*r)) for r in ((-20, W), (-20, H), (16, 300), (16, 300)))
            yy, xx = np.mgrid[:b, :a]
            p = int(rng.integers(1, 9))
            m = [(xx // p + yy // p) % 2, (xx // p) % 2, (yy // p) % 2, (xx // p) % 2 & (yy // p) % 2, ((xx + yy) // p) % 2][rng.integers(0, 5)][..., None]
            im.paste(Image.fromarray((m * np.array(color()) + (1 - m) * np.array(color())).astype(np.uint8)), (x, y))
    else:               # subtitles, logos, shapes
        for _ in range(rng.integers(15, 70)):
            x, y, a, b = (int(rng.integers(*r)) for r in ((-50, W), (-50, H), (3, 500), (3, 300)))
            k = rng.integers(0, 6)
            if k == 0: d.rectangle([x, y, x + a, y + b], fill=color(), outline=color())
            elif k == 1: d.ellipse([x, y, x + a, y + b], fill=color(), outline=color(), width=int(rng.integers(1, 6)))
            elif k == 2: d.line([x, y, x + a, y + int(rng.integers(-300, 300))], fill=color(), width=int(rng.integers(1, 7)))
            else:
                stroke = int(rng.integers(0, 5)) if rng.random() < .4 else 0
                d.text((x, y), text(rng.integers(1, 7)), font=font(14, 110), fill=color(), stroke_width=stroke, stroke_fill=color())
    x, r = np.asarray(im), np.zeros((0, 0, 3), np.uint8)
    if rng.random() < .7:
        x, r = np.asarray(im.resize((W // 2, H // 2), Image.LANCZOS)), x
    if rng.random() < .6:
        h, w = x.shape[:2]
        yuv = ffmpeg(*raw(w, h, 'rgb24'), '-vf', 'scale=out_color_matrix=bt709:out_range=tv:in_range=full,format=yuv420p', '-f', 'rawvideo', 'pipe:1', data=x.tobytes())
        x = encode(rng, yuv, w, h, 1)
    np.savez(out / f'g_{seed:04d}.npz', x=x, r=r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('set', type=Path)
    out = parser.parse_args().set
    frames = out / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(fetch, frames, *item) for item in CLIPS.items()] + [pool.submit(fetch_movie, frames, clip) for clip in MOVIES]
        for job in jobs:
            job.result()
    fonts = latin_fonts()
    with ProcessPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as pool:
        list(pool.map(video, [(p, i) for i, p in enumerate(sorted(frames.glob('*.npy')))]))
        list(pool.map(drawing, [(out, i, fonts) for i in range(DRAWINGS)]))
    print(len(list(out.glob('v_*.npz'))), 'video pictures,', len(list(out.glob('g_*.npz'))), 'drawings')


if __name__ == '__main__':
    main()
