"""Export the exact stripped WebNN input and D3 cut from the installed extension weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import coremltools as ct
from export_coreml import build_program, level0_size

root = Path(__file__).resolve().parents[1]
out = root / 'build' / 'host'
out.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument('--sizes', default='1920x1080,1280x720,854x480,960x540,640x360')
parser.add_argument('--models', default='streaming-medium,streaming-low,medium,low,highbitrate-medium,highbitrate-low')
args = parser.parse_args()
for name in args.models.split(','):
    size = name.split('-')[-1]
    spec = json.loads((root / 'build/models' / (size + '.json')).read_text())
    weights = root.parent / 'extension/public/weights'
    manifest = weights / (name + '_manifest.json')
    data = weights / (name + '.bin')
    info = json.loads(manifest.read_text())
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if info['model'] != name or digest != info['bundle_sha256']:
        raise ValueError(name)
    spec['weights_manifest'] = str(manifest)
    spec['weights_bin'] = str(data)
    keys = {(t['layer'], t['kind'], t['op']): key for key, t in info['tensors'].items()}
    classic = json.loads((weights / (size + '_manifest.json')).read_text())['tensors']
    for conv in spec['convs'].values():
        for kind in ['weight', 'bias']:
            t = classic[conv[kind]]
            conv[kind] = keys[t['layer'], kind, t['op']]
    for dims in args.sizes.split(','):
        w, h = level0_size(spec, *map(int, dims.split('x')))
        stem = f'{name}_{w}x{h}_{digest}'
        if (out / (stem + '.mlmodelc')).is_dir():
            continue
        prog = build_program(spec, w, h, 'packed')
        net = ct.convert(prog, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                         minimum_deployment_target=ct.target.macOS15,
                         outputs=[ct.TensorType(name='d3', dtype=__import__('numpy').float16)])
        package = out / (stem + '.mlpackage')
        net.save(str(package))
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(package), str(out)], check=True)
