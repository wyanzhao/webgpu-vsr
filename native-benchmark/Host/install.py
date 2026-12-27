"""Register the built host for the caller's unpacked Chrome extension only."""
import argparse
import json
from pathlib import Path
import re
import os

ap = argparse.ArgumentParser()
ap.add_argument('id', help='unpacked extension ID shown by Chrome')
ap.add_argument('--remove', action='store_true')
args = ap.parse_args()
if not re.fullmatch('[a-p]{32}', args.id):
    ap.error('invalid extension ID')
directory = Path.home() / 'Library/Application Support/Google/Chrome/NativeMessagingHosts'
exe = Path(__file__).resolve().parents[1] / 'build/host/metal-vsr-host'
name = 'com.metalvsr.coreml'
path = directory / (name + '.json')
manifest = dict(name=name, description='Metal VSR local Core ML inference', path=str(exe),
                type='stdio', allowed_origins=[f'chrome-extension://{args.id}/'])
if path.exists() and json.loads(path.read_text()) != manifest:
    ap.error('existing host registration differs, refusing to overwrite')
if args.remove:
    path.unlink(missing_ok=True)
else:
    if not os.access(exe, os.X_OK):
        ap.error('build the host first')
    directory.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open('x') as f:
            json.dump(manifest, f, indent=2)
