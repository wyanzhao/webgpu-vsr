#!/usr/bin/env python3
"""
tools/extract_videofx_weights.py

Extracts the folded NVIDIA VideoFX SDK 1.3 VSR weight bundles (Streaming / broadcast,
High-Bitrate / lossless, and Standard) directly from a VideoFX 1.3 VSR runtime binary
(`libnvidia-ngx-vsr.so.1.8.3` Linux ELF x86-64) into WebGPU-ready binary bundles.

Usage:
  python3 tools/extract_videofx_weights.py --source /path/to/libnvidia-ngx-vsr.so.1.8.3

Outputs (in extension/public/weights/):
  streaming-low.bin / streaming-low_manifest.json         (Flatten_DLPP_broadcast_low_2x)
  streaming-medium.bin / streaming-medium_manifest.json   (Flatten_DLPP_broadcast_medium_2x)
  highbitrate-low.bin / highbitrate-low_manifest.json     (Flatten_DLPP_lossless_low_2x)
  highbitrate-medium.bin / highbitrate-medium_manifest.json (Flatten_DLPP_lossless_medium_2x)

Also verifies that `low` and `medium` in extension/public/weights/ match
`Flatten_DLPP_low_2x` and `Flatten_DLPP_medium_2x` byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "extension" / "public" / "weights"
ALIGNMENT = 16
FOLD_CHANNELS = 16
HEAD_HIDDEN = 64
HEAD_OUT = 48

# (bundle_model_id, internal_tensor_prefix, encoder_channels)
FOLDED_MODELS: list[tuple[str, str, list[int]]] = [
    ("streaming-low", "Flatten_DLPP_broadcast_low_2x", [16, 32, 32, 64, 64]),
    ("streaming-medium", "Flatten_DLPP_broadcast_medium_2x", [32, 64, 64, 64, 64]),
    ("highbitrate-low", "Flatten_DLPP_lossless_low_2x", [16, 32, 32, 64, 64]),
    ("highbitrate-medium", "Flatten_DLPP_lossless_medium_2x", [32, 64, 64, 64, 64]),
]

STANDARD_MODELS: list[tuple[str, str, list[int]]] = [
    ("low", "Flatten_DLPP_low_2x", [16, 32, 32, 64, 64]),
    ("medium", "Flatten_DLPP_medium_2x", [32, 64, 64, 64, 64]),
]


def parse_elf_sections(data: bytes) -> list[dict]:
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("Expected a 64-bit little-endian ELF binary (libnvidia-ngx-vsr.so.1.8.3)")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, *_ = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append({"name_off": sh_name, "type": sh_type, "addr": sh_addr, "offset": sh_offset, "size": sh_size})
    shstr_sec = sections[e_shstrndx]
    shstr = data[shstr_sec["offset"]: shstr_sec["offset"] + shstr_sec["size"]]
    for s in sections:
        end = shstr.index(b"\x00", s["name_off"])
        s["name"] = shstr[s["name_off"]:end].decode("ascii", errors="replace")
    return sections


def make_vma_reader(data: bytes, sections: list[dict]):
    def vma_to_off(vma: int) -> int | None:
        for s in sections:
            if s["addr"] and s["addr"] <= vma < s["addr"] + s["size"]:
                return s["offset"] + (vma - s["addr"])
        return None

    def read_cstr(vma: int) -> str | None:
        off = vma_to_off(vma)
        if off is None or off >= len(data):
            return None
        end = data.find(b"\x00", off, off + 256)
        if end == -1:
            return None
        try:
            s = data[off:end].decode("ascii")
            return s if s.isprintable() else None
        except UnicodeDecodeError:
            return None

    return vma_to_off, read_cstr


def discover_tensor_table(elf_path: Path, data: bytes, sections: list[dict]) -> dict[str, int]:
    """Locate every Flatten_DLPP_* tensor name -> VMA registered in ELF static constructors."""
    vma_to_off, read_cstr = make_vma_reader(data, sections)
    by_name = {s["name"]: s for s in sections}
    ctors = by_name.get(".ctors")
    if ctors is None:
        raise ValueError("ELF binary has no .ctors section")

    # Resolve constructor target VMAs from .rela.dyn R_X86_64_RELATIVE relocations into .ctors
    rela = by_name[".rela.dyn"]
    ctor_targets: list[int] = []
    c_start, c_end = ctors["addr"], ctors["addr"] + ctors["size"]
    for off in range(rela["offset"], rela["offset"] + rela["size"], 24):
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", data, off)
        if (r_info & 0xFFFFFFFF) == 8 and c_start <= r_offset < c_end:
            ctor_targets.append(r_addend)
    ctor_targets.sort()
    if not ctor_targets:
        raise ValueError("No constructor relocations found in .ctors")

    # Disassemble the constructor range covering all model registrations
    text = by_name[".text"]
    start_addr = min(ctor_targets)
    stop_addr = min(text["addr"] + text["size"], max(ctor_targets) + 0x2000)
    dis = subprocess.check_output(
        ["objdump", "-d", f"--start-address=0x{start_addr:x}", f"--stop-address=0x{stop_addr:x}", str(elf_path)],
        text=True,
    )

    lea_re = re.compile(r"leaq\s+[^#]+#\s+0x([0-9a-f]+)")
    tmap: dict[str, int] = {}
    pending_str: str | None = None
    for line in dis.splitlines():
        m = lea_re.search(line)
        if not m:
            continue
        vma = int(m.group(1), 16)
        if "%rsi" in line:
            s = read_cstr(vma)
            if s and s.startswith("Flatten_DLPP_"):
                pending_str = s
        elif "%rax" in line and pending_str is not None:
            tmap[pending_str] = vma
            pending_str = None

    if not tmap:
        raise ValueError("Failed to extract Flatten_DLPP_* tensor table from ELF constructors")
    return tmap


def expected_folded_tensors(prefix: str, K: list[int]) -> list[dict]:
    """Return the exact 99 expected tensors for a folded p4/r2 model in deterministic sorted order."""
    specs: list[dict] = []

    def add(layer: str, kind: str, op: str, logical: list[int] | None):
        name = f"{prefix}_{layer}_{kind}_{op}"
        if logical is None:
            specs.append({"name": name, "layer": layer, "kind": kind, "op": op, "dtype": "opaque8", "logical": None, "physical": None, "size": 8})
        else:
            physical = [logical[0], logical[2], logical[3], logical[1]] if len(logical) == 4 else list(logical)
            specs.append({
                "name": name,
                "layer": layer,
                "kind": kind,
                "op": op,
                "dtype": "float16",
                "logical": logical,
                "physical": physical,
                "size": math.prod(logical) * 2,
            })

    def block(layer: str, k: int, cin: int, cmid: int):
        add(layer, "weight", "3x3_0", [k, cin, 3, 3])
        add(layer, "bias", "3x3_0", [k])
        add(layer, "weight", "3x3_1", [k, cmid, 3, 3])
        add(layer, "bias", "3x3_1", [k])
        add(layer, "weight", "1x1", [k, cin, 1, 1])
        add(layer, "bias", "1x1", [k])
        for op in ("3x3_0", "3x3_1", "1x1"):
            add(layer, "amax_output", op, None)

    for i in range(5):
        block(f"rb{i}", K[i], FOLD_CHANNELS if i == 0 else K[i - 1], K[i])
    for j in range(4):
        L = 3 - j
        kl = K[L]
        prev_k = K[4] if j == 0 else K[L + 1]
        block(f"tb{j}", kl, 2 * kl, kl)
        add(f"tb{j}", "weight", "3x3_u", [kl, prev_k, 3, 3])
        add(f"tb{j}", "bias", "3x3_u", [kl])
        add(f"tb{j}", "amax_output", "3x3_u", None)

    add("sr", "weight", "3x3", [HEAD_HIDDEN, K[0], 3, 3])
    add("sr", "bias", "3x3", [HEAD_HIDDEN])
    add("sr", "weight", "1x1", [HEAD_OUT, HEAD_HIDDEN, 1, 1])
    add("sr", "bias", "1x1", [HEAD_OUT])
    add("sr", "amax_output", "3x3", None)
    add("sr", "amax_output", "1x1", None)

    specs.sort(key=lambda s: s["name"])
    assert len(specs) == 99
    return specs


def check_fp16_finite(name: str, payload: bytes) -> None:
    for (value,) in struct.iter_unpack("<e", payload):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite FP16 value in {name}")


def pack_model(
    model_id: str,
    prefix: str,
    K: list[int],
    data: bytes,
    vma_to_off,
    tmap: dict[str, int],
    source_sha256: str,
    write: bool = True,
) -> tuple[bytes, dict]:
    specs = expected_folded_tensors(prefix, K)
    binary = bytearray()
    raw_total = 0
    tensors: dict[str, dict] = {}

    for spec in specs:
        name = spec["name"]
        vma = tmap.get(name)
        if vma is None:
            raise KeyError(f"Missing tensor in binary: {name}")
        off = vma_to_off(vma)
        if off is None:
            raise ValueError(f"Unmapped VMA 0x{vma:x} for {name}")
        payload = data[off: off + spec["size"]]
        if len(payload) != spec["size"]:
            raise ValueError(f"{name}: truncated payload ({len(payload)} != {spec['size']})")
        if spec["dtype"] == "float16":
            check_fp16_finite(name, payload)
        if spec["kind"] == "bias" and spec["op"] == "1x1" and spec["layer"] != "sr":
            if any(payload):
                raise ValueError(f"{name}: 1x1 skip bias is not exactly zero")

        binary.extend(b"\x00" * ((-len(binary)) % ALIGNMENT))
        boff = len(binary)
        binary.extend(payload)
        raw_total += len(payload)

        tensors[name] = {
            "offset": boff,
            "size": len(payload),
            "dtype": spec["dtype"],
            "logical_shape": spec["logical"],
            "physical_shape": spec["physical"],
            "physical_layout": "KRSC" if spec["physical"] is not None and len(spec["physical"]) == 4 else None,
            "layer": spec["layer"],
            "kind": spec["kind"],
            "op": spec["op"],
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    bundle_bytes = bytes(binary)
    manifest = {
        "model": model_id,
        "format_version": 1,
        "byte_order": "little_endian",
        "alignment_bytes": ALIGNMENT,
        "source_dll_sha256": source_sha256,
        "encoder_channels": K,
        "total_size_bytes": len(bundle_bytes),
        "raw_payload_bytes": raw_total,
        "bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
        "tensor_count": len(tensors),
        "tensors": tensors,
    }

    if write:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        bin_path = OUTPUT_DIR / f"{model_id}.bin"
        manifest_path = OUTPUT_DIR / f"{model_id}_manifest.json"
        bin_path.write_bytes(bundle_bytes)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"[+] Wrote {bin_path.name} ({len(bundle_bytes):,} bytes aligned, {raw_total:,} bytes raw, "
            f"{len(tensors)} tensors) and {manifest_path.name}"
        )

    return bundle_bytes, manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract folded VSR 1.3 weight bundles from libnvidia-ngx-vsr.so.1.8.3")
    ap.add_argument(
        "--source",
        default=os.environ.get("NVIDIA_VIDEOFX_VSR_BIN"),
        help="Path to VideoFX 1.3 libnvidia-ngx-vsr.so.1.8.3 (or set NVIDIA_VIDEOFX_VSR_BIN)",
    )
    args = ap.parse_args()
    if not args.source:
        raise SystemExit("Pass --source /path/to/libnvidia-ngx-vsr.so.1.8.3 or set NVIDIA_VIDEOFX_VSR_BIN.")
    elf_path = Path(args.source).expanduser()
    if not elf_path.is_file():
        raise SystemExit(f"Source binary not found: {elf_path}")

    data = elf_path.read_bytes()
    source_sha = hashlib.sha256(data).hexdigest()
    sections = parse_elf_sections(data)
    vma_to_off, _ = make_vma_reader(data, sections)
    tmap = discover_tensor_table(elf_path, data, sections)
    print(f"[*] Parsed {len(tmap)} tensors from {elf_path.name} (sha256={source_sha[:16]}...)")

    # Verify standard low/medium bundles already in extension/public/weights match v1.3 tensors byte-for-byte.
    for model_id, prefix, K in STANDARD_MODELS:
        existing_bin = OUTPUT_DIR / f"{model_id}.bin"
        existing_mf = OUTPUT_DIR / f"{model_id}_manifest.json"
        if existing_bin.is_file() and existing_mf.is_file():
            mf_old = json.loads(existing_mf.read_text())
            _, mf_new = pack_model(model_id, prefix, K, data, vma_to_off, tmap, source_sha, write=False)
            for tname, info in mf_old["tensors"].items():
                if mf_new["tensors"][tname]["sha256"] != info["sha256"]:
                    raise ValueError(f"Standard {model_id} tensor {tname} differs from v1.3 binary!")
            print(f"[=] Verified existing {model_id}.bin matches v1.3 {prefix} (99/99 tensors identical)")

    for model_id, prefix, K in FOLDED_MODELS:
        pack_model(model_id, prefix, K, data, vma_to_off, tmap, source_sha, write=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
