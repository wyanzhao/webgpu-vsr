#!/usr/bin/env python3
"""
tools/extract_truehdr_weights.py

Extracts the NVIDIA TrueHDR 1.3 (libnvidia-ngx-truehdr.so.1.2.3) Flatten_DLDebander
4-layer CNN FP16 weights & biases and the truehdr_debanding polar-jitter uint8 LUTs
(randR, randAngle) into a WebGPU-ready binary bundle and manifest.

Inputs (read-only):
  Path to libnvidia-ngx-truehdr.so.1.2.3 via CLI argument or NVIDIA_TRUEHDR_LIB env var.

Outputs:
  extension/public/weights/truehdr-deband.bin   16-byte aligned contiguous payload
  extension/public/weights/truehdr-deband.json  offsets, sizes, dtypes, shapes, SHA-256

All 4-D convolution weights are unswizzled from NVIDIA Tensor Core MMA (m16n8k16 / m16n8k8)
packed layout into standard KRSC ([K, R, S, C] = [C_out, K_h, K_w, C_in]) FP16 little-endian,
matching the repository's VSR weight bundle convention. Layers 0..2 are cross-checked
bit-for-bit against the embedded sm_75 m16n8k8 weight tables in the same binary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import NamedTuple

ALIGNMENT = 16
EXPECTED_SO_SHA256 = "2ec41bc1a5664c44f2a8a97ab59e60890ab3becda143b753337d12588c993688"


class LayerSpec(NamedTuple):
    name: str
    op: str
    cout: int
    kh: int
    kw: int
    cin: int
    k_mma: int
    rodata_vma: int
    blob_bytes: int
    sm75_k8_vma: int | None


# Exact .rodata VMAs (where .rodata VMA == file offset) in libnvidia-ngx-truehdr.so.1.2.3
# Each blob stores [active weights | unused zero half | 16x-replicated bias tiles (128 f16 per 8 ch)].
LAYERS: tuple[LayerSpec, ...] = (
    LayerSpec("conv0", "7x7", 32, 7, 7, 16, 16, 0x15FDE0, 0x18C00, 0x1EECE0),
    LayerSpec("conv1", "5x5", 64, 5, 5, 32, 16, 0x115AA0, 0x32800, 0x1A1DC0),
    LayerSpec("conv2", "3x3", 32, 3, 3, 64, 16, 0x1036A0, 0x12400, 0x185FA0),
    LayerSpec("conv3", "3x3",  8, 3, 3, 32,  8, 0x19F8C0, 0x02500, None),
)

# Exact .data VMAs for truehdr_debanding uint8 LUTs
LUT_LEN_VMA = 0x52F560
RAND_R_VMA = 0x52F580
RAND_ANGLE_VMA = 0x4B53C0
EXPECTED_LUT_LEN = 500128


def parse_elf_sections(data: bytes) -> dict[str, tuple[int, int, int]]:
    """Return {section_name: (vma, file_offset, size)} for a 64-bit little-endian ELF."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("Input file is not a 64-bit little-endian ELF shared library")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    sections: dict[str, tuple[int, int, int]] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, _sh_type, _sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        end = data.index(b"\x00", shstr_off + sh_name)
        name = data[shstr_off + sh_name : end].decode("ascii", errors="replace")
        sections[name] = (sh_addr, sh_offset, sh_size)
    return sections


def read_vma(data: bytes, sections: dict[str, tuple[int, int, int]], vma: int, size: int) -> bytes:
    for _name, (sh_addr, sh_offset, sh_size) in sections.items():
        if sh_addr != 0 and sh_addr <= vma and vma + size <= sh_addr + sh_size:
            foff = sh_offset + (vma - sh_addr)
            return data[foff : foff + size]
    raise ValueError(f"VMA range [0x{vma:x}, 0x{vma + size:x}) not found in any ELF section")


def unpack_mma_blob(
    blob: bytes, cout: int, kh: int, kw: int, cin: int, k_mma: int
) -> tuple[bytes, bytes]:
    """
    Unpack a Flatten_DLDebander FP16 weight+bias blob into:
      - weight_krsc: bytes of FP16 [cout, kh, kw, cin] (little-endian)
      - bias:        bytes of FP16 [cout] (little-endian)
    """
    n_weight = cout * kh * kw * cin
    n_bias_tiles = (cout // 8) * 128
    expected_bytes = (2 * n_weight + n_bias_tiles) * 2
    if len(blob) != expected_bytes:
        raise ValueError(f"Blob size {len(blob)} != expected {expected_bytes}")

    raw_u16 = struct.unpack(f"<{len(blob) // 2}H", blob)

    # Verify the second half of the weight buffer is all-zero padding (never read by kernels)
    zero_half = raw_u16[n_weight : 2 * n_weight]
    if any(zero_half):
        raise ValueError("Expected zero padding in second half of weight blob, found non-zero data")

    # Extract and verify 16x-replicated bias tiles (8 channels repeated 16 times per tile)
    b_raw = raw_u16[2 * n_weight :]
    bias_u16: list[int] = []
    for cb in range(cout // 8):
        tile = b_raw[cb * 128 : (cb + 1) * 128]
        base8 = tile[:8]
        for rep in range(1, 16):
            if tile[rep * 8 : (rep + 1) * 8] != base8:
                raise ValueError(f"Bias tile {cb} repetition {rep} mismatch")
        bias_u16.extend(base8)

    # Unswizzle weights into KRSC [cout, kh, kw, cin]
    w_raw = raw_u16[:n_weight]
    weight_u16 = [0] * n_weight
    out_idx = 0
    for co in range(cout):
        cb, cl = co // 8, co % 8
        for r in range(kh):
            for s in range(kw):
                base = (((cb * kh + r) * kw + s) * cin) * 8
                for ci in range(cin):
                    cib, cil = ci // k_mma, ci % k_mma
                    if k_mma == 16:
                        # m16n8k16.row.col lane-interleaved k order:
                        # [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
                        sw = ((cil % 8) // 2) * 4 + (cil // 8) * 2 + (cil % 2)
                    elif k_mma == 8:
                        sw = cil
                    else:
                        raise ValueError(f"Unsupported k_mma={k_mma}")
                    weight_u16[out_idx] = w_raw[base + cib * (8 * k_mma) + cl * k_mma + sw]
                    out_idx += 1

    weight_bytes = struct.pack(f"<{n_weight}H", *weight_u16)
    bias_bytes = struct.pack(f"<{cout}H", *bias_u16)
    return weight_bytes, bias_bytes


def check_fp16_finite(name: str, payload: bytes) -> None:
    for (val,) in struct.iter_unpack("<e", payload):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite FP16 value found in {name}")


def resolve_lib_path(cli_arg: str | None) -> Path:
    raw = cli_arg or os.environ.get("NVIDIA_TRUEHDR_LIB")
    if not raw:
        raise SystemExit(
            "Provide path to libnvidia-ngx-truehdr.so.1.2.3 via CLI argument or "
            "NVIDIA_TRUEHDR_LIB environment variable."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"Library file not found: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lib_path",
        nargs="?",
        default=None,
        help="Path to libnvidia-ngx-truehdr.so.1.2.3 (or set NVIDIA_TRUEHDR_LIB)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "extension" / "public" / "weights",
        help="Output directory (default: extension/public/weights)",
    )
    args = parser.parse_args()

    lib_path = resolve_lib_path(args.lib_path)
    data = lib_path.read_bytes()
    source_sha256 = hashlib.sha256(data).hexdigest()
    if source_sha256 != EXPECTED_SO_SHA256:
        print(
            f"[!] Warning: source SHA-256 {source_sha256} != expected {EXPECTED_SO_SHA256}",
            file=sys.stderr,
        )

    sections = parse_elf_sections(data)
    binary = bytearray()
    raw_total = 0
    tensors: dict[str, dict] = {}

    def append_tensor(
        name: str,
        payload: bytes,
        dtype: str,
        logical_shape: list[int],
        physical_shape: list[int],
        physical_layout: str | None,
        layer: str,
        kind: str,
        op: str,
    ) -> None:
        nonlocal raw_total
        binary.extend(b"\x00" * ((-len(binary)) % ALIGNMENT))
        offset = len(binary)
        binary.extend(payload)
        raw_total += len(payload)
        tensors[name] = {
            "offset": offset,
            "size": len(payload),
            "dtype": dtype,
            "logical_shape": logical_shape,
            "physical_shape": physical_shape,
            "physical_layout": physical_layout,
            "layer": layer,
            "kind": kind,
            "op": op,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    # 1. Extract and cross-check all 4 Flatten_DLDebander CNN layers
    for spec in LAYERS:
        blob = read_vma(data, sections, spec.rodata_vma, spec.blob_bytes)
        w_bytes, b_bytes = unpack_mma_blob(
            blob, spec.cout, spec.kh, spec.kw, spec.cin, spec.k_mma
        )
        check_fp16_finite(f"{spec.name}_weight", w_bytes)
        check_fp16_finite(f"{spec.name}_bias", b_bytes)

        # Bit-for-bit cross-check against sm_75 m16n8k8 blob when present
        if spec.sm75_k8_vma is not None:
            blob_k8 = read_vma(data, sections, spec.sm75_k8_vma, spec.blob_bytes)
            w_k8, b_k8 = unpack_mma_blob(
                blob_k8, spec.cout, spec.kh, spec.kw, spec.cin, 8
            )
            if w_bytes != w_k8 or b_bytes != b_k8:
                raise RuntimeError(
                    f"{spec.name}: k16 vs sm_75 k8 unpacked bit-exact cross-check FAILED"
                )

        append_tensor(
            name=f"Flatten_DLDebander_{spec.name}_weight_{spec.op}",
            payload=w_bytes,
            dtype="float16",
            logical_shape=[spec.cout, spec.cin, spec.kh, spec.kw],
            physical_shape=[spec.cout, spec.kh, spec.kw, spec.cin],
            physical_layout="KRSC",
            layer=spec.name,
            kind="weight",
            op=spec.op,
        )
        append_tensor(
            name=f"Flatten_DLDebander_{spec.name}_bias_{spec.op}",
            payload=b_bytes,
            dtype="float16",
            logical_shape=[spec.cout],
            physical_shape=[spec.cout],
            physical_layout=None,
            layer=spec.name,
            kind="bias",
            op=spec.op,
        )

    # 2. Extract exact truehdr_debanding uint8 polar-jitter LUTs from .data
    lut_len = struct.unpack("<I", read_vma(data, sections, LUT_LEN_VMA, 4))[0]
    if lut_len != EXPECTED_LUT_LEN:
        raise ValueError(f"Unexpected debanding LUT length {lut_len} (expected {EXPECTED_LUT_LEN})")

    rand_r = read_vma(data, sections, RAND_R_VMA, lut_len)
    rand_angle = read_vma(data, sections, RAND_ANGLE_VMA, lut_len)

    append_tensor(
        name="truehdr_debanding_randR",
        payload=rand_r,
        dtype="uint8",
        logical_shape=[lut_len],
        physical_shape=[lut_len],
        physical_layout=None,
        layer="deband_lut",
        kind="lut",
        op="polar_radius",
    )
    append_tensor(
        name="truehdr_debanding_randAngle",
        payload=rand_angle,
        dtype="uint8",
        logical_shape=[lut_len],
        physical_shape=[lut_len],
        physical_layout=None,
        layer="deband_lut",
        kind="lut",
        op="polar_angle",
    )

    # 3. Write bundle + manifest
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "truehdr-deband.bin"
    manifest_path = args.out_dir / "truehdr-deband.json"

    bin_bytes = bytes(binary)
    bin_path.write_bytes(bin_bytes)

    manifest = {
        "model": "truehdr-deband",
        "format_version": 1,
        "byte_order": "little_endian",
        "alignment_bytes": ALIGNMENT,
        "source_lib_sha256": source_sha256,
        "architecture": {
            "name": "Flatten_DLDebander",
            "input_channels": 4,
            "unshuffle_factor": 2,
            "layers": [
                {
                    "name": "conv0",
                    "in_channels": 16,
                    "out_channels": 32,
                    "kernel": [7, 7],
                    "stride": 1,
                    "pad": 3,
                    "activation": "leaky_relu",
                    "leaky_slope": 0.1,
                    "post_op": "max_pool_2x2",
                },
                {
                    "name": "conv1",
                    "in_channels": 32,
                    "out_channels": 64,
                    "kernel": [5, 5],
                    "stride": 1,
                    "pad": 2,
                    "activation": "leaky_relu",
                    "leaky_slope": 0.1,
                    "post_op": None,
                },
                {
                    "name": "conv2",
                    "pre_op": "nearest_upsample_2x",
                    "in_channels": 64,
                    "out_channels": 32,
                    "kernel": [3, 3],
                    "stride": 1,
                    "pad": 1,
                    "activation": "leaky_relu",
                    "leaky_slope": 0.1,
                    "post_op": None,
                },
                {
                    "name": "conv3",
                    "pre_op": "nearest_upsample_2x",
                    "in_channels": 32,
                    "out_channels": 8,
                    "kernel": [3, 3],
                    "stride": 1,
                    "pad": 1,
                    "activation": "relu",
                    "post_op": None,
                },
            ],
            "debanding_lut_length": lut_len,
        },
        "total_size_bytes": len(bin_bytes),
        "raw_payload_bytes": raw_total,
        "bundle_sha256": hashlib.sha256(bin_bytes).hexdigest(),
        "tensor_count": len(tensors),
        "tensors": tensors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"[+] Wrote {bin_path} ({len(bin_bytes)} bytes, sha256={manifest['bundle_sha256'][:16]}...)"
    )
    print(f"[+] Wrote {manifest_path} ({len(tensors)} tensors; k16/k8 cross-check PASS)")


if __name__ == "__main__":
    main()
