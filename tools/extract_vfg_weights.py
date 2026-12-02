#!/usr/bin/env python3
"""Extract NVIDIA VideoFX SDK 1.3 FGX_Small (NoviNarwhaleFp16) weights into
a packed WebGPU weight bundle.

Usage:
    NVIDIA_VFG_LIB=/path/to/libnvVFXVideoFrameGeneration.so \
        python3 tools/extract_vfg_weights.py

    # or pass the shared library path explicitly:
    python3 tools/extract_vfg_weights.py \
        --lib /path/to/libnvVFXVideoFrameGeneration.so \
        --out-dir extension/public/weights

Produces:
    extension/public/weights/vfg-small.bin   (16-byte aligned little-endian FP16)
    extension/public/weights/vfg-small.json  (manifest with shapes, offsets, SHA-256)

Notes:
    - Uses Python 3 standard library only (zero third-party dependencies).
    - Parses the ELF64 .dynsym/.dynstr/.rela.dyn/.symtab sections directly to
      resolve all 130 entries of NVP_FGX_Weights::c_NoviNarwhaleFp16 and
      verifies exact byte sizes, logical shapes, and finite FP16 values.
    - The extracted weights are NVIDIA-derived parameters for personal use;
      do not redistribute them.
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
from typing import Dict, List, Tuple

ALIGN_BYTES = 16
FORMAT_VERSION = 1
EXPECTED_TENSOR_COUNT = 130
EXPECTED_RAW_BYTES = 2_438_440

C_ARRAY_SYMBOL = "_ZN15NVP_FGX_WeightsL18c_NoviNarwhaleFp16E"
WEIGHT_NS_PREFIX = "_ZN15NVP_FGX_Weights16NoviNarwhaleFp16"


def prod(shape: List[int]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def build_tensor_metadata() -> Dict[str, Tuple[List[int], str, str]]:
    """Canonical (logical_shape, stage, kind) for all 130 FGX_Small tensors.

    All conv weights are stored in PyTorch OIHW [C_out, C_in, kH, kW] order.
    All linear weights are stored in PyTorch [C_out, C_in] order.
    Attention pos_embedding is [num_heads, 64, 64] (8x8 window relative bias).
    """
    meta: Dict[str, Tuple[List[int], str, str]] = {
        # Stage 1: CNN feature pyramid (block1 / patch_embed2 / block2 / patch_embed3 / block3)
        "feature_bone_block1_conv_0_weight": ([8, 6, 3, 3], "block1", "conv_weight"),
        "feature_bone_block1_conv_0_bias": ([8], "block1", "conv_bias"),
        "feature_bone_block1_conv_1_weight": ([8], "block1", "prelu"),
        "feature_bone_block1_conv_2_weight": ([8, 8, 3, 3], "block1", "conv_weight"),
        "feature_bone_block1_conv_2_bias": ([8], "block1", "conv_bias"),
        "feature_bone_block1_conv_3_weight": ([8], "block1", "prelu"),
        "feature_bone_patch_embed2_0_weight": ([16, 8, 3, 3], "patch_embed2", "conv_weight"),
        "feature_bone_patch_embed2_0_bias": ([16], "patch_embed2", "conv_bias"),
        "feature_bone_patch_embed2_1_weight": ([16], "patch_embed2", "prelu"),
        "feature_bone_block2_conv_0_weight": ([16, 16, 3, 3], "block2", "conv_weight"),
        "feature_bone_block2_conv_0_bias": ([16], "block2", "conv_bias"),
        "feature_bone_block2_conv_1_weight": ([16], "block2", "prelu"),
        "feature_bone_block2_conv_2_weight": ([16, 16, 3, 3], "block2", "conv_weight"),
        "feature_bone_block2_conv_2_bias": ([16], "block2", "conv_bias"),
        "feature_bone_block2_conv_3_weight": ([16], "block2", "prelu"),
        "feature_bone_patch_embed3_0_weight": ([32, 16, 3, 3], "patch_embed3", "conv_weight"),
        "feature_bone_patch_embed3_0_bias": ([32], "patch_embed3", "conv_bias"),
        "feature_bone_patch_embed3_1_weight": ([32], "patch_embed3", "prelu"),
        "feature_bone_block3_conv_0_weight": ([32, 32, 3, 3], "block3", "conv_weight"),
        "feature_bone_block3_conv_0_bias": ([32], "block3", "conv_bias"),
        "feature_bone_block3_conv_1_weight": ([32], "block3", "prelu"),
        "feature_bone_block3_conv_2_weight": ([32, 32, 3, 3], "block3", "conv_weight"),
        "feature_bone_block3_conv_2_bias": ([32], "block3", "conv_bias"),
        "feature_bone_block3_conv_3_weight": ([32], "block3", "prelu"),
        # Stage 2: Multi-scale dilated fusion (patch_embed4)
        "feature_bone_patch_embed4_layers_0_weight": ([8, 32, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_0_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_1_weight": ([8, 16, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_1_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_2_weight": ([8, 16, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_2_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_3_weight": ([8, 8, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_3_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_4_weight": ([8, 8, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_4_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_5_weight": ([8, 8, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_5_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_layers_6_weight": ([8, 8, 3, 3], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_layers_6_bias": ([8], "patch_embed4", "conv_bias"),
        "feature_bone_patch_embed4_proj_weight": ([64, 56, 1, 1], "patch_embed4", "conv_weight"),
        "feature_bone_patch_embed4_proj_bias": ([64], "patch_embed4", "conv_bias"),
        # Stage 4 entry: patch_embed5 (1/8x -> 1/16x)
        "feature_bone_patch_embed5_proj_weight": ([128, 64, 3, 3], "patch_embed5", "conv_weight"),
        "feature_bone_patch_embed5_proj_bias": ([128], "patch_embed5", "conv_bias"),
        # Stage 6: Flow/mask head (block_0, at 1/4x)
        "block_0_conv_0_0_weight": ([32, 15, 3, 3], "block_0", "conv_weight"),
        "block_0_conv_0_0_bias": ([32], "block_0", "conv_bias"),
        "block_0_conv_0_1_weight": ([32], "block_0", "prelu"),
        "block_0_conv_1_0_weight": ([32, 32, 3, 3], "block_0", "conv_weight"),
        "block_0_conv_1_0_bias": ([32], "block_0", "conv_bias"),
        "block_0_conv_1_1_weight": ([32], "block_0", "prelu"),
        "block_0_conv_2_0_weight": ([12, 32, 3, 3], "block_0", "conv_weight"),
        "block_0_conv_2_0_bias": ([12], "block_0", "conv_bias"),
    }

    # Stage 3 (block4: 4x Window Attention, C=64, heads=2) and
    # Stage 4 (block5: 4x Window Attention, C=128, heads=4)
    for stage, dim, heads in (("block4", 64, 2), ("block5", 128, 4)):
        for blk in range(4):
            p = f"feature_bone_{stage}_block_{blk}"
            s = f"{stage}.block_{blk}"
            meta[f"{p}_window_norm_norm_weight"] = ([dim], s, "rmsnorm_weight")
            meta[f"{p}_window_attention_pos_embedding"] = ([heads, 64, 64], s, "pos_embedding")
            meta[f"{p}_window_attention_to_qkv_weight"] = ([3 * dim, dim], s, "linear_weight")
            meta[f"{p}_window_attention_to_out_weight"] = ([dim, dim], s, "linear_weight")
            meta[f"{p}_window_attention_to_out_bias"] = ([dim], s, "linear_bias")
            meta[f"{p}_ff_norm_norm_weight"] = ([dim], s, "rmsnorm_weight")
            meta[f"{p}_feed_forward_net_0_weight"] = ([4 * dim, dim], s, "linear_weight")
            meta[f"{p}_feed_forward_net_0_bias"] = ([4 * dim], s, "linear_bias")
            meta[f"{p}_feed_forward_net_2_weight"] = ([dim, 4 * dim], s, "linear_weight")
            meta[f"{p}_feed_forward_net_2_bias"] = ([dim], s, "linear_bias")

    assert len(meta) == EXPECTED_TENSOR_COUNT
    return meta


def parse_short_name(mangled: str) -> str:
    """Extract canonical tensor name from mangled NVP_FGX_Weights::NoviNarwhaleFp16::module_net_* symbol."""
    marker = "module_net_"
    idx = mangled.find(marker)
    if idx < 0 or not mangled.endswith("E"):
        raise ValueError(f"Unexpected mangled symbol name: {mangled}")
    return mangled[idx + len(marker) : -1]


def parse_elf64(lib_path: Path):
    """Parse ELF64 section headers, symbol tables, and PT_LOAD / section VA->offset map."""
    with lib_path.open("rb") as f:
        ehdr = f.read(64)
        if ehdr[:4] != b"\x7fELF" or ehdr[4] != 2 or ehdr[5] != 1:
            raise ValueError(f"{lib_path} is not a little-endian 64-bit ELF file")

        e_shoff = struct.unpack_from("<Q", ehdr, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", ehdr, 58)
        if e_shentsize != 64:
            raise ValueError(f"Unexpected ELF64 section header entry size: {e_shentsize}")

        f.seek(e_shoff)
        shdrs = [struct.unpack("<IIQQQQIIQQ", f.read(64)) for _ in range(e_shnum)]

        shstr_off, shstr_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
        f.seek(shstr_off)
        shstr = f.read(shstr_sz)

        sections = {}
        for sh in shdrs:
            name_off = sh[0]
            end = shstr.index(b"\0", name_off)
            name = shstr[name_off:end].decode("ascii")
            sections[name] = {
                "sh_type": sh[1],
                "sh_flags": sh[2],
                "sh_addr": sh[3],
                "sh_offset": sh[4],
                "sh_size": sh[5],
            }

        def read_sec(name: str) -> bytes:
            if name not in sections:
                raise ValueError(f"Required ELF section {name!r} not found in {lib_path}")
            sec = sections[name]
            f.seek(sec["sh_offset"])
            return f.read(sec["sh_size"])

        dynsym = read_sec(".dynsym")
        dynstr = read_sec(".dynstr")
        rela_dyn = read_sec(".rela.dyn")

        symtab_names = set()
        if ".symtab" in sections and ".strtab" in sections:
            symtab = read_sec(".symtab")
            strtab = read_sec(".strtab")
            for off in range(0, len(symtab), 24):
                st_name = struct.unpack_from("<I", symtab, off)[0]
                end = strtab.index(b"\0", st_name)
                nm = strtab[st_name:end].decode("ascii", errors="replace")
                if nm.startswith(WEIGHT_NS_PREFIX):
                    symtab_names.add(nm)

        # Find c_NoviNarwhaleFp16 in .dynsym (or .symtab)
        c_array_va = None
        c_array_size = None
        for off in range(0, len(dynsym), 24):
            st_name, _info, _other, _shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", dynsym, off)
            end = dynstr.index(b"\0", st_name)
            nm = dynstr[st_name:end].decode("ascii", errors="replace")
            if nm == C_ARRAY_SYMBOL:
                c_array_va = st_val
                c_array_size = st_size
                break

        if c_array_va is None or c_array_size is None:
            # Fallback to .symtab (c_NoviNarwhaleFp16 is local `d` symbol in .data.rel.ro)
            symtab = read_sec(".symtab")
            strtab = read_sec(".strtab")
            for off in range(0, len(symtab), 24):
                st_name, _info, _other, _shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", symtab, off)
                end = strtab.index(b"\0", st_name)
                nm = strtab[st_name:end].decode("ascii", errors="replace")
                if nm == C_ARRAY_SYMBOL:
                    c_array_va = st_val
                    c_array_size = st_size
                    break

        if c_array_va is None or c_array_size is None:
            raise ValueError(f"Symbol {C_ARRAY_SYMBOL} not found in {lib_path}")

        n_entries = c_array_size // 8
        if n_entries != EXPECTED_TENSOR_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_TENSOR_COUNT} entries in c_NoviNarwhaleFp16, got {n_entries}"
            )

        # Resolve all R_X86_64_64 relocations inside c_NoviNarwhaleFp16
        ordered_entries: Dict[int, Tuple[str, int, int]] = {}
        for off in range(0, len(rela_dyn), 24):
            r_off, r_info, r_add = struct.unpack_from("<QQq", rela_dyn, off)
            if c_array_va <= r_off < c_array_va + c_array_size:
                idx = (r_off - c_array_va) // 8
                r_type = r_info & 0xFFFFFFFF
                sym_idx = r_info >> 32
                if r_type != 1:  # R_X86_64_64
                    raise ValueError(f"Unexpected relocation type {r_type} at index {idx}")
                st_name, _info, _other, _shndx, st_val, st_size = struct.unpack_from(
                    "<IBBHQQ", dynsym, sym_idx * 24
                )
                end = dynstr.index(b"\0", st_name)
                nm = dynstr[st_name:end].decode("ascii")
                ordered_entries[idx] = (nm, st_val + r_add, st_size)

        if len(ordered_entries) != EXPECTED_TENSOR_COUNT:
            raise ValueError(
                f"Resolved {len(ordered_entries)} relocations in c_NoviNarwhaleFp16, "
                f"expected {EXPECTED_TENSOR_COUNT}"
            )

        # Cross-check against .symtab NoviNarwhaleFp16 symbols
        resolved_names = {ordered_entries[i][0] for i in range(EXPECTED_TENSOR_COUNT)}
        if symtab_names and resolved_names != symtab_names:
            missing = symtab_names - resolved_names
            extra = resolved_names - symtab_names
            raise ValueError(f"Symbol mismatch vs .symtab: missing={missing}, extra={extra}")

        # Helper to map VA -> file offset using PROGBITS allocated sections
        prog_secs = [
            sec for sec in sections.values()
            if sec["sh_type"] == 1 and sec["sh_addr"] != 0 and sec["sh_size"] != 0
        ]

        def va_to_file_offset(va: int, size: int) -> int:
            for sec in prog_secs:
                start = sec["sh_addr"]
                end = start + sec["sh_size"]
                if start <= va and va + size <= end:
                    return sec["sh_offset"] + (va - start)
            raise ValueError(f"Virtual address 0x{va:x} (size {size}) not mapped to any PROGBITS section")

        tensors_raw: List[Tuple[int, str, bytes]] = []
        for i in range(EXPECTED_TENSOR_COUNT):
            mangled, va, size = ordered_entries[i]
            file_off = va_to_file_offset(va, size)
            f.seek(file_off)
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError(f"Short read for {mangled}: got {len(raw)} of {size} bytes")
            tensors_raw.append((i, mangled, raw))

        return tensors_raw


def validate_fp16(raw: bytes, name: str) -> Tuple[float, float]:
    """Ensure every IEEE-754 binary16 element is finite; return (min, max)."""
    if len(raw) % 2 != 0:
        raise ValueError(f"{name}: byte length {len(raw)} is not a multiple of 2")
    count = len(raw) // 2
    vals = struct.unpack(f"<{count}e", raw)
    lo = math.inf
    hi = -math.inf
    for idx, v in enumerate(vals):
        if not math.isfinite(v):
            raise ValueError(f"{name}: non-finite FP16 value {v!r} at element {idx}")
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return lo, hi


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(lib_path: Path, out_dir: Path) -> None:
    if not lib_path.is_file():
        raise FileNotFoundError(f"SDK library not found: {lib_path}")

    meta_map = build_tensor_metadata()
    tensors_raw = parse_elf64(lib_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "vfg-small.bin"
    json_path = out_dir / "vfg-small.json"

    blob = bytearray()
    manifest_tensors: Dict[str, dict] = {}
    raw_total = 0

    for c_index, mangled, raw in tensors_raw:
        short_name = parse_short_name(mangled)
        if short_name not in meta_map:
            raise KeyError(f"Unmapped tensor {short_name!r} (c_index={c_index})")

        logical_shape, stage, kind = meta_map[short_name]
        expected_bytes = prod(logical_shape) * 2
        if len(raw) != expected_bytes:
            raise ValueError(
                f"{short_name}: byte size {len(raw)} != expected {expected_bytes} for shape {logical_shape}"
            )

        vmin, vmax = validate_fp16(raw, short_name)

        rem = len(blob) % ALIGN_BYTES
        if rem:
            blob.extend(b"\x00" * (ALIGN_BYTES - rem))
        offset = len(blob)
        blob.extend(raw)
        raw_total += len(raw)

        manifest_tensors[short_name] = {
            "c_index": c_index,
            "stage": stage,
            "kind": kind,
            "offset": offset,
            "size": len(raw),
            "dtype": "float16",
            "logical_shape": logical_shape,
            "min": round(vmin, 6),
            "max": round(vmax, 6),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    # Pad final bundle size to ALIGN_BYTES for clean WebGPU buffer mapping
    rem = len(blob) % ALIGN_BYTES
    if rem:
        blob.extend(b"\x00" * (ALIGN_BYTES - rem))

    if raw_total != EXPECTED_RAW_BYTES:
        raise ValueError(f"Expected {EXPECTED_RAW_BYTES} raw FP16 bytes, got {raw_total}")

    bundle_bytes = bytes(blob)
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()

    bin_path.write_bytes(bundle_bytes)

    manifest = {
        "model": "vfg-small",
        "source_model": "FGX_Small / NVP_FGX_Weights::NoviNarwhaleFp16",
        "format_version": FORMAT_VERSION,
        "byte_order": "little_endian",
        "alignment_bytes": ALIGN_BYTES,
        "tensor_count": len(manifest_tensors),
        "raw_payload_bytes": raw_total,
        "total_size_bytes": len(bundle_bytes),
        "bundle_sha256": bundle_sha256,
        "source_lib_sha256": sha256_file(lib_path),
        "tensors": manifest_tensors,
    }
    json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"Extracted {len(manifest_tensors)} FP16 tensors ({raw_total:,} raw bytes -> "
        f"{len(bundle_bytes):,} aligned bytes)\n"
        f"  bin:  {bin_path} (sha256={bundle_sha256[:16]}...)\n"
        f"  json: {json_path}"
    )


def main(argv: List[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "extension" / "public" / "weights"

    parser = argparse.ArgumentParser(
        description="Extract NVIDIA FGX_Small (NoviNarwhaleFp16) weights into vfg-small.{bin,json}."
    )
    parser.add_argument(
        "--lib",
        default=os.environ.get("NVIDIA_VFG_LIB", ""),
        help="Path to libnvVFXVideoFrameGeneration.so (or set NVIDIA_VFG_LIB env var).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help=f"Output directory for vfg-small.bin and vfg-small.json (default: {default_out}).",
    )
    args = parser.parse_args(argv)

    if not args.lib:
        parser.error("Provide --lib /path/to/libnvVFXVideoFrameGeneration.so or set NVIDIA_VFG_LIB.")

    extract(Path(args.lib), args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
