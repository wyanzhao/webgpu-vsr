#!/usr/bin/env python3
"""
native-benchmark/tools/export_coreml.py

Builds Core ML (ML Program) versions of the folded VSR U-Net (low, medium) for the ANE
feasibility experiment. The model covers the network body only:

    x0 [1, 16, H0, W0] fp16  ->  5 RBs, 4 pools, 4 TBs  ->  d3 [1, K0, H0, W0] fp16   (cut "d3")
                                                         ->  z  [1, 48, H0, W0] fp16   (cut "logits")

The fold (vsr_prep) and the head composition (baseline, T, dlpp_postProcessE) stay on Metal, so
their bit-exact contracts are untouched. Inside the model the ANE decides accumulation precision
and rounding; this path is validated against tolerances, never bit-exactly.

Graph (same as Sources/CPUReference.swift):
    RB(x)    = ELU(C3_1(ELU(C3_0(x)))) + C1(x)          C1 has no bias (stored bias is zero)
    pool     = 2x2 average, stride 2
    TB_j(d)  = RB(concat[ELU(C3_u(nearest2x(d))), skip_{3-j}])
    logits   = C1_head(ELU(C3_head(d3)))

Usage (coremltools is not a dependency of the regular build; run it in an isolated env):
    uv run --python 3.12 --with coremltools --with numpy \
        tools/export_coreml.py build --models low,medium --sizes 960x540,1280x720,1920x1080 --cut d3
Writes build/coreml/<model>_<W>x<H>_<cut>.mlpackage (W x H is the source frame size).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def level0_size(model: dict, width: int, height: int) -> tuple[int, int]:
    """Level-0 grid of Geometry in Sources/ModelSpec.swift."""
    a = model["input_alignment"]
    tw = a * ((width + a - 1) // a)
    th = a * ((height + a - 1) // a)
    f = model["fold_factor"]
    w0, h0 = tw // f, th // f
    if w0 % 16 or h0 % 16:
        raise SystemExit(f"level-0 grid {w0}x{h0} not divisible by 16")
    return w0, h0


class Weights:
    def __init__(self, model: dict):
        self.model = model
        self.blob = Path(model["weights_bin"]).read_bytes()
        self.manifest = json.loads(Path(model["weights_manifest"]).read_text())["tensors"]

    def tensor(self, name: str) -> np.ndarray:
        t = self.manifest[name]
        if t["dtype"] != "float16":
            raise SystemExit(f"{name}: dtype {t['dtype']}")
        a = np.frombuffer(self.blob, dtype="<f2", count=t["size"] // 2, offset=t["offset"]).astype(np.float16)
        if not np.isfinite(a).all():
            raise SystemExit(f"{name}: non-finite values")
        return a.reshape(t["physical_shape"])

    def conv(self, cid: str) -> tuple[np.ndarray, np.ndarray]:
        spec = self.model["convs"][cid]
        k, c, r, s = spec["logical_KCRS"]
        w = self.tensor(spec["weight"])
        if list(w.shape) == [k, r, s, c]:          # physical KRSC -> logical OIHW
            w = w.transpose(0, 3, 1, 2)
        elif list(w.shape) != [k, c, r, s]:
            raise SystemExit(f"{cid}: physical shape {w.shape} does not match KCRS {spec['logical_KCRS']}")
        b = self.tensor(spec["bias"]).reshape(k)
        return np.ascontiguousarray(w), b


def build_program(model: dict, w0: int, h0: int, cut: str):
    W = Weights(model)
    cin = 12 if cut == "packed" else model["input_channels"]

    def conv(x, cid, elu: bool, bias: bool = True):
        w, b = W.conv(cid)
        if cut == "packed" and cid in ("rb0.c0", "rb0.projection"):
            w = np.ascontiguousarray(w[:, [i for i in range(16) if i % 4 != 3]])
        pad = (w.shape[2] - 1) // 2
        kwargs = dict(x=x, weight=w, strides=[1, 1], pad_type="custom", pad=[pad] * 4, name=cid.replace(".", "_"))
        if bias:
            kwargs["bias"] = b
        elif np.any(b != 0):
            raise SystemExit(f"{cid}: projection bias is not zero")
        y = mb.conv(**kwargs)
        return mb.elu(x=y, alpha=1.0, name=cid.replace(".", "_") + "_elu") if elu else y

    def rb(x, prefix):
        m = conv(x, f"{prefix}.c0", elu=True)
        e = conv(m, f"{prefix}.c1", elu=True)
        p = conv(x, f"{prefix}.projection", elu=False, bias=False)
        return mb.add(x=e, y=p, name=f"{prefix}_merge")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, cin, h0, w0), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def prog(x0):
        x = x0
        skips = []
        for i in range(4):
            s = rb(x, f"rb{i}")
            skips.append(s)
            x = mb.avg_pool(x=s, kernel_sizes=[2, 2], strides=[2, 2], pad_type="valid", name=f"pool{i}")
        d = rb(x, "rb4")
        for j in range(4):
            u = mb.upsample_nearest_neighbor(x=d, scale_factor_height=2, scale_factor_width=2, name=f"tb{j}_up2x")
            u = conv(u, f"tb{j}.u", elu=True)
            cat = mb.concat(values=[u, skips[3 - j]], axis=1, name=f"tb{j}_cat")
            d = rb(cat, f"tb{j}")
        if cut in ("d3", "packed"):
            return mb.identity(x=d, name="d3")
        h = conv(d, "head.c0", elu=True)
        return mb.identity(x=conv(h, "head.c1", elu=False), name="logits")

    return prog


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", type=Path)
    ap.add_argument("--models", default="low,medium")
    ap.add_argument("--sizes", default="960x540,1280x720,1920x1080")
    ap.add_argument("--cut", choices=["d3", "logits"], default="d3")
    args = ap.parse_args()

    out_dir = args.build_dir / "coreml"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.models.split(","):
        model = json.loads((args.build_dir / "models" / f"{name}.json").read_text())
        if model["family"] != "folded":
            raise SystemExit(f"{name}: only the folded models (low, medium) are supported")
        for size in args.sizes.split(","):
            width, height = (int(v) for v in size.lower().split("x"))
            w0, h0 = level0_size(model, width, height)
            prog = build_program(model, w0, h0, args.cut)
            out_name = "d3" if args.cut == "d3" else "logits"
            mlmodel = ct.convert(
                prog,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15,
                outputs=[ct.TensorType(name=out_name, dtype=np.float16)],
            )
            mlmodel.short_description = f"VSR {name} U-Net body, x0 {w0}x{h0} -> {out_name} ({width}x{height} source)"
            path = out_dir / f"{name}_{width}x{height}_{args.cut}.mlpackage"
            mlmodel.save(str(path))
            print(f"wrote {path}  (x0 1x{model['input_channels']}x{h0}x{w0})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
