#!/usr/bin/env python3
"""
native-benchmark/tools/coreml_plan.py

Prints where Core ML places each operation of an exported VSR model (MLComputePlan) and a
summary per op type and device, weighted by Core ML's estimated cost.

Usage:
    uv run --python 3.12 --with coremltools --with numpy \
        tools/coreml_plan.py build/coreml/medium_1920x1080_d3.mlpackage [--units ane|all|gpu|cpu] [--ops]
"""

from __future__ import annotations

import argparse
import collections
import subprocess
import sys
from pathlib import Path

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

UNITS = {
    "ane": ct.ComputeUnit.CPU_AND_NE,
    "all": ct.ComputeUnit.ALL,
    "gpu": ct.ComputeUnit.CPU_AND_GPU,
    "cpu": ct.ComputeUnit.CPU_ONLY,
}


def device_name(dev) -> str:
    n = type(dev).__name__
    return {"MLNeuralEngineComputeDevice": "ANE", "MLGPUComputeDevice": "GPU", "MLCPUComputeDevice": "CPU"}.get(n, n)


def compiled_path(model: str) -> str:
    """A .mlmodelc next to the .mlpackage (compiled with coremlcompiler when missing or stale)."""
    src = Path(model)
    if src.suffix == ".mlmodelc":
        return str(src)
    out = src.with_suffix(".mlmodelc")
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(src), str(src.parent)],
                       check=True, stdout=subprocess.DEVNULL)
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--units", choices=UNITS, default="ane")
    ap.add_argument("--ops", action="store_true", help="list every operation")
    args = ap.parse_args()

    compiled = compiled_path(args.model)
    plan = MLComputePlan.load_from_path(compiled, compute_units=UNITS[args.units])
    program = plan.model_structure.program
    if program is None:
        raise SystemExit("not an ML program")
    ops = program.functions["main"].block.operations

    by_dev = collections.Counter()
    cost_by_dev = collections.Counter()
    by_type = collections.defaultdict(collections.Counter)
    for op in ops:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        dev = device_name(usage.preferred_compute_device) if usage else "-"
        supported = ",".join(sorted(device_name(d) for d in usage.supported_compute_devices)) if usage else "-"
        w = cost.weight if cost else 0.0
        if op.operator_name in ("const",):
            continue
        by_dev[dev] += 1
        cost_by_dev[dev] += w
        by_type[op.operator_name][dev] += 1
        if args.ops:
            outs = ",".join(o.name for o in op.outputs)
            print(f"{op.operator_name:28s} {dev:4s} supported={supported:12s} cost={w:.4f} {outs}")

    print(f"model {args.model}  units={args.units}")
    print("ops per device:  " + "  ".join(f"{d}={n}" for d, n in by_dev.most_common()))
    print("cost per device: " + "  ".join(f"{d}={c:.3f}" for d, c in cost_by_dev.most_common()))
    for t, c in sorted(by_type.items()):
        print(f"  {t:28s} " + "  ".join(f"{d}={n}" for d, n in c.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
