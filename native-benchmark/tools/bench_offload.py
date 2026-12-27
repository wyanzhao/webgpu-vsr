"""Measure the TrueHDR and VFG convolution cuts on Core ML, excluding WebNN staging.

Run from native-benchmark with uv run --python 3.12 --with coremltools==9.0
--with numpy tools/bench_offload.py. No external weights or video are required.
"""
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "extension/public/weights"
H, W = 544, 960


def tensors():
    manifest = json.loads((WEIGHTS / "truehdr-deband.json").read_text())
    data = (WEIGHTS / "truehdr-deband.bin").read_bytes()
    result = {}
    for t in manifest["tensors"].values():
        if t.get("kind") not in ("weight", "bias"):
            continue
        x = np.frombuffer(data, "<f2", t["size"] // 2, t["offset"]).reshape(t["physical_shape"])
        if t["kind"] == "weight":
            x = x.transpose(0, 3, 1, 2).copy()
        result[t["layer"], t["kind"]] = x
    return result


def build():
    params = tensors()

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 16, H // 2, W // 2), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(folded):
        x = folded
        for i in range(4):
            if i >= 2:
                x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
            name = f"conv{i}"
            x = mb.conv(x=x, weight=params[name, "weight"], bias=params[name, "bias"], pad_type="same")
            if i == 3:
                return mb.relu(x=x, name="logits")
            x = mb.leaky_relu(x=x, alpha=np.float16(0.1))
            if i == 0:
                x = mb.max_pool(x=x, kernel_sizes=[2, 2], strides=[2, 2], pad_type="valid")

    return ct.convert(program, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE,
                      outputs=[ct.TensorType(name="logits", dtype=np.float16)])


def mask(logits):
    y = np.clip(logits.astype(np.float32), 0, 1)
    radius = y[:, 1:].sum(axis=1)
    return np.where(radius > .1, [radius * 4, y[:, 0] + radius], 0)


def bench_deband():
    model = build()
    path = ROOT / "native-benchmark/build/coreml/deband.mlpackage"
    path.parent.mkdir(exist_ok=True, parents=True)
    model.save(str(path))
    ref = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
    rng = np.random.default_rng(17)
    for kind in ("ramp", "noise"):
        frame = np.zeros((H, W, 4), dtype=np.float16)
        frame[:, :, :3] = (np.linspace(0, 1, W)[None, :, None] if kind == "ramp"
                            else rng.random((H, W, 3)))
        folded = frame.reshape(H // 2, 2, W // 2, 2, 4).transpose(0, 2, 1, 3, 4)
        inputs = {"folded": np.ascontiguousarray(folded.reshape(-1, 16).T.reshape(1, 16, H // 2, W // 2))}
        expected = mask(ref.predict(inputs)["logits"])
        times = []
        for i in range(35):
            start = time.perf_counter()
            result = model.predict(inputs)["logits"]
            if i >= 5:
                times.append(1000 * (time.perf_counter() - start))
        actual = mask(result)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta = np.abs(actual - expected)
        print(kind, "prediction ms p50/p95", np.percentile(times, [50, 95]),
              "4K mask MAE (radius px, weight)", delta.mean(axis=(1, 2, 3)),
              "gate disagreement", np.mean((expected[0] > 0) != (actual[0] > 0)))


def bench_vfg():
    # conv_fused needs all three feature levels, not only the final activation.
    manifest = json.loads((WEIGHTS / "vfg-small.json").read_text())
    data = (WEIGHTS / "vfg-small.bin").read_bytes()
    params = {}
    for t in manifest["tensors"].values():
        if t["c_index"] < 24:
            params[t["c_index"]] = np.frombuffer(data, "<f2", t["size"] // 2, t["offset"]).reshape(t["logical_shape"])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 6, H, W), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(pair):
        x = pair
        levels = []
        for i in range(8):
            stride = 2 if i in (2, 5) else 1
            x = mb.conv(x=x, weight=params[3 * i], bias=params[3 * i + 1],
                        pad_type="custom", pad=[1, 1, 1, 1], strides=[stride, stride])
            x = mb.prelu(x=x, alpha=params[3 * i + 2], name=f"layer{i + 1}")
            if i in (1, 4, 7):
                levels.append(x)
        return tuple(levels)

    model = ct.convert(program, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE,
                       outputs=[ct.TensorType(name=f"layer{i}", dtype=np.float16) for i in (2, 5, 8)])
    path = ROOT / "native-benchmark/build/coreml/vfg-front.mlpackage"
    model.save(str(path))
    inputs = {"pair": np.random.default_rng(17).random((1, 6, H, W)).astype(np.float16)}
    ref = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY).predict(inputs)
    times = []
    for i in range(35):
        start = time.perf_counter()
        result = model.predict(inputs)
        if i >= 5:
            times.append(1000 * (time.perf_counter() - start))
    print("VFG prediction ms p50/p95", np.percentile(times, [50, 95]))
    for key, value in result.items():
        assert np.isfinite(value).all()
        print(key, value.shape, "bytes", value.nbytes, "feature MAE", np.abs(value.astype(np.float32) - ref[key]).mean())


if __name__ == "__main__":
    bench_deband()
    bench_vfg()
