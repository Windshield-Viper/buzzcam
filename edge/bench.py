"""Time the ONNX models on whatever machine this runs on (meant for the Raspberry Pi).

Only needs onnxruntime and numpy, so it runs on a Pi without fastai or torch:

    python3 -m venv ~/buzzcam-venv
    ~/buzzcam-venv/bin/pip install onnxruntime numpy
    ~/buzzcam-venv/bin/python bench.py buzzcam_fp32.onnx buzzcam_int8.onnx --golden golden.npz

Each model is timed one image at a time, which is how a camera would feed it.

--golden takes the golden.npz that quantize.py writes: a few test photos plus the
answers each model gave on the machine that built it. int8 math is done by
different CPU instructions on ARM and x86, so this checks the Pi gets the same
answers before the timings mean anything.
"""

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GOLDEN_KEYS = {"buzzcam_fp32": "fp32", "buzzcam_int8": "int8"}


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "model\t", "model ")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def make_session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def bench(path, threads, runs, warmup):
    sess = make_session(path, threads)
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def check_golden(path, golden):
    """Run the golden photos and compare with the answers saved by quantize.py."""
    crops = golden["crops"].astype(np.float32) / 255.0
    x = np.ascontiguousarray(((crops - MEAN) / STD).transpose(0, 3, 1, 2))
    sess = make_session(path, 0)
    preds = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i : i + 8]})[0].argmax(1) for i in range(0, len(x), 8)])
    correct = int((preds == golden["labels"]).sum())
    line = f"{path.name}: {correct}/{len(x)} golden photos correct"
    key = GOLDEN_KEYS.get(path.stem)
    if key:
        same = int((preds == golden[key]).sum())
        line += f", {same}/{len(x)} same answer as the machine that built it"
    print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--golden", type=Path, help="golden.npz from quantize.py")
    args = parser.parse_args()

    print(f"{cpu_name()} | {platform.machine()} | onnxruntime {ort.__version__}")
    print()
    if args.golden:
        golden = np.load(args.golden)
        for path in args.models:
            check_golden(path, golden)
        print()

    print("| Model | Size (MB) | Threads | Median (ms) | p95 (ms) | Images/sec |")
    print("|---|---|---|---|---|---|")
    for path in args.models:
        size_mb = path.stat().st_size / 1e6
        for threads in args.threads:
            median, p95 = bench(path, threads, args.runs, args.warmup)
            print(f"| {path.name} | {size_mb:.1f} | {threads} | {median:.1f} | {p95:.1f} | {1000 / median:.1f} |")


if __name__ == "__main__":
    main()
