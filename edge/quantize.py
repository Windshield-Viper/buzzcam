"""Export the bee classifier to ONNX, quantize it to int8, and measure what that costs.

Steps:
  1. Load the fastai learner (from Hugging Face, or a local .pkl) and export the
     PyTorch model to a float32 ONNX file.
  2. Check that nothing changed on the way: the preprocessing here has to match
     fastai's, and the ONNX model has to match PyTorch.
  3. Quantize to int8 with ONNX Runtime's static quantization. "Static" means the
     value range of every layer is measured ahead of time by running calibration
     photos through the model, so the int8 model needs no float math at run time.
  4. Score the float32 and int8 models on the same held-out photos, and record
     file size and CPU latency.

Three int8 versions get built, because the first one I tried fell apart:
  int8_default      ONNX Runtime's defaults. Each layer's range is the most extreme
                    value seen in any calibration photo, so one freak activation
                    stretches the range and the 256 int8 levels get spread too thin.
  int8_mavg         Same, but the range is averaged over the calibration photos
                    instead ("moving average"), which ignores the freak values.
  int8              Moving average, plus a separate scale for every output channel
                    of each conv layer ("per-channel"). This is the one to use.

Run fetch_test_set.py first to get the calibration and test photos.

Usage:
    python edge/fetch_test_set.py
    python edge/quantize.py
    python edge/quantize.py --pkl bee_classifier_all_states.pkl   # use a local learner
    python edge/quantize.py --export-only                         # just write the float32 ONNX
"""

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_DIR = HERE / "models"
RESULTS_JSON = HERE / "results.json"
RESULTS_MD = HERE / "RESULTS.md"
GOLDEN = MODEL_DIR / "golden.npz"

HF_REPO = "windshield-viper/buzzcam-bee-classifier"
HF_FILE = "bee_classifier_all_states.pkl"

SIZE = 224
# ImageNet stats, which vision_learner adds for a pretrained ResNet.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH = 32
N_GOLDEN = 32

# name -> (output file, per_channel, extra options for quantize_static)
VARIANTS = {
    "int8_default": ("buzzcam_int8_default.onnx", False, {}),
    "int8_mavg": ("buzzcam_int8_mavg.onnx", False, {"CalibMovingAverage": True}),
    "int8": ("buzzcam_int8.onnx", True, {"CalibMovingAverage": True}),
}


def load_crop(path) -> np.ndarray:
    """What fastai's Resize(224) does to a validation image: center-crop the
    largest square, then resize to 224 with bilinear filtering. Returns uint8 HWC."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    m = min(w / SIZE, h / SIZE)
    cw, ch = int(m * SIZE), int(m * SIZE)
    left, top = int(0.5 * (w - cw)), int(0.5 * (h - ch))
    img = img.crop((left, top, left + cw, top + ch)).resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def normalize(crop: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 CHW, scaled to 0-1 and normalized. bench.py repeats this."""
    x = (crop.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess(path) -> np.ndarray:
    """Written out by hand so the same steps can be redone later without fastai
    (on the Pi, or in C++)."""
    return normalize(load_crop(path))


def batches(files, bs=BATCH):
    for i in range(0, len(files), bs):
        yield np.stack([preprocess(f) for f in files[i : i + bs]])


def list_images(split, vocab):
    """(path, label index) for every photo in a split. Same rule as the notebook:
    the folder is the species, and anything outside the top 10 is "other"."""
    other = vocab.index("other")
    items = []
    for path in sorted((DATA_DIR / split).glob("*/*.jpg")):
        items.append((path, vocab.index(path.parent.name) if path.parent.name in vocab else other))
    if not items:
        raise SystemExit(f"No photos under {DATA_DIR / split}/ - run edge/fetch_test_set.py first.")
    return items


def load_learner_any(pkl):
    from fastai.vision.all import load_learner

    if pkl is None:
        from huggingface_hub import hf_hub_download

        pkl = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_learner(pkl)


def export_onnx(model, path):
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )


def make_session(path, threads=0):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 0 lets ONNX Runtime use every core
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check_parity(learn, fp32_path, files):
    """Stop early if the hand-written preprocessing or the ONNX export drifted."""
    mine = np.stack([preprocess(f) for f in files])

    dl = learn.dls.test_dl(files, bs=len(files), num_workers=0)
    theirs = next(iter(dl))[0].cpu().numpy()
    prep_diff = float(np.abs(mine - theirs).max())

    with torch.no_grad():
        torch_logits = learn.model(torch.from_numpy(mine)).numpy()
    onnx_logits = make_session(fp32_path).run(None, {"input": mine})[0]
    export_diff = float(np.abs(torch_logits - onnx_logits).max())

    print(f"preprocessing vs fastai: max abs diff {prep_diff:.2e}")
    print(f"ONNX vs PyTorch logits:  max abs diff {export_diff:.2e}")
    # One grey level is about 1.7e-2 after normalizing, so 1e-3 means "same pixels".
    if prep_diff > 1e-3:
        raise SystemExit("Preprocessing does not match fastai's - fix load_crop() before trusting any number.")
    if export_diff > 1e-3:
        raise SystemExit("The ONNX export does not match PyTorch.")
    return {"preprocess_max_abs_diff": prep_diff, "export_max_abs_diff": export_diff, "n_images": len(files)}


class CalibReader(CalibrationDataReader):
    """Feeds calibration photos one at a time. The moving average is taken over
    these calls, so the batch size of 1 is part of the recipe."""

    def __init__(self, files, desc):
        self.it = iter(tqdm(files, desc=desc, unit="img"))

    def get_next(self):
        f = next(self.it, None)
        return None if f is None else {"input": preprocess(f)[None]}


def quantize(prep_path, out_path, calib_files, per_channel, extra, desc):
    quantize_static(
        str(prep_path),
        str(out_path),
        CalibReader(calib_files, desc),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        extra_options=extra,
    )


def predict(path, files, desc):
    sess = make_session(path)
    preds = []
    for x in tqdm(batches(files), total=(len(files) + BATCH - 1) // BATCH, desc=desc, unit="batch"):
        preds.append(sess.run(None, {"input": x})[0].argmax(axis=1))
    return np.concatenate(preds)


def latency_ms(path, threads, runs=60, warmup=10):
    sess = make_session(path, threads)
    x = np.random.default_rng(0).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pkl", help="local fastai learner; default downloads it from Hugging Face")
    parser.add_argument("--export-only", action="store_true", help="write the float32 ONNX file and stop")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = MODEL_DIR / "buzzcam_fp32.onnx"

    learn = load_learner_any(args.pkl)
    vocab = list(learn.dls.vocab)
    export_onnx(learn.model.eval().cpu(), fp32_path)
    if args.export_only:
        print(f"Wrote {fp32_path}")
        return

    calib_files = [p for p, _ in list_images("calib", vocab)]
    test = list_images("test", vocab)
    test_files = [p for p, _ in test]
    y = np.array([label for _, label in test])
    print(f"{len(calib_files)} calibration photos, {len(test)} test photos, {len(vocab)} classes")

    parity = check_parity(learn, fp32_path, test_files[:32])

    prep_path = MODEL_DIR / "buzzcam_fp32_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path))  # shape inference + graph cleanup
    for name, (fname, per_channel, extra) in VARIANTS.items():
        quantize(prep_path, MODEL_DIR / fname, calib_files, per_channel, extra, desc=f"calibrating {name}")
    prep_path.unlink()

    cores = torch.get_num_threads()
    majority = int(np.bincount(y).argmax())
    rows, preds_by_model = [], {}
    for name, path in [("fp32", fp32_path)] + [(n, MODEL_DIR / v[0]) for n, v in VARIANTS.items()]:
        preds = predict(path, test_files, desc=f"scoring {name}")
        preds_by_model[name] = preds
        rows.append(
            {
                "model": name,
                "file": path.name,
                "size_mb": round(path.stat().st_size / 1e6, 1),
                "accuracy": round(float((preds == y).mean()) * 100, 2),
                "agrees_with_fp32": round(float((preds == preds_by_model["fp32"]).mean()) * 100, 2),
                "latency_ms_1_thread": round(latency_ms(path, 1), 1),
                f"latency_ms_{cores}_threads": round(latency_ms(path, cores), 1),
            }
        )

    # A few test photos with this machine's answers, so bench.py can confirm that
    # the int8 model gives the same answers on a different CPU (the Pi is ARM).
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(test_files), N_GOLDEN, replace=False))
    np.savez_compressed(
        GOLDEN,
        crops=np.stack([load_crop(test_files[i]) for i in pick]),
        labels=y[pick],
        fp32=preds_by_model["fp32"][pick],
        int8=preds_by_model["int8"][pick],
    )

    results = {
        "test_photos": len(test),
        "calibration_photos": len(calib_files),
        "classes": vocab,
        "majority_class": vocab[majority],
        "majority_class_share": round(float((y == majority).mean()) * 100, 2),
        "parity": parity,
        "machine": f"{platform.processor() or platform.machine()}, {cores} threads",
        "versions": {"onnxruntime": ort.__version__, "torch": torch.__version__, "python": platform.python_version()},
        "variants": {n: {"per_channel": v[1], "extra_options": v[2]} for n, v in VARIANTS.items()},
        "rows": rows,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n")
    write_markdown(results, cores)
    print(RESULTS_MD.read_text())


def write_markdown(results, cores):
    lines = [
        "# Quantization results",
        "",
        f"Scored on {results['test_photos']} iNaturalist photos the classifier never saw "
        f"(see `fetch_test_set.py`); calibrated on {results['calibration_photos']} others.",
        "",
        f"| Model | Size (MB) | Accuracy | Same answer as fp32 | Latency, 1 thread (ms) | Latency, {cores} threads (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in results["rows"]:
        lines.append(
            f"| {r['model']} | {r['size_mb']} | {r['accuracy']}% | {r['agrees_with_fp32']}% | "
            f"{r['latency_ms_1_thread']} | {r[f'latency_ms_{cores}_threads']} |"
        )
    lines += [
        "",
        f"For scale, always guessing the most common class ({results['majority_class']}) "
        f"would score {results['majority_class_share']}% on these photos.",
        "",
        f"Latency is one image at a time on the machine that ran this script ({results['machine']}), "
        "not on a Raspberry Pi. Use `bench.py` for that.",
        "",
        f"Made with onnxruntime {results['versions']['onnxruntime']}, torch {results['versions']['torch']}, "
        f"Python {results['versions']['python']}.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
