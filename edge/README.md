# Shrinking the bee classifier for a Raspberry Pi

The bee classifier is ~100 MB of 32-bit floats, which is a lot to carry around on a Raspberry Pi. The code in this folder converts it to ONNX and quantizes it to int8 (every weight and activation stored as an 8-bit integer instead of a 32-bit float), then measures how much accuracy that costs.

## Results

| Model | Size (MB) | Accuracy | Same answer as float32 |
|---|---|---|---|
| float32 (original) | 102.4 | 92.15% | - |
| int8, default settings | 25.8 | 24.85% | 25.15% |
| int8, averaged ranges | 25.8 | 87.8% | 91.8% |
| int8, averaged ranges + per-channel | 26.2 | 91.45% | 97.55% |

The last row is the one to use. It is about a quarter of the size and gets 1,829 of the 2,000 test photos right, against 1,843 for the original, so 14 more mistakes.

The test photos are 2,000 research-grade iNaturalist observations from Rhode Island, Massachusetts and Connecticut that were created after July 15, 2026. The classifier's weights were uploaded on July 6, so it cannot have seen any of them. This is a different set from the 20% validation split in `bee_classifier.ipynb`, which is why the float32 number here is 92.15% and not 86.1%: almost half of these photos (48.55%) are *Bombus impatiens*, which the model seems to find easy (95.8% of them come out right).

The full table, with latency, is in `RESULTS.md`.

## What went wrong first

The first attempt used ONNX Runtime's default settings, and the int8 model scored 24.85%. That is worse than always guessing *Bombus impatiens*.

Static quantization has to decide, for every layer, what range of values the 256 int8 levels should cover. It does that by running calibration photos (500 here) through the model and watching the activations. By default the range is the most extreme value seen in any photo. It seems that a few freak activations were stretching those ranges, which leaves too few levels to tell normal values apart.

Two changes fixed it:

- Averaging the range over the calibration photos (ONNX Runtime calls this a "moving average") instead of taking the extreme brought accuracy back to 87.8%.
- Giving every output channel of each conv layer its own scale ("per-channel" quantization) got it to 91.45%.

## Running it

```
pip install -r edge/requirements.txt
python edge/fetch_test_set.py   # ~1.3 GB of photos into edge/data/
python edge/quantize.py         # writes edge/models/ and edge/RESULTS.md
```

Before it quantizes anything, `quantize.py` checks that its hand-written preprocessing matches fastai's and that the ONNX model matches PyTorch, and stops if either is off.

## On the Raspberry Pi

This has not been measured yet. `bench.py` only needs `onnxruntime` and `numpy`, so it should run on a Pi as is. Copy `buzzcam_fp32.onnx`, `buzzcam_int8.onnx` and `golden.npz` from `edge/models/` to the Pi along with `bench.py`, then:

```
python3 -m venv ~/buzzcam-venv
~/buzzcam-venv/bin/pip install onnxruntime numpy
~/buzzcam-venv/bin/python bench.py buzzcam_fp32.onnx buzzcam_int8.onnx --golden golden.npz
```

`golden.npz` holds 32 test photos and the answers each model gave on the machine that built it. int8 math uses different CPU instructions on ARM and x86, so `bench.py` first checks that the Pi gives the same answers.

The latency columns in `RESULTS.md` come from a 2-core x86 machine, so they say very little about the Pi.

## Limits

- The accuracy is on iNaturalist photos, not on trail-camera crops (the same caveat as the classifier itself).
- The int8 settings were chosen by looking at these same test photos. All three attempts are in the table, but the 91.45% is probably a little optimistic.
- The 0.70-point drop has sampling noise. Resampling the 2,000 photos puts it somewhere between ~0.1 and ~1.35 points.
- The averaging is done over calibration batches, and the script feeds one photo per batch. A different batch size would give different ranges.
