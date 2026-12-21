# Quantization results

Scored on 2000 iNaturalist photos the classifier never saw (see `fetch_test_set.py`); calibrated on 500 others.

| Model | Size (MB) | Accuracy | Same answer as fp32 | Latency, 1 thread (ms) | Latency, 2 threads (ms) |
|---|---|---|---|---|---|
| fp32 | 102.4 | 92.15% | 100.0% | 57.9 | 31.1 |
| int8_default | 25.8 | 24.85% | 25.15% | 46.8 | 30.7 |
| int8_mavg | 25.8 | 87.8% | 91.8% | 46.3 | 30.5 |
| int8 | 26.2 | 91.45% | 97.55% | 46.8 | 30.8 |

For scale, always guessing the most common class (Bombus_impatiens) would score 48.55% on these photos.

Latency is one image at a time on the machine that ran this script (x86_64, 2 threads), not on a Raspberry Pi. Use `bench.py` for that.

Made with onnxruntime 1.32.0, torch 2.12.1+cpu, Python 3.14.6.
