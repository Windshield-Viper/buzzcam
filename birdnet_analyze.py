"""Run BirdNET on extracted camera-trap audio clips to see what birds they hear.

birdnetlib expects `tflite_runtime` (or a full `tensorflow` install) to run its
model, but neither has a wheel for this Python version yet. `ai-edge-litert`
(Google's official tflite_runtime successor) does, and its Interpreter is
API-compatible, so it's shimmed into sys.modules before birdnetlib is imported.

Usage:
    python birdnet_analyze.py                  # batch: every data_extracted/**/audio.wav
    python birdnet_analyze.py path/to/audio.wav # single file, prints detections
"""

import csv
import re
import sys
import types
from datetime import datetime
from pathlib import Path

from ai_edge_litert import interpreter as litert_interpreter

_tflite_runtime = types.ModuleType("tflite_runtime")
_tflite_runtime_interpreter = types.ModuleType("tflite_runtime.interpreter")
_tflite_runtime_interpreter.Interpreter = litert_interpreter.Interpreter
sys.modules.setdefault("tflite_runtime", _tflite_runtime)
sys.modules["tflite_runtime.interpreter"] = _tflite_runtime_interpreter

from birdnetlib import Recording  # noqa: E402
from birdnetlib.analyzer import Analyzer  # noqa: E402
from tqdm import tqdm  # noqa: E402

DATA_EXTRACTED_DIR = Path("data_extracted")
DEFAULT_WAV = DATA_EXTRACTED_DIR / "109MEDIA/NSCF----_260701092730_0001/audio.wav"
OUTPUT_CSV = Path("birdnet_detections.csv")
MIN_CONFIDENCE = 0.1

# All clips were recorded at the property trailhead (about 41.75°N, 71.33°W, rounded to ~1 km).
# Passing lat/lon (+ date, parsed per-clip below) lets BirdNET restrict
# predictions to species plausible for that place and time of year, via its
# eBird-based location/season filter.
LAT = 41.75
LON = -71.33

CLIP_TIMESTAMP_RE = re.compile(r"NSCF----_(\d{12})_")


def parse_clip_date(wav_path: Path):
    match = CLIP_TIMESTAMP_RE.search(str(wav_path))
    if not match:
        return None
    return datetime.strptime(match.group(1), "%y%m%d%H%M%S")


def analyze(wav_path: Path, analyzer: Analyzer, min_conf: float = MIN_CONFIDENCE):
    recording = Recording(
        analyzer, str(wav_path), min_conf=min_conf,
        lat=LAT, lon=LON, date=parse_clip_date(wav_path),
    )
    recording.analyze()
    return recording.detections


def analyze_single(wav_path: Path):
    print(f"Analyzing {wav_path} ...")
    detections = analyze(wav_path, Analyzer())

    if not detections:
        print("No birds detected above confidence threshold.")
        return

    for d in detections:
        print(
            f"{d['start_time']:.1f}-{d['end_time']:.1f}s  "
            f"{d['common_name']} ({d['scientific_name']})  conf={d['confidence']:.2f}"
        )


def analyze_batch():
    wav_paths = sorted(DATA_EXTRACTED_DIR.rglob("audio.wav"))
    if not wav_paths:
        raise SystemExit(f"No audio.wav files found under {DATA_EXTRACTED_DIR}/")
    print(f"Found {len(wav_paths)} audio clips under {DATA_EXTRACTED_DIR}/")

    analyzer = Analyzer()
    rows = []
    progress = tqdm(wav_paths, unit="clip")
    for wav_path in progress:
        progress.set_postfix_str(str(wav_path.relative_to(DATA_EXTRACTED_DIR)))
        try:
            detections = analyze(wav_path, analyzer)
        except Exception as e:
            progress.write(f"  failed on {wav_path}: {e}")
            continue

        for d in detections:
            rows.append(
                {
                    "clip": str(wav_path.relative_to(DATA_EXTRACTED_DIR)),
                    "start_time": d["start_time"],
                    "end_time": d["end_time"],
                    "common_name": d["common_name"],
                    "scientific_name": d["scientific_name"],
                    "confidence": d["confidence"],
                }
            )

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["clip", "start_time", "end_time", "common_name", "scientific_name", "confidence"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} detections across {len(wav_paths)} clips to {OUTPUT_CSV}")


def main():
    if len(sys.argv) > 1:
        wav_path = Path(sys.argv[1])
        if not wav_path.exists():
            raise SystemExit(f"No such file: {wav_path}")
        analyze_single(wav_path)
    else:
        analyze_batch()


if __name__ == "__main__":
    main()
