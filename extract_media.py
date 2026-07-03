"""Slice camera-trap clips into sampled frames and extract their audio tracks.

Walks DATA_DIR for *.MP4 and *.JPG files. MP4 clips get N evenly-spaced
frames plus a mono WAV of the audio track; JPG stills are copied through
as a single frame. Output mirrors the input's subfolder layout under
OUTPUT_DIR.
"""

import shutil
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from tqdm import tqdm

DATA_DIR = Path("data")
OUTPUT_DIR = Path("data_extracted")
FRAMES_PER_CLIP = 5
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def extract_frames(video_path: Path, out_dir: Path, n_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        return

    indices = np.linspace(0, frame_count - 1, min(n_frames, frame_count)).astype(int)
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(out_dir / f"frame_{i:02d}.jpg"), frame)
    cap.release()


def extract_audio(video_path: Path, out_dir: Path):
    audio_path = out_dir / "audio.wav"
    subprocess.run(
        [
            FFMPEG_EXE, "-y", "-i", str(video_path),
            "-map", "0:a:0", "-vn", "-acodec", "pcm_s16le",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )


def process_video(video_path: Path, out_dir: Path, progress: tqdm):
    extract_frames(video_path, out_dir, FRAMES_PER_CLIP)
    try:
        extract_audio(video_path, out_dir)
    except subprocess.CalledProcessError as e:
        progress.write(f"  audio extraction failed for {video_path}: {e.stderr.decode(errors='ignore')}")


def process_image(image_path: Path, out_dir: Path):
    shutil.copy2(image_path, out_dir / "frame_00.jpg")


def main():
    video_paths = {p.resolve() for p in DATA_DIR.rglob("*") if p.suffix.lower() == ".mp4"}
    image_paths = {p.resolve() for p in DATA_DIR.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")}
    all_paths = sorted(video_paths | image_paths)
    print(f"Found {len(video_paths)} clips and {len(image_paths)} stills under {DATA_DIR}/")

    progress = tqdm(all_paths, unit="file")
    for path in progress:
        rel_dir = path.relative_to(DATA_DIR.resolve()).with_suffix("")
        out_dir = OUTPUT_DIR / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        progress.set_postfix_str(path.name)

        if path in video_paths:
            process_video(path, out_dir, progress)
        else:
            process_image(path, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()
