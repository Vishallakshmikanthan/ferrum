"""Verify rendered MP4 deliverables (duration, resolution, FPS, codec, peak & RMS dBFS)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def find_bin(name: str) -> str:
    hits = list((ROOT / "node_modules" / "@remotion").glob(f"**/{name}.exe"))
    return str(hits[0]) if hits else name


def measure_audio_levels(ffmpeg: str, path: Path) -> tuple[float, float, int]:
    """Extracts MP4 audio track to temp 16-bit PCM WAV via ffmpeg and measures exact Peak/RMS dBFS."""
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "probe.wav"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
        )
        samples, _ = sf.read(str(wav_path), dtype="float32")
    if samples.size == 0:
        return (-120.0, -120.0, 0)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    clipped = int(np.sum(np.abs(samples) >= 0.999))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    return (peak_db, rms_db, clipped)


def probe_video(ffprobe: str, ffmpeg: str, path: Path) -> None:
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    dur = float(data["format"]["duration"])
    size_mb = path.stat().st_size / (1024 * 1024)

    print(f"=== {path.name} ({size_mb:.2f} MB) ===")
    if v:
        print(
            f"  Video : {v['width']}x{v['height']} @ {v.get('r_frame_rate')} fps | "
            f"{v['codec_name']} ({v.get('pix_fmt')}) | dur={dur:.2f}s"
        )
    if a:
        peak_db, rms_db, clipped = measure_audio_levels(ffmpeg, path)
        print(
            f"  Audio : {a['codec_name']} | {a.get('sample_rate')} Hz | "
            f"{a.get('channels')} ch | peak={peak_db:.2f} dBFS | rms={rms_db:.2f} dBFS | clipped={clipped}"
        )


def main() -> None:
    ffprobe = find_bin("ffprobe")
    ffmpeg = find_bin("ffmpeg")
    mp4s = sorted(OUT.glob("*.mp4"))
    if not mp4s:
        print("No MP4 files found in out/")
        sys.exit(1)
    for mp4 in mp4s:
        probe_video(ffprobe, ffmpeg, mp4)


if __name__ == "__main__":
    main()
