"""Create a small SYNTHETIC test clip (black video + noisy "traffic" audio + two artificial horns).

This is only a smoke test for the pipeline. Artificial beeps are not real Indian road horns, so
do not judge the real accuracy of the detector on this file: use your own recordings for that.

Run from the project folder:   python samples/make_synthetic_sample.py
Output:                        samples/synthetic_horn_test.mp4
Ground truth (written to samples/synthetic_horn_test_truth.txt): horn 1 at 3.0-3.6 s, horn 2 at 7.0-8.5 s.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Make "horn_detector" importable when running this file directly from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from horn_detector.audio_extract import find_ffmpeg   # noqa: E402

SAMPLE_RATE = 16000
DURATION_S = 12.0
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(42)    # fixed seed -> the same file every time


def traffic_noise(n: int) -> np.ndarray:
    """Low-frequency rumble (engines) plus a little hiss, plus random clicks."""
    white = rng.normal(0, 1, n)
    rumble = np.convolve(white, np.ones(80) / 80, mode="same")     # crude low-pass filter
    hiss = rng.normal(0, 0.05, n)
    clicks = (rng.random(n) < 0.0004) * rng.normal(0, 1.5, n)
    return 0.25 * (rumble / rumble.std()) + hiss + 0.1 * clicks


def horn(duration_s: float) -> np.ndarray:
    """Two-note horn (about 420 Hz + 510 Hz) with harmonics and fast attack/release."""
    t = np.arange(int(duration_s * SAMPLE_RATE)) / SAMPLE_RATE
    tone = np.zeros_like(t)
    for base, level in ((420.0, 1.0), (510.0, 0.8)):
        for harmonic, weight in ((1, 1.0), (2, 0.5), (3, 0.3)):
            tone += level * weight * np.sin(2 * np.pi * base * harmonic * t)
    envelope = np.minimum(1.0, np.minimum(t / 0.02, (t[-1] - t) / 0.03))
    return 0.35 * tone / np.abs(tone).max() * envelope


def main() -> None:
    n = int(DURATION_S * SAMPLE_RATE)
    audio = traffic_noise(n)
    for start, length in ((3.0, 0.6), (7.0, 1.5)):
        begin = int(start * SAMPLE_RATE)
        beep = horn(length)
        audio[begin: begin + len(beep)] += beep
    audio = np.clip(audio, -1, 1).astype("float32")

    wav_path = HERE / "synthetic_horn_test.wav"
    mp4_path = HERE / "synthetic_horn_test.mp4"
    sf.write(str(wav_path), audio, SAMPLE_RATE)

    command = [
        find_ffmpeg(), "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=320x240:r=10",   # generated black video
        "-i", str(wav_path),
        "-t", str(DURATION_S), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(mp4_path),
    ]
    subprocess.run(command, check=True)
    wav_path.unlink()    # keep only the mp4
    (HERE / "synthetic_horn_test_truth.txt").write_text("horn 1: 3.0-3.6 s\nhorn 2: 7.0-8.5 s\n")
    print(f"Created {mp4_path}")


if __name__ == "__main__":
    main()
