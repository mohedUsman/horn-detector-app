"""Extract the audio track of a video into a mono 16 kHz WAV file, using ffmpeg."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf   # reads WAV files into numpy arrays

log = logging.getLogger(__name__)   # one logger per module, like a static Logger in Java


class AudioExtractionError(Exception):
    """The video could not be read, or it has no usable audio."""


def find_ffmpeg(configured_path: Optional[str] = None) -> str:
    """Locate an ffmpeg executable.

    Order: path from config -> ffmpeg on PATH -> the copy bundled in the venv (imageio-ffmpeg).
    """
    if configured_path:
        if Path(configured_path).is_file():
            return configured_path
        raise AudioExtractionError(f"ffmpeg_path in config does not exist: {configured_path}")

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    try:
        import imageio_ffmpeg   # imported here so a missing package gives a clear message below
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:  # noqa: BLE001 - we want to report any failure clearly
        raise AudioExtractionError(
            "ffmpeg not found. Install the requirements (pip install -r requirements.txt) "
            "or set audio.ffmpeg_path in config.yaml."
        ) from error


def extract_audio(video_path: Path, wav_path: Path, sample_rate: int,
                  ffmpeg_path: Optional[str] = None) -> np.ndarray:
    """Write the video's audio to wav_path (mono, sample_rate Hz) and return it as a float array.

    Raises AudioExtractionError if the file is missing/unreadable or has no audio track.
    """
    if not video_path.is_file():
        raise AudioExtractionError(f"Video file not found: {video_path}")

    ffmpeg = find_ffmpeg(ffmpeg_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",                       # ignore the video stream
        "-ac", "1",                  # mix down to mono
        "-ar", str(sample_rate),     # resample
        "-f", "wav", str(wav_path),
    ]
    log.info("Extracting audio with ffmpeg: %s", video_path.name)
    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        message = result.stderr.strip()
        # ffmpeg says this when the file has no audio stream at all
        if "does not contain any stream" in message or "matches no streams" in message:
            raise AudioExtractionError(f"{video_path.name} has no audio track.")
        raise AudioExtractionError(f"ffmpeg could not read {video_path.name}: {message}")

    samples, actual_rate = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:             # should not happen (we asked for mono) but be safe
        samples = samples.mean(axis=1)
    if len(samples) == 0:
        raise AudioExtractionError(f"{video_path.name} has an empty audio track.")
    log.info("Audio: %.1f s at %d Hz", len(samples) / actual_rate, actual_rate)
    return samples
