"""Reading frames from a video and writing the annotated video."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoError(Exception):
    """The video file is missing, unreadable, or has no frames."""


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int      # may be 0 or wrong for some files; only used for progress messages


def open_video(path: Path) -> Tuple[cv2.VideoCapture, VideoInfo]:
    """Open a video for reading. Raises VideoError with a clear message if that is not possible."""
    if not path.is_file():
        raise VideoError(f"Video file not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError(f"OpenCV could not open {path.name} (unsupported or corrupt file).")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:        # some files report nonsense
        log.warning("Video reports an invalid frame rate (%s); assuming 25 fps", fps)
        fps = 25.0
    info = VideoInfo(
        fps=float(fps),
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    )
    if info.width <= 0 or info.height <= 0:
        capture.release()
        raise VideoError(f"{path.name} has no usable video stream.")
    return capture, info


def iter_frames(capture: cv2.VideoCapture, max_frames: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) until the video ends or max_frames is reached.

    Java comparison: a function with `yield` is a generator, a lazy Iterator you can loop over
    with `for`. Frames are produced one at a time, so a long video never sits in memory.
    """
    index = 0
    while max_frames is None or index < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        yield index, frame
        index += 1


class AnnotatedVideoWriter:
    """Writes frames to an mp4. On close, optionally re-encodes to H.264 so every player can open it."""

    def __init__(self, final_path: Path, info: VideoInfo, ffmpeg: Optional[str], reencode: bool):
        final_path.parent.mkdir(parents=True, exist_ok=True)
        self.final_path = final_path
        self._raw_path = final_path.with_name(final_path.stem + "_raw.mp4")
        self._ffmpeg = ffmpeg
        self._reencode = reencode and ffmpeg is not None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self._raw_path), fourcc, info.fps, (info.width, info.height))
        if not self._writer.isOpened():
            raise VideoError(f"Could not create output video {self._raw_path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> Path:
        """Finish the file. Returns the path of the final video."""
        self._writer.release()
        if self._reencode:
            command = [self._ffmpeg, "-y", "-loglevel", "error", "-i", str(self._raw_path),
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(self.final_path)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                self._raw_path.unlink(missing_ok=True)
                return self.final_path
            log.warning("H.264 re-encode failed (%s); keeping the plain mp4v file", result.stderr.strip()[:200])
        self._raw_path.replace(self.final_path)
        return self.final_path
