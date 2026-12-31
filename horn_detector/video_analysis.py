"""Stage 2 entry point: analyse a video's picture (vehicles, motion, signal) and draw the result.

Later stages use the returned VideoAnalysis: Stage 3 (attribution) needs where each vehicle was at
each moment, Stage 4 (rules) also needs the signal state and moving/stopped status.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .annotate import draw_frame
from .audio_extract import find_ffmpeg
from .config import Config
from .motion import TrackRegistry
from .traffic_light import SignalSmoother, UNKNOWN, classify_signal, clamp_roi
from .vehicles import Box, VehicleTracker
from .video_io import AnnotatedVideoWriter, VideoInfo, iter_frames, open_video

log = logging.getLogger(__name__)


@dataclass
class VehicleSnapshot:
    """A vehicle as it appeared in one frame."""
    track_id: int
    vehicle_type: str       # stable label (vote over the track so far)
    confidence: float
    box: Box
    status: str             # "moving", "stopped" or "unknown"
    speed: Optional[float]  # vehicle-diagonals per second, None until enough history


@dataclass
class FrameRecord:
    frame_index: int
    time_s: float
    signal_state: str       # "red", "yellow", "green" or "unknown"
    vehicles: List[VehicleSnapshot]


@dataclass
class VehicleSummary:
    track_id: int
    vehicle_type: str
    first_s: float
    last_s: float
    frames: int
    moving_fraction: float


@dataclass
class VideoAnalysis:
    info: VideoInfo
    frames: List[FrameRecord]
    summaries: List[VehicleSummary]
    signal_segments: List[Tuple[str, float, float]]   # (state, start_s, end_s)
    has_signal_region: bool
    annotated_video: Optional[Path]
    notes: List[str] = field(default_factory=list)


def _signal_segments(frames: List[FrameRecord], fps: float) -> List[Tuple[str, float, float]]:
    """Compress the per-frame signal states into (state, start, end) stretches."""
    segments: List[Tuple[str, float, float]] = []
    for record in frames:
        end = record.time_s + 1.0 / fps
        if segments and segments[-1][0] == record.signal_state:
            segments[-1] = (segments[-1][0], segments[-1][1], end)
        else:
            segments.append((record.signal_state, record.time_s, end))
    return segments


def analyze_video(video_path: Path, cfg: Config, models_dir: Path, out_video_path: Optional[Path],
                  signal_roi: Optional[List[int]] = None, max_seconds: Optional[float] = None,
                  first_frame_callback=None) -> VideoAnalysis:
    """Detect, track and annotate. Raises VideoError / VehicleModelError for unusable input.

    signal_roi: [x, y, w, h] marking the traffic signal (overrides config). None = no signal.
    first_frame_callback: optional function(first_frame) -> roi or None. It lets main.py open the
        mouse-selection window without this module knowing about the GUI.
    """
    notes: List[str] = []
    capture, info = open_video(video_path)
    try:
        tracker = VehicleTracker(cfg.vehicles, models_dir)
        registry = TrackRegistry(cfg.motion)
        smoother = SignalSmoother(cfg.signal_light.smooth_frames,
                                  hold_frames=int(round(cfg.signal_light.hold_s * info.fps)))

        limit_s = max_seconds if max_seconds is not None else cfg.vision.max_seconds
        max_frames = int(limit_s * info.fps) if limit_s else None
        total = min(info.frame_count, max_frames) if (info.frame_count and max_frames) else (max_frames or info.frame_count)

        writer: Optional[AnnotatedVideoWriter] = None
        roi: Optional[Tuple[int, int, int, int]] = None
        frames: List[FrameRecord] = []
        started = time.time()

        for index, frame in iter_frames(capture, max_frames):
            if index == 0:
                # Decide the signal region once, on the first frame.
                wanted = signal_roi or cfg.signal_light.roi
                if wanted is None and first_frame_callback is not None:
                    wanted = first_frame_callback(frame)
                if wanted is not None:
                    roi = clamp_roi(wanted, info.width, info.height)
                    if roi is None:
                        notes.append("The signal region lies outside the video frame; signal state not detected.")
                else:
                    notes.append("No signal region marked: signal state not detected "
                                 "(use --select-signal or signal_light.roi).")
                if out_video_path is not None:
                    ffmpeg = None
                    try:
                        ffmpeg = find_ffmpeg()
                    except Exception:  # noqa: BLE001 - re-encoding is optional
                        pass
                    writer = AnnotatedVideoWriter(out_video_path, info, ffmpeg, cfg.annotate.reencode_h264)

            time_s = index / info.fps

            # 1. vehicles
            snapshots: List[VehicleSnapshot] = []
            for detection in tracker.track(frame):
                state = registry.update(detection.track_id, time_s, detection.box,
                                        detection.vehicle_type, detection.confidence)
                snapshots.append(VehicleSnapshot(detection.track_id, state.vehicle_type, detection.confidence,
                                                 detection.box, state.status, state.speed))

            # 2. signal colour
            signal_state = UNKNOWN
            if roi is not None:
                x, y, w, h = roi
                raw_state, _ = classify_signal(frame[y:y + h, x:x + w], cfg.signal_light)
                signal_state = smoother.update(raw_state)

            frames.append(FrameRecord(index, time_s, signal_state, snapshots))

            # 3. draw
            if writer is not None:
                draw_frame(frame, snapshots, signal_state, roi, roi is not None, cfg.annotate)
                writer.write(frame)

            if (index + 1) % 50 == 0:
                speed = (index + 1) / max(time.time() - started, 1e-6)
                log.info("  vision progress: frame %d%s (%.1f frames/s)", index + 1, f"/{total}" if total else "", speed)

        final_path = writer.close() if writer is not None else None
    finally:
        capture.release()

    if not frames:
        notes.append("The video contained no readable frames.")

    summaries = [
        VehicleSummary(s.track_id, s.vehicle_type, s.first_t or 0.0, s.last_t, s.frames_seen, round(s.moving_fraction, 3))
        for s in sorted(registry.tracks.values(), key=lambda s: s.track_id)
    ]
    log.info("Vision: %d frames, %d vehicle tracks", len(frames), len(summaries))
    return VideoAnalysis(info, frames, summaries, _signal_segments(frames, info.fps),
                         roi is not None, final_path, notes)
