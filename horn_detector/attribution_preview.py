"""Stage 3 visual check: one picture per horn with the ranked candidates drawn on the video frame."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import cv2

from .attribution import EventAttribution

log = logging.getLogger(__name__)

RANK_COLOURS = [(40, 40, 230), (0, 140, 255), (0, 215, 255), (200, 200, 200), (200, 200, 200)]   # BGR


def save_previews(video_path: Path, attributions: Sequence[EventAttribution], out_dir: Path, stem: str,
                  max_events: int) -> List[Path]:
    """Save <stem>_horn<N>_candidates.jpg for the first max_events horns. Returns the paths written."""
    if max_events <= 0 or not attributions:
        return []
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        log.warning("Could not reopen %s for the preview pictures", video_path.name)
        return []
    paths: List[Path] = []
    try:
        for attribution in list(attributions)[:max_events]:
            middle_ms = (attribution.start_s + attribution.end_s) / 2.0 * 1000.0
            capture.set(cv2.CAP_PROP_POS_MSEC, middle_ms)
            ok, frame = capture.read()
            if not ok:
                continue
            for rank, candidate in enumerate(attribution.candidates, start=1):
                if candidate.box is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in candidate.box]
                colour = RANK_COLOURS[min(rank, len(RANK_COLOURS)) - 1]
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 4 if rank == 1 else 2)
                label = f"{rank}. #{candidate.track_id} {candidate.vehicle_type} {candidate.confidence:.0%}"
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
            banner = (f"HORN #{attribution.event_id} at {attribution.start_s:.1f}s   "
                      f"not visible / camera vehicle: {attribution.off_screen.confidence:.0%}   (a guess, see README)")
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(frame, banner, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            path = out_dir / f"{stem}_horn{attribution.event_id}_candidates.jpg"
            cv2.imwrite(str(path), frame)
            paths.append(path)
    finally:
        capture.release()
    return paths
