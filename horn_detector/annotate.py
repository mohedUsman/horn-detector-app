"""Stage 2: draw boxes, IDs, vehicle types, moving/stopped status and signal state on a frame."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from .config import AnnotateConfig
from .motion import MOVING, STOPPED

# Colours are BGR (blue, green, red), which is OpenCV's order, not RGB.
STATUS_COLOURS = {MOVING: (60, 180, 60), STOPPED: (50, 50, 220)}
DEFAULT_COLOUR = (160, 160, 160)
SIGNAL_COLOURS = {"red": (50, 50, 230), "yellow": (0, 215, 255), "green": (60, 200, 60), "unknown": (150, 150, 150)}


def _label(frame: np.ndarray, text: str, x: int, y: int, colour: Tuple[int, int, int], cfg: AnnotateConfig) -> None:
    """Text on a filled background so it stays readable on any scene."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, cfg.font_scale, 1)
    top = max(0, y - height - baseline - 2)
    cv2.rectangle(frame, (x, top), (x + width + 4, top + height + baseline + 4), colour, -1)
    cv2.putText(frame, text, (x + 2, top + height + 1), font, cfg.font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_vehicle(frame: np.ndarray, track_id: int, vehicle_type: str, status: str,
                 box: Tuple[float, float, float, float], cfg: AnnotateConfig) -> None:
    x1, y1, x2, y2 = [int(v) for v in box]
    colour = STATUS_COLOURS.get(status, DEFAULT_COLOUR)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, cfg.box_thickness)
    _label(frame, f"#{track_id} {vehicle_type} {status.upper()}", x1, y1, colour, cfg)


def draw_signal(frame: np.ndarray, state: str, roi: Optional[Tuple[int, int, int, int]], cfg: AnnotateConfig) -> None:
    """Signal banner in the top-left corner, plus an outline around the marked region."""
    colour = SIGNAL_COLOURS.get(state, SIGNAL_COLOURS["unknown"])
    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
    cv2.circle(frame, (24, 24), 12, colour, -1)
    cv2.circle(frame, (24, 24), 12, (255, 255, 255), 1)
    _label(frame, f"SIGNAL: {state.upper()}", 44, 36, colour, cfg)


def draw_frame(frame: np.ndarray, vehicles: Iterable, signal_state: str,
               roi: Optional[Tuple[int, int, int, int]], has_signal: bool, cfg: AnnotateConfig) -> np.ndarray:
    """Draw everything onto the frame (in place) and return it.

    `vehicles` holds objects with track_id, vehicle_type, status and box attributes.
    """
    for vehicle in vehicles:
        draw_vehicle(frame, vehicle.track_id, vehicle.vehicle_type, vehicle.status, vehicle.box, cfg)
    if has_signal:
        draw_signal(frame, signal_state, roi, cfg)
    return frame


__all__ = ["draw_frame", "draw_vehicle", "draw_signal", "STOPPED", "MOVING"]
