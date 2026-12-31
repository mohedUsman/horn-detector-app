"""Stage 2: traffic signal colour (red / yellow / green) from a marked region of the frame.

The user marks the region ONCE on the first frame (a mouse drag with --select-signal, or
signal_light.roi in config.yaml). For every frame we crop that region and look at which bright,
saturated colour dominates, using the HSV colour space.

Why HSV: in BGR, "red" is a mix of three channel values that change with brightness. In HSV the
colour (hue) is a separate number, so "red-ish" can be tested with a simple range.
OpenCV hue runs 0-179 (not 0-360): red ~0 and ~175, yellow ~30, green ~60.

Limitations: a very overexposed lamp looks white in the middle (only its rim is coloured), and red
and amber lamps can be close in hue on some cameras. Tune signal_light.* in config.yaml on your footage.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from .config import SignalLightConfig

RED, YELLOW, GREEN, UNKNOWN = "red", "yellow", "green", "unknown"


def clamp_roi(roi, frame_width: int, frame_height: int) -> Optional[Tuple[int, int, int, int]]:
    """Make sure the region lies inside the frame. Returns (x, y, w, h) or None if nothing is left."""
    x, y, w, h = [int(v) for v in roi]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame_width, x + w), min(frame_height, y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def colour_fractions(crop_bgr: np.ndarray, cfg: SignalLightConfig) -> Dict[str, float]:
    """Share of the crop's pixels that are bright and strongly red / yellow / green."""
    if crop_bgr.size == 0:
        return {RED: 0.0, YELLOW: 0.0, GREEN: 0.0}
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    lit = (sat >= cfg.sat_min) & (val >= cfg.val_min)          # bright + colourful only
    red = lit & ((hue <= cfg.red_hue_max) | (hue >= cfg.red_hue_min))   # red wraps around hue 0
    yellow = lit & (hue >= cfg.yellow_hue_min) & (hue <= cfg.yellow_hue_max)
    green = lit & (hue >= cfg.green_hue_min) & (hue <= cfg.green_hue_max)
    return {RED: float(red.mean()), YELLOW: float(yellow.mean()), GREEN: float(green.mean())}


def classify_signal(crop_bgr: np.ndarray, cfg: SignalLightConfig) -> Tuple[str, Dict[str, float]]:
    """Return (state, fractions) for one frame's crop. state is red/yellow/green/unknown."""
    fractions = colour_fractions(crop_bgr, cfg)
    best = max(fractions, key=fractions.get)       # key with the largest value
    if fractions[best] < cfg.min_fraction:
        return UNKNOWN, fractions                  # lamp off, hidden, or not enough colour
    return best, fractions


class SignalSmoother:
    """Steadies the per-frame colour.

    1. Majority vote over the last few frames, so a single odd frame does not flip the state.
    2. LED signal lamps flicker (they are pulsed on and off faster than the eye can see, and the
       camera catches the dark moments). If the colour disappears for a short time we keep
       reporting the last known colour; only a longer gap becomes "unknown".
    """

    def __init__(self, size: int, hold_frames: int = 0):
        self._recent: Deque[str] = deque(maxlen=max(1, size))   # old entries drop off automatically
        self._hold_frames = hold_frames
        self._last_known = UNKNOWN
        self._unknown_run = 0

    def update(self, state: str) -> str:
        self._recent.append(state)
        # How many frames in a row had no colour at all (hold_frames = 0 means: never hold).
        self._unknown_run = self._unknown_run + 1 if state == UNKNOWN else 0
        if self._unknown_run > self._hold_frames:
            return UNKNOWN                       # dark for too long: really unknown

        known = [s for s in self._recent if s != UNKNOWN]
        if known:
            self._last_known = Counter(known).most_common(1)[0][0]
        return self._last_known                  # during a short gap this is the previous colour


def select_signal_roi(first_frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Open a window on the first frame; the user drags a box around the signal and presses ENTER.

    Returns (x, y, w, h) in the ORIGINAL frame's pixels, or None if cancelled (ESC / empty box).
    Needs a screen, so it cannot run on a headless machine.
    """
    height, width = first_frame.shape[:2]
    scale = min(1.0, 1280.0 / width, 720.0 / height)      # shrink big frames to fit the screen
    shown = cv2.resize(first_frame, None, fx=scale, fy=scale) if scale < 1.0 else first_frame
    title = "Drag a box around the TRAFFIC SIGNAL, then press ENTER (ESC = skip)"
    x, y, w, h = cv2.selectROI(title, shown, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
