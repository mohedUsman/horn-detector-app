"""Stage 2: is a tracked vehicle moving or stopped?

Pure logic (no video, no YOLO), so it is easy to unit test.

How it works
- For every vehicle ID we keep a short history of its box: time, centre and diagonal length.
- Speed = how far the box moved (centre shift plus size change) over the recent window, measured in
  "vehicle diagonals per second". Dividing by the vehicle's own size means a far-away car (small box)
  and a near one (big box) are judged on the same scale.
- Status uses two thresholds ("hysteresis"): moving at or above `moving_speed`, stopped at or below
  `stopped_speed`, and in between the previous status is kept. This stops a vehicle flickering
  between moving and stopped when it creeps along.

Assumption: the camera is fixed (a junction camera, or a phone on a tripod). A moving camera makes
every parked vehicle look like it is moving. Camera-motion compensation is not implemented yet.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Sequence, Tuple

from .config import MotionConfig

MOVING = "moving"
STOPPED = "stopped"
UNKNOWN = "unknown"

Box = Tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels


@dataclass
class TrackPoint:
    """One observation of a vehicle."""
    t: float        # seconds from the start of the video
    cx: float       # box centre x
    cy: float       # box centre y
    diag: float     # box diagonal length


def make_point(t: float, box: Box) -> TrackPoint:
    x1, y1, x2, y2 = box
    return TrackPoint(t, (x1 + x2) / 2.0, (y1 + y2) / 2.0, math.hypot(x2 - x1, y2 - y1))


def motion_speed(points: Sequence[TrackPoint], min_history_s: float) -> Optional[float]:
    """Speed in vehicle-diagonals per second, or None if there is not enough history yet.

    To reduce detector jitter we compare the AVERAGE of the first third of the points with the
    average of the last third, instead of just the two end points.
    """
    if len(points) < 2 or (points[-1].t - points[0].t) < min_history_s:
        return None
    third = max(1, len(points) // 3)
    first, last = points[:third], points[-third:]

    def average(group: Sequence[TrackPoint]) -> TrackPoint:
        n = len(group)
        return TrackPoint(sum(p.t for p in group) / n, sum(p.cx for p in group) / n,
                          sum(p.cy for p in group) / n, sum(p.diag for p in group) / n)

    a, b = average(first), average(last)
    elapsed = b.t - a.t
    if elapsed <= 0:
        return None
    moved = math.sqrt((b.cx - a.cx) ** 2 + (b.cy - a.cy) ** 2 + (b.diag - a.diag) ** 2)
    size = (a.diag + b.diag) / 2.0
    if size <= 0:
        return None
    return moved / size / elapsed


def next_status(previous: str, speed: Optional[float], cfg: MotionConfig) -> str:
    """Apply the two-threshold rule described at the top of this file."""
    if speed is None:
        return previous
    if speed >= cfg.moving_speed:
        return MOVING
    if speed <= cfg.stopped_speed:
        return STOPPED
    return previous if previous != UNKNOWN else STOPPED   # in between: keep, but never stay "unknown"


class TrackState:
    """Everything we remember about one tracked vehicle.

    Java comparison: a small mutable class; `self` is `this`.
    """

    def __init__(self, track_id: int, cfg: MotionConfig):
        self.track_id = track_id
        self._cfg = cfg
        self._points: Deque[TrackPoint] = deque()
        self._type_votes: Counter = Counter()          # vehicle type -> total confidence
        self.status: str = UNKNOWN
        self.speed: Optional[float] = None
        self.first_t: Optional[float] = None
        self.last_t: float = 0.0
        self.frames_seen = 0
        self.frames_moving = 0
        self.frames_stopped = 0

    def add(self, t: float, box: Box, vehicle_type: str, confidence: float) -> None:
        """Record a new observation and update status."""
        self._points.append(make_point(t, box))
        # Forget history older than the window, but always keep the 2 newest observations: a vehicle
        # that is only detected every second or so would otherwise never have enough history.
        while len(self._points) > 2 and t - self._points[0].t > self._cfg.window_s:
            self._points.popleft()

        self._type_votes[vehicle_type] += confidence
        if self.first_t is None:
            self.first_t = t
        self.last_t = t
        self.frames_seen += 1

        self.speed = motion_speed(list(self._points), self._cfg.min_history_s)
        self.status = next_status(self.status, self.speed, self._cfg)
        if self.status == MOVING:
            self.frames_moving += 1
        elif self.status == STOPPED:
            self.frames_stopped += 1

    @property
    def vehicle_type(self) -> str:
        """The type this vehicle was most often (confidence-weighted) detected as.

        YOLO may call the same car "car" in one frame and "truck" in the next; voting keeps the
        label stable over the whole track.
        """
        return self._type_votes.most_common(1)[0][0] if self._type_votes else "vehicle"

    @property
    def moving_fraction(self) -> float:
        decided = self.frames_moving + self.frames_stopped
        return self.frames_moving / decided if decided else 0.0


class TrackRegistry:
    """All tracks seen so far, by ID. Creates a TrackState the first time an ID appears."""

    def __init__(self, cfg: MotionConfig):
        self._cfg = cfg
        self.tracks: Dict[int, TrackState] = {}

    def update(self, track_id: int, t: float, box: Box, vehicle_type: str, confidence: float) -> TrackState:
        state = self.tracks.get(track_id)
        if state is None:
            state = self.tracks[track_id] = TrackState(track_id, self._cfg)
        state.add(t, box, vehicle_type, confidence)
        return state
