"""Stage 3: which vehicle most likely honked? (ranked guesses, never a single hard answer)

IMPORTANT - what this can and cannot do
A single microphone records WHAT sounded, not WHERE it came from: it gives no direction and no
reliable distance. So this module does not listen at all. It looks at the PICTURE around the moment
of the horn and scores each visible vehicle with simple clues:

  1. proximity  - nearer to the camera means louder on the microphone, so more likely to be heard
  2. blocked    - stuck right behind another vehicle (the classic reason to honk)
  3. stopped    - stationary or slow vehicles honk at the one in front more than free-flowing ones
  4. presence   - in view for the whole horn, not just a flicker

Every horn also gets an explicit "not on screen / the camera's own vehicle" candidate, because the
honker may be behind the camera (for example the motorbike the phone is mounted on) or outside the
frame. Confidences are capped (attribution.max_confidence) and always leave room for "we cannot know".

A microphone ARRAY (several microphones a known distance apart) could estimate the direction a sound
came from and would make this far more reliable. That is a possible future hardware upgrade.

No video, YOLO or audio model is needed to run this module, so it is easy to unit test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import AttributionConfig
from .video_analysis import FrameRecord, VehicleSnapshot

Box = Tuple[float, float, float, float]

OFF_SCREEN_TYPE = "off-screen / camera vehicle"

NOTE_SINGLE_MIC = ("A single microphone cannot give direction or distance. This ranking is a guess "
                   "from where vehicles are in the picture, not from the sound. A microphone array "
                   "would allow a real direction estimate.")


@dataclass
class Candidate:
    """One possible honker."""
    track_id: Optional[int]          # None for the off-screen / camera-vehicle candidate
    vehicle_type: str
    score: float                     # 0..1 heuristic score (higher = more likely)
    confidence: float                # share of the total, scaled by max_confidence
    proximity: float = 0.0           # the clue values behind the score (each 0..1)
    blocked: float = 0.0
    stopped: float = 0.0
    presence: float = 0.0
    visible_frames: int = 0
    box: Optional[Box] = None        # box closest to the middle of the horn (for the preview picture)


@dataclass
class EventAttribution:
    event_id: int
    start_s: float
    end_s: float
    candidates: List[Candidate]      # ranked, best first, top_n of them; never includes the off-screen one
    off_screen: Candidate            # the "not visible" candidate with its own confidence
    notes: List[str] = field(default_factory=list)


def proximity_clue(box: Box, frame_w: int, frame_h: int, cfg: AttributionConfig) -> float:
    """0..1, higher = closer to the camera.

    Two signs of "close" for a camera looking along the road: the box sits low in the picture (its
    bottom edge is near the bottom of the frame) and the box is large. We average the two.
    """
    x1, y1, x2, y2 = box
    lowness = min(max(y2 / frame_h, 0.0), 1.0)
    size = math.sqrt(max(x2 - x1, 0.0) * max(y2 - y1, 0.0)) / math.sqrt(frame_w * frame_h)
    bigness = min(size / cfg.proximity_size_ref, 1.0)
    return 0.5 * lowness + 0.5 * bigness


def find_lead(candidate: VehicleSnapshot, others: Sequence[VehicleSnapshot],
              cfg: AttributionConfig) -> Optional[VehicleSnapshot]:
    """The vehicle directly ahead of `candidate`, if there is one close enough. Otherwise None.

    "Ahead" means: farther from the camera (its box bottom is higher in the picture), overlapping
    us sideways (same lane), and close (the difference of the box bottoms is small compared with our
    own height). Assumes the camera looks along the direction of traffic.
    """
    cx1, cy1, cx2, cy2 = candidate.box
    width, height = cx2 - cx1, cy2 - cy1
    if width <= 0 or height <= 0:
        return None
    best: Optional[VehicleSnapshot] = None
    best_gap = float("inf")
    for other in others:
        if other.track_id == candidate.track_id:
            continue
        ox1, oy1, ox2, oy2 = other.box
        gap = cy2 - oy2                                  # > 0 means the other one is farther away
        if gap <= 0 or gap / height > cfg.max_gap_ratio:
            continue
        overlap = min(cx2, ox2) - max(cx1, ox1)          # sideways overlap in pixels
        if overlap / width < cfg.lane_overlap:
            continue
        if gap < best_gap:                               # keep the nearest one ahead
            best, best_gap = other, gap
    return best


def blocked_clue(candidate: VehicleSnapshot, others: Sequence[VehicleSnapshot], cfg: AttributionConfig) -> float:
    lead = find_lead(candidate, others, cfg)
    if lead is None:
        return 0.0
    if lead.status == "stopped":
        return cfg.blocked_lead_stopped
    if lead.status == "moving":
        return cfg.blocked_lead_moving
    return cfg.blocked_lead_unknown


def stopped_clue(vehicle: VehicleSnapshot, cfg: AttributionConfig) -> float:
    if vehicle.status == "stopped":
        return cfg.stopped_score
    if vehicle.status == "moving":
        slow = vehicle.speed is not None and vehicle.speed <= cfg.slow_speed
        return cfg.slow_score if slow else 0.0
    return cfg.unknown_score


@dataclass
class _Accumulator:
    """Running totals for one vehicle over the frames of a horn."""
    vehicle_type: str = ""
    frames: int = 0
    proximity: float = 0.0
    blocked: float = 0.0
    stopped: float = 0.0
    last_box: Optional[Box] = None
    box_gap: float = float("inf")                        # distance (s) of the kept box from the horn's middle
    box_taken: bool = False


def combine_score(proximity: float, blocked: float, stopped: float, presence: float, cfg: AttributionConfig) -> float:
    """Weighted average of the four clues (0..1)."""
    total = cfg.weight_proximity + cfg.weight_blocked + cfg.weight_stopped + cfg.weight_presence
    return (cfg.weight_proximity * proximity + cfg.weight_blocked * blocked +
            cfg.weight_stopped * stopped + cfg.weight_presence * presence) / total


def attribute_event(event_id: int, start_s: float, end_s: float, frames: Sequence[FrameRecord],
                    frame_w: int, frame_h: int, fps: float, cfg: AttributionConfig) -> EventAttribution:
    """Rank the vehicles that might have honked during [start_s, end_s]."""
    window_start, window_end = start_s - cfg.window_pad_s, end_s + cfg.window_pad_s
    middle = (start_s + end_s) / 2.0
    expected_frames = max(1.0, (window_end - window_start) * fps)

    totals: Dict[int, _Accumulator] = {}
    ego_skipped = 0
    for record in frames:
        if record.time_s < window_start or record.time_s > window_end:
            continue
        for vehicle in record.vehicles:
            # A box cut off by the bottom edge of the picture is the camera's own vehicle (for example
            # the front wheel and mirror of the motorbike the phone is mounted on), not a honking candidate.
            if cfg.ego_bottom_margin > 0 and vehicle.box[3] >= frame_h * (1.0 - cfg.ego_bottom_margin):
                ego_skipped += 1
                continue
            acc = totals.setdefault(vehicle.track_id, _Accumulator())
            acc.vehicle_type = vehicle.vehicle_type
            acc.frames += 1
            acc.proximity += proximity_clue(vehicle.box, frame_w, frame_h, cfg)
            acc.blocked += blocked_clue(vehicle, record.vehicles, cfg)
            acc.stopped += stopped_clue(vehicle, cfg)
            gap = abs(record.time_s - middle)
            if gap < acc.box_gap:                        # remember the box nearest the middle of the horn
                acc.box_gap, acc.last_box = gap, vehicle.box

    notes: List[str] = [NOTE_SINGLE_MIC]
    if ego_skipped:
        notes.append(f"Ignored {ego_skipped} box(es) touching the bottom of the picture (the camera's own vehicle).")
    scored: List[Candidate] = []
    for track_id, acc in totals.items():
        if acc.frames < cfg.min_visible_frames:
            continue
        proximity, blocked, stopped = acc.proximity / acc.frames, acc.blocked / acc.frames, acc.stopped / acc.frames
        presence = min(acc.frames / expected_frames, 1.0)
        score = combine_score(proximity, blocked, stopped, presence, cfg)
        scored.append(Candidate(track_id, acc.vehicle_type, score, 0.0, proximity, blocked, stopped,
                                presence, acc.frames, acc.last_box))

    # Turn scores into confidences: each candidate's share of (all scores + the off-screen prior),
    # scaled down by max_confidence so that the remainder means "we cannot know".
    total = sum(c.score for c in scored) + cfg.offscreen_prior
    for candidate in scored:
        candidate.confidence = cfg.max_confidence * candidate.score / total if total > 0 else 0.0
    off_screen = Candidate(None, OFF_SCREEN_TYPE, cfg.offscreen_prior,
                           cfg.max_confidence * cfg.offscreen_prior / total if total > 0 else cfg.max_confidence)

    scored.sort(key=lambda c: c.score, reverse=True)
    if not scored:
        notes.append("No vehicle was visible for long enough around this horn; it may have come from "
                     "outside the picture or from the camera's own vehicle.")
    return EventAttribution(event_id, start_s, end_s, scored[:cfg.top_n], off_screen, notes)
