"""Tests for the moving/stopped logic (pure Python, no video or YOLO needed)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from horn_detector.config import MotionConfig   # noqa: E402
from horn_detector.motion import (MOVING, STOPPED, UNKNOWN, TrackRegistry, TrackState,   # noqa: E402
                                  make_point, motion_speed, next_status)

CFG = MotionConfig()          # window 1.0 s, min history 0.5 s, moving >= 0.10, stopped <= 0.05
FPS = 25


def box_at(cx: float, cy: float = 300.0, w: float = 100.0, h: float = 60.0):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def feed(state: TrackState, frames: int, x_of_frame, vehicle_type="car"):
    for i in range(frames):
        state.add(i / FPS, box_at(x_of_frame(i)), vehicle_type, 0.9)


def test_parked_vehicle_with_detector_jitter_is_stopped():
    random.seed(1)
    state = TrackState(1, CFG)
    feed(state, 50, lambda i: 500 + random.uniform(-2, 2))       # +-2 px jitter on a 117 px diagonal
    assert state.status == STOPPED


def test_vehicle_driving_across_the_frame_is_moving():
    state = TrackState(1, CFG)
    feed(state, 50, lambda i: 100 + 8 * i)                        # 8 px/frame = 200 px/s
    assert state.status == MOVING
    assert state.speed > CFG.moving_speed


def test_status_is_unknown_until_enough_history():
    state = TrackState(1, CFG)
    feed(state, 5, lambda i: 100 + 8 * i)                         # only 0.2 s of history
    assert state.status == UNKNOWN
    assert state.speed is None


def test_vehicle_that_stops_changes_from_moving_to_stopped():
    state = TrackState(1, CFG)
    feed(state, 40, lambda i: 100 + 8 * i)
    assert state.status == MOVING
    for i in range(40, 100):                                       # now it stays at the same place
        state.add(i / FPS, box_at(100 + 8 * 39), "car", 0.9)
    assert state.status == STOPPED


def test_hysteresis_keeps_previous_status_between_thresholds():
    mid = (CFG.moving_speed + CFG.stopped_speed) / 2
    assert next_status(MOVING, mid, CFG) == MOVING
    assert next_status(STOPPED, mid, CFG) == STOPPED
    assert next_status(UNKNOWN, mid, CFG) == STOPPED              # never stays "unknown" once measurable
    assert next_status(MOVING, None, CFG) == MOVING               # no new information: keep


def test_speed_is_scale_independent():
    # same motion relative to the vehicle's own size gives the same speed for a near and a far vehicle
    near = [make_point(i / FPS, box_at(100 + 8 * i, w=200, h=120)) for i in range(26)]
    far = [make_point(i / FPS, box_at(100 + 4 * i, w=100, h=60)) for i in range(26)]
    assert abs(motion_speed(near, 0.5) - motion_speed(far, 0.5)) < 1e-6


def test_sparsely_detected_vehicle_still_gets_a_status():
    # detected only twice, 1.6 s apart (e.g. a small distant car): it moved 25 px on a ~37 px box
    state = TrackState(1, CFG)
    state.add(4.2, box_at(502, w=32, h=18), "car", 0.5)
    state.add(5.8, box_at(477, w=32, h=18), "car", 0.5)
    assert state.status == MOVING


def test_vehicle_type_is_decided_by_vote_not_by_the_last_frame():
    state = TrackState(1, CFG)
    for i in range(10):
        state.add(i / FPS, box_at(500), "car", 0.9)
    state.add(10 / FPS, box_at(500), "truck", 0.4)                # one odd frame
    assert state.vehicle_type == "car"


def test_registry_creates_one_state_per_id():
    registry = TrackRegistry(CFG)
    registry.update(7, 0.0, box_at(100), "bus", 0.8)
    registry.update(7, 0.04, box_at(101), "bus", 0.8)
    registry.update(9, 0.04, box_at(300), "car", 0.8)
    assert sorted(registry.tracks) == [7, 9]
    assert registry.tracks[7].frames_seen == 2
