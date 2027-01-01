"""Unit tests for Stage 3 (horn attribution). No video, model or audio needed: we build fake frames."""

import json

import pytest

from horn_detector.attribution import attribute_event, blocked_clue, find_lead, proximity_clue, stopped_clue
from horn_detector.attribution_report import (MissingInputError, load_horn_events, load_tracks,
                                              write_attribution_reports)
from horn_detector.config import AttributionConfig, ConfigError, load_config
from horn_detector.events import HornEvent
from horn_detector.video_analysis import FrameRecord, VehicleSnapshot

W, H, FPS = 1000, 1000, 10.0


def vehicle(track_id, box, status="stopped", speed=0.0, vtype="car"):
    return VehicleSnapshot(track_id, vtype, 0.9, box, status, speed)


def frames_of(vehicles, seconds=2.0):
    """The same vehicles in every frame for `seconds`."""
    return [FrameRecord(i, i / FPS, "unknown", list(vehicles)) for i in range(int(seconds * FPS))]


def cfg():
    return AttributionConfig()


# Geometry used below: a big car low in the picture directly behind a smaller car higher up (ahead).
NEAR_BOX = (300, 550, 700, 900)      # close to the camera (bottom y2 = 900, above the camera-vehicle margin)
LEAD_BOX = (350, 400, 650, 650)      # ahead of it: same lane, bottom y2 = 650 (gap 250 < 1.2 * 350)
FAR_BOX = (800, 100, 850, 140)       # tiny, far away, other side of the road


def test_find_lead_finds_vehicle_ahead_in_same_lane():
    near, lead = vehicle(1, NEAR_BOX), vehicle(2, LEAD_BOX)
    assert find_lead(near, [near, lead], cfg()) is lead
    assert find_lead(lead, [near, lead], cfg()) is None          # nothing is ahead of the lead car


def test_find_lead_ignores_other_lane_and_far_gap():
    near = vehicle(1, NEAR_BOX)
    other_lane = vehicle(2, (800, 450, 950, 700))                # no sideways overlap
    too_far = vehicle(3, (350, 100, 650, 150))                   # gap far bigger than max_gap_ratio
    assert find_lead(near, [near, other_lane, too_far], cfg()) is None


def test_blocked_clue_depends_on_lead_status():
    near = vehicle(1, NEAR_BOX)
    c = cfg()
    assert blocked_clue(near, [near, vehicle(2, LEAD_BOX, "stopped")], c) == c.blocked_lead_stopped
    assert blocked_clue(near, [near, vehicle(2, LEAD_BOX, "moving", 1.0)], c) == c.blocked_lead_moving
    assert blocked_clue(near, [near, vehicle(2, LEAD_BOX, "unknown", None)], c) == c.blocked_lead_unknown
    assert blocked_clue(near, [near], c) == 0.0


def test_stopped_clue():
    c = cfg()
    assert stopped_clue(vehicle(1, NEAR_BOX, "stopped"), c) == c.stopped_score
    assert stopped_clue(vehicle(1, NEAR_BOX, "unknown", None), c) == c.unknown_score
    assert stopped_clue(vehicle(1, NEAR_BOX, "moving", c.slow_speed / 2), c) == c.slow_score
    assert stopped_clue(vehicle(1, NEAR_BOX, "moving", c.slow_speed * 3), c) == 0.0


def test_proximity_is_higher_for_big_low_boxes():
    assert proximity_clue(NEAR_BOX, W, H, cfg()) > proximity_clue(FAR_BOX, W, H, cfg())
    assert 0.0 <= proximity_clue((0, 0, W, H), W, H, cfg()) <= 1.0


def test_stopped_blocked_close_vehicle_ranks_first():
    vehicles = [vehicle(1, NEAR_BOX, "stopped"), vehicle(2, LEAD_BOX, "stopped"),
                vehicle(3, FAR_BOX, "moving", 1.0)]
    result = attribute_event(1, 0.5, 1.0, frames_of(vehicles), W, H, FPS, cfg())
    assert [c.track_id for c in result.candidates][0] == 1
    assert result.candidates[0].confidence > result.candidates[-1].confidence
    assert result.candidates[0].blocked == 1.0


def test_confidences_are_capped_and_leave_room_for_unknown():
    c = cfg()
    vehicles = [vehicle(1, NEAR_BOX), vehicle(2, LEAD_BOX), vehicle(3, FAR_BOX, "moving", 1.0)]
    result = attribute_event(1, 0.5, 1.0, frames_of(vehicles), W, H, FPS, c)
    total = sum(x.confidence for x in result.candidates) + result.off_screen.confidence
    assert total == pytest.approx(c.max_confidence)
    assert total < 1.0
    assert result.off_screen.track_id is None and result.off_screen.confidence > 0


def test_no_vehicles_gives_empty_list_and_a_note():
    result = attribute_event(1, 0.5, 1.0, [], W, H, FPS, cfg())
    assert result.candidates == []
    assert result.off_screen.confidence == pytest.approx(cfg().max_confidence)
    assert any("No vehicle" in n for n in result.notes)
    assert any("single microphone" in n for n in result.notes)   # the honest limitation is always stated


def test_box_at_bottom_edge_is_the_cameras_own_vehicle():
    own_wheel = vehicle(7, (0, 700, 100, 1000), "stopped")        # bottom edge = frame bottom
    result = attribute_event(1, 0.5, 1.0, frames_of([own_wheel, vehicle(2, LEAD_BOX)]), W, H, FPS, cfg())
    assert [c.track_id for c in result.candidates] == [2]
    assert any("camera's own vehicle" in n for n in result.notes)
    c = cfg()
    c.ego_bottom_margin = 0.0                                      # switched off -> it is a candidate again
    result = attribute_event(1, 0.5, 1.0, frames_of([own_wheel, vehicle(2, LEAD_BOX)]), W, H, FPS, c)
    assert 7 in [x.track_id for x in result.candidates]


def test_vehicle_seen_too_briefly_is_skipped():
    frames = frames_of([], seconds=2.0)
    frames[7].vehicles.append(vehicle(9, NEAR_BOX))               # only 1 frame (< min_visible_frames)
    result = attribute_event(1, 0.5, 1.0, frames, W, H, FPS, cfg())
    assert result.candidates == []


def test_only_frames_near_the_horn_count():
    early = frames_of([vehicle(1, NEAR_BOX)], seconds=1.0)        # 0.0 - 0.9 s
    result = attribute_event(1, 1.5, 1.8, early, W, H, FPS, cfg())
    assert result.candidates == []


def test_top_n_limits_the_list():
    c = cfg()
    c.top_n = 2
    vehicles = [vehicle(i, (i * 100, 500, i * 100 + 80, 600)) for i in range(1, 6)]
    result = attribute_event(1, 0.5, 1.0, frames_of(vehicles), W, H, FPS, c)
    assert len(result.candidates) == 2


def test_config_validation_rejects_bad_attribution_values(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("attribution:\n  max_confidence: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(str(path))
    path.write_text("attribution:\n  weight_proximity: 0\n  weight_blocked: 0\n  weight_stopped: 0\n"
                    "  weight_presence: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(str(path))


def test_default_config_file_loads_attribution():
    assert load_config(None).attribution.max_confidence == pytest.approx(0.70)


def test_reports_and_loaders_round_trip(tmp_path):
    vehicles = [vehicle(1, NEAR_BOX), vehicle(2, LEAD_BOX)]
    result = attribute_event(1, 0.5, 1.0, frames_of(vehicles), W, H, FPS, cfg())
    event = HornEvent(0.5, 1.0, 0.8, "signal")
    paths = write_attribution_reports([result], [event], "clip.mp4", tmp_path, "clip")
    document = json.loads(paths[0].read_text(encoding="utf-8"))
    assert document["events"][0]["candidates"][0]["track_id"] in (1, 2)
    assert "single microphone" in document["limitations"]
    assert len(paths[1].read_text(encoding="utf-8").strip().splitlines()) == 1 + len(result.candidates)

    # Stage 1 JSON -> events
    horns_json = tmp_path / "clip_horns.json"
    horns_json.write_text(json.dumps({"events": [{"start_s": 0.5, "end_s": 1.0, "confidence": 0.8,
                                                  "detector": "signal"}]}), encoding="utf-8")
    loaded = load_horn_events(horns_json)
    assert (loaded[0].start_s, loaded[0].end_s, loaded[0].source) == (0.5, 1.0, "signal")


def test_load_tracks_reads_stage2_files(tmp_path):
    (tmp_path / "clip_scene.json").write_text(json.dumps({"fps": 10.0, "frame_size": [1000, 1000]}), encoding="utf-8")
    (tmp_path / "clip_tracks.csv").write_text(
        "frame,time_s,track_id,vehicle_type,confidence,x1,y1,x2,y2,status,speed_diag_per_s,signal_state\n"
        "0,0.0,1,car,0.9,300,550,700,900,stopped,0.0,unknown\n"
        "0,0.0,2,bus,0.8,350,450,650,700,unknown,,unknown\n"
        "1,0.1,1,car,0.9,300,550,700,900,stopped,0.0,unknown\n", encoding="utf-8")
    frames, fps, w, h = load_tracks(tmp_path / "clip_tracks.csv", tmp_path / "clip_scene.json")
    assert (fps, w, h) == (10.0, 1000, 1000)
    assert [len(f.vehicles) for f in frames] == [2, 1]
    assert frames[0].vehicles[1].speed is None and frames[0].vehicles[1].status == "unknown"


def test_missing_inputs_give_clean_errors(tmp_path):
    with pytest.raises(MissingInputError):
        load_horn_events(tmp_path / "nope.json")
    with pytest.raises(MissingInputError):
        load_tracks(tmp_path / "nope.csv", tmp_path / "nope.json")
