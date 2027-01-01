"""Stage 3 outputs: the ranked-candidates report, and reading earlier Stage 1 / Stage 2 results back in.

Reading saved results back lets you re-run Stage 3 in seconds while tuning, instead of repeating the
slow audio and video stages.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .attribution import NOTE_SINGLE_MIC, EventAttribution
from .events import HornEvent
from .video_analysis import FrameRecord, VehicleSnapshot

log = logging.getLogger(__name__)


class MissingInputError(Exception):
    """A saved Stage 1 or Stage 2 result needed by Stage 3 does not exist or is unreadable."""


def _candidate_row(rank: int, c) -> Dict[str, Any]:
    return {
        "rank": rank,
        "track_id": c.track_id,
        "vehicle_type": c.vehicle_type,
        "confidence": round(c.confidence, 3),
        "score": round(c.score, 3),
        "proximity": round(c.proximity, 3),
        "blocked": round(c.blocked, 3),
        "stopped": round(c.stopped, 3),
        "presence": round(c.presence, 3),
        "visible_frames": c.visible_frames,
    }


def write_attribution_reports(attributions: Sequence[EventAttribution], events: Sequence[HornEvent],
                              video_name: str, out_dir: Path, stem: str) -> List[Path]:
    """Write <stem>_attribution.json (full detail) and <stem>_attribution.csv (one row per candidate)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}_attribution.json"
    csv_path = out_dir / f"{stem}_attribution.csv"

    document_events = []
    csv_rows = []
    for attribution, event in zip(attributions, events):
        ranked = [_candidate_row(rank, c) for rank, c in enumerate(attribution.candidates, start=1)]
        document_events.append({
            "event_id": attribution.event_id,
            "start_s": round(attribution.start_s, 2),
            "end_s": round(attribution.end_s, 2),
            "horn_confidence": round(event.confidence, 3),
            "horn_detector": event.source,
            "candidates": ranked,
            "off_screen_confidence": round(attribution.off_screen.confidence, 3),
            "notes": attribution.notes,
        })
        for row in ranked:
            csv_rows.append({"event_id": attribution.event_id, "start_s": round(attribution.start_s, 2),
                             "end_s": round(attribution.end_s, 2), **row})
        if not ranked:    # keep one row so that every horn appears in the CSV
            csv_rows.append({"event_id": attribution.event_id, "start_s": round(attribution.start_s, 2),
                             "end_s": round(attribution.end_s, 2), "rank": "", "track_id": "",
                             "vehicle_type": "none visible", "confidence": "", "score": "", "proximity": "",
                             "blocked": "", "stopped": "", "presence": "", "visible_frames": 0})

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"generated_at": datetime.now().isoformat(timespec="seconds"), "video": video_name,
                   "stage": 3, "event_count": len(document_events), "limitations": NOTE_SINGLE_MIC,
                   "events": document_events}, handle, indent=2)

    columns = ["event_id", "start_s", "end_s", "rank", "track_id", "vehicle_type", "confidence", "score",
               "proximity", "blocked", "stopped", "presence", "visible_frames"]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info("Wrote %s and %s", json_path, csv_path)
    return [json_path, csv_path]


def load_horn_events(json_path: Path) -> List[HornEvent]:
    """Read the Stage 1 report (<clip>_horns.json) back into HornEvent objects."""
    if not json_path.is_file():
        raise MissingInputError(f"Horn results not found: {json_path}. Run '--stages audio' first, "
                                "or pass --horns-json.")
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        return [HornEvent(float(e["start_s"]), float(e["end_s"]), float(e["confidence"]), e.get("detector", ""))
                for e in document["events"]]
    except (ValueError, KeyError, TypeError) as error:
        raise MissingInputError(f"Could not read horn results from {json_path}: {error}") from error


def load_tracks(csv_path: Path, scene_json_path: Path) -> Tuple[List[FrameRecord], float, int, int]:
    """Read the Stage 2 results (<clip>_tracks.csv + <clip>_scene.json) back.

    Returns (frame records, fps, frame width, frame height). Frames without any vehicle are not in the
    CSV, so they are simply absent from the returned list (which is fine for Stage 3).
    """
    for path, hint in ((csv_path, "tracks CSV"), (scene_json_path, "scene JSON")):
        if not path.is_file():
            raise MissingInputError(f"Vision results ({hint}) not found: {path}. Run '--stages vision' first, "
                                    "or pass --tracks-csv.")
    try:
        with open(scene_json_path, "r", encoding="utf-8") as handle:
            scene = json.load(handle)
        fps = float(scene["fps"])
        width, height = int(scene["frame_size"][0]), int(scene["frame_size"][1])

        by_frame: Dict[int, FrameRecord] = {}
        with open(csv_path, "r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                index = int(row["frame"])
                record = by_frame.get(index)
                if record is None:
                    record = by_frame[index] = FrameRecord(index, float(row["time_s"]), row["signal_state"], [])
                speed = float(row["speed_diag_per_s"]) if row["speed_diag_per_s"] != "" else None
                record.vehicles.append(VehicleSnapshot(
                    int(row["track_id"]), row["vehicle_type"], float(row["confidence"]),
                    (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
                    row["status"], speed))
        return [by_frame[i] for i in sorted(by_frame)], fps, width, height
    except (ValueError, KeyError, TypeError) as error:
        raise MissingInputError(f"Could not read vision results ({csv_path.name}): {error}") from error
