"""Write the Stage 2 results: a per-frame tracks CSV and a scene summary JSON."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List

from .video_analysis import VideoAnalysis

log = logging.getLogger(__name__)


def write_vision_reports(analysis: VideoAnalysis, video_name: str, out_dir: Path, stem: str) -> List[Path]:
    """Write <stem>_tracks.csv (one row per vehicle per frame) and <stem>_scene.json (summary)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_tracks.csv"
    json_path = out_dir / f"{stem}_scene.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "time_s", "track_id", "vehicle_type", "confidence",
                         "x1", "y1", "x2", "y2", "status", "speed_diag_per_s", "signal_state"])
        for record in analysis.frames:
            for v in record.vehicles:
                writer.writerow([record.frame_index, round(record.time_s, 3), v.track_id, v.vehicle_type,
                                 round(v.confidence, 3), *[round(c, 1) for c in v.box], v.status,
                                 "" if v.speed is None else round(v.speed, 3), record.signal_state])

    document = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video": video_name,
        "stage": 2,
        "fps": round(analysis.info.fps, 3),
        "frame_size": [analysis.info.width, analysis.info.height],
        "frames_processed": len(analysis.frames),
        "signal_region_marked": analysis.has_signal_region,
        "signal_timeline": [{"state": s, "start_s": round(a, 2), "end_s": round(b, 2)}
                            for s, a, b in analysis.signal_segments],
        "vehicles": [{"track_id": v.track_id, "type": v.vehicle_type, "first_s": round(v.first_s, 2),
                      "last_s": round(v.last_s, 2), "frames": v.frames, "moving_fraction": v.moving_fraction}
                     for v in analysis.summaries],
        "annotated_video": str(analysis.annotated_video) if analysis.annotated_video else None,
        "notes": analysis.notes + [
            "Vehicle types come from a COCO-trained YOLO model: it has no auto-rickshaw class, so autos "
            "appear as car or motorcycle.",
            "Moving/stopped assumes a fixed camera.",
        ],
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
    log.info("Wrote %s and %s", csv_path, json_path)
    return [csv_path, json_path]
