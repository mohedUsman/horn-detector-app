"""Write the horn events to CSV and JSON report files.

Later stages will add more columns (vehicle, signal state, verdict, reason...). The writer takes
a list of plain dicts ("rows") so adding columns later needs no changes here.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from .events import HornEvent

log = logging.getLogger(__name__)


def events_to_rows(events: List[HornEvent]) -> List[Dict[str, Any]]:
    """One dict per event, ready for CSV/JSON."""
    rows = []
    for number, event in enumerate(events, start=1):
        rows.append({
            "event_id": number,
            "start_s": round(event.start_s, 2),
            "end_s": round(event.end_s, 2),
            "duration_s": round(event.duration_s, 2),
            "confidence": round(event.confidence, 3),
            "detector": event.source,
        })
    return rows


def write_reports(rows: List[Dict[str, Any]], metadata: Dict[str, Any], out_dir: Path, stem: str) -> List[Path]:
    """Write <stem>_horns.csv and <stem>_horns.json into out_dir. Returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_horns.csv"
    json_path = out_dir / f"{stem}_horns.json"

    columns = list(rows[0].keys()) if rows else list(events_to_rows([HornEvent(0, 0, 0)])[0].keys())
    # newline="" is required by the csv module on Windows to avoid blank lines between rows.
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    document = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        **metadata,
        "event_count": len(rows),
        "events": rows,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)

    log.info("Wrote %s and %s", csv_path, json_path)
    return [csv_path, json_path]
