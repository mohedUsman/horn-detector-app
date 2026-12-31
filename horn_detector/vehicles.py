"""Stage 2: vehicle detection (YOLO) and tracking (ByteTrack) with stable IDs.

YOLO finds vehicles in each frame. ByteTrack then links detections across frames, so the same
physical vehicle keeps the same ID. Both are provided by the `ultralytics` package: we just call
model.track(...) once per frame.

The weights (about 5 MB for the "nano" model) are cached in models/yolo/.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .config import VehiclesConfig

log = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]


class VehicleModelError(Exception):
    """The YOLO model or its tracker could not be loaded."""


@dataclass
class VehicleDetection:
    """One tracked vehicle in one frame."""
    track_id: int
    vehicle_type: str       # as detected in THIS frame (the stable per-track label comes from voting)
    confidence: float
    box: Box                # x1, y1, x2, y2 in pixels


class VehicleTracker:
    """Wraps YOLO + ByteTrack. Create once per video (the tracker keeps state between frames)."""

    def __init__(self, cfg: VehiclesConfig, models_dir: Path):
        self.cfg = cfg
        yolo_dir = models_dir / "yolo"
        yolo_dir.mkdir(parents=True, exist_ok=True)

        # Keep ultralytics' settings/cache files inside the project, not in %APPDATA%.
        # Must be set BEFORE importing ultralytics.
        os.environ["YOLO_CONFIG_DIR"] = str(models_dir / "ultralytics")

        try:
            from ultralytics import YOLO, settings
        except ImportError as error:
            raise VehicleModelError("ultralytics is not installed. Run: pip install -r requirements.txt") from error
        try:
            settings.update({"sync": False})      # no analytics / cloud sync
        except Exception:  # noqa: BLE001 - not important if this setting is missing in some version
            pass

        weights_path = yolo_dir / cfg.weights
        if not weights_path.exists():
            log.info("YOLO weights not found locally: downloading %s (about 5 MB, first run only)...", cfg.weights)
        try:
            self.model = YOLO(str(weights_path))   # downloads to weights_path if it does not exist yet
        except Exception as error:  # noqa: BLE001
            raise VehicleModelError(f"Could not load YOLO weights '{cfg.weights}': {error}") from error

        if cfg.device == "auto":
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device
        self.class_ids = sorted(cfg.class_map)
        log.info("Vehicle model %s on %s, tracking classes %s", cfg.weights, self.device,
                 {i: cfg.class_map[i] for i in self.class_ids})

    def track(self, frame: np.ndarray) -> List[VehicleDetection]:
        """Detect and track vehicles in one frame (frames must be fed in order)."""
        results = self.model.track(
            frame,
            persist=True,                  # keep tracker state between calls (this is what gives stable IDs)
            tracker=self.cfg.tracker,
            classes=self.class_ids,
            conf=self.cfg.confidence,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:     # no tracked vehicles in this frame
            return []

        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()
        detections = []
        for track_id, class_id, confidence, xyxy in zip(ids, classes, confidences, coordinates):
            name = self.cfg.class_map.get(class_id)
            if name is None:
                continue
            detections.append(VehicleDetection(track_id, name, float(confidence), tuple(xyxy)))
        return detections
