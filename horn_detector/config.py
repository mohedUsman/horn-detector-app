"""Configuration loading.

All tunable thresholds live in config.yaml. This module reads that file into plain
"dataclasses".

Java comparison: a @dataclass is like a Java record / simple POJO. Python generates the
constructor, equals() and toString() for you from the field list. Each field has a default
value, so config.yaml only needs to contain the values you want to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path  # Path is Python's java.nio.file.Path
from typing import Dict, List, Optional

import yaml  # PyYAML: parses the YAML config file

# The project root is the folder that contains main.py (one level above this package).
# __file__ is the path of the current source file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    """Raised when config.yaml is missing or contains something we do not understand."""


@dataclass
class PathsConfig:
    models_dir: str = "models"   # downloaded model files are cached here (inside the project)
    output_dir: str = "output"   # reports, plots, extracted audio and videos are written here


@dataclass
class AudioConfig:
    sample_rate: int = 16000     # Hz. The AST model expects 16 kHz mono.
    ffmpeg_path: Optional[str] = None  # None = use system ffmpeg if found, else the bundled one
    mode: str = "combined"       # "model", "signal" or "combined" (see README)


@dataclass
class ModelConfig:
    name: str = "MIT/ast-finetuned-audioset-10-10-0.4593"  # pretrained AudioSet classifier
    window_s: float = 2.0        # length of each audio slice given to the model
    hop_s: float = 0.5           # step between slices (smaller = finer timing, slower)
    batch_size: int = 4          # slices processed per model call
    device: str = "auto"         # "auto" = CUDA GPU if available, otherwise CPU
    # AudioSet class names that count as a horn. The score of a slice is the highest of these.
    horn_labels: List[str] = field(default_factory=lambda: [
        "Vehicle horn, car horn, honking",
        "Toot",
        "Air horn, truck horn",
    ])


@dataclass
class SignalConfig:
    """Settings for the simple signal check (steady narrow-band tones such as horns)."""
    fft_size: int = 2048          # STFT window length in samples (about 128 ms at 16 kHz)
    hop_size: int = 512           # STFT step in samples (about 32 ms at 16 kHz)
    band_low_hz: float = 250.0    # horns have most energy in this band
    band_high_hz: float = 3500.0
    background_bins: int = 41     # width (in frequency bins) of the local "background" estimate
    peak_db: float = 12.0         # a tone must stand this many dB above its local background
    dynamic_range_db: float = 45.0  # ignore peaks more than this far below the loudest peak
    min_tone_s: float = 0.12      # a tone must last at least this long to count
    target_tracks: int = 2        # a horn usually shows >= 2 tones (fundamental + harmonic/2nd note)
    active_threshold: float = 0.75  # frame counts as "tonal" if its score reaches this (0.75 = needs 2 tone lines)


@dataclass
class EventsConfig:
    threshold: float = 0.30       # a frame is "horn" if its score reaches this
    min_duration_s: float = 0.15  # shorter events are discarded
    merge_gap_s: float = 0.30     # events separated by less than this are merged into one
    refine_with_signal: bool = True   # trim model events to where a tone is actually present
    refine_pad_s: float = 0.05    # padding kept around the trimmed event
    min_tonal_fraction: float = 0.10  # below this, an event has little tonal evidence ...
    no_signal_penalty: float = 0.6    # ... so its confidence is multiplied by this
    signal_only_confidence_cap: float = 0.6  # the tone check alone is never more sure than this
    # In combined mode, also report tone-only detections the network did not confirm
    # (flagged "signal", low confidence). Helps with short beeps in loud noise; may add false alarms.
    include_signal_only_events: bool = True


@dataclass
class PlotConfig:
    enabled: bool = True
    max_freq_hz: float = 4000.0   # spectrogram upper limit
    dpi: int = 110


@dataclass
class VehiclesConfig:
    """Stage 2: YOLO vehicle detection + ByteTrack tracking."""
    weights: str = "yolo11n.pt"   # "n" = nano: smallest and fastest (about 5 MB), fine for a CPU
    imgsz: int = 640              # YOLO input size; bigger finds small/far vehicles but is slower
    confidence: float = 0.25      # detections below this are ignored
    iou: float = 0.5              # overlap above which two boxes count as the same vehicle (NMS)
    tracker: str = "bytetrack.yaml"   # ByteTrack ships with ultralytics
    device: str = "auto"          # "auto" = NVIDIA GPU if available, otherwise CPU
    # Which COCO class ids we keep, and the name we give them. COCO has no auto-rickshaw class,
    # so "auto" cannot be detected with this model (see README); with a custom-trained model,
    # change the ids/names here.
    class_map: Dict[int, str] = field(default_factory=lambda: {
        2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
    })


@dataclass
class MotionConfig:
    """Stage 2: decide whether a tracked vehicle is moving or stopped (fixed camera assumed)."""
    window_s: float = 1.0         # look at the last this-many seconds of the vehicle's path
    min_history_s: float = 0.5    # need at least this much history before deciding
    # Speed is measured in "vehicle diagonals per second", so it works for near and far vehicles.
    moving_speed: float = 0.10    # at or above this: moving
    stopped_speed: float = 0.05   # at or below this: stopped. In between: keep the previous status


@dataclass
class SignalLightConfig:
    """Stage 2: traffic signal colour from a marked region of the frame."""
    roi: Optional[List[int]] = None   # [x, y, width, height] in pixels of the video frame; null = no signal
    sat_min: int = 90             # ignore washed-out pixels (HSV saturation 0-255)
    val_min: int = 140            # ignore dark pixels (HSV brightness 0-255)
    red_hue_max: int = 10         # OpenCV hue runs 0-179; red wraps around, so two ranges
    red_hue_min: int = 165
    yellow_hue_min: int = 15
    yellow_hue_max: int = 35
    green_hue_min: int = 40
    green_hue_max: int = 100
    min_fraction: float = 0.01    # a colour must cover at least this share of the region
    smooth_frames: int = 5        # majority vote over this many frames to stop flicker
    hold_s: float = 1.5           # keep the last known colour through gaps shorter than this (LED flicker)


@dataclass
class AnnotateConfig:
    """Stage 2: how the output video is drawn."""
    box_thickness: int = 2
    font_scale: float = 0.6
    reencode_h264: bool = True    # re-encode with ffmpeg so the mp4 plays everywhere


@dataclass
class VisionConfig:
    """Stage 2: general video-processing settings."""
    max_seconds: Optional[float] = None   # only process the first N seconds (handy for quick tests)


@dataclass
class AttributionConfig:
    """Stage 3: guess which vehicle honked. Everything here is a heuristic weight, not a measurement."""
    window_pad_s: float = 0.2        # look this far before/after the horn (audio and video are not perfectly in sync)
    min_visible_frames: int = 3      # a vehicle must be seen in at least this many frames of the window
    # How much each clue counts in a vehicle's score (they are normalised, only the ratios matter).
    weight_proximity: float = 0.35   # closer to the camera = louder on the microphone
    weight_blocked: float = 0.30     # stuck right behind another vehicle
    weight_stopped: float = 0.25     # stationary or slow
    weight_presence: float = 0.10    # visible for the whole horn, not just a flicker
    proximity_size_ref: float = 0.35  # box size (sqrt of area / sqrt of frame area) that counts as "very close"
    # "Vehicle ahead" test (assumes the camera looks along the road, so the car in front is higher in the picture)
    lane_overlap: float = 0.5        # the other vehicle must overlap at least this share of our width sideways
    max_gap_ratio: float = 1.2       # and be this close: (difference of the box bottoms) / (our box height)
    blocked_lead_stopped: float = 1.0   # clue value when the vehicle ahead is stopped
    blocked_lead_unknown: float = 0.5   # ... status unknown
    blocked_lead_moving: float = 0.25   # ... moving (tailgating)
    stopped_score: float = 1.0       # clue value for a stopped vehicle
    unknown_score: float = 0.5       # ... status unknown
    slow_speed: float = 0.30         # a "moving" vehicle slower than this (diagonals/s) counts as slow
    slow_score: float = 0.5
    ego_bottom_margin: float = 0.06  # boxes reaching this close to the frame bottom are the camera's OWN vehicle (0 = off)
    offscreen_prior: float = 0.25    # weight of "not on screen / the camera's own vehicle" against the visible ones
    max_confidence: float = 0.70     # one microphone cannot give direction: confidences never add up to more than this
    top_n: int = 5                   # candidates listed per horn


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    vehicles: VehiclesConfig = field(default_factory=VehiclesConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    signal_light: SignalLightConfig = field(default_factory=SignalLightConfig)
    annotate: AnnotateConfig = field(default_factory=AnnotateConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)


# Maps a section name in config.yaml to the dataclass that holds it.
# Later stages will add "rules", ... here.
_SECTIONS = {
    "paths": PathsConfig,
    "audio": AudioConfig,
    "model": ModelConfig,
    "signal": SignalConfig,
    "events": EventsConfig,
    "plot": PlotConfig,
    "vehicles": VehiclesConfig,
    "motion": MotionConfig,
    "signal_light": SignalLightConfig,
    "annotate": AnnotateConfig,
    "vision": VisionConfig,
    "attribution": AttributionConfig,
}


def load_config(path: Optional[str] = None) -> Config:
    """Read config.yaml (default: the one in the project root) and return a Config."""
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}   # "x or {}" handles an empty file
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a YAML mapping at the top level")

    unknown_sections = set(raw) - set(_SECTIONS)
    if unknown_sections:
        raise ConfigError(f"Unknown config section(s): {sorted(unknown_sections)}")

    config = Config()
    for name, section_class in _SECTIONS.items():
        values = raw.get(name) or {}
        try:
            # section_class(**values) calls the constructor with keyword arguments
            # taken from the dict. An unknown key raises TypeError.
            setattr(config, name, section_class(**values))
        except TypeError as error:
            raise ConfigError(f"Bad value in config section '{name}': {error}") from error

    if config.audio.mode not in ("model", "signal", "combined"):
        raise ConfigError("audio.mode must be 'model', 'signal' or 'combined'")
    roi = config.signal_light.roi
    if roi is not None and (len(roi) != 4 or roi[2] <= 0 or roi[3] <= 0):
        raise ConfigError("signal_light.roi must be [x, y, width, height] with positive width and height")
    if config.motion.stopped_speed > config.motion.moving_speed:
        raise ConfigError("motion.stopped_speed must not be larger than motion.moving_speed")
    a = config.attribution
    weights = [a.weight_proximity, a.weight_blocked, a.weight_stopped, a.weight_presence]
    if min(weights) < 0 or sum(weights) <= 0:
        raise ConfigError("attribution.weight_* must not be negative and must not all be zero")
    if not 0 < a.max_confidence <= 1:
        raise ConfigError("attribution.max_confidence must be between 0 (exclusive) and 1")
    if not 0 <= a.ego_bottom_margin < 1:
        raise ConfigError("attribution.ego_bottom_margin must be from 0 up to (not including) 1")
    if a.offscreen_prior < 0:
        raise ConfigError("attribution.offscreen_prior must not be negative")
    return config


def resolve_path(path_text: str) -> Path:
    """Turn a path from the config into an absolute path. Relative paths are relative to the project root."""
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path
