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
from typing import List, Optional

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
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)


# Maps a section name in config.yaml to the dataclass that holds it.
# Later stages will add "vehicles", "signal_light", "attribution", "rules", ... here.
_SECTIONS = {
    "paths": PathsConfig,
    "audio": AudioConfig,
    "model": ModelConfig,
    "signal": SignalConfig,
    "events": EventsConfig,
    "plot": PlotConfig,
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
    return config


def resolve_path(path_text: str) -> Path:
    """Turn a path from the config into an absolute path. Relative paths are relative to the project root."""
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path
