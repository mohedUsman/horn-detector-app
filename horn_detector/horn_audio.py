"""Stage 1 entry point: find horn events in an audio signal.

Combines the neural-network scores (model_horn) with the simple tone check (signal_horn).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import Config
from .events import (HornEvent, Span, drop_short_spans, fraction_active, mask_to_spans,
                     max_score_in_span, merge_close_spans, overlaps_any,
                     split_span_by_activity)
from .model_horn import HornClassifier, ModelUnavailableError
from .signal_horn import tonal_horn_score

log = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Everything Stage 1 produces: the events, plus the raw score curves used for plotting."""
    events: List[HornEvent]
    frame_times: np.ndarray                  # time (s) of each analysis frame
    tonal_scores: np.ndarray                 # tone-detector score per frame (0..1)
    model_scores: Optional[np.ndarray]       # network score per frame (0..1), None if not used
    mode_used: str                           # "model", "signal" or "combined" (may differ from config)
    notes: List[str] = field(default_factory=list)   # warnings to put in the report


def detect_horns(samples: np.ndarray, sample_rate: int, cfg: Config, models_dir: Path) -> DetectionResult:
    """Detect horn events. Never raises for 'normal' problems; it records them in result.notes."""
    notes: List[str] = []
    ev = cfg.events

    # --- Tone detector: cheap, always computed (also drawn on the plot) -----------------------
    frame_times, tonal_scores = tonal_horn_score(samples, sample_rate, cfg.signal)
    tonal_active = tonal_scores >= cfg.signal.active_threshold

    # --- Neural network (optional) -------------------------------------------------------------
    mode = cfg.audio.mode
    model_scores: Optional[np.ndarray] = None
    if mode in ("model", "combined"):
        try:
            classifier = HornClassifier(cfg.model, models_dir)
            centres, window_scores = classifier.horn_scores(samples, sample_rate)
            # Put the network's per-window scores on the same time grid as the tone detector.
            model_scores = np.interp(frame_times, centres, window_scores)
        except ModelUnavailableError as error:
            message = f"Audio model unavailable ({error}). Fell back to the simple signal check."
            log.warning(message)
            notes.append(message)
            mode = "signal"

    # --- Turn scores into events ---------------------------------------------------------------
    if mode == "signal":
        spans = mask_to_spans(tonal_active, frame_times)
        spans = drop_short_spans(merge_close_spans(spans, ev.merge_gap_s), ev.min_duration_s)
        events = []
        for span in spans:
            inside = (frame_times >= span[0]) & (frame_times <= span[1])
            confidence = min(float(tonal_scores[inside].mean()), ev.signal_only_confidence_cap)
            events.append(HornEvent(span[0], span[1], confidence, "signal"))
        notes.append("Signal-only mode: tones from sirens, whistles or speech can look like horns.")
    else:
        assert model_scores is not None   # guaranteed by the code above
        spans = mask_to_spans(model_scores >= ev.threshold, frame_times)
        if mode == "combined" and ev.refine_with_signal:
            # The network's windows are wide, so its spans are rough. Inside each one, keep only
            # the stretches where a tone is really present (separate honks stay separate).
            refined: List[Span] = []
            for span in spans:
                pieces = split_span_by_activity(span, tonal_active, frame_times,
                                                ev.refine_pad_s, ev.merge_gap_s)
                refined.extend(pieces if pieces else [span])   # no tone found: keep the rough span
            spans = refined
        spans = drop_short_spans(merge_close_spans(spans, ev.merge_gap_s), ev.min_duration_s)

        events = []
        for span in spans:
            confidence = max_score_in_span(span, model_scores, frame_times)
            source = "model"
            if mode == "combined":
                if fraction_active(span, tonal_active, frame_times) >= ev.min_tonal_fraction:
                    source = "model+signal"
                else:
                    confidence *= ev.no_signal_penalty   # network says horn, but no clear tone
            events.append(HornEvent(span[0], span[1], confidence, source))

        # The network is weak on very short beeps inside loud noise, but the tone check may still
        # see them. Keep those as low-confidence "signal" events (they never outrank network ones).
        if mode == "combined" and ev.include_signal_only_events:
            tonal_spans = drop_short_spans(
                merge_close_spans(mask_to_spans(tonal_active, frame_times), ev.merge_gap_s),
                ev.min_duration_s)
            taken = [(e.start_s, e.end_s) for e in events]
            extra = 0
            for span in tonal_spans:
                if not overlaps_any(span, taken):
                    inside = (frame_times >= span[0]) & (frame_times <= span[1])
                    confidence = min(float(tonal_scores[inside].mean()), ev.signal_only_confidence_cap)
                    events.append(HornEvent(span[0], span[1], confidence, "signal"))
                    extra += 1
            if extra:
                events.sort(key=lambda e: e.start_s)
                notes.append(f"{extra} event(s) come from the tone check only (network did not "
                             "confirm them): treat as lower confidence.")

    log.info("Detected %d horn event(s) using mode '%s'", len(events), mode)
    return DetectionResult(events, frame_times, tonal_scores, model_scores, mode, notes)
