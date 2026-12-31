"""Horn event data type and the pure "event logic" (turning frame scores into events).

Nothing in this file needs a model, audio file or GPU, so it is easy to unit test.

A "span" below is just a (start_s, end_s) tuple of seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

Span = Tuple[float, float]   # a type alias, like giving a name to a generic type in Java


@dataclass
class HornEvent:
    """One detected horn sound."""
    start_s: float
    end_s: float
    confidence: float          # 0..1, how sure we are that this is a horn
    source: str = ""           # which detector(s) produced it, e.g. "model+signal"

    @property                  # a read-only computed attribute, like a Java getter
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def frame_step(frame_times: np.ndarray) -> float:
    """Spacing between consecutive frames, in seconds."""
    if len(frame_times) < 2:
        return 0.0
    return float(np.median(np.diff(frame_times)))


def mask_to_spans(mask: np.ndarray, frame_times: np.ndarray) -> List[Span]:
    """Turn a True/False-per-frame array into a list of (start, end) spans of consecutive True frames.

    frame_times holds the time of each frame's centre. A span starts half a frame before its first
    True frame and ends half a frame after its last one.
    """
    step = frame_step(frame_times)
    spans: List[Span] = []
    run_start = None
    for index, is_on in enumerate(mask):
        if is_on and run_start is None:
            run_start = index                      # a run of True frames begins
        elif not is_on and run_start is not None:
            spans.append(_frames_to_span(run_start, index - 1, frame_times, step))
            run_start = None
    if run_start is not None:                      # the run lasted until the last frame
        spans.append(_frames_to_span(run_start, len(mask) - 1, frame_times, step))
    return spans


def _frames_to_span(first: int, last: int, frame_times: np.ndarray, step: float) -> Span:
    start = max(0.0, float(frame_times[first]) - step / 2)
    end = float(frame_times[last]) + step / 2
    return (start, end)


def merge_close_spans(spans: List[Span], max_gap_s: float) -> List[Span]:
    """Merge spans that are separated by no more than max_gap_s (e.g. a honk-honk pair)."""
    merged: List[Span] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] <= max_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def drop_short_spans(spans: List[Span], min_duration_s: float) -> List[Span]:
    """Remove spans shorter than min_duration_s."""
    return [(s, e) for (s, e) in spans if (e - s) >= min_duration_s]


def refine_span(span: Span, active: np.ndarray, frame_times: np.ndarray, pad_s: float) -> Span | None:
    """Trim a span to the stretch where `active` (True per frame) is actually True.

    Only the two ends are trimmed. To keep separate honks inside one span apart, use
    split_span_by_activity instead.
    Returns None if no frame inside the span is active (nothing to trim to).
    """
    start, end = span
    inside = (frame_times >= start) & (frame_times <= end)
    active_times = frame_times[inside & active]
    if len(active_times) == 0:
        return None
    step = frame_step(frame_times)
    new_start = max(start, float(active_times[0]) - step / 2 - pad_s)
    new_end = min(end, float(active_times[-1]) + step / 2 + pad_s)
    return (new_start, new_end)


def split_span_by_activity(span: Span, active: np.ndarray, frame_times: np.ndarray,
                           pad_s: float, merge_gap_s: float) -> List[Span]:
    """Replace one rough span by the separate stretches inside it where `active` is True.

    Unlike refine_span (which only trims the two ends), this keeps two honks separated by silence
    as two events: stretches closer than merge_gap_s are joined, farther ones stay apart.
    Returns an empty list if nothing inside the span is active.
    """
    start, end = span
    inside = (frame_times >= start) & (frame_times <= end)
    runs = merge_close_spans(mask_to_spans(active & inside, frame_times), merge_gap_s)
    return [(max(start, run_start - pad_s), min(end, run_end + pad_s)) for run_start, run_end in runs]


def overlaps_any(span: Span, others: List[Span]) -> bool:
    """True if the span overlaps in time with at least one of the other spans."""
    return any(span[0] < other_end and other_start < span[1] for other_start, other_end in others)


def fraction_active(span: Span, active: np.ndarray, frame_times: np.ndarray) -> float:
    """Fraction of the frames inside the span for which `active` is True (0 if no frames)."""
    inside = (frame_times >= span[0]) & (frame_times <= span[1])
    if not inside.any():
        return 0.0
    return float(active[inside].mean())


def max_score_in_span(span: Span, scores: np.ndarray, frame_times: np.ndarray) -> float:
    """Highest score among the frames inside the span (0 if no frames)."""
    inside = (frame_times >= span[0]) & (frame_times <= span[1])
    if not inside.any():
        return 0.0
    return float(scores[inside].max())
