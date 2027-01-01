"""Unit tests for the event logic (no model, audio file or GPU needed).

Run with:  python -m pytest -q
Java comparison: pytest finds functions named test_* automatically, and uses plain `assert`
instead of assertEquals(...).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # make horn_detector importable

from horn_detector.events import (drop_short_spans, fraction_active, mask_to_spans,   # noqa: E402
                                  max_score_in_span, merge_close_spans, overlaps_any,
                                  refine_span, split_span_by_activity)

# 10 frames, 0.1 s apart, centred at 0.0, 0.1, ... 0.9
TIMES = np.arange(10) * 0.1


def test_mask_to_spans_finds_runs():
    mask = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
    spans = mask_to_spans(mask, TIMES)
    assert len(spans) == 2
    assert np.allclose(spans[0], (0.15, 0.35))
    assert np.allclose(spans[1], (0.65, 0.75))


def test_mask_to_spans_run_reaching_the_end():
    mask = np.array([0] * 8 + [1, 1], dtype=bool)
    spans = mask_to_spans(mask, TIMES)
    assert len(spans) == 1
    assert np.allclose(spans[0], (0.75, 0.95))


def test_mask_to_spans_empty_and_all_false():
    assert mask_to_spans(np.zeros(10, dtype=bool), TIMES) == []
    assert mask_to_spans(np.array([], dtype=bool), np.array([])) == []


def test_merge_close_spans_merges_small_gaps_only():
    spans = [(1.0, 1.5), (1.7, 2.0), (4.0, 4.5)]
    assert merge_close_spans(spans, max_gap_s=0.3) == [(1.0, 2.0), (4.0, 4.5)]
    assert merge_close_spans(spans, max_gap_s=0.1) == spans


def test_merge_close_spans_handles_unsorted_and_overlapping():
    assert merge_close_spans([(3.0, 4.0), (1.0, 3.5)], max_gap_s=0.0) == [(1.0, 4.0)]


def test_drop_short_spans():
    spans = [(0.0, 0.1), (1.0, 1.5)]
    assert drop_short_spans(spans, 0.15) == [(1.0, 1.5)]


def test_refine_span_trims_to_active_frames():
    active = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    refined = refine_span((0.0, 1.0), active, TIMES, pad_s=0.0)
    assert np.allclose(refined, (0.25, 0.55))


def test_refine_span_returns_none_without_active_frames():
    assert refine_span((0.0, 1.0), np.zeros(10, dtype=bool), TIMES, pad_s=0.05) is None


def test_split_span_keeps_separate_honks_apart():
    # two bursts (frames 1-2 and 7-8) inside one rough span: they must stay two events
    active = np.array([0, 1, 1, 0, 0, 0, 0, 1, 1, 0], dtype=bool)
    pieces = split_span_by_activity((0.0, 1.0), active, TIMES, pad_s=0.0, merge_gap_s=0.3)
    assert len(pieces) == 2
    assert np.allclose(pieces[0], (0.05, 0.25))
    assert np.allclose(pieces[1], (0.65, 0.85))


def test_split_span_joins_bursts_closer_than_merge_gap_and_handles_none():
    active = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0], dtype=bool)   # 0.1 s gap
    assert len(split_span_by_activity((0.0, 1.0), active, TIMES, 0.0, merge_gap_s=0.3)) == 1
    assert split_span_by_activity((0.0, 1.0), np.zeros(10, dtype=bool), TIMES, 0.0, 0.3) == []


def test_overlaps_any():
    assert overlaps_any((1.0, 2.0), [(0.0, 1.5)])
    assert not overlaps_any((1.0, 2.0), [(0.0, 1.0), (2.0, 3.0)])   # touching is not overlapping
    assert not overlaps_any((1.0, 2.0), [])


def test_fraction_active_and_max_score():
    active = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    # span end 0.35 (not 0.3) avoids a floating-point edge: 3 * 0.1 is 0.30000000000000004
    assert fraction_active((0.0, 0.35), active, TIMES) == 0.5    # frames 0..3 -> 2 of 4
    scores = np.linspace(0, 0.9, 10)
    assert np.isclose(max_score_in_span((0.0, 0.5), scores, TIMES), 0.5)
    assert max_score_in_span((5.0, 6.0), scores, TIMES) == 0.0   # no frames inside
