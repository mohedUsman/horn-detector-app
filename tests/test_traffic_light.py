"""Tests for traffic signal colour classification, using small synthetic images."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from horn_detector.config import SignalLightConfig, load_config   # noqa: E402
from horn_detector.traffic_light import (GREEN, RED, UNKNOWN, YELLOW, SignalSmoother,   # noqa: E402
                                         classify_signal, clamp_roi)

CFG = SignalLightConfig()


def lamp_image(bgr_colour, radius=6, size=40):
    """A dark housing with one lit circular lamp in the middle. Colours are BGR."""
    image = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.circle(image, (size // 2, size // 2), radius, bgr_colour, -1)
    return image


@pytest.mark.parametrize("bgr, expected", [
    ((0, 0, 255), RED),
    ((0, 255, 255), YELLOW),
    ((0, 255, 0), GREEN),
])
def test_lit_lamp_is_classified(bgr, expected):
    state, fractions = classify_signal(lamp_image(bgr), CFG)
    assert state == expected
    assert fractions[expected] > CFG.min_fraction


def test_dark_housing_is_unknown():
    state, _ = classify_signal(np.zeros((40, 40, 3), dtype=np.uint8), CFG)
    assert state == UNKNOWN


def test_dim_or_washed_out_colours_are_ignored():
    dim_red = lamp_image((0, 0, 90))            # too dark
    pale_red = lamp_image((200, 200, 255))      # too little saturation (nearly white)
    assert classify_signal(dim_red, CFG)[0] == UNKNOWN
    assert classify_signal(pale_red, CFG)[0] == UNKNOWN


def test_empty_crop_does_not_crash():
    assert classify_signal(np.zeros((0, 0, 3), dtype=np.uint8), CFG)[0] == UNKNOWN


def test_smoother_ignores_a_single_odd_frame():
    smoother = SignalSmoother(5)
    states = [smoother.update(s) for s in [RED, RED, RED, GREEN, RED]]
    assert states[-1] == RED
    assert SignalSmoother(5).update(UNKNOWN) == UNKNOWN


def test_smoother_follows_a_real_change():
    smoother = SignalSmoother(3)
    for s in [RED, RED, RED]:
        smoother.update(s)
    results = [smoother.update(GREEN) for _ in range(3)]
    assert results[-1] == GREEN


def test_smoother_holds_last_colour_through_short_flicker_but_not_long_gaps():
    smoother = SignalSmoother(size=3, hold_frames=10)
    for _ in range(5):
        smoother.update(RED)
    results = [smoother.update(UNKNOWN) for _ in range(12)]      # lamp goes dark (LED flicker)
    assert results[0] == RED and results[8] == RED                # short gap: still red
    assert results[-1] == UNKNOWN                                 # long gap: now unknown
    assert smoother.update(RED) == RED                            # and it recovers


def test_clamp_roi():
    assert clamp_roi([10, 10, 50, 50], 640, 480) == (10, 10, 50, 50)
    assert clamp_roi([600, 400, 100, 100], 640, 480) == (600, 400, 40, 80)   # cut at the frame edge
    assert clamp_roi([700, 10, 50, 50], 640, 480) is None                    # completely outside


def test_config_with_roi_loads_and_bad_roi_is_rejected(tmp_path):
    from horn_detector.config import ConfigError
    good = tmp_path / "good.yaml"
    good.write_text("signal_light:\n  roi: [100, 50, 30, 60]\n")
    assert load_config(str(good)).signal_light.roi == [100, 50, 30, 60]
    bad = tmp_path / "bad.yaml"
    bad.write_text("signal_light:\n  roi: [100, 50, 30]\n")
    with pytest.raises(ConfigError):
        load_config(str(bad))
