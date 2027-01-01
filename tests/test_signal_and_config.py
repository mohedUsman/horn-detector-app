"""Tests for the tone detector (with synthetic audio) and for config loading."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from horn_detector.config import ConfigError, SignalConfig, load_config   # noqa: E402
from horn_detector.signal_horn import tonal_horn_score                    # noqa: E402

SR = 16000


def _two_note_horn(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return 0.3 * (np.sin(2 * np.pi * 420 * t) + np.sin(2 * np.pi * 510 * t))


def test_tone_detector_fires_on_horn_but_not_on_noise():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.05, 4 * SR)               # 4 s of noise
    audio[SR: SR + SR // 2] += _two_note_horn(0.5)     # horn at 1.0 - 1.5 s
    times, scores = tonal_horn_score(audio.astype("float32"), SR, SignalConfig())

    during = scores[(times > 1.1) & (times < 1.4)]
    before = scores[times < 0.8]
    after = scores[times > 2.0]
    assert during.mean() > 0.8       # horn is clearly detected
    assert before.mean() < 0.1       # noise alone is not
    assert after.mean() < 0.1


def test_tone_detector_handles_silence_and_tiny_input():
    _, silent = tonal_horn_score(np.zeros(SR, dtype="float32"), SR, SignalConfig())
    assert silent.max() == 0.0
    _, tiny = tonal_horn_score(np.zeros(100, dtype="float32"), SR, SignalConfig())
    assert tiny.max() == 0.0


def test_default_config_file_loads():
    cfg = load_config()      # reads the real config.yaml in the project root
    assert cfg.audio.sample_rate == 16000
    assert cfg.events.threshold > 0


def test_bad_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("events:\n  not_a_real_setting: 1\n")
    with pytest.raises(ConfigError):
        load_config(str(bad))
    bad.write_text("audio:\n  mode: banana\n")
    with pytest.raises(ConfigError):
        load_config(str(bad))
