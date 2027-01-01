"""A picture for checking the results by eye: waveform + spectrogram + score curves, with horn events marked."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed (works on any machine)
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .config import PlotConfig
from .horn_audio import DetectionResult


def save_detection_plot(samples: np.ndarray, sample_rate: int, result: DetectionResult,
                        out_path: Path, title: str, cfg: PlotConfig) -> None:
    """Save a PNG with three stacked panels sharing one time axis."""
    duration = len(samples) / sample_rate
    fig, (ax_wave, ax_spec, ax_score) = plt.subplots(
        3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [1, 2, 1.2]}
    )

    # Panel 1: waveform
    times = np.arange(len(samples)) / sample_rate
    ax_wave.plot(times, samples, linewidth=0.4, color="#333333")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_title(title)

    # Panel 2: spectrogram (brighter = more energy). Horns appear as horizontal lines.
    freqs, spec_times, spectrum = signal.spectrogram(samples, fs=sample_rate, nperseg=1024, noverlap=768)
    keep = freqs <= cfg.max_freq_hz
    ax_spec.pcolormesh(spec_times, freqs[keep], 10 * np.log10(spectrum[keep] + 1e-12),
                       shading="auto", cmap="magma")
    ax_spec.set_ylabel("Frequency (Hz)")

    # Panel 3: the score curves and the threshold
    if result.model_scores is not None:
        ax_score.plot(result.frame_times, result.model_scores, color="#1f77b4", label="network horn score")
    ax_score.plot(result.frame_times, result.tonal_scores, color="#2ca02c", alpha=0.7, label="tone score")
    ax_score.set_ylim(0, 1.05)
    ax_score.set_ylabel("Score")
    ax_score.set_xlabel("Time (s)")
    ax_score.legend(loc="upper right", fontsize=8)

    # Mark every detected event on all three panels
    for index, event in enumerate(result.events, start=1):
        for axis in (ax_wave, ax_spec, ax_score):
            axis.axvspan(event.start_s, event.end_s, color="red", alpha=0.25)
        ax_wave.text(event.start_s, ax_wave.get_ylim()[1] * 0.85,
                     f" #{index}  {event.confidence:.2f}", color="red", fontsize=9, va="top")

    ax_score.set_xlim(0, duration)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=cfg.dpi)
    plt.close(fig)   # free memory
