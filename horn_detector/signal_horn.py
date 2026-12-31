"""Simple signal-processing horn check (no machine learning, no download).

Idea: a car horn is a *steady, narrow-band tone* (usually two notes plus harmonics), which shows up
in a spectrogram as horizontal lines. Engine rumble, crowd noise and wind are broadband, so they
do not form lines. We look for lines that:
  1. stand out from the surrounding frequencies (peak_db),
  2. last long enough (min_tone_s),
  3. are not far quieter than the loudest tone in the clip (dynamic_range_db).
The score of a time frame is how many such lines it has, relative to target_tracks (capped at 1).

Limitations (be aware): sirens, whistles, speech vowels and music also make tones, so this is a
fallback and a timing aid, not a replacement for the neural network.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import ndimage, signal

from .config import SignalConfig


def tonal_horn_score(samples: np.ndarray, sample_rate: int,
                     cfg: SignalConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Return (frame_times, scores). One score between 0 and 1 per STFT frame.

    STFT = short-time Fourier transform: the spectrogram. Rows are frequencies, columns are time.
    """
    # Audio shorter than one FFT window would make scipy shrink its window and fail, so pad it.
    if len(samples) < cfg.fft_size:
        samples = np.pad(samples, (0, cfg.fft_size - len(samples)))

    freqs, times, spectrum = signal.stft(
        samples, fs=sample_rate, window="hann",
        nperseg=cfg.fft_size, noverlap=cfg.fft_size - cfg.hop_size,
    )

    # Keep only the frequency band where horns live.
    band = (freqs >= cfg.band_low_hz) & (freqs <= cfg.band_high_hz)
    magnitude_db = 20.0 * np.log10(np.abs(spectrum[band, :]) + 1e-10)

    # Silence (or a clip that is all zeros) has no tones.
    if magnitude_db.size == 0 or magnitude_db.max() < -80.0:
        return times, np.zeros(len(times))

    # "Background" = median of nearby frequencies in the same frame. A tone is a peak above it.
    background = ndimage.median_filter(magnitude_db, size=(cfg.background_bins, 1), mode="nearest")
    stands_out = (magnitude_db - background) >= cfg.peak_db
    loud_enough = magnitude_db >= (magnitude_db.max() - cfg.dynamic_range_db)
    peaks = stands_out & loud_enough

    # A horn may wobble by a bin or so, so widen each peak by one bin up and down ...
    peaks = ndimage.binary_dilation(peaks, structure=np.ones((3, 1), dtype=bool))
    # ... then keep only peaks that persist for min_tone_s. "Opening" along the time axis removes
    # anything shorter than the structuring element (here: min_frames wide, 1 bin tall).
    frames_per_second = sample_rate / cfg.hop_size
    min_frames = max(1, int(round(cfg.min_tone_s * frames_per_second)))
    peaks = ndimage.binary_opening(peaks, structure=np.ones((1, min_frames), dtype=bool))

    # Count separate tone lines in each frame: every False->True step going up the frequency axis.
    rising = peaks[1:, :] & ~peaks[:-1, :]
    track_count = rising.sum(axis=0) + peaks[0, :].astype(int)

    scores = np.clip(track_count / float(cfg.target_tracks), 0.0, 1.0)
    return times, scores
