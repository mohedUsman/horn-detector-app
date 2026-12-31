"""Horn detection with a pretrained audio classifier (AST trained on Google AudioSet).

AudioSet has 527 sound classes, including "Vehicle horn, car horn, honking". We slide a short
window over the audio, ask the model for the probability of every class, and keep the highest
probability among the configured horn-related classes.

The model files are downloaded on first use into the project's models/ folder.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .config import ModelConfig

log = logging.getLogger(__name__)


class ModelUnavailableError(Exception):
    """The pretrained model could not be loaded (not installed, no internet on first run, ...)."""


class HornClassifier:
    """Wraps the pretrained model. Create it once, then call horn_scores() on audio.

    Java comparison: __init__ is the constructor, and `self` is `this` (it must be written
    explicitly as the first parameter of every instance method).
    """

    def __init__(self, cfg: ModelConfig, models_dir: Path):
        self.cfg = cfg
        cache_dir = models_dir / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Keep every download inside the project. These variables must be set BEFORE the
        # libraries are imported, which is why the imports are inside this method.
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"   # Windows without symlink rights
        os.environ["TORCH_HOME"] = str(models_dir / "torch")

        try:
            import torch
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
        except ImportError as error:
            raise ModelUnavailableError(
                "torch/transformers are not installed. Run: pip install -r requirements.txt"
            ) from error

        self._torch = torch
        if cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device
        log.info("Audio model: %s on %s (cache: %s)", cfg.name, self.device, cache_dir)

        # Try the local cache first: it takes about a second. Going online (even just to check for
        # updates) took ~3 minutes on the developer's network. Only if the model is not cached yet
        # do we download it (about 330 MB, once).
        def load(local_only: bool):
            options = {"cache_dir": str(cache_dir), "local_files_only": local_only}
            return (ASTFeatureExtractor.from_pretrained(cfg.name, **options),
                    ASTForAudioClassification.from_pretrained(cfg.name, **options))

        try:
            try:
                self.extractor, self.model = load(local_only=True)
                log.info("Loaded audio model from local cache")
            except OSError:   # not cached yet
                log.info("Audio model not cached yet: downloading (about 330 MB, first run only)...")
                self.extractor, self.model = load(local_only=False)
        except Exception as error:  # noqa: BLE001 - network, disk and format errors all land here
            raise ModelUnavailableError(f"Could not load model '{cfg.name}': {error}") from error
        self.model.to(self.device)
        self.model.eval()   # inference mode (switches off training-only behaviour)

        # Find which output index belongs to each horn label.
        label_to_id = {label: idx for idx, label in self.model.config.id2label.items()}
        self.horn_ids: List[int] = []
        for label in cfg.horn_labels:
            if label in label_to_id:
                self.horn_ids.append(int(label_to_id[label]))
            else:
                log.warning("Horn label not found in model, ignoring: %r", label)
        if not self.horn_ids:
            raise ModelUnavailableError("None of model.horn_labels exist in the model's label list.")

    def horn_scores(self, samples: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (window_centre_times, horn_probability) for sliding windows over the audio."""
        torch = self._torch
        window = int(self.cfg.window_s * sample_rate)
        hop = int(self.cfg.hop_s * sample_rate)

        # Pad half a window of silence on both sides, so that window centres run from the very
        # first to the very last second of the real audio (no smearing of edge values).
        pad = window // 2
        samples = np.pad(samples, (pad, pad))

        # Window start positions (in padded samples); the last window ends at the padded end.
        last_start = len(samples) - window
        starts = list(range(0, last_start + 1, hop))
        if starts[-1] != last_start:
            starts.append(last_start)

        # A window starting at padded position s is centred at s - pad + window/2 = s (original time).
        centres = np.array([s / sample_rate for s in starts])
        scores = np.zeros(len(starts))

        for batch_begin in range(0, len(starts), self.cfg.batch_size):
            batch_starts = starts[batch_begin: batch_begin + self.cfg.batch_size]
            chunks = [samples[s: s + window] for s in batch_starts]
            inputs = self.extractor(chunks, sampling_rate=sample_rate, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.no_grad():                      # no gradients needed when only predicting
                logits = self.model(**inputs).logits   # shape: (batch, 527)
            # AudioSet is multi-label (several sounds at once), so use sigmoid, not softmax.
            probabilities = torch.sigmoid(logits)[:, self.horn_ids]
            scores[batch_begin: batch_begin + len(chunks)] = probabilities.max(dim=1).values.cpu().numpy()
            log.info("  model progress: %d/%d windows", min(batch_begin + len(chunks), len(starts)), len(starts))
        return centres, scores
