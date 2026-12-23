"""Optional local name detection for plain text, without a customer or vendor list.

Import this module explicitly after installing the optional dependencies. See
benchmarks/offline_names.md for setup and known limitations.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trusthub.exceptions import VaultResolverError
from trusthub.vault._name_features import WORD, features
from trusthub.vault._name_models import MODELS, Encoder
from trusthub.vault._name_spans import spans
from trusthub.vault.resolvers import Finding

# Logistic regression fitted on invented sets A, B and C only. Reproduce with
# benchmarks/offline_names_eval.py --fit. Order follows _name_features.features.
_WEIGHTS = np.array(
    [
        2.506898,
        -0.22899,
        -0.139586,
        1.285093,
        0.933789,
        0.278266,
        0.147182,
        -0.466877,
        0.511326,
        -0.087279,
        -0.13618,
        0.811969,
        -0.117654,
        -0.635279,
        -0.222576,
        0.168057,
        1.315431,
        0.486814,
        0.739021,
        -0.305118,
        -0.07286,
        0.898897,
        -0.189508,
        0.160422,
        -1.006347,
        -0.357143,
        -0.694585,
        -0.881967,
        -0.45006,
        -0.749174,
        0.755949,
        0.790789,
        0.765501,
        1.036551,
        0.606982,
        0.398405,
    ]
)
# Prefer coverage over precision at the operating point selected on practice documents.
_THRESHOLD = -1.5


class OfflineNameResolver:
    """Opt-in CPU resolver. Load once and reuse. No network or document cache."""

    name = "offline-names"

    def __init__(self, root: str | Path) -> None:
        try:
            self._models = tuple(Encoder(Path(root), spec) for spec in MODELS)
        except Exception:
            raise VaultResolverError("Check the files for the local name models") from None

    def classify_fields(self, paths: Sequence[str]) -> dict[str, str]:
        return {}

    def _features(self, text: str, words: list[re.Match[str]]) -> tuple[np.ndarray, np.ndarray]:
        evidence = np.stack([model.scores(text) for model in self._models], axis=1)
        return features(text, words, evidence, self._models[0].tokenizer.token_to_id)

    def find(self, text: str) -> list[Finding]:
        try:
            words = list(WORD.finditer(text))
            if not words:
                return []
            design, company = self._features(text, words)
            margins = design @ _WEIGHTS - _THRESHOLD
            if not np.isfinite(margins).all():
                raise ValueError
            return list(spans(text, words, company, margins))
        except Exception:
            # Inference errors may include the text. Stop without exposing the cause.
            raise VaultResolverError("Local name detection failed") from None
