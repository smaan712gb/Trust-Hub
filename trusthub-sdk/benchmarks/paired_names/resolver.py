"""Two local encoders and a calibrated, name-free word classifier."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

from .decoder import decode, features
from .models import Pair

# See calibrate.py. The model stores feature coefficients, never names.
WEIGHTS = (
    -0.3205293,
    -0.0667697,
    -0.4699721,
    1.4589983,
    -0.0020431,
    0.0191129,
    0.1470176,
    2.9971817,
    0.8365218,
    -1.1054753,
    0.7102576,
    0.4990141,
    1.3905545,
    0.121697,
    -0.4873738,
    2.0505974,
    -0.0176985,
    -0.5870516,
    -0.5851933,
    -0.6278791,
    1.4362047,
    -0.5068437,
    1.3557857,
    -0.290433,
    -0.0479207,
    -1.1043091,
    -0.6501976,
    -0.4916072,
    0.0113004,
    -0.732186,
    -0.0142563,
    0.3168801,
    0.2166403,
    -0.6286793,
    0.6932326,
    0.2757049,
    -0.5890124,
    0.0334041,
    1.142628,
    0.4792601,
    0.6157445,
    0.3756286,
    -0.0869861,
    0.9314117,
    0.7976152,
    0.9278083,
    0.7747942,
    0.5070642,
    -0.135796,
    0.3408884,
    0.0682035,
    -0.3278185,
    1.9482895,
    0.4720438,
    -0.5092878,
    -0.9142597,
    -0.1083037,
    1.0697075,
    0.7342606,
)

_CUT = math.log(0.13 / 0.87)


class PairedNameResolver:
    """Optional English prose resolver. This changes no Trust Vault defaults."""

    name = "paired_names"

    def __init__(self, models: Path, *, threads: int = 2):
        self._models = Pair(models, threads)

    def classify_fields(self, paths: Sequence[str]) -> dict[str, str]:
        return {}

    def find(self, text: str) -> list[Finding]:
        if not isinstance(text, str) or len(text) > 16_384:
            raise VaultResolverError("Paired names expects at most 16384 characters")
        if not text.strip():
            return []
        try:
            spans, rows, votes = features(text, *self._models.pieces(text))
            if not spans:
                return []
            result = decode(text, spans, rows @ np.asarray(WEIGHTS), votes, _CUT)
            return [Finding(i, j, kind, self.name) for i, j, kind in result]
        except Exception:
            # Never include the untrusted document (or exception text) in an error.
            raise VaultResolverError("Paired names could not process a document") from None
