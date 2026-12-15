"""Open-source detectors that security teams already use, as resolvers the benchmark can score.

These are comparison points for ``sensitive_values.py``, not part of the SDK. Install them only to
reproduce the scoreboard:

    pip install -e "./trusthub-sdk[baselines]"
    python -m spacy download en_core_web_sm
    python -m spacy download en_core_web_lg

    presidio          Microsoft Presidio's analyzer with its defaults: spaCy en_core_web_lg plus
                      its own recognizers, every entity it supports, no score threshold. Presidio
                      ignores spaCy's company names by default, so it finds no ORG.
    presidio-org      the same, with company names turned back on (Presidio's own setting)
    spacy:MODEL       plain spaCy named entities, such as spacy:en_core_web_sm. Only PERSON and
                      ORG are taken: spaCy has no labels for IDs, numbers or contact details.

Everything runs on the CPU of the machine it is started on and sends nothing out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress

from trusthub.vault.resolvers import Finding

# Presidio's entity names, as the nearest Trust Vault kind. The kind only labels the token:
# the benchmark counts a value as hidden or not, whatever kind it was given.
PRESIDIO_KINDS = {
    "PERSON": "PERSON",
    "ORGANIZATION": "ORG",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "LOCATION": "ADDRESS",
    "DATE_TIME": "DOB",
    "US_SSN": "SSN",
    "US_ITIN": "TAXID",
    "US_PASSPORT": "GOVID",
    "US_DRIVER_LICENSE": "GOVID",
    "CREDIT_CARD": "CARD",
    "IBAN_CODE": "IBAN",
    "US_BANK_NUMBER": "ACCOUNT",
    "IP_ADDRESS": "IP",
    "CRYPTO": "SECRET",
    "UK_NHS": "HEALTHID",
    "MEDICAL_LICENSE": "OTHERID",
}
SPACY_KINDS = {"PERSON": "PERSON", "ORG": "ORG"}


class PresidioResolver:
    """Microsoft Presidio's ``AnalyzerEngine``, as it comes."""

    def __init__(self, organizations: bool = False) -> None:
        from presidio_analyzer import AnalyzerEngine

        self.name = "presidio-org" if organizations else "presidio"
        if organizations:
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            # Presidio's default configuration, less ORGANIZATION in labels_to_ignore
            provider = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
                "ner_model_configuration": {
                    "model_to_presidio_entity_mapping": {
                        "PER": "PERSON", "PERSON": "PERSON", "NORP": "NRP", "FAC": "LOCATION",
                        "LOC": "LOCATION", "GPE": "LOCATION", "LOCATION": "LOCATION",
                        "ORG": "ORGANIZATION", "ORGANIZATION": "ORGANIZATION",
                        "DATE": "DATE_TIME", "TIME": "DATE_TIME",
                    },
                    "low_confidence_score_multiplier": 0.4,
                    "low_score_entity_names": [],
                    "labels_to_ignore": ["CARDINAL", "EVENT", "LANGUAGE", "LAW", "MONEY", "ORDINAL",
                                         "PERCENT", "PRODUCT", "QUANTITY", "WORK_OF_ART"],
                },
            })
            self._engine = AnalyzerEngine(nlp_engine=provider.create_engine())
        else:
            self._engine = AnalyzerEngine()
        # So that first-call set-up is not timed
        self._engine.analyze("Warm up, Ada Lovelace.", language="en")

    def find(self, text: str) -> Iterable[Finding]:
        for result in self._engine.analyze(text, language="en"):
            kind = PRESIDIO_KINDS.get(result.entity_type, "OTHERID")
            yield Finding(result.start, result.end, kind, self.name)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}


class SpacyResolver:
    """Plain spaCy named-entity recognition, people and organizations only."""

    def __init__(self, model: str) -> None:
        import spacy

        self.name = f"spacy-{model}"
        self._nlp = spacy.load(model)
        self._nlp("Warm up, Ada Lovelace.")

    def find(self, text: str) -> Iterable[Finding]:
        for entity in self._nlp(text).ents:
            if entity.label_ in SPACY_KINDS:
                kind = SPACY_KINDS[entity.label_]
                yield Finding(entity.start_char, entity.end_char, kind, self.name)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}


def baseline(name: str):
    """The resolver for a ``--baseline`` name."""
    if name == "presidio":
        return PresidioResolver()
    if name == "presidio-org":
        return PresidioResolver(organizations=True)
    if name.startswith("spacy:"):
        return SpacyResolver(name.split(":", 1)[1])
    raise SystemExit(f"Unknown baseline {name!r}: use presidio, presidio-org or spacy:MODEL")


def versions() -> dict:
    """Package and model versions, for the record."""
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("presidio-analyzer", "spacy", "en-core-web-sm", "en-core-web-lg"):
        with suppress(PackageNotFoundError):
            found[package] = version(package)
    return found
