# Local English name detection

This optional resolver for [#9](https://github.com/smaan712gb/Trust-Hub/issues/9)
runs on CPU. It requires no customer list or inference service. The SDK defaults
and the existing `sensitive_values.measure` scorer stay unchanged.

## Reproduce

From `trusthub-sdk` in a fresh Python 3.12 environment, install the SDK and the
optional dependencies once. Both fitting and inference can then run offline.

```sh
python -m pip install -e . pytest pytest-asyncio python-crfsuite==0.9.12 wordfreq==3.1.1 spacy==3.8.21
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
python -m pytest -q tests/unit/vault/test_cpu_names.py
python benchmarks/cpu_names.py --split d
python benchmarks/cpu_names.py --split e
```

For an independent test, run `python benchmarks/cpu_names.py --corpus path/to/synthetic.json`
with a labelled corpus in the same format. Training uses A through D only.
Keep real records out of training and evaluation. The runner writes a temporary
CRFsuite model, reads it into memory and removes the temporary directory.

## How it works

A linear-chain conditional random field learns where names begin and continue
from spans aligned to the invented training records. Each token gets features
from the surrounding words, character case, English word frequency, field cues
and spaCy's part-of-speech and entity predictions. Runtime input to the resolver
is the document text alone. The medium English model also supplies static
word vectors. Each alphabetic token uses a title-case lookup with a lowercase
fallback. This lets words in different cases share evidence while retaining
their original capitalization as a separate feature.

For each group of four training documents, the trainer also tries a lowercase
copy of the first and an uppercase copy of the second. It skips unchanged
copies and any conversion that shifts token offsets. No evaluation record is
augmented. Refit the CRF with the medium pipeline before using this revision.

The resolver sums the probability of all name labels by subtracting the outside
probability from one. A low threshold (0.02) favors recall when several labels
are plausible. It then chooses the more probable type and joins continuation
tokens into spans in the original text. Newlines break spans. The tokenizer
combines these findings with the same strict patterns as the model baseline.

## Measurements

Python 3.12.14 on Windows, Intel Core i5-11300H, CPU only. The mean includes
tokenization and scoring. It excludes fitting, pipeline initialization and the
separate full-coverage pass. The scorer also checks exact restoration.

| Evaluation | Training | PERSON | ORG | Combined | Fully covered | Extra values | Mean ms/doc |
|---|---|---|---|---|---|---|---|
| [D, development](results/cpu_names_set_d.json) | A–C | 103/103 | 47/48 | 150/151 | 146/151 | 208 | 20.611 |
| [E, public comparison](results/cpu_names_set_e.json) | A–D | 138/140 | 57/59 | 195/199 | 190/199 | 209 | 16.901 |

The project scorer counts a value if the original string disappears. Partial
masking can therefore count as a hit. The fully covered column requires every non-space
character in every literal occurrence to be covered. It measures coverage by
the combined tokenizer, regardless of the predicted type.

The previous version (049f35d) scored 192/199 on E, with 188 fully covered
and 208 extra values. E had already been scored for that version. Development
and threshold selection for this revision used A–D. The revised E score is
98.0% combined, 95.5% fully covered and 96.6% for ORG under the project scorer.
The published Qwen comparison has 195/199 names and 226 extra values on E.
This run did not remeasure Qwen or use the private test.

## Limits

The detector misses names and masks ordinary words. On E, the combined pipeline
changed 11 of 12 documents with no labelled values. Use human review where a
miss matters. Short English records are the only evaluated setting. Long texts,
different layouts, other languages and other domains may behave differently.
One resolver serializes access to its spaCy pipeline. Only load trusted locally
trained weights. Training data and model size influence initialization costs.

## Dependencies and credits

No model weights, vocabulary or third-party source are included here.
The optional packages are [python-crfsuite](https://github.com/scrapinghub/python-crfsuite)
(MIT), [spaCy](https://github.com/explosion/spaCy) and
[en_core_web_md](https://github.com/explosion/spacy-models/releases/tag/en_core_web_md-3.8.0)
(MIT), and [wordfreq](https://github.com/rspeer/wordfreq#license) by Robyn Speer
([citation](https://doi.org/10.5281/zenodo.7199437), Apache 2.0 code, CC BY-SA 4.0
data with upstream credits including OpenSubtitles). Keep the original notices
and consult the package's data terms when redistributing.
