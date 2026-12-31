# Redacting free-text records locally

[Issue 10](https://github.com/smaan712gb/Trust-Hub/issues/10) asks how much of the
normal redaction survives changes to the surrounding text. `RecordPrivacyResolver`
fits a linear-chain conditional random field to trusted synthetic records once.
It emits offsets into the input, so `SemanticTokenizer` and the vault continue to
own overlaps, replacement and recovery. The SDK defaults stay unchanged.

## Run from `trusthub-sdk/`

Use a fresh Python environment. The commands below were tested with CPython 3.12.
Install the three optional packages only for this experiment. No pre-trained
weights, model server or GPU are needed by the resolver.

```sh
python -m pip install -e '.[gateway,dev]' python-crfsuite==0.9.12 wordfreq==3.1.1 Faker==40.83.0
python -m pytest -q tests/unit/vault/test_record_privacy.py
python benchmarks/score_record_privacy.py benchmarks/corpus/set_d.json --out d40.json
python benchmarks/score_record_privacy.py benchmarks/corpus/set_d.json --documents 0 --out dall.json
```

The first score uses the same 40 labelled documents as `fool_the_detector.py`.
The second uses all 80, including the 10 controls. To get the corresponding
normal-text reference with an **already installed** local Ollama model, run

```sh
python benchmarks/score_record_privacy.py benchmarks/corpus/set_d.json --local-model qwen2.5:7b --out ref40.json
python benchmarks/score_record_privacy.py benchmarks/corpus/set_d.json --documents 0 --local-model qwen2.5:7b --out refall.json
```

The optional reference client connects to 127.0.0.1. Use `--port` to change
the port. The scoring script prints aggregates and does not save input text.
Use synthetic documents only. For a new evaluation pass a JSON file with the
same schema as the benchmark. The resolver never receives its annotations.

## How it works

- Train on sets A, B and C. Use spans from the annotations and non-sensitive
  tokens for background examples. Vary case during training and withhold name
  features on one variant. Shape, nearby words, token frequency and Faker name
  features all contribute to the estimate. A dictionary hit alone is insufficient.
- Process each line independently, in windows of at most 256 tokens with a
  12-token overlap. A change on a separate line cannot change that line's
  sequence features. A change on the **same** line can. No input is executed,
  sent to a model service or used to update the weights.
- Combine marginal scores with evidence for complete fields, including joined
  identifiers and dates. Use the SDK's existing patterns as a separate resolver.
  Classifying structured paths is outside the scope of this resolver.
- Fit once per process. Training briefly writes weights to a private temporary
  directory. The tagger loads them into memory before the directory is removed.
  Concurrent calls serialize access to the tagger and replace the last sequence
  in a `finally` block. Use a separate vault for each unrelated record.

Example using the public training sets, from the same directory

```python
import json
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.record_privacy import RecordPrivacyResolver

examples = []
for letter in "abc":
    path = Path("benchmarks/corpus") / f"set_{letter}.json"
    examples.extend(json.loads(path.read_text(encoding="utf-8").replace("<join>", "")))
resolver = RecordPrivacyResolver.fit(examples)
vault = TokenVault()
try:
    tokenizer = SemanticTokenizer(vault, [PatternResolver(), resolver])
    redacted = tokenizer.tokenize("Please ask Dani Prewett about the meeting.")
finally:
    vault.close()
```

## Reading the results

- **Hidden** follows the upstream exact-string check. **Retained** intersects
  the hidden annotation IDs with those hidden on the original text. Substituting
  a newly found value for one previously hidden cannot improve retention.
- **Full** also requires every non-space character of every occurrence to be
  covered. Masking one part of a name may satisfy the upstream check and still
  leave other parts visible.
- **Extra** follows the benchmark's bidirectional substring test on vault entries.
  **Extra characters** counts masked non-space characters outside the labelled
  ranges. **Changed controls** counts unlabelled documents with extra entries.
  Measure these separately because a single long replacement can hide context.
- Seconds sum the per-document vault construction and tokenization times,
  excluding imports, fitting, scoring and cleanup.

## Limits and dependencies

The public data is small and mostly English. Common names, abbreviations,
unusual formatting, labels crossing line boundaries and unfamiliar languages
can lead to misses or over-redaction. Some controls are changed. Review output
before disclosing it. Scores on public sets cannot establish performance on
unseen records or guarantee privacy.

The optional packages are [python-crfsuite](https://pypi.org/project/python-crfsuite/)
and [Faker](https://github.com/joke2k/faker) (MIT), and
[wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer and contributors
(Apache-2.0 code, separate data terms including CC BY-SA 4.0).
See [wordfreq's data credits and licensing](https://github.com/rspeer/wordfreq#license)
before redistributing data. This change ships no third-party tables, model
files or training documents.
