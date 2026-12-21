# Tagging names locally

For an optional CPU detector, run a token classifier alongside the vault's existing
patterns. The classifier scores positions in its input. It never writes a list of
answers or uses a chat prompt. Document text is always data.

## Install once

From `trusthub-sdk/` in a virtual environment, install the extra and fetch the five
files below. This setup step needs a connection. You can also copy the directory
from another machine. Keep it outside the repository, in a location only trusted
operators can modify.

```sh
python -m pip install '.[entity-tagger]' huggingface_hub
export TRUSTHUB_TAGGER_DIR="$HOME/.local/share/trusthub/pii-redactor-base"
python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Horizon-Labs/pii-redactor-base",
    revision="7f191a76e1365a9a54df1b617339835ff7e382d2",
    allow_patterns=[
        "config.json", "tokenizer.json", "onnx/model_quantized.onnx", "LICENSE", "NOTICE"
    ],
    local_dir=os.environ["TRUSTHUB_TAGGER_DIR"],
)
PY
```

[Horizon Labs' model](https://huggingface.co/Horizon-Labs/pii-redactor-base/tree/7f191a76e1365a9a54df1b617339835ff7e382d2)
is under Apache 2.0. Its [notice](https://huggingface.co/Horizon-Labs/pii-redactor-base/blob/7f191a76e1365a9a54df1b617339835ff7e382d2/NOTICE)
includes the MIT license for the underlying mmBERT model. Keep the notices when copying
it. This repository contains no weights. Allow about 650 MiB on disk for the files.

## Use offline

```python
import os

from trusthub.vault import LocalTaggerResolver, PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.tokens import TOKEN

tagger = LocalTaggerResolver(os.environ["TRUSTHUB_TAGGER_DIR"])
vault = TokenVault()
original = "Please ask Alina Quill to join the meeting."
masked = SemanticTokenizer(vault, [PatternResolver(), tagger]).tokenize_text(original)
assert "Alina" not in masked and "Quill" not in masked
assert TOKEN.sub(lambda m: vault.value_of(m.group()), masked) == original
```

Reuse the resolver. Keep the token map private and scoped to the session. For an
existing vault, append the resolver to the resolvers you already use. Keep any
stricter patterns, field rules and known names in place.

Construction verifies the SHA-256 digests of the graph, tokenizer and label map
before loading the CPU session. The runtime uses local files only. It never fetches a
missing model. Stop the request on `VaultResolverError`, including a load or inference
failure. Sending the original text as a fallback would defeat the vault.

## How it works and where it can miss

- Blank lines separate contexts. Long paragraphs use overlapping 4,096-character
  blocks, with 256 characters of overlap. Inside each block the tokenizer returns
  overlapping windows of up to 256 tokens with a stride of 64 overlapping tokens.
  All windows contribute findings using offsets into the original block.
- The decision rule favors finding names. It multiplies the relative weight of
  person tags by 10 and organization tags by 100 before choosing the highest
  score. These are development choices on synthetic A–D data. Weights of the
  network itself are unchanged. Extra ordinary words can be hidden.
- A tagged name can extend to nearby capitalized words on its line. A tagged
  address can include an adjacent unit, region and postal code. Tax records
  can include a space between a VAT country prefix and the number.
- Dates, amounts and short numbers use context. Without a birth label, the
  extra date rule looks for a separate numeric field in a record containing
  a person and an identifier. A birth date embedded in prose can still be missed.
- In pasted tables, the resolver recognizes the SDK's field names and staff
  numbers. It keeps column positions through Markdown and SQL table rules.
  Inconsistent quoting or a change of row width can end a table early.
  For files, prefer the existing CSV or structured input support.
- Added words in the same paragraph can still affect a prediction. A broken-up
  name, unfamiliar script, incomplete address or unlabelled identifier can be
  missed or partly exposed. The benchmark counts a value as hidden when the
  entire literal disappears, even if a fragment remains. Review actual output
  on invented examples representative of the deployment before relying on it.

## Reproduce the paired development check

Run from `trusthub-sdk/`. The benchmark filters to labelled documents and uses its
usual stride to select 40 of them. Use the same input file for both detectors.

```sh
python - <<'PY'
import json
from pathlib import Path

rows = []
for key in "abcd":
    path = Path(f"benchmarks/corpus/set_{key}.json")
    rows.extend(json.loads(path.read_text(encoding="utf-8")))
Path("development.json").write_text(json.dumps(rows), encoding="utf-8")
PY
python benchmarks/fool_the_detector.py development.json --documents 40 \
    --tagger-dir "$TRUSTHUB_TAGGER_DIR" --out tagger-results.json
# Optional comparison with an existing local Ollama instance and model
python benchmarks/fool_the_detector.py development.json --documents 40 \
    --local-model qwen2.5:7b --out qwen-results.json
```

`hidden` retains the original metric. For each variation, `retained` counts only
the document and label pairs already hidden under `none`. Divide it by
`hidden.none` when that count is positive. `hidden_needlessly` counts extra values
by the same substring rule as `sensitive_values.py`, including the inserted text.

With the development dependencies installed, run
`python -m pytest tests/unit/vault/test_entity_tagger.py`. The real model test
requires `TRUSTHUB_TAGGER_DIR`. The ordinary test suite needs no model download.
