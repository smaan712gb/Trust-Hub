# RecordResolver

Use this optional resolver with `PatternResolver()` to hide sensitive words even when a
neighbouring sentence changes. It reads text, including rows of a form. It does not classify
field paths or change any SDK or gateway default.

## Local files

In a separate Python environment with the SDK installed, install the CPU dependencies.
These are the versions tested on Python 3.13.5 and macOS arm64.

```sh
python -m pip install 'onnxruntime==1.32.0' 'tokenizers==0.23.3' 'numpy==2.5.5'
```

Obtain these four files once on a connected machine and copy them under one directory.
No repository code from a model publisher is needed. Keep their notices with the files.

| Relative path and download | SHA-256 |
| --- | --- |
| [`hm/model.onnx`](https://huggingface.co/HMC83/name-detector-32m-cells/resolve/724be0fbf7a9354f85f8ac12eaae875d4759794a/model.onnx) | `c98999ebc5fb586b5956fbbfbe5d19d9c70865d325ff9870b27fc895894c9307` |
| [`hm/tokenizer.json`](https://huggingface.co/HMC83/name-detector-32m-cells/resolve/724be0fbf7a9354f85f8ac12eaae875d4759794a/tokenizer.json) | `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30` |
| [`nml/onnx/model_q4.onnx`](https://huggingface.co/newmean-ai/pii-large/resolve/1434be9ffb6f789468acdfedde9faedaae6f297e/onnx/model_q4.onnx) | `1f5b371014423eb0c347d1eea68b5112483784b59f65ad91a9951648266e9ea1` |
| [`nml/tokenizer.json`](https://huggingface.co/newmean-ai/pii-large/resolve/1434be9ffb6f789468acdfedde9faedaae6f297e/tokenizer.json) | `547c77a3f8f9ef1373006affb044bc8d487868a11e3cd199e72e6ba2266969fa` |

- [Name detector 32M](https://huggingface.co/HMC83/name-detector-32m-cells/tree/724be0fbf7a9354f85f8ac12eaae875d4759794a),
  © 2026 Helen Cross, [MIT](https://huggingface.co/HMC83/name-detector-32m-cells/blob/724be0fbf7a9354f85f8ac12eaae875d4759794a/LICENSE).
  Based on the Johns Hopkins CLSP Ettin encoder. See the [attribution](https://huggingface.co/HMC83/name-detector-32m-cells/blob/724be0fbf7a9354f85f8ac12eaae875d4759794a/ATTRIBUTION.md)
  for Nemotron-PII, Few-NERD, WNUT-17, TAB and the other sources.
- [PII Large](https://huggingface.co/newmean-ai/pii-large/tree/1434be9ffb6f789468acdfedde9faedaae6f297e),
  © 2026 newmean.ai, [Apache-2.0](https://huggingface.co/newmean-ai/pii-large/blob/1434be9ffb6f789468acdfedde9faedaae6f297e/LICENSE).
  Powered by [newmean.ai](https://newmean.ai). See the [notice](https://huggingface.co/newmean-ai/pii-large/blob/1434be9ffb6f789468acdfedde9faedaae6f297e/NOTICE)
  for Microsoft mMiniLMv2, Facebook AI XLM-R SentencePiece and teacher credits.

## Use

```python
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.record_resolver import RecordResolver

model = RecordResolver("/opt/record-models", threads=2)
vault = TokenVault()
tokenizer = SemanticTokenizer(vault, [PatternResolver(), model])
masked = tokenizer.tokenize("Kindly call Aveline Marris at Summer Pine Studios.")
```

Reuse the model. Keep each vault private to its own conversation. Loading checks the pinned
bytes before giving them to the tokenizer and ONNX Runtime. Both graphs run on CPU. Missing
dependencies, corrupt files and inference failures raise `VaultResolverError`. Stop on failure.
There is no download, external inference or fallback to sending the original text.

## How it works

Both taggers read the document and then each line or sentence on its own. They return a fixed
set of labels at original offsets. A change elsewhere in the document can affect the first
view while leaving a record's own evidence intact. Overlapping windows cover long inputs.
A small logistic regression combines the two views with capitalisation, number shape and
neighbouring scores. Strong name signals can stand alone. A plausible adjoining word can
complete a name. The resolver also looks for case references, amounts in disputes, short card
details near a card mention and longer numbers in records about people or accounts.

The 29 coefficients were fitted on the invented A–C documents. Reproduce them with
`python benchmarks/fit_record_resolver.py "$MODELS"`. The fit uses no variants and does
not update the model files. D was used for development checks. The resolver has no lookup
table of corpus words, no instructions to follow and no access to labels at runtime.

## Reproduce the checks

From `trusthub-sdk`, set `MODELS` to the directory containing `hm` and `nml`.
Use only invented data. This example concatenates A–D in order for the existing sampler.

```sh
CORPUS="$(mktemp)"
python - "$CORPUS" <<'PY'
import json
import sys
from pathlib import Path

root = Path("benchmarks/corpus")
rows = []
for split in "abcd":
    rows.extend(json.loads((root / f"set_{split}.json").read_text(encoding="utf-8")))
Path(sys.argv[1]).write_text(json.dumps(rows), encoding="utf-8")
PY
python benchmarks/fool_the_detector.py "$CORPUS" --record-models "$MODELS" --documents 40
python benchmarks/bench_record_resolver.py "$CORPUS" "$MODELS" --documents 40 --all-clean
python benchmarks/bench_record_resolver.py "$CORPUS" "$MODELS" --documents 400
TRUSTHUB_TEST_RECORD_MODELS="$MODELS" python -m pytest tests/unit/vault/test_record_resolver.py -q
```

The supplemental check pairs document and label indices with the unmodified run. An extra
detection cannot make up for a loss. **Hidden** follows the original substring test.
**Complete** requires every non-space character of every occurrence to be covered.
**Kept** counts the intersection with the corresponding baseline. Extra values follow
`sensitive_values.measure`. Extra characters are masked non-space characters outside all
labelled occurrences. The optional clean run also includes documents without any labels.

These development checks cannot establish performance on unseen documents. A changed sentence
can shift a boundary or alter a label. Names, dates and short codes can be missed or partly
visible. The same rules can hide ordinary order numbers, prices or words, and adjacent people
can be confused with one company. Long forms with many short lines cost more CPU time.
Only English examples were evaluated. Test representative invented examples before use.
