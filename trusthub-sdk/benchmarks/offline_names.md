# Find English names on a CPU without a customer or vendor list

This opt-in plain-text resolver for [#9](https://github.com/smaan712gb/Trust-Hub/issues/9)
runs three small ONNX encoders locally. The SDK's default resolvers and dependencies stay
unchanged. It adds evidence about people and organizations to the existing strict patterns.
Keep structured field handling and any trusted business rules you already use.

## Reproduce the run

Start in `trusthub-sdk` in a fresh Python 3.13 virtual environment. The install and the
explicit `--fetch` step need a network connection. They can be done on a separate machine.
Copy the resulting directory with its relative paths intact for offline use.

```sh
python -m pip install -e ".[dev]"
python -m pip install numpy==2.4.6 onnxruntime==1.26.0 tokenizers==0.23.1
python benchmarks/offline_names_eval.py --models ../../local-models --fetch
```

The last command obtains only the three ONNX files and their tokenizers (181,395,036 bytes).
Use a local directory outside the checkout for the files if you intend to commit changes.
The revision, path, SHA-256 and label indices are pinned in
[`_name_models.py`](../src/trusthub/vault/_name_models.py). Existing files are checked and
never overwritten. The loader verifies the bytes it passes to each library. No remote model
Python or user-supplied model code is loaded. The model cards list the following licenses.

| Folder | Pinned model card | File | License |
|---|---|---|---|
| compact | [BERT small](https://huggingface.co/onnx-community/bert-small-pii-detection-ONNX/tree/6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c) | `onnx/model_int8.onnx` | Apache-2.0 |
| ettin | [Ettin 32M](https://huggingface.co/rulesentry-io/ettin-32m-nemotron-pii-onnx/tree/a7564cc972723bd22ccb3c7a248aadb456adb267) | `model.onnx` | MIT |
| moz8 | [Mozilla smart PII redactor](https://huggingface.co/Mozilla/smart-pii-redactor-v1-onnx/tree/5febfa13dbaa8771072af90914fee0de8bbcf6b7) | `onnx/model_uint8.onnx` | Apache-2.0 |

The models have separate terms. No model weights or training documents are distributed
with this patch. Review the associated model cards before deployment.

The following commands work offline. Use only invented labelled documents for evaluation.
The calibration command reads A, B and C and prints numbers without writing to the SDK.

```sh
python benchmarks/offline_names_eval.py --models ../../local-models --fit
python benchmarks/offline_names_eval.py --models ../../local-models --corpus benchmarks/corpus/set_e.json --repeats 3
```

For the real-model tests, set `TRUSTHUB_NAME_MODELS` to the model folder. In PowerShell
use `$env:TRUSTHUB_NAME_MODELS = "../../local-models"`. In a POSIX shell use
`export TRUSTHUB_NAME_MODELS=../../local-models`. Then run
`python -m pytest -q tests/unit/vault/test_offline_names.py`. Those tests block Python socket
connections and DNS lookups while the model fixture is active. This is a check of Python
paths only. To test the entire process in isolation, disconnect networking after setup.

## Use in the SDK

```python
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.offline_names import OfflineNameResolver

names = OfflineNameResolver("../../local-models")
patterns = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
result = SemanticTokenizer(vault, [patterns, names]).tokenize_text(
    "Report prepared by Jo-Lee Arveth."
)
```

Reuse the resolver across documents. Give each independent session its own vault.
The resolver returns character offsets and kinds. It holds no document cache and returns no
field classifications. Missing or incorrect files and inference failures raise
`VaultResolverError`. Never send the original text as a fallback on failure.

## How it works

1. Each encoder runs in its own CPU session with two intra-op threads and one inter-op
   thread. The sessions run sequentially. Up to 254 content tokens fit in a window.
   Adjacent windows share 48 tokens. Model offsets stay in the original Python string.
2. For each word, keep both peak and mean evidence for people and companies. A regularized
   logistic model combines these with case, punctuation, layout, nearby evidence and
   whether the general WordPiece vocabulary contains a word. The feature vector contains
   no per-name identity. The decision threshold is a logit of −1.5.
3. Use simple tables, recurring speakers and short introductions as additional cues.
   Extend supported spans over initials and particles, then choose the majority kind
   from the strongest per-word predictions. The SDK handles overlaps and repetitions.
   The official measure tests whether text was hidden, irrespective of the predicted kind.

## Measured results

Windows 11, Intel Core i5-12600KF, CPU provider only, Python 3.13.0 and the versions above.
Each timed run follows one initial warm-up for that configuration. Mean wall time includes
the unmodified [official scorer](sensitive_values.py) and its verification overhead.
Model loading took 752 ms in the E run and is reported separately. No input was refused.

| Set | Documents | People | Organizations | Hidden labels | Unnecessary values | Mean ms per document |
|---|---:|---:|---:|---:|---:|---:|
| A | 120 | 161/161 | 24/24 | 418/419 | 253 | 40.29 |
| B | 120 | 160/160 | 18/18 | 381/390 | 270 | 38.15 |
| C | 80 | 105/105 | 42/42 | 438/439 | 179 | 39.50 |
| D | 80 | 103/103 | 48/48 | 429/429 | 185 | 42.04 |
| E, strict patterns alone | 100 | 16/140 | 16/59 | 330/503 | 155 | 1.13, 1.08, 1.10 |
| E, strict + local names | 100 | 139/140 | 55/59 | 494/503 | 177 | 39.66, 41.40, 38.96 |

The 36 coefficients were fitted on A–C. A–D and additional invented examples were used
during development, including to choose span rules. The E corpus was left out of the
working tree until code, tests and calibration were frozen. E is public and the maintainer's
private evaluation is independent. All three E runs returned identical counts.

The combined E name score is **194/199 (97.5%)**. The [published reference](../../CHALLENGE.md)
for Qwen with strict patterns hides 498/503 labels with 226 unnecessary values.
[Issue #9](https://github.com/smaan712gb/Trust-Hub/issues/9) reports 195/199 names for that
model. These are published figures. I did not rerun Qwen on this machine.

## What the headline score misses

The official scorer can credit a partial replacement. A separate pass restores token offsets
and checks every occurrence. On E, **188/199** names have all letters and digits hidden and
**187/199** have every non-space character hidden (137 people and 50 organizations).
The combination hides 1,353 non-space characters outside labels versus 1,117 with strict
patterns alone. It changes 11 of 12 documents with no labels. It misses five names by the
official measure and hides some unrelated words, including possible public organizations.
Short or ambiguous fragments, casing, uncommon scripts and complicated table layouts can
change results. Longer documents require more windows and may take over 100 ms.
The test does not establish complete redaction, type accuracy or performance on real data.
