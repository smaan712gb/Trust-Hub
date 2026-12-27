# Finding names on CPU without a directory

This optional English resolver combines one small frozen encoder with a linear-chain
conditional random field (CRF). It leaves the default resolver stack untouched.
It targets prose, short messages, forms and business records.

## Reproduce

From `trusthub-sdk` in a clean Python 3.12 environment, install the SDK and optional
dependencies. The model files live in a fresh directory outside the checkout.
The URLs below are the only model downloads. The resolver checks all three SHA-256
digests before use. Neither fitting nor inference needs a network connection.

```sh
python -m pip install -e '.[dev]' numpy onnxruntime==1.31.1 tokenizers==0.23.3 python-crfsuite==0.9.11
export SEQUENCE_NAMES_DIR="$(mktemp -d)"
base=https://huggingface.co/tinylens/pii-detection-small/resolve/7628024ea46af27f06306d947b8dedde3774b5a7
for file in config.json tokenizer.json onnx/model_quantized.onnx
do
  curl -fLsS "$base/$file" -o "$SEQUENCE_NAMES_DIR/$(basename "$file")" || exit 1
done
python benchmarks/sequence_names_cpu.py "$SEQUENCE_NAMES_DIR" "$SEQUENCE_NAMES_DIR/calibration.json" --fit
python benchmarks/sequence_names_cpu.py "$SEQUENCE_NAMES_DIR" "$SEQUENCE_NAMES_DIR/calibration.json" \
  --corpus benchmarks/corpus/set_d.json benchmarks/corpus/set_e.json
python -m pytest -q tests/unit/vault
```

For independent evaluation, pass a fresh synthetic JSON file after `--corpus`.
`--fit` exclusively reads practice sets A, B and C. It creates a new calibration file
and refuses to overwrite an existing one. Keep that file and the encoder fixed for
all subsequent runs. Use a trusted local directory. CRFsuite is only needed to fit.

## Use in an application

```python
from pathlib import Path
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.sequence_names import SequenceNameResolver

def make_tokenizer(assets: Path, vault: TokenVault) -> SemanticTokenizer:
    names = SequenceNameResolver(assets, assets / "calibration.json")
    strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    return SemanticTokenizer(vault, [strict, names])
```

Each model window contributes first-name, last-name and company evidence at the
original character offsets. At overlapping window boundaries, the view with more
surrounding context wins. Calibration uses quantized confidence, word shapes,
separators, role categories and neighboring evidence. The JSON contains numeric
weights keyed by categories. It has no customer directory or raw examples.
A constrained Viterbi pass keeps continuations with their own type and stops them
at new records. Two recall bonuses were chosen using only A-C.

## Local checks

Windows, Python 3.12.10, CPU only, two inference threads. Each run warms the model
once. The wall mean includes the official `sensitive_values.measure` scoring work.
Model setup, fitting, JSON loading and the supplementary coverage pass are outside it.

| Held out | People | Companies | Official names | All letters hidden | Extra values | Mean ms/doc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D, 80 documents | 101/103 | 47/48 | 148/151 | 145/151 | 192 | 17.548 |
| E, 100 documents | 138/140 | 55/59 | 193/199 | 188/199 | 182 | 18.505 |

The official rule counts a label if the complete string disappears. The supplementary
pass independently checks every alphanumeric character of every occurrence via the
vault's offset map. On E, five additional labels fail this stricter check.
The pipeline altered 9 of 10 clean documents on D and 11 of 12 on E. Extras include
the strict pattern resolver. No local Qwen comparison or private evaluation is claimed.

This is probabilistic. It can miss unconventional spellings, lowercase fragments and
unfamiliar organizations. Headings and locations can be over-redacted. It does not
classify fields or establish that publishing a document is safe. Run the supplemental
audit on the same input text that reaches the tokenizer, since normalization can change
offsets. CPU and runtime versions can change latency and predictions.

## Attribution

* [TinyLens PII detection small](https://huggingface.co/tinylens/pii-detection-small/tree/7628024ea46af27f06306d947b8dedde3774b5a7)
  by TinyLens, Apache-2.0. The external INT8 graph is used unmodified.
* The [model card](https://huggingface.co/tinylens/pii-detection-small) identifies
  [Google ELECTRA small](https://huggingface.co/google/electra-small-discriminator)
  (Apache-2.0) and NVIDIA's synthetic [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) as the backbone and training source.
* [python-crfsuite](https://github.com/scrapinghub/python-crfsuite) (MIT) fits the local
  sequence model on this project's invented examples. No external weights or data are committed.
