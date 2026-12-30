# Local name detection without a contacts file

Use `CalibratedNameResolver` for English business text when you do not have a list of
people and companies. It adds PERSON and ORG spans to the normal patterns. It never
opens a network connection. Nothing changes for callers who do not opt in.

## Prepare once

The following commands start inside `trusthub-sdk` in an activated Python 3.12 or 3.13
environment. The packages and two model files are the only additional inputs. Copy those
files from a connected machine if the inference environment is offline.

```sh
python -m pip install -e ".[gateway,dev]"
python -m pip install numpy==2.6.0 tokenizers==0.23.3 onnxruntime==1.32.0
base=https://huggingface.co/tinylens/pii-detection-small/resolve/7628024ea46af27f06306d947b8dedde3774b5a7
model=$(mktemp -d)
mkdir -p "$model/onnx"
curl -fLsS "$base/tokenizer.json" -o "$model/tokenizer.json"
curl -fLsS "$base/onnx/model_quantized.onnx" -o "$model/onnx/model_quantized.onnx"
```

The [TinyLens small model](https://huggingface.co/tinylens/pii-detection-small/tree/7628024ea46af27f06306d947b8dedde3774b5a7)
is published under Apache-2.0. Its [model card](https://huggingface.co/tinylens/pii-detection-small/blob/7628024ea46af27f06306d947b8dedde3774b5a7/README.md)
credits NVIDIA's synthetic Nemotron-PII dataset (CC BY 4.0). No weights or tokenizer
are included here. The resolver checks both files against pinned SHA-256 digests and
loads the verified bytes. It uses the CPU provider only.

## Run offline

```sh
TRUSTHUB_TEST_TINYLENS="$model" python -m pytest -q tests/unit/vault/test_word_names.py
python benchmarks/calibrated_names.py "$model" --corpus benchmarks/corpus/set_e.json
```

For example, pass the folder as the first argument to a script containing this code.

```python
import sys
from pathlib import Path

from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.word_names import CalibratedNameResolver

names = CalibratedNameResolver(Path(sys.argv[1]))
strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
mask = SemanticTokenizer(vault, [strict, names])
print(mask.tokenize("Send this to Mariella Donati at Alderfold Ceramics LLC."))
```

Reuse the resolver. Create a separate vault for each independent session. The resolver
uses 512-token windows with a 64-token overlap. For each repeated token it takes the
prediction farther from the edge. It combines first-name, last-name and company scores
at character offsets in the original text. The uncased encoder cannot tell an initial
from the same letter in lowercase. A small logistic regression adds back case, adjacent
capitals, layout and cues such as a preceding role. A second pass can extend a name to
an adjacent weak word. It does not chain extensions through a paragraph.

The feature weights were fit on practice sets A, B and C. To print the fit again, run
`python benchmarks/calibrated_names.py "$model" --refit`. This reads only those three
sets. Numerical differences across CPUs or library versions are possible. Evaluation
uses the fixed vector and never reads a directory of known values.

## Reading the output

The script calls the original `sensitive_values.measure` on strict patterns alone and
again with the additional resolver. Separate timed passes use one warm-up, a fresh vault
per document and the entire tokenization step. Each mean includes every document and
excludes loading and scoring. A failed call stops the run.

An exact label can disappear even if part of a name remains visible. The supplementary
count requires every letter and digit of every occurrence to be covered. The script
also counts non-space characters hidden outside any labelled span, including text
attached to an otherwise correct match. Neither check proves that a document is safe
to release. Names used as common words, lowercase fragments, unfamiliar companies,
non-English text and administrative headings are difficult. Name types and boundaries
can be wrong. The resolver does not classify structured field paths. Keep the existing
resolvers, and use a known list when one is available.
