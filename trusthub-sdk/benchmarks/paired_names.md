# Finding names without a customer list

`PairedNameResolver` is an optional English `SensitivityResolver` for issue #9.
It only examines text. It does not classify field paths, use labels or call a
service. No change to the SDK defaults or the existing benchmark is required.

## Prepare once

From `trusthub-sdk`, in a fresh Python 3.13 environment, install the SDK and
these optional packages. These are the versions used for the CPU run.

```sh
python -m pip install . numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3
```

Run this Python snippet once with internet access **before** processing any
documents. It writes four data files to a new directory outside the checkout.
Copy that directory to the offline machine if needed.

```python
from pathlib import Path
from urllib.request import urlretrieve

root = Path("../../paired-name-models")
root.mkdir()
for size, revision in {
    "small": "7628024ea46af27f06306d947b8dedde3774b5a7",
    "base": "e61141e24c4342d3c3b1a20a56ed2b4982018466",
}.items():
    folder = root / size
    folder.mkdir()
    prefix = f"https://huggingface.co/tinylens/pii-detection-{size}/resolve/{revision}"
    for path in ("tokenizer.json", "onnx/model_quantized.onnx"):
        urlretrieve(f"{prefix}/{path}", folder / Path(path).name)
```

The resolver verifies the SHA-256 digests in `paired_names.py` before parsing
the files. It loads each tokenizer and model from verified bytes. Only ONNX Runtime's
CPU execution provider is selected, with two intra-op threads per session.
Construct the resolver once and reuse it.

```python
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.paired_names import PairedNameResolver

finder = PairedNameResolver(Path("../../paired-name-models"))
vault = TokenVault()
tokenizer = SemanticTokenizer(vault, [PatternResolver(strict=True), finder])
masked = tokenizer.tokenize_text("Customer name: Mirella Varenton.")
```

## Measure offline

```sh
python benchmarks/paired_names.py benchmarks/corpus/set_a.json --models ../../paired-name-models
```

Use invented data only. Substitute another corpus path for each run.
The script calls `sensitive_values.measure` unchanged with
`PatternResolver(EVERYTHING, strict=True)` plus the finder, then with the strict
patterns alone. There are no names on file. Model setup and one warm-up call
are outside the timer. An additional pass times the same tokenization operation
for the mean and checks round trips. It also counts names with all letters and
digits hidden, names with all non-space characters hidden, and non-space
characters hidden outside any label. These checks cover every exact occurrence
of each value. The official metric can count a partially masked name as hidden.

The regular unit tests run without model files. To include the long-input test,
install pytest, point `TINYLENS_DIR` at the model directory and run
`python -m pytest tests/unit/vault/test_paired_names.py`.

## How it works and where it fails

The two classifiers can split the same name differently. For each source word
we take the strongest first/last-name and company evidence per classifier
across all overlapping subwords and windows. Each classifier gets one vote.
The finder combines the scores with local cues such as greetings, fields,
initials and capitalization, then joins adjoining words at their original
offsets. The cutoffs are heuristics developed on invented examples. They
are not calibrated probabilities.

Ambiguous business names, isolated words, casual spelling, punctuation and
names outside English can cause misses or incomplete spans. Headings, products,
addresses and roles can be over-masked. A PERSON/ORG tag can also be wrong
even when the right span is hidden. Long documents need more windows and
take longer. The resolver raises a generic error if inference fails. Successful
inference alone does not establish that a document is safe to share.

## Sources

- TinyLens [small](https://huggingface.co/tinylens/pii-detection-small/tree/7628024ea46af27f06306d947b8dedde3774b5a7)
  and [base](https://huggingface.co/tinylens/pii-detection-base/tree/e61141e24c4342d3c3b1a20a56ed2b4982018466)
  are published under Apache-2.0. Their respective backbones are
  [ELECTRA Small](https://huggingface.co/google/electra-small-discriminator)
  and [DistilBERT cased](https://huggingface.co/distilbert/distilbert-base-cased),
  also Apache-2.0.
- Both model cards credit the synthetic training data
  [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII),
  © NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  No weights, tokenizers or training data are included here.
