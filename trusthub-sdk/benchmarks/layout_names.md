# Finding names in English text on the CPU

`LayoutNameResolver` looks for people and organizations without loading a customer list. It is
opt-in. The default resolver list, existing token format and published scorer are unchanged.
The resolver accepts plain text. It has no information about field names or the corpus.
It makes no network calls and uses the CPU build of ONNX Runtime. Each call takes one
document. Only the model and tokenizer are reused.

## Try it on invented data

From `trusthub-sdk`, use a virtual environment with the SDK installed. The following versions
are the ones used for the local check. These inference dependencies are optional.

```sh
python -m pip install numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3
```

The weights are separate from the patch. To prepare an offline computer, run the download
step once on a connected machine, then copy the resulting directory. In a Python interpreter
with the patched SDK installed, this uses the three file names and checksums in the resolver.
It loads no model-supplied Python.

```python
import hashlib
import urllib.request
from pathlib import Path

from trusthub.vault.layout_names import ARTIFACTS, MODEL_REVISION

folder = Path("layout-model")
folder.mkdir(exist_ok=True)
base = "https://huggingface.co/gravitee-io/bert-small-pii-detection/resolve/"
for filename, expected in ARTIFACTS.items():
    with urllib.request.urlopen(f"{base}{MODEL_REVISION}/{filename}", timeout=120) as response:
        raw = response.read(32 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected content for {filename}")
    (folder / filename).write_bytes(raw)
```

Disconnect before inference. The constructor checks all three files again before opening
the tokenizer or the CPU session. There is no download, hosted service or default fallback.

```python
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.layout_names import LayoutNameResolver

names = LayoutNameResolver("layout-model", threads=1)
patterns = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
safe = SemanticTokenizer(vault, [patterns, names]).tokenize(
    "Contact: Tessa Ardel. Her new employer is Marling Fabrication."
)
print(safe)
```

Use a fresh vault for each independent conversation. A missing file, a digest mismatch or
a runtime error stops processing. A detector can also miss a name without raising an error.
Do not take a successful return as a guarantee that the text is anonymous.

## What the resolver does

1. Encode the original text with the pinned tokenizer. Use windows of 384 tokens with 96
   overlapping tokens. For an offset present twice, prefer the window with more context on
   the shorter side. The last window is included.
2. Sum the beginning and inside probabilities separately for each of the person and
   organization labels. Map the results back to whole words at the original character
   offsets. A confident fragment of a surname supports the whole word. Accents, apostrophes
   and hyphenated parts stay attached.
3. Evaluate a word alone and as part of a phrase of at most seven words. Context matters.
   A time-stamped speaker label can support a first name with less model evidence than
   an isolated lowercase word in prose. A numeric column on each side can help identify
   a name split into several pieces in a table. Connect initials, name particles and
   business suffixes without joining successive lines or crossing a field delimiter.
4. Return spans to the SDK. Its existing rules handle overlap, repetition and reversal.
   No name lookup table, document identifiers, domain tags or labels enter the resolver.

The vocabulary of function words and field headings, cutoffs and layout rules were developed
on public practice sets A through D and invented examples. The cutoffs are heuristics,
not calibrated probabilities of privacy. There is no fine-tuning step.

## Reproduce the measurements

```sh
python benchmarks/measure_layout_names.py benchmarks/corpus/set_e.json --model-dir layout-model --threads 1 --passes 3
python -m pytest -q tests/unit/vault/test_layout_names.py
```

Pass a different labeled JSON file in place of `set_e.json` to score new documents. Setting
`TRUSTHUB_NAMES_DIR` to the absolute path to the model directory also runs the real
multi-window check in pytest. All other tests use tiny fixed scores and need no weights.

The benchmark imports `measure` from the original [sensitive_values.py](sensitive_values.py).
It reports the strict baseline and strict rules plus the new resolver. It sums the PERSON
and ORG counts and uses the scorer's own total for unnecessary values. A refusal invalidates
the result. After one invented warm-up, the official score is followed by fresh passes over
the full corpus, in order, one document at a time. Each elapsed time covers constructing
`SemanticTokenizer` and calling `tokenize`, including the patterns, model and vault work.
Model loading, corpus I/O and scoring are outside the interval. `mean_ms` is wall time.
`process_mean_ms` is supplemental CPU time, which can differ under load or with multiple
threads. Median and nearest-rank p95 are also reported.

The official measure checks whether a whole labeled value remains visible. Hiding a single
part of a long name can satisfy that check. The separate audit reverses tokens to source
positions, requires the entire document to round-trip and counts a name only when every
letter or digit in **every** exact occurrence was replaced. It also reports how many names
were covered including spaces and punctuation, and counts replaced non-space characters
outside all labels. One label repeated three times still counts as one label.

## Limits and sources

This is a text detector. Short ambiguous words, unmarked lowercase business names and
unfamiliar scripts can be missed. Headings, locations and ordinary capitalized phrases can
be hidden by mistake. The kind assigned to a span can be wrong. There is no OCR, schema
inference, cross-document memory or claim of robustness outside the measured setup. Long
documents take more windows and more time. Test on representative invented documents
before deciding where to use it.

* [Gravitee's fine-tuned BERT and tokenizer](https://huggingface.co/gravitee-io/bert-small-pii-detection/tree/f8c27a85c51c0168f07b9dcf00265bf0a4097939)
  list Apache-2.0. The runtime uses `model.quant.onnx`.
* The upstream model card identifies [BERT-Small](https://huggingface.co/prajjwal1/bert-small)
  (MIT) and the [Gravitee dataset](https://huggingface.co/datasets/gravitee-io/pii-detection-dataset)
  (Apache-2.0). No training examples or weights are redistributed.

OpenAI Codex developed and tested this contribution. Human review and the organizer's
independent measurements are separate.
