# Local context names

`ContextNameResolver` is an opt-in text resolver for people and private organizations,
designed for English notes and transcripts. Pair it with strict patterns. It takes no
customer file. Field classification and the SDK defaults are unchanged.

## Prepare once

Start in `trusthub-sdk`. The Python packages below are optional. These commands target
CPython 3.12 on x86-64 with AVX2. The encoder runs on CPU. Package installation needs
access to package indexes. The curl commands download public model artifacts. Alternatively stage
the two files on another host and copy them over.

```sh
python -m pip install -e . numpy==2.4.6 onnx==1.24.0 onnxruntime==1.32.0 tokenizers==0.23.3
mkdir -p minilm
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$base/tokenizer.json" -o minilm/tokenizer.json
curl -fL "$base/onnx/model_quint8_avx2.onnx" -o minilm/model_quint8_avx2.onnx
```

On Windows the same two downloads are [tokenizer.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json)
and [model_quint8_avx2.onnx](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx).
Save both directly under `minilm`. The resolver checks byte counts and SHA-256
before parsing those bytes. It has no download or fallback path.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| tokenizer.json | 466247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| model_quint8_avx2.onnx | 23046789 | `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21` |

The [Sentence Transformers all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md)
declares Apache-2.0. The two upstream artifacts remain external. The code reads the
pinned graph in memory, selects two intermediate outputs and removes later computation.
Only the new linear coefficients trained on this repository's invented documents ship
with this resolver.

## Use offline

```python
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.context_names import ContextNameResolver

names = ContextNameResolver("minilm")  # reuse this instance
strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()  # one example conversation
safe = SemanticTokenizer(vault, [strict, names]).tokenize(
    "Please send the check to Anais Blume at Copperlane Marine Parts."
)
```

Use a local filesystem. ONNX Runtime uses the CPU provider with four intra-op threads.
Construction disables ONNX Runtime telemetry for the process. There is no external
model service, runtime fitting, customer list, or stored document cache. Errors raise
`VaultResolverError`. A successful return still needs a privacy assessment.

## Measure

```sh
python benchmarks/context_names.py minilm benchmarks/corpus/set_e.json
TRUSTHUB_CONTEXT_MODEL=minilm python -m pytest tests/test_context_names.py -q
```

For the tests install `.[dev]` as well. On PowerShell set
`$env:TRUSTHUB_CONTEXT_MODEL = "minilm"` before running pytest. Without a model
directory the integration cases skip. The command accepts another labelled JSON
file in place of the public final set. Use synthetic data only.

The output includes the unmodified `sensitive_values.measure` result with strict
patterns plus this resolver. Its name score counts a missing exact string even if
part remains visible. The additional counts require every letter and digit, or
every non-space character, hidden at **all** occurrences. The extra-character count
covers non-space characters hidden outside every label. These are coverage metrics.
A longer than necessary span can cover a name, and coverage alone does not establish
the correct type.

Three separate runs time `SemanticTokenizer(vault, resolvers).tokenize(text)` with
a fresh vault per document, including resolver work, overlap handling and replacement.
Model loading, one untimed warm-up, vault construction and verification are excluded.
Each run checks restoration and complete coverage. The script stops on an error.

## Rebuild and check the readouts

```sh
python -m pip install scipy==1.17.1
python benchmarks/train_context_names.py minilm rebuilt.json --check-folds
```

The trainer writes a new file and refuses to overwrite an existing one. The bundled
`src/trusthub/vault/context_names/coefficients.json` uses six decimal places or fewer.
Tiny numerical differences are possible across inference kernels and BLAS libraries.
The optional fold check fits fresh coefficients on three sets and scores the fourth,
rotating over A, B, C and D. These are development estimates. Feature and threshold
choices used these sets. The full fit reads only A–D. It learns from synthetic
PERSON and ORG labels aligned back to the source text. The model sees no labelled
examples at inference time.

The input is broken into source words, keeping hyphens and internal apostrophes.
We average MiniLM blocks three and four, then pool over the pieces of each word.
A surface vector adds cues such as case, line breaks, roles and adjacent punctuation.
Three L2-regularized logistic regressions score whether a word is in a name, whether
a name word is organizational, and whether adjacent words share a single label.
The last step can recover a weak initial or company suffix next to a strong word.
The decision rules use lower cutoffs for linked words and extra caution around
ordinary function words. The original character offsets determine the final spans.

A 240-piece window overlaps the next by 80 pieces. We divide the overlap at its
midpoint to keep the prediction with more surrounding context. Character blocks
bound temporary storage for longer documents. The two kinds of overlap are separate.

## Limits

- Unusual spellings, nicknames that are ordinary words, isolated lowercase names,
  abbreviated companies and text in other languages can be missed.
- Place names, product names, headings and public organizations can be over-masked.
  A job title can get joined to a name. Two people listed together can be merged.
  Long unbroken strings, wide gaps and characters discarded by the tokenizer
  make alignment less reliable. A failed alignment stops the call.
- The detector is probabilistic. It does not guarantee anonymization, identify
  every kind of sensitive value or address deliberate attempts to fool a detector.
