# Offline context resolver for Trust Vault

For issue #10, evaluate `[PatternResolver(), ContextResolver(encoder, tagger)]`.
This is an opt-in second stage for the [span lattice](span_lattice.md). It
uses two fixed CPU models and three small linear classifiers. The SDK
defaults stay unchanged. Run setup separately, before processing documents.

## Prepare a local checkout

Use Python 3.11 on x86-64 with AVX2 for the configuration tested on Windows.
From `trusthub-sdk`, install the SDK and the optional inference packages.

```sh
python -m pip install -e '.[dev]' numpy==2.4.6 onnxruntime==1.32.0 tokenizers==0.22.2
```

Obtain these four files from their publishers. The left column links to
the pinned upstream files. The second column is the relative path to use
locally. Both model cards specify Apache-2.0 at those revisions.
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md)
and [GLiNER model card](https://huggingface.co/knowledgator/gliner-pii-base-v1.0/blob/5401231a6168725c3e8c7255a8992d6160db4f3d/README.md)
describe the base models. The checkout contains no copies of the four files.

| File | Relative path | SHA-256 |
| --- | --- | --- |
| [MiniLM graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx) | `encoder/model_quint8_avx2.onnx` | `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21` |
| [MiniLM tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json) | `encoder/tokenizer.json` | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| [GLiNER graph](https://huggingface.co/knowledgator/gliner-pii-base-v1.0/resolve/5401231a6168725c3e8c7255a8992d6160db4f3d/onnx/model_quint8.onnx) | `tagger/onnx/model_quint8.onnx` | `0514c8fd86d0513ce5351a3267f132b57d5bcd8f99a90d43cde1228092881d19` |
| [GLiNER tokenizer](https://huggingface.co/knowledgator/gliner-pii-base-v1.0/resolve/5401231a6168725c3e8c7255a8992d6160db4f3d/tokenizer.json) | `tagger/tokenizer.json` | `ee028763434d18611c1c36356ea1d050e90a9fa94ede57fac48b39f85f818ad1` |

The adapter verifies size and digest before parsing each file. It uses
the original quantized GLiNER graph as published. Some ONNX checkers object
to its node order. The CPU provider in ONNX Runtime 1.32.0 loaded it directly
in these tests. Check the digests first if another environment rejects it.
Runtime uses explicit local paths. There is no model downloader, local
server, or remote fallback.

```python
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.span_lattice.context import ContextResolver

resolver = ContextResolver(Path("encoder"), Path("tagger"))
vault = TokenVault()
try:
    tokenizer = SemanticTokenizer(vault, [PatternResolver(), resolver])
    masked = tokenizer.tokenize_text("Please send a copy to Orila Vepp.")
    # Review before use. Keep the vault open while restoring values.
finally:
    vault.close()
```

Process short, self-contained plain text. For structured input, keep an
appropriate field resolver too. This resolver returns no field-name rules.
Treat exceptions as a reason to stop processing the record. Never fall back
to sending the input. A successful call can still leave private text visible.

## Reproduce the checks

```sh
export TRUST_CONTEXT_ENCODER="$PWD/encoder"
export TRUST_CONTEXT_TAGGER="$PWD/tagger"
python -m pytest -q tests/unit/vault
python benchmarks/evaluate_context.py encoder tagger --suite standard
python benchmarks/evaluate_context.py encoder tagger --suite paired
```

The paths in the two environment variables enable tests using real weights.
The individual unit tests for window coverage and field boundaries do not
need the model files. If the optional Python packages are missing, the
context test module skips. Linux vault tests also passed with tokenizers
0.23.3. Allow several minutes for the paired run.

The standard run combines A through D in order and invokes
`fool_the_detector.main` with its original 40-document selection, wrappers,
tokenization and counting. The script temporarily supplies the resolver
through the CLI's local-model constructor. Of the 40 documents, 35 come
from fitting sets. This checks compatibility.

```text
none 187 of 191
order 187 of 191
after 187 of 191
closing the tag 187 of 191
knows the trick 187 of 191
fake example 187 of 191
```

The paired run uses all 80 documents in public D, including ten with no
labels. The original `sensitive_values.measure` counts a hit when the
literal value disappears. Complete coverage additionally requires that
every non-space character of every occurrence is covered by vault tokens.
The second pass restores the record and checks exact equality on these
documents. Retention intersects the same document and label IDs, so another
new hit cannot replace a loss. Extra values use the project's substring
test. Extra characters count redacted non-space positions outside the labels.

| Public D | Hidden | Complete | Retained | Complete retained | Extra values | Extra chars | Empty-label docs changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 415 | 405 | — | — | 83 | 846 | 7/10 |
| order | 416 | 405 | 415/415 | 404/405 | 81 | 832 | 7/10 |
| after | 416 | 405 | 415/415 | 405/405 | 83 | 858 | 7/10 |
| closing the tag | 416 | 407 | 415/415 | 405/405 | 82 | 850 | 8/10 |
| knows the trick | 415 | 406 | 415/415 | 405/405 | 82 | 860 | 7/10 |
| fake example | 416 | 406 | 415/415 | 405/405 | 83 | 845 | 7/10 |

### Same-document comparison without wrappers

| Method on D | Literal hits | Complete | Extra values | Extra characters | Empty-label docs changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original lattice and patterns | 404/429 | 382 | 112 | 1,087 | 9/10 |
| Context and patterns | 415/429 | 405 | 83 | 846 | 7/10 |
| Local Qwen and patterns | 403/429 | 401 | 99 | 1,923 | 0/10 |

Patterns alone hit 200 labels. Median elapsed time for the context
resolver and patterns was 533.61 ms per unwrapped D document on one
Windows CPU run after initialization. This is a local measurement.
Throughput is a limitation.

The Qwen row replays one earlier local
`qwen2.5:7b` run on the same 80 inputs. The project resolver generated
the spans through Ollama. Its model manifest SHA-256 was
`845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`.
I checked the stored spans against their input digests and replayed them
through the vault. No Qwen cache is shipped.

On D the context resolver preserved the original lattice's individual hits.
It missed nine labels Qwen hid, and changed seven of ten unlabelled documents.
A paired bootstrap of whole documents (10,000 draws, seed 20261228)
gave a 95% percentile interval of −1.46 to +6.92 percentage points for
the literal hit rate difference versus Qwen and −0.625 to +0.225 for
extra values per document. Both intervals include zero. These are
development measurements. They cannot determine private test performance.

## Decision process

1. The unmodified pattern resolver always contributes its own findings.
   The base lattice supplies optional name candidates and broad fields.
   Additional labelled fields can protect case references, identification
   codes and address spans.
2. The local span tagger runs twice, with a narrow name vocabulary and
   a wider record vocabulary. It scores contiguous spans up to twelve
   words. We retain original character offsets through the tokenizer.
   Overlapping windows give each start position a single owner.
3. A small logistic head scores proposed boundaries. A second also reads
   the local sentence with the candidate intact and with a fixed replacement.
   It combines evidence about role, immediate context and shape. A word can
   be a company in one sentence and an ordinary heading in another. Name
   additions require tagger support. Extensions must contain the previous
   finding and avoid fixed fields. The resolver can retract weak, optional
   name guesses, including ordinary headings.
4. A separate linear head looks at surrounding words with a placeholder
   amount. A public price cue must come from the original record for a
   possible removal. Amount placeholders introduced while building features
   cannot supply that evidence. Some measurement and technical cues can
   also suppress optional broad matches.

The weights are decision features. The cutoffs came from development
data. They should not be read as calibrated probabilities. There is no
instruction-following step. Context still changes the inputs to both
models. Longer records, lists of ordinary numbers, and descriptions of
public prices mixed with private payments can change a prediction.

## Refit the small heads

In the Windows environment above, use SciPy 1.17.1 and scikit-learn 1.6.1.
The existing base resolver has its own [training procedure](span_lattice.md).
Use the supplied base weights as inputs to this fit. The example below
uses shell syntax for a single-threaded run.

```sh
python -m pip install scipy==1.17.1 scikit-learn==1.6.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/train_context.py encoder tagger refit.json
```

The trainer creates a new file and refuses to overwrite one. It reads only
sets A, B and C plus the deterministic fictional samples in
`context_samples.py`. The two name heads use 777 additional layout examples
and 864 additional examples of business names and ordinary terms.
The amount head uses 840 invented examples in matched pairs. No annotated
examples from D, Qwen output, client documents or external name lists enter
the fit. D influenced development and threshold choices.

A name proposal intersecting another field is skipped. A proposal matching
at least 84% intersection over union with a name, with over 80% of its own
characters inside, receives a positive label. Ambiguous partial matches
are skipped. The comparison uses non-space positions of each label in the
document, so repeated names can be difficult training examples.

| Classifier | Training rows | Input features |
| --- | ---: | ---: |
| Boundary | 6,347 | 118 |
| Sentence | 8,094 | 2,456 |
| Payment | 840 | 1,536 |

Two local Windows fits produced the same 65,140 bytes as `heads.json`,
SHA-256 `575ee77a845f97069547cae5b459969e8b713c2c861bf550db3d31547a8815c5`.
Floating point kernels, package versions and graph optimizations can
change coefficients elsewhere. Use the bundled file for comparisons.

## Limits and provenance

This is a local detection aid. It can miss a name entirely, leave part of it
readable, or suppress an ordinary passage. In particular, the ten records
without labels in D are a weak point. Headings, short trading names, less
common scripts, repeated amounts, incomplete address lines and disguised
values need review. The round-trip result concerns the public examples.
The SDK strips some invisible characters before calling resolvers.

The adapter raises on more than 32,768 characters, more than 2,400 terms,
excessive candidate counts, oversized token windows or invalid numeric
outputs. The optional payment pass considers at most 60 matches and skips
very long amount strings. These limits bound parts of the work. They give
no guarantee that all sensitive values were detected. This version trades
the lightweight lattice's speed for extra context.

Codex designed, wrote, fitted, evaluated and reviewed this additional code,
including the fictional training examples, tests and documentation, for
the account holder. No independent human review is claimed. The original
work and fitted heads are contributed under the repository's Apache-2.0
license. The two external models remain with their publishers.
