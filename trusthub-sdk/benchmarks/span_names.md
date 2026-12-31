# Offline PERSON and ORG spans without a customer list

This opt-in resolver implements `SensitivityResolver` for English text (#9).
It makes no changes to the SDK install, exports, field policy or default tokenizer.
The existing strict patterns still handle structured identifiers. Each document gets
its own vault. Reuse the resolver, not a vault containing another document's values.

## One-time setup

Tested with Python 3.12 on Apple silicon. From `trusthub-sdk/`, use a new environment
and an empty, trusted directory **outside the checkout**. These are the only network
steps. Neither model is distributed with this change.

```sh
python3.12 -m venv ../.span-env
. ../.span-env/bin/activate
python -m pip install -e . pytest==9.2.0 pytest-asyncio==1.5.0
python -m pip install numpy==2.6.0 onnx==1.24.0 onnxruntime==1.32.0 \
    tokenizers==0.22.2 scikit-learn==1.10.0 scipy==1.18.1
models="$(mktemp -d)"
set -eu
mkdir -p "$models/mini" "$models/cbx"
mini=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
cbx=https://huggingface.co/CobuildX-AI/cbx-pii-extractor-4M/resolve/d3f47a748bfb2e47715faeffe0f63acf8ca0bf8d
curl -fsSL --retry 3 "$mini/onnx/model_qint8_arm64.onnx" -o "$models/mini/model_qint8_arm64.onnx"
curl -fsSL --retry 3 "$mini/tokenizer.json" -o "$models/mini/tokenizer.json"
curl -fsSL --retry 3 "$cbx/onnx/model.onnx" -o "$models/cbx/model.onnx"
curl -fsSL --retry 3 "$cbx/tokenizer.json" -o "$models/cbx/tokenizer.json"
```

[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [cbx-pii-extractor-4M](https://huggingface.co/CobuildX-AI/cbx-pii-extractor-4M)
both declare Apache-2.0. The loader checks the length and SHA-256 of all four
assets before use. It reads only local files, with no remote model code or fallback
download. The quantized MiniLM file name identifies the upstream export. This
uses ONNX Runtime's CPU provider only. Verify runtime support and speed on your CPU.

## Offline calibration and scoring

Stay in the same shell. You can disconnect now. The fit reads **only** sets A–D
and writes `span-head.npz` under `$models`. Use your own fit, never a head from
an untrusted source. NumPy loads the four numeric arrays with pickles disabled.
Scikit-learn is needed for fitting, not for detection.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python benchmarks/score_span_names.py "$models" --fit
SPAN_NAME_MODELS="$models" python -m pytest -q tests/unit/vault/test_span_names.py
# Final evaluation only. Do not tune on E.
python benchmarks/score_span_names.py "$models" --score benchmarks/corpus/set_e.json
```

For a development fold, fit with `--fit --omit b`, for example, then score
`benchmarks/corpus/set_b.json`. Each fit overwrites the head, so refit on A–D
before the final run. For new evaluation documents, pass a different labelled
synthetic corpus in the same format to `--score`. Never use production data here.

`official` comes from the unmodified `sensitive_values.measure`. Separately, a
timed pass measures strict patterns and the resolver together, including
tokenization. It checks that the original text can be reconstructed and counts
whether **every occurrence** of each name has every alphanumeric character
covered, and also whether punctuation and spaces are covered. The extra
alphanumeric count is across all labels and both resolvers. It is a character
count, distinct from the official count of unnecessary values. Timings exclude
scoring and disk I/O for the corpus. Setup covers resolver construction, not
Python startup or fitting. No actual matches are printed.

## How the resolver works

- Map both subword tokenizations back to the original character offsets. Overlap
  long windows by 64 pieces and retain each position just once.
- Pool MiniLM layer four as context and CBX logits as local signals. Include
  neighboring word shapes and separators. No gazetteer or input name list.
- Fit four small, fixed-seed classifiers. Two see full documents and two also
  see short fields and lowercase variants. Each word gets membership, PERSON,
  ORG and two boundary-link scores. Links let a weak initial stay with a
  stronger surname. Field hints require a linked capitalized phrase. A legal
  suffix can extend a detected company within a field.
- Use `SpanNameResolver(Path(...))` from `trusthub.vault.span_names` beside
  `PatternResolver` as in the scoring script. Handle `VaultResolverError` by
  stopping or routing the document for review, never forwarding the original.

## Limits

This is statistical detection, not a guarantee of anonymity. Lowercase and
ambiguous names, uncommon abbreviations, single words and company boundaries
can be missed. Titles, products and ordinary form responses can be overmasked.
Spans are capped at eight words. Non-English text, documents longer than 32,768
characters, and speed on very long inputs are outside the target. Split long
documents at safe boundaries first. Scores can vary with CPU and numerical
libraries. No robustness claim is made for #10.
