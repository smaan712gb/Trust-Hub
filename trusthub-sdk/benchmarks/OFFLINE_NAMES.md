# Finding unfamiliar names on a CPU

`OfflineNameResolver` detects people and organizations in short English business documents. It is opt-in. It can be combined with strict patterns in the same tokenizer. A customer list, a GPU and a model server are unnecessary.

## Reproduce the run

Run these commands in `trusthub-sdk/` in a Python 3.12 virtual environment. The installation and two downloads need network access. The two model files together are about 192 MB. They can also be copied from a staging machine. The loader checks both against fixed SHA-256 digests before parsing them.

```sh
python -m pip install -e '.[offline-names,dev]' scipy
export TRUSTHUB_NAME_MODEL_DIR="$PWD/.venv/name-model"
mkdir -p "$TRUSTHUB_NAME_MODEL_DIR"
base=https://huggingface.co/onnx-community/gliner_small-v2.1/resolve/8142fb00740ccea973e64b1272949ff48653df5e
curl -fLsS "$base/tokenizer.json" -o "$TRUSTHUB_NAME_MODEL_DIR/tokenizer.json"
curl -fLsS "$base/onnx/model_quantized.onnx" -o "$TRUSTHUB_NAME_MODEL_DIR/model_quantized.onnx"
```

The rest works offline. Fit once, using the synthetic practice sets A through D. This writes `names.npz` in the model directory and replaces an earlier calibration there. Keep these files in a trusted directory. Neither model weights nor calibration files belong in the PR. SciPy is needed only to fit the calibration.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/fit_offline_names.py "$TRUSTHUB_NAME_MODEL_DIR"
python -m pytest -q tests/unit/vault/test_offline_names.py
python benchmarks/score_offline_names.py benchmarks/corpus/set_e.json "$TRUSTHUB_NAME_MODEL_DIR" --out names-result.json
```

For the published measurement, the optional packages were NumPy 2.5.5, SciPy 1.18.1, ONNX Runtime 1.32.0 and tokenizers 0.22.2. Other execution providers, builds and machines may change latency and decisions close to a threshold.

## Use

```python
import os
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault
)
from trusthub.vault.offline_names import OfflineNameResolver

# Construct once. Use a fresh token vault for each independent session.
names = OfflineNameResolver(os.environ["TRUSTHUB_NAME_MODEL_DIR"])
strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
safe_text = SemanticTokenizer(vault, [strict, names]).tokenize(
    "Caller: Helene Muirfield. Vendor: Soleno Gateworks Ltd."
)
```

## How it works

1. The [quantized ONNX export](https://huggingface.co/onnx-community/gliner_small-v2.1/tree/8142fb00740ccea973e64b1272949ff48653df5e) of [GLiNER small v2.1](https://huggingface.co/urchade/gliner_small-v2.1) provides one 512-dimensional vector per word. The upstream model card lists Apache 2.0. The resolver fetches a word-vector output already exposed by this exact export. Changing the checkpoint requires checking that output and refitting the projection.
2. A regularized linear classifier uses these vectors and the shape of the current and neighbouring words to predict background, person or organization. It learns from labelled spans on A–D. The persisted calibration holds numeric arrays only. Training and inference use no record IDs or domain labels.
3. A lower cutoff near a confident word helps recover name fragments. A short, capitalized name in an explicitly labelled field can be recognized independently. The resolver joins adjacent parts of the same type across a limited set of separators and emits offsets into the original text.
4. Long input uses overlapping windows with averaged logits. Work per inference window is capped at 192 words and 512 encoded pieces. Only the first 96 characters of each word reach the encoder. A model or alignment failure raises a resolver error. No field classifications, logs of inputs or network calls are needed.

## Measurement and limits

The runner calls the original `sensitive_values.measure` with strict patterns and this resolver. The elapsed mean includes the scorer and excludes the separately measured initial load. An additional pass reconstructs source positions from the vault and counts a name occurrence only if every alphanumeric character was covered. This catches partially hidden names that count as hidden under the original substring metric.

On the 100 public E documents, the original metric counted 140/140 people and 58/59 organizations. The stricter pass counted 141/142 person occurrences and 57/61 organization occurrences. Five occurrences were incompletely protected. Mean time including scoring was 43.284 ms per document. The first load took 1.484 seconds on this CPU. There were 171 unnecessary values hidden, including 20 classified as PERSON or ORG, and 11 of the 12 negative documents changed under the combined configuration.

The model can miss informal aliases, unfamiliar scripts, mixed alphanumeric company names, unusual separators and lowercase fragments. It can hide places and ordinary headings as names. These public examples are synthetic. Test representative documents before relying on the resolver, retain known-value rules when available, and treat uncertain documents as requiring review.
