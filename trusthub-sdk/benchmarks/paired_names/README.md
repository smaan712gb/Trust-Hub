# Find names with two small local encoders

This optional benchmark resolver combines a case-insensitive English token classifier and
a multilingual one. It looks for people and organizations in English documents without
a customer list. It does not change the default resolver, package dependencies or scoring
code. It returns offsets and a predicted kind. There is no model download during inference.

## Public results

Against `eb010e7c322309acef4658cb9142a24c22295a89`, the target pair is
`PatternResolver(EVERYTHING, strict=True)` plus `PairedNameResolver`.
The first four sets were used in development and in the final fit.
All eight Python files were frozen before obtaining E. Each row has 100 invented documents.

Set | People | Companies | Names | Fully hidden* | Needless (strict only) | Mean ms
--- | --- | --- | --- | --- | --- | ---
A | 160/161 | 24/24 | 184/185 | 182/185 | 270 (228) | 65.462
B | 159/160 | 17/18 | 176/178 | 175/178 | 287 (243) | 61.450
C | 105/105 | 41/42 | 146/147 | 146/147 | 187 (165) | 64.192
D | 103/103 | 47/48 | 150/151 | 145/151 | 192 (171) | 62.636
E | 139/140 | 58/59 | 197/199 | 190/199 | 189 (155) | 59.816

\* Every letter and digit of every literal occurrence is covered. On E the count is
also 190/199 if punctuation is required. The official metric counts a name once it no
longer appears intact. The difference matters, as pieces of names can remain visible.
On E the combined system covered 1,500 non-space characters outside the labels. It
changed 11 of the 12 documents with no labels. The 226 needless values for Qwen are
the project's published reference, with no Qwen run here. See [the full E output](set_e_results.json).

These numbers are from Windows, i7-14650HX, Python 3.12.16 and two ONNX CPU threads
per session. Other CPU-bound calculations were running concurrently. For the local test
the scoring, exceptions, resolver, token, and tokenizer modules were taken unchanged
from the revision above. A minimal import harness exposed just the needed classes.
The full SDK suite has not been run.

## Reproduce from trusthub-sdk

Use an isolated environment with this SDK installed. The additional packages used were
`numpy==2.3.5`, `onnxruntime==1.32.0` (CPU build), and `tokenizers==0.23.3`.
For a clean benchmark, download the four data files below once, outside the timer.
Use the relative names in the left column under a local directory called `models`.
No model code, credentials or Hub client are needed.

File | Source pinned to a revision
--- | ---
`grv/tokenizer.json` | [Gravitee tokenizer](https://huggingface.co/gravitee-io/bert-small-pii-detection/resolve/f8c27a85c51c0168f07b9dcf00265bf0a4097939/tokenizer.json)
`grv/model.quant.onnx` | [Gravitee model](https://huggingface.co/gravitee-io/bert-small-pii-detection/resolve/f8c27a85c51c0168f07b9dcf00265bf0a4097939/model.quant.onnx)
`moz/tokenizer.json` | [Mozilla tokenizer](https://huggingface.co/Mozilla/smart-pii-redactor-v1-onnx/resolve/5febfa13dbaa8771072af90914fee0de8bbcf6b7/tokenizer.json)
`moz/onnx/model_q4.onnx` | [Mozilla model](https://huggingface.co/Mozilla/smart-pii-redactor-v1-onnx/resolve/5febfa13dbaa8771072af90914fee0de8bbcf6b7/onnx/model_q4.onnx)

The loader checks the SHA-256 digests in [models.py](models.py) before it deserializes
the exact same bytes. Once installed, all commands below can run disconnected.

```sh
python -m benchmarks.paired_names.checks --models models
python -m benchmarks.paired_names.run --models models --corpus benchmarks/corpus/set_d.json
python -m benchmarks.paired_names.run --models models --corpus benchmarks/corpus/set_e.json
```

The runner uses the repository's `measure` function, including its round-trip assertion.
It warms up once with unrelated text. A separate pass measures the arithmetic mean and
p95 for the whole `SemanticTokenizer(...).tokenize` call, including tokenization and both
models. Model loading, vault construction and checking the output are outside that timer.
The audit assumes the benchmark's literal labels and exact round trips. It is not a
general tool for documents the SDK normalizes before tokenization.

For a new corpus of fictional documents pass its path to `--corpus`. The classifier gets
only the text. To reproduce the coefficients separately, run
`python -m benchmarks.paired_names.calibrate --models models`. The fit reads only A–D and
[42 invented examples](fiction.py). Floating-point and quantization differences can change the
last decimals. Both the resolver and the timed benchmark recompute token scores on every call.

## How it works

The two tokenizers split names differently. The decoder maps each one's scores back
to Unicode word offsets using the overlap length in characters. It keeps first-piece
continuation evidence, peak confidence and the mass on competing location and
honorific or public-name labels. The classifier also sees word shape, wordpiece rarity,
speaker and role context, and evidence from both adjacent words. It has no name list.
A ridge-regularized logistic fit predicts one probability per word for the union of
people and companies. The 0.13 cutoff favors recall. A limited extension can catch a
neighboring initial, company suffix or part of a capitalized name. It never grows
recursively. Votes on the selected words estimate the kind. Long documents use overlapping
windows, preferring the token occurrence farther from either edge.

## Limits

Misses include isolated first names and company fragments. A person/company mix-up
can still conceal the text under the wrong kind. Products, headings and locations can
be mistaken for names. Multilingual use, noisy transcripts, long unbroken strings and
decomposed characters have limited coverage. This resolver classifies text only.
It refuses inputs over 16,384 code points and propagates runtime failures as a generic
resolver error. It makes no claim that a document is safe to disclose after filtering.

## Models and attribution

* [Gravitee BERT small](https://huggingface.co/gravitee-io/bert-small-pii-detection)
  declares Apache-2.0. Its [base](https://huggingface.co/prajjwal1/bert-small) lists MIT
  and its [training set](https://huggingface.co/datasets/gravitee-io/pii-detection-dataset)
  lists Apache-2.0.
* [Mozilla smart-pii-redactor v1](https://huggingface.co/Mozilla/smart-pii-redactor-v1-onnx)
  declares Apache-2.0 and credits Microsoft's MiniLMv2 under MIT. Its
  [data card and credits](https://huggingface.co/datasets/Mozilla/smart-pii-redactor-data)
  identify Mozilla, ai4privacy OpenPII, Gretel, NVIDIA Nemotron-PII, DialogPII and
  MultiCoNER sources under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  and [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
* The contribution uses the published weights as provided. Neither model files nor
  their training records are redistributed here. A–D are read from this repository.
