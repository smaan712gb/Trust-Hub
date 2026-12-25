# Find names locally without a customer list

`OfflineNameResolver` looks for people and organizations in free text. It runs one
quantized encoder on the CPU and returns character spans. Use it alongside the
existing pattern resolver for addresses, numbers and other kinds of data. The
resolver is opt-in and makes no changes to the default rules.

## Set up once

These commands use Python 3.13 in a virtual environment, from `trusthub-sdk/`.
The extra packages are needed only for this resolver.

```sh
python -m pip install -e ".[dev]" "onnxruntime==1.32.0" "tokenizers==0.23.3" "numpy==2.5.5"
```

Download these two files from the pinned
[Horizon Labs release](https://huggingface.co/Horizon-Labs/pii-redactor-small/tree/d68e6d89698de9bd91c1dadc49d16479024b7213)
into a directory **outside the repository**. For example, if that directory is
`$HOME/name-model`, keep the graph in `$HOME/name-model/onnx/`.

| File relative to the model directory | SHA-256 |
| --- | --- |
| [tokenizer.json](https://huggingface.co/Horizon-Labs/pii-redactor-small/resolve/d68e6d89698de9bd91c1dadc49d16479024b7213/tokenizer.json) | `ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e` |
| [onnx/model_quantized.onnx](https://huggingface.co/Horizon-Labs/pii-redactor-small/resolve/d68e6d89698de9bd91c1dadc49d16479024b7213/onnx/model_quantized.onnx) | `0866ce86f352b1a1149049e87511aa68b1cb87958a3a4fa5ef5f63536d94ffa0` |

Together the files use about 289 MiB on disk. The resolver checks the exact
bytes before loading them. It never fetches a model, runs a model repository's
Python files or calls a service. Initialization disables ONNX Runtime telemetry
for the process. Keep one instance loaded across documents. Use a separate
vault for each unrelated request.

## Run offline

```python
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.offline_names import OfflineNameResolver

names = OfflineNameResolver(Path.home() / "name-model", threads=4)
vault = TokenVault()
tokenizer = SemanticTokenizer(vault, [PatternResolver(strict=True), names])
masked = tokenizer.tokenize("Ask Livia Paxton at Blueberry Whistle Ltd to call.")
```

The model scores pieces of words. A high score on a piece covers the spelling
of the whole word, including internal hyphens and apostrophes. The decoder
also accepts two neighbouring words with weaker company evidence. It can
extend a name by one weak word, for instance an initial. It combines scores
from overlapping 512-token windows before grouping spans. Failures raise
`VaultResolverError` instead of returning a partial list.

## Reproduce the measurements

Use only invented documents. Use A–D for development. Reserve E for the final
measurement. The commands below use set D and the Unix shell.

```sh
python benchmarks/bench_offline_names.py benchmarks/corpus/set_d.json "$HOME/name-model"
TRUSTHUB_TEST_NAME_MODEL="$HOME/name-model" python -m pytest tests/unit/vault/test_offline_names.py -q
```

The script calls `sensitive_values.measure` unchanged, with the strict patterns
and this resolver. It does not build a list from the labels. The model loads
once and gets one warm-up call. The mean includes the scorer's round-trip
checks and comparisons. The median and slowest times come from the scorer.
Use `--threads` to change the default of four CPU threads.

## Limits

The thresholds were chosen on A–C for English text. Small businesses,
lowercase names and initials may be missed. Ordinary titles, locations or
product names can be hidden. A firm named after a person can get the wrong
type. The official score counts a name as hidden when its complete spelling
no longer appears, even if part remains visible. Inspect coverage before
relying on these results. The resolver does not classify field paths or
guarantee anonymity. Long inputs need memory for token offsets and two
scores per character.

## Attribution

Horizon Labs, [PII Redactor small](https://huggingface.co/Horizon-Labs/pii-redactor-small),
2026, Apache-2.0. Its [model card](https://huggingface.co/Horizon-Labs/pii-redactor-small/blob/d68e6d89698de9bd91c1dadc49d16479024b7213/README.md)
credits the MIT-licensed mmBERT-small backbone, OpenPII by ai4privacy and
Nemotron-PII by NVIDIA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
and Gretel PII masking EN v1 under Apache-2.0. This contribution does not
redistribute or modify the weights, tokenizer or training data.
