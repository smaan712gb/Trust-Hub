# Local compact name resolver (experimental)

An explicitly opt-in, CPU-only PERSON/ORG resolver. It uses a frozen INT8
BERT token classifier and structured BIO decoding. It is English-focused,
probabilistic, and does not guarantee complete redaction. Combine it with
other resolvers for other types of sensitive values.

## Reproduce

Tested with Python 3.12, onnxruntime 1.32.0, tokenizers 0.23.3 and numpy 2.5.5.
Install those optional packages separately; the ordinary SDK has no new
mandatory dependency. For explicit artifact preparation install huggingface-hub.

From trusthub-sdk:

```sh
python -m pip install -e '.[gateway,dev]' onnxruntime==1.32.0 tokenizers==0.23.3 numpy==2.5.5 huggingface-hub
hf download onnx-community/bert-small-pii-detection-ONNX --revision 6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c --include config.json tokenizer.json onnx/model_int8.onnx --local-dir /path/to/model
python benchmarks/local_compact_names.py /path/to/model --threads 2
pytest tests --ignore=tests/e2e
```

For maintainer-owned fresh synthetic documents in the same labelled JSON
format, use `python benchmarks/local_compact_names.py /path/to/model --corpus
/path/to/new-corpus.json --threads 2`. This reports direct upstream evaluator
metrics, mean latency and supplementary character coverage; compare against a
fresh local Qwen run on that same corpus. Do not send the independent corpus
to the contributor.

The download is a separate explicit preparation action, never part of
inference. Use a trusted read-only local directory. The resolver checks
the SHA-256 of each required file before loading. No model weights are
committed to Git. Do not pass real documents to the benchmark.

```python
from trusthub.vault import (
    AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver, SemanticTokenizer, TokenVault,
)
from trusthub.vault.local_compact_names import LocalCompactNameResolver

resolver = LocalCompactNameResolver("/path/to/model", threads=2)
rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
cleaned = SemanticTokenizer(vault, [rules, resolver]).tokenize("Ada Vale arrived.")
```

## Provenance

Pinned ONNX model:
https://huggingface.co/onnx-community/bert-small-pii-detection-ONNX/tree/6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c
(declared Apache-2.0).

Fine-tuned source: https://huggingface.co/gravitee-io/bert-small-pii-detection
(declared Apache-2.0). Backbone: https://huggingface.co/prajjwal1/bert-small
(declared MIT). Review upstream notices and training-data provenance before
redistributing weights. No training datasets are distributed here.

## Evidence and limitations

Frozen development candidate CP189, run
https://github.com/SamDevlab/Trust-Hub/actions/runs/49507505044:
400 A-D documents; official names 634/661; full-name coverage 630/661;
1645/1677 sensitive values; 981 extra values; 10489 extra nonspace chars;
6.69 ms mean in that Linux CI environment.

Paired development sample of 40 exact documents (reference CP177):
66/67 full names vs Qwen 64/67, 114 vs 116 extra values, 1246 vs 1249 extra
nonspace characters. Qwen comparison is only a reused, input-hash-verified
sample, not a full-corpus or independent validation. The threshold candidate
lost 249 previously protected annotated characters relative to CP184, with
5 recovered. A small aggregate margin is not a universal privacy guarantee.

Standalone SDK validation (CP190):
https://github.com/SamDevlab/Trust-Hub/actions/runs/49508333709
passed 1,628 tests (2 skipped, 1 expected failure), including 10 new resolver
tests. No known vulnerabilities were reported by pip-audit in that environment.
The integrated resolver reproduced the Linux development scores at 6.65 ms mean.

A clean checkout on a physical AMD Ryzen 5 3400G (Windows, CPU only, two
threads, Python 3.12, ORT 1.32.0) measured 66.83 ms mean, 630/661 complete
names, 633/661 official names, 1,644/1,677 total values, 988 extra values
and 10,577 extra characters on A-D. On the 40 paired documents it protected
66/67 names with 115 extra values and 1,259 extra characters, compared with
Qwen 116 and 1,249. Thus Windows exceeds Qwen by ten extra nonspace
characters on that sample despite fewer extra values. This is a reproducible
cross-platform limitation, not a passed parity gate. The cause is not yet
established; enabling deterministic ORT computation alone did not change
the Windows scores. No Windows-specific threshold was fitted to the paired
sample. Do not assume numerical or quality parity across CPU/runtime builds.

A broad diagnostic search in the wider campaign accidentally displayed
lines of set E; those lines were not used for model selection or tuning.
This was disclosed on issue #9. No further E inspection or use is permitted.
Ask the maintainers to judge on new independent documents.

AI-assisted implementation and testing. No claim of prize qualification until
independent judgment. The detector is not enabled by default.
