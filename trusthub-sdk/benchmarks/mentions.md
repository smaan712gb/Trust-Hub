# Find people and companies without a customer list

`MentionResolver` returns character offsets for English free text. It uses one CPU encoder and two linear classifiers. It never downloads a model, opens a service or learns a list of names. Load the resolver once, then reuse it across documents. Give each independent document a fresh vault.

## Reproduce a measurement

Run from `trusthub-sdk` with Python 3.13.2. Use a clean environment. The installation and model download require network access. Both scoring passes run offline.

```sh
python -m pip install . numpy==2.6.0 onnxruntime==1.32.0 tokenizers==0.23.3
base=https://huggingface.co/Horizon-Labs/pii-redactor-small/resolve/953c5777caaac9741586d3bd64f87a4905ea3a9a
model_dir=$(mktemp -d)
mkdir "$model_dir/onnx"
for file in tokenizer.json onnx/model_quantized.onnx LICENSE NOTICE README.md SHA256SUMS
do
    curl -fL "$base/$file" -o "$model_dir/$file"
done
python benchmarks/measure_mentions.py "$model_dir" benchmarks/corpus/set_d.json
```

Replace the last argument with any labelled corpus in the same format. The resolver checks both file hashes before loading the tokenizer and the quantized graph. The weights and tokenizer stay outside the package.

The first pass uses the repository's `sensitive_values.measure` with strict patterns and the local resolver. The second uses the same timer boundaries to give an arithmetic mean in milliseconds. It checks the round trip, counts names whose letters and digits are hidden in every occurrence, and repeats that check including punctuation. Both passes follow one warm-up. Loading, restoring and grading are outside the timer. A skipped document or inconsistent name count fails the measurement.

## Use the resolver

```python
from trusthub.vault import AMOUNT_PATTERNS, DEFAULT_PATTERNS, PatternResolver
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.mentions import MentionResolver

names = MentionResolver("path/to/the/downloaded/model")
patterns = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
vault = TokenVault()
result = SemanticTokenizer(vault, [patterns, names]).tokenize("Speak to Amira Pell at Willow Works.")
```

The encoder reads overlapping windows. Its token offsets map back to words in the original string. One classifier asks whether a word is part of a name. Another asks whether the words on either side of a separator belong to the same name. A positive word keeps its entire linked group, so an initial or a middle word with weak evidence can still be covered. Aggregate person and organization scores decide the kind. The method uses capitalization, spacing, punctuation and nearby model scores. It does not keep the spelling of a training name as a feature.

## Rebuild the small classifiers

The checked-in `mentions.json` contains the two coefficient vectors. To reproduce them, install `scipy==1.17.1` in the same environment and run the command below. Compare the resulting numbers with `src/trusthub/vault/mentions.json`. Numerical libraries can differ in the last digits.

```sh
python benchmarks/fit_mentions.py "$model_dir" > "$model_dir/mentions-fit.json"
```

Only the public invented collections A through D supply labels. The fit uses regularized logistic losses. Missing a name word costs four times as much as adding one, while both types of boundary errors have equal weight. Training leaves the encoder unchanged. Development-set results with the shipped coefficients are in-sample.

## Limits and credits

An isolated first name, a lowercase business, an initial or a surname can still be missed. A neighboring word can be included by mistake. The official measure can give credit for partially hidden names. Word boundaries in scripts without spaces and combining marks need separate evaluation. The resolver does not classify field paths. Latency increases with input length and the number of windows. Do not rely on this detector alone to remove every sensitive value.

The model is [Horizon Labs' pii-redactor-small](https://huggingface.co/Horizon-Labs/pii-redactor-small/tree/953c5777caaac9741586d3bd64f87a4905ea3a9a), copyright 2026 Horizon Labs, Apache 2.0. Its [notice](https://huggingface.co/Horizon-Labs/pii-redactor-small/blob/953c5777caaac9741586d3bd64f87a4905ea3a9a/NOTICE) includes the MIT license for [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) from Johns Hopkins University CLSP. The model was trained on CC BY 4.0 data from ai4privacy ([OpenPII](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m)) and NVIDIA ([Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII)), and on [Gretel PII masking EN v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) under Apache 2.0. Retain these credits and the model's license and notice when redistributing its files.
