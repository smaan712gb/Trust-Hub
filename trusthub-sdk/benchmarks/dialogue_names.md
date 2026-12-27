# People and organizations in short English documents

`DialogueNameResolver` is an opt-in resolver for [issue 9](https://github.com/smaan712gb/Trust-Hub/issues/9).
It finds names in text without a contact list. Default behavior and SDK dependencies are unchanged.
Load it once and pass it alongside the existing strict pattern resolver. It leaves field classification
to other resolvers.

The uncased encoder helps with spoken names and lowercase chat. The small finance encoder adds
context for employers and vendors. The third encoder votes on people. They tokenize differently,
so the resolver works in the original string's character offsets. Subwords and overlapping windows
from one encoder give at most one vote per word. Agreement or a strong single prediction seeds
a span. Greetings and speaker tags lower the evidence required. A bounded pass joins initials,
particles and company suffixes. A speaker tag can recur within one document. There is no
cross-document speaker list.

## Prepare the model directory

Use a separate environment with the SDK and Python 3.12. In `trusthub-sdk/` install the optional
runtime and fetch these six public files before going offline. The Hugging Face CLI is needed
only for this preparation step. Keep the downloaded files outside the checkout.

```sh
python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3 numpy==2.3.5 huggingface_hub
hf download jkomyno/minilmv2-l6-h384-ner-en-it-q8 tokenizer.json onnx/model_quantized.onnx --revision 61dd72a5cac8e8d3e2702b57cba8154a8720c2af --local-dir ../../models/finance
hf download onnx-community/bert-small-pii-detection-ONNX tokenizer.json onnx/model_int8.onnx --revision 6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c --local-dir ../../models/uncased
hf download sheltron-ai/privacy-filter-ettin-32m tokenizer.json onnx/model_quantized.onnx --revision 4a7b43147d2127e989d7e1a436becd605c98a417 --local-dir ../../models/privacy
```

Model cards and declared weight licenses at the pinned revisions

- [MiniLMv2 finance NER, jkomyno](https://huggingface.co/jkomyno/minilmv2-l6-h384-ner-en-it-q8/tree/61dd72a5cac8e8d3e2702b57cba8154a8720c2af) (MIT)
- [BERT-small PII, ONNX Community](https://huggingface.co/onnx-community/bert-small-pii-detection-ONNX/tree/6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c) ([Gravitee source](https://huggingface.co/gravitee-io/bert-small-pii-detection), Apache 2.0)
- [Privacy Filter Ettin 32M, Sheltron AI](https://huggingface.co/sheltron-ai/privacy-filter-ettin-32m/tree/4a7b43147d2127e989d7e1a436becd605c98a417) (Apache 2.0)

No model files are included here. The six files total 102,461,281 bytes. The resolver reads local
bytes, checks each SHA-256 against `MODELS` and constructs CPU sessions. It does not use a hub
client, request remote model code or initiate downloads. Missing files, bad checksums or
inference errors raise `VaultResolverError`. There is no fallback that drops a model.

## Reproduce the score

Use synthetic documents. Run from `trusthub-sdk/` after installing the SDK in your environment.

```sh
python -m pytest -q tests/unit/vault/test_dialogue_names.py
python benchmarks/dialogue_names_cpu.py --models ../../models --corpus benchmarks/corpus/set_e.json --out result-e.json
```

The first pass calls the repository's `sensitive_values.measure` unchanged. It uses
`PatternResolver(EVERYTHING, strict=True)` and the new resolver. One warm-up call precedes
measurement. The second pass times `SemanticTokenizer(...).tokenize`, excluding model load,
vault creation and scoring. It also reconstructs offsets to check every occurrence of every
labeled name. Both passes use a fresh vault for each document.

## Public scores

The rules and model choices were developed on A–C. D and E were held out until the resolver
and the measurement script were fixed. These are single local runs on Windows, Core Ultra 9 275HX,
Python 3.12.14 and the versions above. Each ONNX session uses one intra-op and one inter-op thread.
The benchmark imported the original tokenizer, vault, pattern and scoring modules directly in an
isolated environment. Python socket connections were blocked by the test harness. This check
does not certify process-wide network isolation.

| Set | Documents | People | Organizations | Names | Fully covered letters and digits | Extra values, all kinds | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 120 | 161/161 | 24/24 | 185/185 | 185/185 | 270 | 35.77 |
| B | 120 | 160/160 | 18/18 | 178/178 | 178/178 | 290 | 36.13 |
| C | 80 | 105/105 | 41/42 | 146/147 | 146/147 | 200 | 38.16 |
| D | 80 | 102/103 | 47/48 | 149/151 | 145/151 | 215 | 35.18 |
| E | 100 | 139/140 | 57/59 | 196/199 | 193/199 | 209 | 34.24 |

The [published E baseline](results/sensitive_values_set_e.json) for strict patterns and
`qwen2.5:7b` found 195 of 199 names with 226 extra values. The local session did not rerun Qwen.
See [the complete E output](results/dialogue_names_e.json) for counts by kind and domain.

## Limitations

The official metric checks whether the entire original value remains visible. It can give credit
for a partial replacement. On E, three names stayed visible and three more had at least one
letter or digit left over. The stricter check including punctuation also covered 193/199.
Of the 209 unnecessary replacements, 24 were tagged as people and 35 as organizations.
The model can confuse roles, places, ordinary capitalized phrases and companies. It can miss
single names, identifiers inside mixed-format text and names in other languages. It focuses on
short English text. Dialogue cues are English-specific. Averages are for these corpora only.
Some documents took over 100 ms. Long inputs need multiple overlapping windows per encoder.
No guarantee of complete anonymization is implied.
