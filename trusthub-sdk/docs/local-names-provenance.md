# Model provenance and licence

This candidate downloads no weights at install or import time. The user fetches two files
once; the resolver checks their SHA-256 digests before loading them.

## Upstream

- Repository: <https://huggingface.co/Horizon-Labs/pii-redactor-base>
- Pinned revision: `7f191a76e1365a9a54df1b617339835ff7e382d2`
- Licence (model repo and `LICENSE` file): **Apache-2.0**. The model card says the model
  is ungated and "trained only on permissively licensed data".
- Backbone: `jhu-clsp/mmBERT-base` (MIT), per the model card.
- Training data (model card): ai4privacy/pii-masking-openpii-1.5m and
  nvidia/Nemotron-PII (CC-BY-4.0), Gretel PII masking EN v1 (Apache-2.0). The card asks
  that the attribution notice for the CC-BY-4.0 data be kept when redistributing
  derivatives. We redistribute no weights. Keep `model/README.md` and `model/LICENSE`
  with any redistribution.
- Source code/data for the model: <https://github.com/horizon-ai-labs/agent-io-guards>.

The downloaded model card was saved as `model/README.md` (`be13becf…c24ebe`, 13,799 B);
the upstream `LICENSE` was saved as `model/LICENSE` (`cfc7749b…523d30`, 11,358 B).
I did not independently audit the training data: these statements are quoted from the
card.

## Files used at runtime

Downloaded 2026-12-16 from the pinned revision via hf-mirror.com because huggingface.co
timed out on this network. The SHA-256 values agree with the pins published in PR #33.

| file | bytes | SHA-256 |
|---|---:|---|
| `tokenizer.json` | 34,363,288 | `ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e` |
| `onnx/model_quantized.onnx` | 641,300,235 | `ceaeb170adb26d595d9061fe6be8a63239dd5bbffd23bb135ebd308ea8ceac35` |
| `config.json` (reference only; not loaded) | 4,759 | `45b2fbde495ed4232caa73ecf10363dbf324de5927b1cbad693649f8e12fe17d` |

`config.json` supplies the 59-label map used here: 41/42 = B-/I-PERSON, 35/36 =
B-/I-ORGANIZATION (O is 0). Other labels are not used by this resolver.

## Code originality

The resolver code in `trusthub-sdk/src/trusthub/vault/local_names.py` and its tests were
written in this workspace as a rewrite. I read the public PR #33 diff for the label ids,
the pinned digests and the general word-joining/threshold idea (0.02 seed / 0.002
continuation, chosen on sets A–C there), and the model card for the label map. My
aggregation has a different break-word list; my first draft also omitted the start
position, which the new tests caught. On top of the names I added the strict-rule and
context-rule layer. I did not copy the PR's source file wholesale; `candidate_resolver.py`
in the experiment folder shows the first, simpler version.

## Benchmark files

`benchmarks/corpus/set_e.json` and the set A–D files are Repository test data, not
redistributed in this bundle. Results are in `../results/`. The qwen2.5:7b comparison
numbers are from the repository's `benchmarks/results/sensitive_values_set_e.json` and
`fool_the_detector.json`; I did not rerun the 7B model (Ollama is not installed here).
