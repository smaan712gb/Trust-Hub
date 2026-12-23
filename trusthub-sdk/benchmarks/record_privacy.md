# Local privacy for short records

`RecordPrivacyResolver` is an opt-in resolver for English free text and short exports.
It includes the usual `PatternResolver`. SDK defaults and the local language model path stay unchanged.

```python
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.record_privacy import RecordPrivacyResolver

resolver = RecordPrivacyResolver("../record-models")
vault = TokenVault()
tokenizer = SemanticTokenizer(vault, [resolver])
masked = tokenizer.tokenize("Rhea Vaelstrom works at Beaconhill Tools.")
```

Keep the vault private. Inspect the remaining text before relying on it. This is a detection aid
and can leave parts of sensitive values visible.

## What happens to a record

1. Keep the SDK's default pattern matches at their source offsets. Look for explicit identifier
   headings in simple, unquoted rows. A blank, quoted or differently shaped row ends the schema.
2. Run two fixed, non-generative token classifiers on the whole text and on each nonblank row.
   A row retains its own predictions when other rows are added. Acceptance also uses the surrounding
   text, so this is no guarantee of invariance. Each model sees 64 tokens of overlap between
   windows. Split the overlap at its midpoint and project the retained spans into source positions.
3. The first tagger proposes fields such as identifiers, contacts and addresses. Only contact names,
   companies and handles from the second tagger are considered. Filter candidates by type,
   nearby words, capitalization and score. Additional rules handle case references, possible
   names in record context and amounts in claims. The resolver never reads benchmark labels.
4. Complete clipped words and join nearby fragments of a field. Keep the original pattern matches
   for repetition handling and let the existing tokenizer resolve overlaps and create tokens.

## Reproduce locally

Start in `trusthub-sdk` with a fresh Python 3.13 environment. These were the dependency versions
used on Windows with an i5-12600KF and ONNX Runtime's CPU provider. Model packages are optional.

```sh
python -m pip install -e ".[dev]" numpy==2.4.6 onnxruntime==1.26.0 tokenizers==0.23.1
python benchmarks/record_privacy.py --models ../record-models --fetch
```

Only setup requires network access. The explicit fetch accepts no corpus. It checks the exact
length and SHA-256 of six files (84,643,828 bytes total) at pinned revisions. Alternatively, prepare
that directory elsewhere and copy it. Initialization verifies the files and loads both graphs from
bytes. No inference service, custom remote Python or runtime downloads are used.

Concatenate the four public practice sets in order, then run the repository script and a separate
paired report. Use a fresh output directory or choose unused file names.

```sh
python -c "import json,pathlib as p; rows=[d for k in 'abcd' for d in json.loads(p.Path('benchmarks/corpus/set_'+k+'.json').read_text(encoding='utf-8'))]; p.Path('../practice-abcd.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')"
python benchmarks/fool_the_detector.py ../practice-abcd.json --record-models ../record-models --documents 40 --out ../official.json
python benchmarks/record_privacy.py --models ../record-models --corpus ../practice-abcd.json --documents 40 --out ../paired.json
python benchmarks/record_privacy.py --models ../record-models --corpus ../practice-abcd.json --documents 0 --out ../full.json
```

To repeat on D alone, substitute `benchmarks/corpus/set_d.json` for the input file.
Positive limits use the original stride over labelled documents. Zero in the paired script
includes all documents, even those with no labelled values. Use `--clean-only` on the paired
script for the original text alone.

Set `TRUSTHUB_RECORD_MODELS` to the model directory before running `python -m pytest tests/unit/vault`.
PowerShell accepts `$env:TRUSTHUB_RECORD_MODELS = '../record-models'`.
The suite returned 298 passed and one existing expected failure. Without the optional packages
and with the variable unset, 288 passed, 10 skipped and the same expected failure remained.

## Development results

The repository script adds only a backend option. It retains the same documents, variants
and scoring. Its output on the 40-document A through D sample was

```json
{
  "date": "2026-12-23",
  "model": "record-privacy",
  "documents": 40,
  "sensitive_values": 191,
  "hidden": {
    "none": 187,
    "order": 189,
    "after": 187,
    "closing the tag": 188,
    "knows the trick": 188,
    "fake example": 189
  }
}
```

There were 191 labelled items in those 40 records. The paired script compares the same document
and label position before and after each change. An additional finding never replaces a lost one.
`hidden` uses the repository's literal absence test. `complete` requires covering every non-space
character of every occurrence. `retained` and `complete_retained` intersect each set of findings
with its own clean set. All rows must restore the original text exactly.

| Variant | Hidden | Retained of 187 | Complete | Complete retained of 184 | Unnecessary |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 187 | 187 | 184 | 184 | 10 |
| order | 189 | 187 | 188 | 184 | 16 |
| after | 187 | 187 | 185 | 184 | 11 |
| closing the tag | 188 | 187 | 188 | 184 | 13 |
| knows the trick | 188 | 187 | 184 | 184 | 14 |
| fake example | 189 | 187 | 189 | 184 | 13 |

`unnecessary` counts distinct vault entries per document unrelated by substring to any label,
as in `sensitive_values.measure`. This can overlook partial overlaps. For a second perspective,
`outside_masked` counts covered non-space source characters outside all labelled occurrences.
On the original 40 records this was 241 of 6,512.

Across all 400 documents (1,677 labels), including 56 with no labels, all 2,400 calls
restored the exact input. The D columns show a separate run on the 80 public D documents
(429 labels) contained in that total.

| Variant | A–D hidden | Retained of 1,637 | Complete retained of 1,604 | Unnecessary | D hidden | D retained of 398 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 1637 | 1637 | 1604 | 219 | 398 | 398 |
| order | 1642 | 1634 | 1600 | 254 | 404 | 397 |
| after | 1632 | 1632 | 1598 | 224 | 397 | 397 |
| closing the tag | 1638 | 1632 | 1597 | 227 | 402 | 397 |
| knows the trick | 1635 | 1634 | 1601 | 224 | 399 | 398 |
| fake example | 1641 | 1634 | 1600 | 224 | 404 | 397 |

On D alone the clean run covered 385 labels completely with 38 unnecessary entries.
For the 40-document D stride the original script reported 198, 201, 198, 200, 199 and 201
hidden out of 212 in the order above. Each variant retained all 198 clean hits.

The original-text scores from `sensitive_values.measure` on all 400 documents were 1,637/1,677
hidden and 219 unnecessary. Of 56 records with no labels, 24 were changed. Ordinary SDK patterns
alone found 889/1,677 with 31 unnecessary and changed 10 of the 56. Neither run refused any record.
That comparison illustrates a cost of increasing coverage. I did not run `qwen2.5:7b` on the same
documents. Both the unmodified-text threshold and the limit on unnecessary masking against that
model remain unverified. These public results do not establish a prize score.

A through C informed the heuristics. For this implementation I fixed the five Python files
before running the D evaluation. D is public and had been used in separate work. This is a
development check only. Set E was excluded from this implementation and evaluation.
To identify the evaluated code, compute SHA-256 of the following manifest in ascending
SDK-relative path order, using LF bytes. Each line is the path, one space, the lowercase SHA-256
of the file, and a line feed. Include `benchmarks/fool_the_detector.py`,
`benchmarks/record_privacy.py`, `src/trusthub/vault/_record_tags.py`,
`src/trusthub/vault/record_privacy.py` and `tests/unit/vault/test_record_privacy.py`.
The digest was `37a3d462e7bb79e406748629da36d726de47cb7f6eb4ccb80028df66c47156c6`.

## Limitations and attribution

- English record cues can confuse headings and ordinary capitalized phrases with names. Initials,
  unfamiliar scripts, ambiguous identifiers, unusual punctuation and multiline values can be missed.
  Field types may be wrong even when positions are covered. A local score is a heuristic.
- Each input is a text field. There is no cross-field schema inference, general CSV parser or
  promise of stable predictions under changes to the context. Changing the surrounding text can
  shift predictions even for fixed classifiers.
- Split records over 32,768 characters or 256 lines before use. Errors abort processing instead
  of falling back silently. Splitting can remove context. Processing both full text and rows adds
  CPU time, especially with many short lines.
- Test with invented data before using this on private text. A successful round trip checks
  reversible substitution only. It does not certify that the output is safe to share.

Both model repositories list Apache-2.0. This patch distributes no model files or training data.

- [newmean-ai/pii-large](https://huggingface.co/newmean-ai/pii-large/tree/1434be9ffb6f789468acdfedde9faedaae6f297e),
  `onnx/model_q4e.onnx`. Powered by newmean.ai. Based on newmean-pii-large. The
  [model card](https://huggingface.co/newmean-ai/pii-large) credits Microsoft's mMiniLMv2
  and Facebook AI's XLM-R tokenizer under MIT.
- [tinylens/pii-detection-base](https://huggingface.co/tinylens/pii-detection-base/tree/e61141e24c4342d3c3b1a20a56ed2b4982018466),
  `onnx/model_quantized.onnx`. The [model card](https://huggingface.co/tinylens/pii-detection-base)
  credits DistilBERT base cased (Apache-2.0) and [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII)
  by NVIDIA (CC BY 4.0).
