# Test documents

500 invented documents with 2,180 labelled sensitive values. Some in every set hold only
look-alikes, such as order numbers and part numbers.

| Set | Documents | Values | Use |
|---|---|---|---|
| `set_a.json` | 120 | 419 | Practice: benefits, courts, hospitals, bank chat, payroll, purchasing, developer text |
| `set_b.json` | 120 | 390 | An earlier exam, for a first version of the patterns. Now practice |
| `set_c.json` | 80 | 439 | Practice: SSNs, cards, passports, banking, birth dates, customers, vendors, legal |
| `set_d.json` | 80 | 429 | The same subjects. An earlier exam, now practice |
| `set_e.json` | 100 | 503 | **The exam.** The same subjects. Written after the patterns were improved on A, C and D. Run again after later fixes that its results did not prompt: 497 of 503 each time with name lists |

They were written by a separate AI agent that was not shown Trust Vault's code or patterns, then
checked by script. That agent knew which subjects to cover. Labels are one author's judgement and
have not been reviewed by a second person.

If you use set E to improve a pattern, it stops being a fair test: add new documents instead.

Nobody in these files is real. `<join>` marks where an invented key was split, so that secret
scanners do not report it. The benchmark removes the marker.

## Detect names without a directory

From `trusthub-sdk`, run this on a practice set.

```sh
python benchmarks/sensitive_values.py benchmarks/corpus/set_a.json --local-names
```

Compare `strict_only` with `strict_and_local_names`. Both run strict patterns, including amounts.
Only the latter adds `LocalNameResolver`. Neither receives the names used by the directory
baselines. Add the PERSON and ORG counts for name coverage. Check `hidden_needlessly` for extra
values and `mean_ms` for average time per document. A partly hidden name can count as hidden
because the benchmark looks for the whole string.

To opt in for text, pass the resolver alongside your other resolvers.

```python
from trusthub.vault import LocalNameResolver, PatternResolver, SemanticTokenizer, TokenVault

vault = TokenVault()
tokenizer = SemanticTokenizer(vault, [PatternResolver(strict=True), LocalNameResolver()])
text = tokenizer.tokenize_text("Please ask Zola Meiriel about Fernleaf & Farrow.")
```

It uses word shapes and nearby cues in English notes, messages and forms. In pasted records
it also looks at explicit keys and column headings. For example, in
`given_name,org\nlu,everpine`, the header distinguishes a person from a company, even though
both names are lowercase. The original offsets are preserved.

This is a text heuristic. It can miss isolated names and mistake places or headings for names.
It does not decode escaped strings, percent encoding, or quoted cells that span multiple lines.
Keep using known values and field resolvers where available. The resolver does not implement
structured field classification or change the default configuration.
