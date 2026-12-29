# A local span resolver for Trust Vault

`SpanLatticeResolver` suggests probable people, organizations and additional sensitive
fields. It is opt-in. It makes no network calls and has no new runtime dependencies.
Keep the ordinary patterns in the resolver list. They cover many identifiers that
the span model does not look for. For structured input, keep the appropriate field
resolver as well.

```python
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.span_lattice import SpanLatticeResolver

vault = TokenVault()
try:
    local = SpanLatticeResolver()
    tokenizer = SemanticTokenizer(vault, [PatternResolver(), local])
    masked = tokenizer.tokenize_text("Please call Rima Vestel tomorrow.")
    # Keep the vault open for as long as the values need to be restored.
finally:
    vault.close()
```

Use stricter rules or explicit field policies where required. The example uses the
same default pattern pass as the evaluation for issue #10. A missed value is still
visible. Never treat this score as authorization to transmit a document.

## How it works

The resolver reads visible words and separators with original string offsets.
It splits on record and sentence boundaries with a few abbreviation exceptions,
and limits a record to 96 words. For each possible name of up to six words it
builds features for case, length, neighboring roles, separators, and familiarity
in ordinary prose. Common vocabulary is evidence, never an exclusion list.
The training code removes labelled name words from the learned background list.
The hand-written English vocabulary can still overlap real names.

A path through a record consists of non-overlapping person and organization
segments and one-word background steps. The two kinds of name share part of a
linear score. A background step scores zero. Forward and backward sums in log
space give the probability mass of paths covering each word and crossing
each gap within a name. A gap with at least 0.05 mass can attach a weak initial
or particle. The resulting group needs a word with mass at least 0.15, or 0.19
for a singleton. The higher summed class mass supplies the type. The cutoffs
were chosen on the practice data and are not calibrated confidence scores.

Separately, the SDK's supplementary patterns propose dates, codes, amounts
and card fields. A regularized logistic classifier uses shape and nearby
context to prioritize matches. Labelled financial text, likely birth dates
and some identifier shapes have additional floors. A year before 2010 in
a calendar-like match is a coarse cue for a historical date. It can hide
ordinary dates and miss recent birth dates. Use the SDK's strict patterns
if all long numbers and dates must be hidden.

Only coefficients and the background vocabulary are cached. There is no
instruction interpreter. Separate records have independent name scores, though
the SDK's repetition logic and some supplementary field rules can use evidence
elsewhere in the document. Text in the same record can change a decision.

## Reproduce

Run in `trusthub-sdk` after installing the SDK and its development dependencies.

```sh
pytest tests/unit/vault
python benchmarks/span_lattice.py
```

The report uses the unmodified fixtures, sampling formula and literal metric
from [the existing test](fool_the_detector.py) with the opt-in resolver in
the second slot. Input consists of the invented documents in A through D.
The concatenated sample is a development check. **35 of its 40 records are
from sets used to fit the model.** The other report covers D in full,
including its ten unlabelled documents. D was excluded from both fits and
from cutoff selection for this submission. D is public practice data and
was previously available during separate work on issue #9. Set E is excluded.

Each cell below uses a fresh vault per document. “Kept” intersects the two
sets of hidden (document position, label position) pairs. A newly hidden
label cannot replace a lost one. The complete check requires token coverage
of every non-whitespace character of every occurrence of the label. It also
verifies the exact round trip for these practice records, which do not
trigger the SDK's removal of unseen marks.

| Sample | Basic patterns alone | Hidden with resolver | Complete | Extra values | Extra nonspace characters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed 40 | 103/191 | 187/191 | 180/191 | 37 | 365 |
| All 80 in D | 200/429 | 404/429 | 382/429 | 112 | 1,087 |

Across each of the five supplied variations the mixed sample kept 187/187
literal and 180/180 complete. D kept 404/404 and 382/382. The extra counts
were unchanged across these fixtures. The extra-value count uses
[sensitive_values.measure](sensitive_values.py), which allows substring
matches. The character count also includes covered characters outside
labelled ranges. **Nine of ten** unlabelled documents in D were changed.
The negative records contain lookalikes such as ordinary codes. This is a
substantial limitation for users who need those values to stay readable.

The published Qwen reference with 243 labels has a different denominator.
I did not run Qwen on these identical records. Only the maintainers can
establish the comparative prize criteria on their private data.

## Refit or leave out a practice set

The optional trainer uses NumPy and SciPy. I used CPython 3.11.1, NumPy
2.4.6 and SciPy 1.17.1 with one BLAS thread. Choose unused output paths.
The trainer does not replace the package's weights. Floating-point
optimizers can produce slightly different weights on different systems.

```sh
python benchmarks/train_span_lattice.py fitted.json
python benchmarks/train_span_lattice.py without-a.json --omit a
python benchmarks/train_span_lattice.py without-b.json --omit b
python benchmarks/train_span_lattice.py without-c.json --omit c
```

The first command fits on A, B and C plus the invented examples in the
trainer. The name fit includes recased copies. Features occurring fewer
than six times are dropped. The objective is the sum of log partition
functions minus labelled scores plus an L2 penalty. Overlapping labels
prefer longer spans. Segment boundaries, punctuation and length limits
leave 30 of 1,716 name annotations across the recased examples without a
matching candidate. They supply no positive term in the objective.
The field fit labels the residue of broad matches after subtracting the
ordinary pattern pass. Any overlap of that residue with a label counts as
positive. This is a weak training signal, especially for partial values.

Each remaining command excludes a whole set from both fits and scores
the left-out set. These are development diagnostics. They influenced
feature and cutoff choices.

| Omitted | Hidden | Complete | Extra values | Extra characters | Unlabelled docs changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 409/419 | 392/419 | 169 | 1,599 | 17/18 |
| B | 366/390 | 346/390 | 193 | 1,867 | 16/18 |
| C | 416/439 | 399/439 | 78 | 768 | 7/10 |

Short single names, name-like headings, incomplete addresses and uncommon
punctuation can all cause mistakes. Some multiword organizations lose only
their last words to the mask, leaving the first word readable. The English
practice data do not establish coverage in other languages or scripts.

## Provenance

Codex wrote and checked this implementation, additional invented examples,
training and evaluation code, documentation and tests. The fitted parameters
come from the sources described here. No external model or name directory
is needed. The existing defaults and the earlier independent entry for #9
are unchanged.
