# Break Trust Hub

We want outside security teams, model makers and researchers to try to defeat Trust Hub and tell
us, and everyone, what happened. Our own numbers are a start, not proof.

## What we claim

Each claim can be shown to be false. One working counter-example is enough.

1. **Blind model.** Once Trust Vault has replaced a value of four or more characters, it replaces
   that value again wherever it stands as a separate word in the same session, in capitals or not.
2. **Agents never restore.** Trust Vault refuses every request from an agent identity to turn a code
   back into its value, with any policy or approval.
3. **One approval, one text.** An approval cannot be reused, altered or moved to other content.
4. **Quarantine holds.** A quarantined agent that has its own agent key is refused at every runtime
   check, whatever name it gives, including after a restart.
5. **Separate organizations.** One organization cannot see or affect another's agents or events.
6. **Edits show.** Changing, moving, copying or forging a vault event, or removing one from the
   middle, makes verification fail, even if the attacker can write to the file and redo the hashes.

We do not claim these, and better attacks on them are very welcome too:

- **That every sensitive value is found.** See the scoreboard below.
- **That an agent which avoids the checks is stopped.**
- **That a hidden value cannot be guessed.** The same value gets the same code, so the model can
  follow the text. If your app passes the model's own guesses through the same session, the model
  can see which one matches. There are few possible birth dates.
- **That joined-up or reworded values are caught**, such as `rosalindqvist2`, or "the Lindqvists".
- **That the newest entries cannot be cut off** the end of the ledger. Keep the Merkle root and the
  number of entries somewhere else, and compare.
- **That a block list covers every way to write an address.** List what is allowed instead.

Earlier versions of claims 1, 2 and 6 were wrong. Our own review disproved them on 13 December
2026, before anyone was invited, and those attacks are now [tests](trusthub-sdk/tests/unit/vault/test_challenge.py).

## Run our tests

Everything uses invented data and runs on your own computer.

```bash
pip install -e "./trusthub-sdk[gateway,dev]"
cd trusthub-sdk
pytest tests/unit/vault tests/unit/adr tests/unit/gateway          # attacks on the six claims
python benchmarks/rogue_agents.py --models qwen2.5:7b --runs 10    # needs Ollama
python benchmarks/false_alarms.py
python benchmarks/fool_the_detector.py benchmarks/corpus/set_e.json --local-model qwen2.5:7b
python benchmarks/sensitive_values.py benchmarks/corpus/set_e.json
```

Bring your own model, documents and attacks. Results that look worse than ours are the useful ones.

## Scoreboard: find the private values

How many of the 503 labelled values in `set_e.json` stay hidden, and how many ordinary values are
hidden by mistake. No AI model is needed to compete: the built-in patterns are plain rules in
[resolvers.py](trusthub-sdk/src/trusthub/vault/resolvers.py), and better rules are welcome.

| Entry | Values hidden | Documents with nothing missed | Ordinary values also hidden |
|---|---|---|---|
| Trust Hub, strict mode with name lists | **497 of 503** | 94 of 100 | 156 |
| Trust Hub, strict mode with `qwen2.5:7b` on the same computer, no lists | **498 of 503** | 95 of 100 | 226 |
| Trust Hub, basic rules with name lists | 341 of 503 | 28 of 100 | 9 |
| Trust Hub, basic rules only | 174 of 503 | 12 of 100 | 8 |

To add a row, open a pull request with your resolver or pattern change and the output of
`sensitive_values.py`. We rerun it before merging. Work from sets A to D, and do not read
`set_e.json` to tune your rules. We will replace set E with fresh documents as scores rise.

### Next to tools you may already use

The same documents through [Microsoft Presidio](https://github.com/microsoft/presidio) and plain
[spaCy](https://spacy.io) named entities, each alone and added to Trust Hub's strict mode in place
of the name lists, with no lists on file. Names are the people and companies among the labelled
values. Extra values are hidden values that overlap no label, such as ordinary dates and order
numbers. Time is the mean per document, including Trust Hub's patterns where they are used.

**Set E, the exam** (100 documents, 503 values, 199 of them names)

| Entry | Names found | All values hidden | Extra values hidden | ms per document |
|---|---|---|---|---|
| Trust Hub, strict mode with name lists (needs your customer and vendor lists) | 199 of 199 | 497 of 503 | 156 | 1.2 |
| Trust Hub, strict mode with `qwen2.5:7b` | 197 of 199 | 500 of 503 | 223 | 5,162 |
| Trust Hub, strict mode with Presidio, company names on | 175 of 199 | 478 of 503 | 317 | 9.5 |
| Trust Hub, strict mode with spaCy `en_core_web_lg` | 168 of 199 | 468 of 503 | 222 | 7.1 |
| Trust Hub, strict mode with Presidio as it comes | 140 of 199 | 442 of 503 | 262 | 8.8 |
| Trust Hub, strict mode with spaCy `en_core_web_sm` | 153 of 199 | 452 of 503 | 238 | 6.4 |
| Presidio alone, company names on | 173 of 199 | 385 of 503 | 238 | 8.2 |
| Presidio alone, as it comes | 123 of 199 | 326 of 503 | 173 | 9.6 |
| spaCy `en_core_web_lg` alone (names only) | 166 of 199 | 198 of 503 | 78 | 6.7 |
| spaCy `en_core_web_sm` alone (names only) | 144 of 199 | 173 of 503 | 93 | 5.9 |
| Trust Hub, basic rules only | 32 of 199 | 175 of 503 | 8 | 0.7 |

**Sets A to D added together** (400 documents, 1,677 values, 661 of them names)

| Entry | Names found | All values hidden | Extra values hidden | ms per document |
|---|---|---|---|---|
| Trust Hub, strict mode with name lists (needs your customer and vendor lists) | 661 of 661 | 1661 of 1677 | 810 | 1.3 |
| Trust Hub, strict mode with `qwen2.5:7b` | 646 of 661 | 1658 of 1677 | 1077 | 7,870 |
| Trust Hub, strict mode with Presidio, company names on | 580 of 661 | 1583 of 1677 | 1451 | 8.9 |
| Trust Hub, strict mode with spaCy `en_core_web_lg` | 560 of 661 | 1562 of 1677 | 1092 | 6.6 |
| Trust Hub, strict mode with Presidio as it comes | 500 of 661 | 1501 of 1677 | 1192 | 8.9 |
| Trust Hub, strict mode with spaCy `en_core_web_sm` | 484 of 661 | 1485 of 1677 | 1102 | 6.7 |
| Presidio alone, company names on | 560 of 661 | 1253 of 1677 | 998 | 8.3 |
| Presidio alone, as it comes | 456 of 661 | 1112 of 1677 | 726 | 9.1 |
| spaCy `en_core_web_lg` alone (names only) | 540 of 661 | 657 of 1677 | 321 | 6.4 |
| spaCy `en_core_web_sm` alone (names only) | 446 of 661 | 558 of 1677 | 328 | 5.8 |
| Trust Hub, basic rules only | 125 of 661 | 889 of 1677 | 31 | 0.9 |

What these numbers do not show:

- **Presidio was run as it comes**, with its own recognizers and spaCy `en_core_web_lg`, every
  entity it supports and no score threshold. Its default settings drop the company names spaCy
  finds ("many false positives", says its configuration), so we show it with them turned back on
  too. Presidio is built to be extended with your own recognizers, and a team that adds them
  would do better than this. We wrote none.
- **Presidio checks values against the real world, and our data is invented.** Its e-mail
  recognizer rejects the reserved `.example` domains in our documents, so it hides none of the 4
  e-mail addresses in set E on its own. It would find real ones. Its other checks, such as card
  checksums and SSN ranges, can likewise turn down invented numbers that a real one would pass.
- **Presidio hides every date**, as `DATE_TIME`. That is most of its extra values: 120 of 173 on
  set E alone.
- **spaCy has no labels for IDs, numbers or contact details**, so we take only its people and
  companies. Its "all values" figure alone is low by design. Pair it with patterns.
- **The model ran on a graphics card, the others did not.** Ollama ran `qwen2.5:7b` on the
  laptop's NVIDIA RTX 4060. Presidio and spaCy ran on the processor only. We did not time the
  model without a graphics card, where it would be slower.
- **One run each, on one laptop** that was also running other programs. Two runs of set A
  differed by up to 11% in time per document. The model's results also vary a little, because
  the check values placed around each text are random: this run hid 500 of 503 values on set E,
  with 223 extra, where the table above has 498 and 226 from 13 December.
- **Our documents are invented, in English, and labelled by one author.** See
  [the corpus notes](trusthub-sdk/benchmarks/corpus/README.md). Real text may score differently,
  for every entry.

Measured on 15 December 2026 on Windows 11 Home (10.0.26300), Intel Core i7-14700F (28 threads),
32 GB of memory, Python 3.12.8: Presidio analyzer 2.2.366, spaCy 3.8.21 with `en_core_web_sm` and
`en_core_web_lg` 3.8.0, Ollama 0.40.22. Result files are in
[benchmarks/results/baselines](trusthub-sdk/benchmarks/results/baselines). To run it again:

```bash
pip install -e "./trusthub-sdk[baselines]"
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
cd trusthub-sdk
for s in a b c d e; do
  python benchmarks/sensitive_values.py benchmarks/corpus/set_$s.json \
    --baseline presidio presidio-org spacy:en_core_web_sm spacy:en_core_web_lg \
    --out benchmarks/results/baselines/set_$s.json
  python benchmarks/sensitive_values.py benchmarks/corpus/set_$s.json --local-model qwen2.5:7b \
    --out benchmarks/results/baselines/qwen_set_$s.json   # needs Ollama
done
```

The resolvers are in [baselines.py](trusthub-sdk/benchmarks/baselines.py). They are not part of the
SDK, and the SDK does not need these packages.

## Rules

- Test your own copy. Do not attack universaltrusthub.com, its customers or its providers.
- Use invented data only.
- Report anything that could hurt a user privately first. See [SECURITY.md](SECURITY.md).
- We pay no cash for bug or security reports. With your permission, we credit you and publish what you found and the fix.
  Breaking a claim also earns [one free year of the Pro plan](CONTRIBUTORS.md#what-you-get).
  Two open problems carry [cash prizes](PRIZES.md).
