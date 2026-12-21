# Optional CPU name resolver

This experiment adds an English PERSON/ORG resolver. It leaves the SDK defaults,
public exports, dependency list and existing benchmark untouched. The resolver
uses a three-state averaged structured perceptron, Viterbi decoding and
features for word shapes, adjacent words, headings and local lexical context.
Training excludes labelled tokens from the context vocabulary. It uses
invented benchmark documents only. No inference service, customer list,
pretrained neural model or accelerator is involved.

## Reproduce from the repository root

The reference checkout is `71f765ceba545b00b87144781ff46b342a8d1c32`.
After applying the patch, run these commands in PowerShell with Python 3.12
and an internet connection for initial SDK installation and the dictionary
download. The temporary folder keeps all generated artifacts out of the repo.

```powershell
$run = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $run | Out-Null
Set-Location trusthub-sdk
python -m venv "$run/venv"
$py = "$run/venv/Scripts/python.exe"
& $py -m pip install -e .
if ($LASTEXITCODE) { throw 'SDK install failed' }
$wn = "$run/wordnet.zip"
Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip' -OutFile $wn
if ((Get-FileHash -LiteralPath $wn -Algorithm SHA256).Hash -ne 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59') { throw 'Unexpected WordNet content' }
& $py -m unittest discover -s tests/unit -p test_context_names.py
if ($LASTEXITCODE) { throw 'Resolver tests failed' }
& $py -X utf8 benchmarks/evaluate_names.py --wordnet $wn --train abcd --test e --epochs 7 --bias 65 --save "$run/names.json"
if ($LASTEXITCODE) { throw 'Training or evaluation failed' }
& $py -c 'import sys, pathlib; from trusthub.vault.context_names import ContextNameResolver; m = ContextNameResolver.from_file(*map(pathlib.Path, sys.argv[1:])); print(len(m.weights), m.bias)' "$run/names.json" $wn
Write-Output $run
```

Use the original [WordNet 3.0 archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml)
as downloaded, including its license. The resolver verifies the same SHA-256
digest before reading it. Review the [Princeton terms](https://wordnet.princeton.edu/license-and-commercial-use)
before redistributing any dictionary data. No corpus, weights or dictionary
is bundled with this change.

After setup all fitting and evaluation run locally. The trainer uses seed 41.
It saves JSON with version, ordinary vocabulary, bias and weights. The reader
also needs the same WordNet archive. Use only trusted local files. Pass the
returned model explicitly after `PatternResolver(EVERYTHING, strict=True)`
in the resolver list for `SemanticTokenizer`, as in `evaluate_names.py`.
For a separate synthetic assessment, add `--holdout PATH` pointing to a
labelled JSON array in the same format. That file replaces the test set.
Keep the training data disjoint and the parameters fixed.

## Interpretation

The first output line reports fit time and feature count. The next line
contains JSON from the unmodified `sensitive_values.measure()`, with timing
and additional coverage checks. Sum PERSON and ORG numerators and denominators
for combined recall. The benchmark checks that a labelled literal is no
longer visible, so partial masking can score a hit. `full_name_occurrences`
checks every alphanumeric character of each occurrence, including repeats.
`hidden_needlessly` includes strict pattern results for all categories.
`wall_ms_per_doc` includes the public scoring loop and excludes training,
lexicon loading and the additional character-level audit.

Treat incomplete masking as a limitation. The experiment is opt-in and
does not provide a guarantee that sensitive text is fully covered.
