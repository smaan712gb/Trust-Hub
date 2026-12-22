# RC1 H1-BALANCED installation

The H1-BALANCED runtime package is stored in this PR branch at
`trusthub-sdk/models/h1-balanced-rc1/trusthub-h1-balanced-rc1.tar.gz`. Pin the
full PR head commit SHA before downloading; do not use the mutable branch name.
The current PR head SHA is shown on [PR #34](https://github.com/smaan712gb/Trust-Hub/pull/34).

```bash
MODEL_REVISION='<full PR head commit SHA>'
MODEL_BASE="https://github.com/SamDevlab/Trust-Hub/raw/${MODEL_REVISION}/trusthub-sdk/models/h1-balanced-rc1"
curl -fsSL "${MODEL_BASE}/trusthub-h1-balanced-rc1.tar.gz" -o trusthub-h1-balanced-rc1.tar.gz
curl -fsSL "${MODEL_BASE}/SHA256SUMS" -o SHA256SUMS
sha256sum -c SHA256SUMS
mkdir -p h1-balanced
tar -xzf trusthub-h1-balanced-rc1.tar.gz -C h1-balanced
(cd h1-balanced/h1-balanced-rc1 && sha256sum -c SHA256SUMS)
```

The frozen H1 profile verifies `config.json`, `tokenizer.json`, and
`onnx/model_int8.onnx` against the artifact hashes in the archive model card.
The runtime profile name is `research-v13-h1-balanced`.

Install the SDK checkout at `MODEL_REVISION` and the local inference
dependencies in the same Python 3.12 environment:

```bash
python -m pip install -e trusthub-sdk
python -m pip install numpy==2.5.5 tokenizers==0.23.3 onnxruntime==1.32.0
```

Load H1 from the extracted package directory:

```python
from trusthub.vault.local_compact_names import LocalCompactNameResolver

h1 = LocalCompactNameResolver(
    "h1-balanced/h1-balanced-rc1",
    threads=2,
    artifact_profile="research-v13-h1-balanced",
)
```

For RC1, use H1 only as the candidate in `ReferencePreservingNameUnionResolver`
alongside the PR #34 reference resolver and the existing pattern resolver.
This package does not replace the reference detector or protections for other
sensitive categories. ONNX inference uses CPU and does not fetch model files
at runtime.
