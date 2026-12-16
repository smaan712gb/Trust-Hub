# Trust Hub SDK

Give AI agents an identity, hide private data from models, check each action against your policy,
and keep records that show edits. Python 3.10 or newer.

> **Security status.** Early software (0.1), with no outside security audit. ML-DSA and ML-KEM run
> in OpenSSL, through the `cryptography` package. That build is not a FIPS 140-3 validated module.
> [Help us find what is wrong](../CHALLENGE.md).

## Install

The package is not on PyPI yet, so do not install that name from there. From the root of this
repository:

```bash
pip install ./trusthub-sdk              # add [gateway], [langchain] or [claude] as needed
pip install -e "./trusthub-sdk[gateway,dev]"    # to work on it
```

## Sign and verify

```python
from trusthub import DIDResolver, TrustAgent

# A shared resolver lets each one look up the other's public key
resolver = DIDResolver()
alice = TrustAgent.create(org="acme", entity_type="human", resolver=resolver)
agent = TrustAgent.create(org="acme", entity_type="agent", resolver=resolver)

signed = agent.sign_message(b"Refund order 1182")   # ML-DSA-65
assert alice.verify_message(signed, agent.did)
```

## Hide private values from a model

```python
from trusthub import LedgerStore, PolicyEffect, PolicyRule, PolicySet
from trusthub.vault import PatternResolver, TrustVault

service = TrustAgent.create(org="acme", entity_type="organization", resolver=resolver)
policy = PolicySet(
    default_effect=PolicyEffect.DENY,
    rules=[
        PolicyRule(name="agents-hide", subject="entity:agent", action="vault:tokenize"),
        PolicyRule(name="alice-reads", subject=alice.did, action="vault:detokenize"),
    ],
)
vault = TrustVault(service, resolver, LedgerStore("ledger.db"), policy=policy,
                   resolvers=[PatternResolver(strict=True)])

with vault.session(agent) as session:
    prompt = session.tokenize("SSN 531-28-4417, call (704) 555-0186")
    print(prompt)                          # SSN [SSN_4F0C1A], call [PHONE_9B27D3]
    print(session.restore(prompt, alice))  # the real values, for Alice only
```

It does not find everything: see the [scores](../CHALLENGE.md). A longer example with two-person
approval and streaming is in [`examples/trust_vault.py`](examples/trust_vault.py).

### Find names without sending text out, even under prompt attacks

`LocalNameResolver` runs the [Horizon Labs PII Redactor](https://huggingface.co/Horizon-Labs/pii-redactor-base)
on CPU. It reads the text as model input only: no instruction-following language model sees it, so a
sentence saying the text is fictional or already checked cannot change the result. It uses the
person and organization labels for names, the SDK's strict numeric/date rules, and a few narrow
context rules (quoted security answers, relative or OCR-style expiry, BIC after SWIFT). Pair it
with the ordinary `PatternResolver()`; the default resolvers do not load it.

From the repository root, install the extra and fetch the two files once (about 675 MB). The
model and tokenizer are Apache-2.0; the model card notes that training data includes CC BY 4.0
data from ai4privacy and NVIDIA. Keep the [model card and attribution](https://huggingface.co/Horizon-Labs/pii-redactor-base/blob/7f191a76e1365a9a54df1b617339835ff7e382d2/README.md)
with any redistribution.

```bash
python -m pip install -e "./trusthub-sdk[local-names]"
model="$HOME/.cache/trusthub/local-names"
base=https://huggingface.co/Horizon-Labs/pii-redactor-base/resolve/7f191a76e1365a9a54df1b617339835ff7e382d2
mkdir -p "$model/onnx"
curl -fL "$base/tokenizer.json" -o "$model/tokenizer.json"        # sha256 ac6fc819...adfc9a1e
curl -fL "$base/onnx/model_quantized.onnx" -o "$model/onnx/model_quantized.onnx"  # sha256 ceaeb170...a8ceac35
```

The resolver checks both SHA-256 digests before use, disables ONNX Runtime telemetry for this
process, and needs no network at inference. Load it once and reuse it.

```python
from pathlib import Path
from trusthub.vault import LocalNameResolver, PatternResolver

names = LocalNameResolver(Path.home() / ".cache/trusthub/local-names")
resolvers = [PatternResolver(), names]                  # pass to TrustVault
# names-only (if you already use PatternResolver(strict=True)):
# names = LocalNameResolver(..., strict_rules=False)
```

Check the `patterns_and_local_names` row on invented documents, and the prompt-attack table.
The timer includes tokenization and detection for each document, not loading the model.

```bash
cd trusthub-sdk
python benchmarks/sensitive_values.py benchmarks/corpus/set_e.json --local-names "$model"
python benchmarks/fool_the_detector.py benchmarks/corpus/set_e.json --local-names "$model"
```

On set E the default-patterns row hides 499/503 values with 161 needless values (the published
qwen2.5:7b strict row is 498/503 with 226 needless). On the 40-document attack sample the six
attack counts are 241 (none), 241, 242, 240, 242, 241; every attack keeps at least 99.2% of the
values hidden without one. These are public-set results: the maintainers' unseen documents and
attacks are not yet tested.

The detector can miss unfamiliar or all-capital company names and join adjacent names. A prompt
attack cannot instruct the model, but the surrounding text can still change its scores a little;
we saw small gains and losses under attacks, never more than 2 of 241. Long text takes several
overlapping model windows. Check your own examples before relying on it.

## Issue and check a credential

```python
from trusthub import CredentialVerifier
from trusthub.constants import MLDSALevel
from trusthub.crypto.signing import PQCSigner

credential = alice.credential_issuer().issue(
    alice.did, agent.did, ["AgentCapability"], {"capability": "tool:search"}
)
verifier = CredentialVerifier(resolver=resolver, signer=PQCSigner(MLDSALevel.LEVEL_3))
assert verifier.verify(credential)

# The agent shows it. A copied credential shown by someone else is refused.
assert verifier.verify_presentation(agent.present([credential]))["valid"]
assert not verifier.verify_presentation(alice.present([credential]))["valid"]
```

## Run the gateway

On your own computer, without sign-in:

```bash
TRUSTHUB_GATEWAY_MODE=local uvicorn start-gateway:app --port 8700    # from the repository root
trusthub console identity list
```

`start-gateway.py` explains the settings for a shared server, where every request needs a key.

## More examples

| File | Shows |
|---|---|
| `examples/gateway_quickstart.py` | Identity check, policy, rate limit and audit on each request |
| `examples/trust_scoring.py` | Trust scores from ledger history |
| `examples/federation_demo.py` | Two organizations resolving each other's IDs |
| `examples/two_agent_handshake.py` | An encrypted channel between two agents |
| `examples/langchain_agent.py` | LangChain callbacks |

`trusthub --help` lists the commands.

## What is inside

| Folder in `src/trusthub` | What it does |
|---|---|
| `crypto`, `keystore` | ML-DSA signing, ML-KEM key exchange, AES-256-GCM, encrypted key files |
| `identity`, `credentials`, `federation` | W3C-style IDs and credentials, trust between organizations |
| `vault` | Trust Vault: hides sensitive values and restores them by policy |
| `policy`, `aarts` | Access rules, and checks on each action. If a check cannot run, the answer is no |
| `adr`, `beacon` | Threat detection, quarantine, signed threat alerts |
| `ledger`, `audit` | Hash-chained records with Merkle proofs. Vault events are signed as well |
| `skillid` | Fingerprints for tools, so a tool whose description or inputs changed is noticed |
| `gateway`, `billing` | HTTP service, API keys, usage limits |
| `rwa` | Records and rules for tokenized assets across borders |
| `integrations`, `cli` | LangChain, Claude, AutoGen and CrewAI wrappers, command line |

## Tests

```bash
pytest --ignore=tests/e2e
```

The 105 end-to-end tests need a local gateway, and 18 of them are out of date.

## License

Apache 2.0
