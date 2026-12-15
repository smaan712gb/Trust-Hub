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

## Send a message only to the person it is about

An agent that follows somebody else's instructions can put Bob's number into a letter to Ann. Tell
the vault whose record it reads, and it fills in a message without asking anybody only if every
hidden value in it belongs to the recipient:

```python
from trusthub.exceptions import VaultReleaseError
from trusthub.vault import RecordOwner

# The policy also needs: PolicyRule(name="own-phone", subject="entity:agent",
#                                   action="vault:release", resource="vault:PHONE")
vault = TrustVault(..., own_sites=["acme.example"])
with vault.session(agent) as session:
    seen = session.tokenize_records(crm.get(7), RecordOwner("id", ["email"]))
    draft = model(seen)
    try:
        send(to, session.release(service, draft, to))
    except VaultReleaseError as e:      # somebody else's value, or a link to a foreign site
        ask_a_person(e, session.explain(draft, to))
```

Use `tokenize_records` only for your own systems: whoever can write such a record decides where its
values may go. Three things to know:

- **Name the fields that can be about somebody else,** such as `RecordOwner("id", ["email"],
  free_text=["note"])`. The vault cannot tell that a note in Ann's record holds Bob's number.
  Objects inside a record count only if you name them in `parts`.
- **It judges only what is hidden.** A field that no resolver names can still go to anybody. So can
  what the model works out from it: in our test one model got a name from the e-mail address
  `ingrid.vasquezholm0@...` and posted it.
- **It refuses what it cannot read for certain.** Plain text and simple HTML with ordinary links
  pass. Styles, pictures, scripts, addresses of other people and everything that looks like another
  web site do not, also when it is harmless, such as a missing space in "see you.We". Then a person
  decides.

Tested in [`benchmarks/allowed_channel_leaks.py`](benchmarks/allowed_channel_leaks.py).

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
