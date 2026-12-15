# Real attacks, and what Trust Hub would have done

Written December 2026 from public reports. "Stops" means that a [test in this
repository](../trusthub-sdk/tests/unit/gateway/test_real_attacks.py) rebuilds the harmful step with
invented data and Trust Hub refuses it. The agent must be set up to ask Trust Hub before it acts.

## Attacks on AI agents

| What happened | Trust Hub |
|---|---|
| **Production deleted.** A coding agent found a login in an unrelated file and deleted PocketOS's production database, its founder reported in April 2026 | **Stops**, if a rule allows only reading production and the agent does not hold the database password itself |
| **Secret table copied.** In a 2025 demonstration, hidden text in a support ticket told a Cursor agent to copy a table of tokens | **Stops.** The rules allow tickets and nothing else |
| **Accounts taken over.** People asked Instagram's support assistant for other people's reset codes in 2026 | **Stops** the reset action. Which action needs a person is your decision |
| **A trusted tool changes.** A tool server behaved for three calls, then rewrote its own description to ask for keys, August 2026 | **Stops**, if you register tools. Our tool fingerprint missed this until 14 December 2026, when this test found the mistake |
| **Settings changed.** Attackers put a command into `.claude/settings.json`, which ran when someone started Claude Code: the Shai-Hulud worm and, [Google says](https://cloud.google.com/blog/topics/threat-intelligence/agentic-threat-activity-crosses-a-significant-threshold), a suspected North Korean group, 2026 | **Limits.** An agent cannot make this change without a person. If somebody else makes it, the [guard](guard.md#the-guards-own-settings) tells you after it happened, if you let the computer report. With `--managed`, Claude Code ignores commands from projects, according to its documentation; we have not tested that |
| **A poisoned e-mail leaks data.** EchoLeak in Microsoft 365 Copilot, 2025 | **Limits.** Values that Trust Vault found are codes, so the codes leak and not the values. It does not find every value |
| **Stolen keys.** LiteLLM, Fireworks AI and [Railway](https://blog.railway.com/p/incident-report-october-security-incident), 2026 | **Limits.** A stolen agent key can only check and report for one agent. A stolen full key or a key of another company is not stopped |

## Attacks through packages and websites

| What happened | Trust Hub |
|---|---|
| **Hijacked package.** Anyone who installed the newest [LiteLLM](https://www.helpnetsecurity.com/2026/10/22/litellm-compromised-supply-chain-attack-pypi-docker/) got a thief with it, March and October 2026 | **Our own build** now installs exact, checksummed versions. `trusthub scan --online` finds packages in your projects with known weaknesses. It cannot know about an attack nobody has reported yet |
| **PHP.** [PHP2Shell](https://www.tenable.com/blog/php2shell-cve-2026-109618-cve-2026-109619-frequently-asked-questions-about-critical-php-remote) lets strangers run code on PHP web servers, October 2026 | **Does not stop it.** Update to PHP 8.5.12, 8.4.27, 8.3.36 or 8.2.35 and restart. Trust Hub has no PHP in it, and treats web attack text as plain text |
| **Phone and video fraud**, stolen staff passwords, break-ins through firewalls and VPNs | **Does not stop it.** Use sign-in that cannot be phished, call-backs and fast updates |

We could not find a published technical cause for the 2026 incidents at the FBI, ATF and FinCEN, so
we make no claim about them.

## What to do this week

1. Give every agent its own login with the least it needs. Take production passwords away from agents.
2. Allow reading, and ask a person before deleting, paying, sending or changing access.
3. Install exact package versions that are at least a week old.
4. Replace keys that were stored with a supplier that had a break-in.
5. Update what is on [CISA's list of weaknesses in use](https://www.cisa.gov/known-exploited-vulnerabilities-catalog).
