"""Find unlisted person and company names with two local TinyLens token classifiers.

The cased model distinguishes typography; the smaller model also works on case-folded
messages. Fuse votes on source words, not subword IDs. The tokenizers disagree on splits.
No model is loaded by default. The caller supplies a directory of pinned data files.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# Apache-2.0. See benchmarks/paired_names.md for the upstream revisions.
_DIGESTS = {
    "small": {
        "tokenizer.json": "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        "model_quantized.onnx": "3e79aae5b09261f3508a938e43792ea47d0826004fe4bd8a8ac4ed31dca38b66",
    },
    "base": {
        "tokenizer.json": "1af4308a2c3bb1fa20bffc3c14b491ba070ecaa3f57f2418d1c386dd73f930ed",
        "model_quantized.onnx": "a0d9524db2ae3181945299c6ea497fd619a791be79643deabb7eb741153c8ef5",
    },
}


def _checked(directory: Path, size: str, filename: str) -> bytes:
    try:
        data = (directory / size / filename).read_bytes()
    except OSError:
        raise VaultResolverError(f"Cannot read local {size}/{filename}") from None
    if hashlib.sha256(data).hexdigest() != _DIGESTS[size][filename]:
        raise VaultResolverError(f"Unexpected checksum for {size}/{filename}")
    return data


@dataclass(slots=True, repr=False)
class _Word:
    start: int
    end: int
    text: str
    # Mean confidence and signed company-versus-person evidence from both views.
    score: float = 0.0
    balance: float = 0.0
    votes: int = 0

    @property
    def lower(self) -> str:
        return self.text.casefold()

    @property
    def capitalized(self) -> bool:
        return self.text[0].isupper() and len(self.text) > 1

    @property
    def initial(self) -> bool:
        return len(self.text) == 1 and self.text.isupper()


class _Tagger:
    def __init__(self, directory: Path, size: str) -> None:
        tokens = _checked(directory, size, "tokenizer.json")
        network = _checked(directory, size, "model_quantized.onnx")
        try:
            ort = import_module("onnxruntime")
            tokenizer = import_module("tokenizers").Tokenizer
        except ImportError:
            raise VaultResolverError("Install onnxruntime and tokenizers for local names") from None

        self._tokens = tokenizer.from_buffer(tokens)
        self._tokens.no_padding()
        self._tokens.enable_truncation(max_length=512, stride=64)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = 4
        self._model = ort.InferenceSession(
            network, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def score(self, text: str, words: list[_Word]) -> list[tuple[float, float]]:
        np = import_module("numpy")

        ends = [w.end for w in words]
        scores = [(0.0, 0.0)] * len(words)
        first = self._tokens.encode(text)
        for window in (first, *first.overflowing):
            ids = np.asarray([window.ids], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            (logits,) = self._model.run(None, inputs)
            if logits.shape != (1, ids.size, 111) or not np.isfinite(logits).all():
                raise ValueError("Invalid token scores")
            probs = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            # Both model cards use identical B/I labels for first, last and company names.
            person = probs[:, [49, 50, 63, 64]].sum(axis=1)
            company = probs[:, [17, 18]].sum(axis=1)
            for (a, b), p, c in zip(window.offsets, person, company, strict=True):
                if a == b:
                    continue
                # Max rather than sum prevents a split word or a window overlap
                # from casting an extra vote.
                i = bisect_right(ends, a)
                while i < len(words) and words[i].start < b:
                    old_p, old_c = scores[i]
                    scores[i] = max(old_p, float(p)), max(old_c, float(c))
                    i += 1
        return scores


_LETTERS = r"[^\W\d_]+"
_WORD = re.compile(rf"{_LETTERS}(?:[-’']{_LETTERS})*")


def _vocab(words: str) -> frozenset[str]:
    return frozenset(words.split())


_PARTICLES = _vocab("al bin da de del den der di dos du el la le of the van von y")
_COMPANY = _vocab("ag bv co corp gmbh inc kg llc llp lp ltd plc pllc sa")
_SUFFIX = _COMPANY | {"jr", "sr", "ii", "iii", "iv"}
_ROLES = _vocab(
    "account address agent applicant attorney author beneficiary borrower brother caller "
    "child claimant client company contact contractor counsel creditor cust customer "
    "daughter debtor decedent defendant doctor driver employee employer family father fax "
    "insurer invoice judge lawyer manager member mother name neighbor nurse officer owner "
    "parent partner patient payee phone physician plaintiff principal provider pt "
    "recipient resident sender signer sister son spouse subscriber supplier tenant vendor "
    "victim witness consignee petitioner respondent appellant surgeon"
)
_BREAK = _vocab(
    "a an and as at by dear do dob dr for from he hello her hi his i if in it its md mr "
    "mrs ms my on or our please prof she ssn that the their they this to we with your "
    "not did attn is it's i'm i’m"
)
_BOUNDARIES = _ROLES | _BREAK
_CUE = re.compile(
    r"(?:^|\W)(?:i am|my name(?: is)?|this is|it['’]?s|name|mr|ms|dr|mrs|prof|signed(?: by)?"
    r"|patient|dear|hi|hello|contact|customer|applicant|vendor|supplier|employee|doctor|payee"
    r"|employer|provider|company|attn)[ :#'.=-]+$",
    re.IGNORECASE,
)


# The confidence cutoffs are heuristics chosen on the public development data.
# They are not calibrated probabilities or a guarantee of detection.
def _anchor(text: str, words: list[_Word], i: int) -> bool:
    """Use the two classifiers' agreement or a name-shaped local context."""
    w = words[i]
    if len(w.text) < 2 or w.lower in _ROLES or (w.lower in _BREAK and w.score < 0.68):
        return False
    if (w.start and text[w.start - 1] in "_@/") or text[w.end : w.end + 1] in {"_", "@", "/"}:
        return False
    prefix = text[max(0, w.start - 32) : w.start]
    tail = text[w.end : w.end + 1]
    speaker = (not prefix or prefix.endswith("\n")) and tail == ":"
    introduced = prefix.endswith((": ", " - ", "\n- ", "\n– "))
    if introduced and w.score >= (0.085 if w.capitalized else 0.25):
        return True
    if prefix.endswith((" from ", " with ", " at ")) and w.score >= 0.04:
        return True
    if w.score >= 0.03 and (speaker or _CUE.search(prefix)):
        return True
    if i and len(words[i - 1].text) == 1 and prefix.endswith(". ") and w.score >= 0.015:
        return True
    if prefix.endswith("(") and w.capitalized and w.balance < 0 and w.score >= 0.02:
        return True
    if w.text.islower() and w.score >= 0.2:
        for j in (i - 1, i + 1):
            if (
                0 <= j < len(words)
                and words[j].score >= 0.2
                and words[j].lower not in _BOUNDARIES
                and text[words[min(i, j)].end : words[max(i, j)].start] == " "
            ):
                return True
    if w.text.isupper():
        # Initials, delimited records and all-capitals headings have different priors.
        if "^" in (prefix[-1:], tail) or (prefix[-1:] in {"|", ";"} and tail in {"|", ";"}):
            return w.score >= 0.025
        if (
            i
            and words[i - 1].lower in _PARTICLES
            and words[i - 1].text.isupper()
            and prefix.endswith(" ")
        ):
            return w.score >= 0.015
        if w.score >= 0.06 and w.balance > 0:
            for j in (i - 1, i + 1):
                if (
                    0 <= j < len(words)
                    and words[j].text.isupper()
                    and words[j].score >= 0.01
                    and words[j].lower not in _BOUNDARIES
                    and text[words[min(i, j)].end : words[max(i, j)].start] == " "
                ):
                    return True
        return w.score >= 0.42 or (w.votes == 2 and w.score >= 0.1)
    if w.capitalized:
        for j in (i - 1, i + 1):
            if 0 <= j < len(words) and words[j].capitalized and words[j].lower not in _BOUNDARIES:
                gap = text[words[min(i, j)].end : words[max(i, j)].start]
                if gap in (" ", "\t", " & ", ", ") and not words[j].text.isupper():
                    return w.score >= 0.003
        return w.score >= 0.36 or (w.score >= 0.08 and w.votes == 2)
    return w.score >= 0.47 or (w.votes == 2 and w.score >= 0.19)


def _join(left: _Word, right: _Word, gap: str) -> bool:
    """A separator cannot by itself pull ordinary text into a span."""
    if gap not in (" ", "\t", "^", ",", ", ", ". ", " & ", "&", "-", ' "', '" ', "<<", "<"):
        return False
    if left.lower.endswith(("'s", "’s")) and left.balance < 0:
        return False
    if left.lower in _ROLES or left.lower in _SUFFIX:
        return False
    if right.lower in _SUFFIX and (left.capitalized or left.score > 0.1):
        return True
    if left.text in ("v", "vs") and right.capitalized:
        return False
    if right.lower == "company" and left.capitalized:
        return True
    if right.lower in _ROLES:
        return False
    if left.lower in _BREAK and not left.initial:
        return False
    if right.lower in _BREAK and not right.initial:
        return False
    if gap in (",", ", "):
        return (
            left.capitalized
            and right.capitalized
            and left.text.isupper() == right.text.isupper()
            and left.balance < 0
            and (right.balance <= 0 or (right.text.isupper() and right.score >= 0.1))
            and left.score >= 0.02
            and right.score >= 0.002
        )
    if gap == ". ":
        return len(left.text) == 1 and (left.score > 0.01 or left.initial) and right.score >= 0.015
    if gap in ("^", "<", "<<"):
        return left.text.isupper() and right.text.isupper()
    if (right.initial or (len(right.text) == 1 and right.score >= 0.006)) and left.score > 0.055:
        return True
    if left.initial and left.score > 0.04 and right.score > 0.04:
        return True
    if left.initial or right.initial:
        return False
    if left.capitalized and right.capitalized:
        if left.text.isupper() != right.text.isupper():
            return min(left.score, right.score) > 0.12
        if left.text.isupper():
            return min(left.score, right.score) >= 0.001
        return True
    if left.capitalized != right.capitalized:
        return min(left.score, right.score) >= 0.18 and left.balance * right.balance > 0
    return min(left.score, right.score) >= 0.01 and (
        left.votes + right.votes >= 3
        or (not left.capitalized and not right.capitalized and left.balance * right.balance >= 0)
    )


def _bridge(text: str, words: list[_Word], edge: int, step: int) -> int | None:
    """Cross a surname particle or the conjunction inside a trading name."""
    j = edge + step
    if step == 1 and words[j].lower == "and" and j + 1 < len(words):
        left, right = words[edge], words[j + 1]
        if text[left.end : words[j].start] != " " or text[words[j].end : right.start] != " ":
            return None
        if right.lower not in _BOUNDARIES and (
            (left.balance > 0 and left.score >= 0.01 and right.capitalized)
            or (
                left.text.islower()
                and right.text.islower()
                and left.score >= 0.015
                and right.score >= 0.2
            )
        ):
            return j + 1
        return None
    if not words[edge].capitalized or words[j].lower not in _PARTICLES:
        return None
    while 0 <= j < len(words) and words[j].lower in _PARTICLES and abs(j - edge) < 3:
        j += step
    if not 0 <= j < len(words) or not words[j].capitalized or words[j].lower in _BOUNDARIES:
        return None
    a, b = sorted((edge, j))
    return j if all(text[words[k].end : words[k + 1].start] == " " for k in range(a, b)) else None


def _phrases(text: str, words: list[_Word]) -> list[Finding]:
    """Extend votes to complete names while keeping the original source offsets."""
    spans: list[tuple[int, int]] = []
    for i in range(len(words)):
        if (spans and i <= spans[-1][1]) or not _anchor(text, words, i):
            continue
        lo = hi = i
        for step in (1, -1):
            edge = i
            # Bound expansion even on a long run of title-cased words.
            for _ in range(6):
                j = edge + step
                if not 0 <= j < len(words):
                    break
                a, b = sorted((edge, j))
                if not _join(words[a], words[b], text[words[a].end : words[b].start]):
                    bridge = _bridge(text, words, edge, step)
                    if bridge is None:
                        break
                    j = bridge
                edge = j
            if step == 1:
                hi = edge
            else:
                lo = edge
        if spans and lo <= spans[-1][1]:
            prior_lo, end = spans.pop()
            lo = min(lo, prior_lo)
            hi = max(end, hi)
        spans.append((lo, hi))

    findings = []
    for a, b in spans:
        end = words[b].end
        if words[b].lower.endswith(("'s", "’s")) and words[b].balance < 0:
            end -= 2
        if (words[b].initial or words[b].lower in _SUFFIX) and text[end : end + 1] == ".":
            end += 1
        is_company = words[b].lower in _COMPANY or sum(w.balance for w in words[a : b + 1]) > 0
        findings.append(
            Finding(words[a].start, end, "ORG" if is_company else "PERSON", "paired-name")
        )
    return findings


class PairedNameResolver:
    """Optional English name finder. The directory must already contain both models."""

    name = "paired-names"

    def __init__(self, directory: Path) -> None:
        self._taggers = (_Tagger(directory, "small"), _Tagger(directory, "base"))

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> list[Finding]:
        words = [_Word(m.start(), m.end(), m[0]) for m in _WORD.finditer(text)]
        if not words:
            return []
        try:
            for tagger in self._taggers:
                for w, (p, c) in zip(words, tagger.score(text, words), strict=True):
                    confidence = max(p, c)
                    w.score += confidence / 2
                    w.votes += int(confidence > 0.08)
                    w.balance += c - p
            return _phrases(text, words)
        except Exception:
            # A tokenizer error can contain document text. Do not propagate the cause
            # or return findings from just one model.
            pass
        raise VaultResolverError("Local name detection failed")
