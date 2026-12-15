"""Token format and the in-memory token map."""

from __future__ import annotations

import re
import secrets
import threading
from collections import Counter
from typing import TYPE_CHECKING

from trusthub.exceptions import VaultClosedError, VaultError

if TYPE_CHECKING:
    from trusthub.vault.owners import Owner

KIND = r"[A-Z][A-Z0-9]{0,15}"
TOKEN = re.compile(rf"\[({KIND})_([0-9A-F]{{6}})\]")
MAX_TOKEN_LENGTH = 1 + 16 + 1 + 6 + 1

# Add this to the model's instructions, so it copies tokens instead of inventing values
# No example code here: small models copied it into their answers
MODEL_NOTE = (
    "Some values are hidden for privacy. Each one is shown as a code: square brackets around a "
    "kind, an underscore and six characters. Copy a code from the text exactly as written, with "
    "its brackets, wherever you would write the value. Never make up a code. The same code always "
    "means the same value. Do not guess or ask for the values: they are filled in later."
)

_KIND_ONLY = re.compile(KIND)


def check_kind(kind: str) -> str:
    """Return ``kind`` if it can name a token type, such as ``EMAIL``."""
    if not _KIND_ONLY.fullmatch(kind):
        raise VaultError("A kind needs 1 to 16 capital letters or digits")
    return kind


class TokenVault:
    """Token map for one session. Held in memory only and never written anywhere.

    Tokens are random. They are not derived from the value, so a token on its own says
    only what kind of value it replaced. The same value gets the same token within a
    session and an unrelated one in the next.
    """

    def __init__(self) -> None:
        self._token_by_value: dict[tuple[str, str], str] = {}
        self._value_by_token: dict[str, str] = {}
        self._owners: dict[str, set[Owner]] = {}  # token: whose value it is
        self._lock = threading.Lock()
        self._closed = False

    def token_for(self, kind: str, value: str) -> str:
        """Return the session's token for a value, creating it on first use."""
        check_kind(kind)
        with self._lock:
            self._check_open()
            # Data that was hidden before, such as chat history, must not be hidden twice
            if value in self._value_by_token:
                return value
            value = TOKEN.sub(lambda m: self._value_by_token.get(m.group(), m.group()), value)
            token = self._token_by_value.get((kind, value))
            while token is None:
                candidate = f"[{kind}_{secrets.token_hex(3).upper()}]"
                if candidate not in self._value_by_token:
                    token = candidate
                    self._token_by_value[(kind, value)] = token
                    self._value_by_token[token] = value
            return token

    def value_of(self, token: str) -> str | None:
        """Return the value behind a token, or None if this session did not issue it."""
        with self._lock:
            self._check_open()
            return self._value_by_token.get(token)

    def belongs_to(self, token: str, owner: Owner) -> None:
        """Remember whose value this is. Two people can share one, such as a phone number."""
        with self._lock:
            self._check_open()
            self._owners.setdefault(token, set()).add(owner)

    def owners_of(self, token: str) -> set[Owner]:
        """The people this value belongs to, as far as is known, with their addresses."""
        with self._lock:
            self._check_open()
            return set(self._owners.get(token, ()))

    def known_values(self) -> list[tuple[str, str]]:
        """Every (kind, value) seen so far."""
        with self._lock:
            self._check_open()
            return list(self._token_by_value)

    def counts(self) -> dict[str, int]:
        """How many values of each kind are held."""
        with self._lock:
            return dict(Counter(kind for kind, _ in self._token_by_value))

    def close(self) -> None:
        """Forget every value. Tokens issued so far can no longer be restored."""
        with self._lock:
            self._token_by_value.clear()
            self._value_by_token.clear()
            self._owners.clear()
            self._closed = True

    def _check_open(self) -> None:
        if self._closed:
            raise VaultClosedError("This vault session has ended")

    # Keep values out of logs, tracebacks and files
    def __repr__(self) -> str:
        return f"<TokenVault {'closed' if self._closed else self.counts()}>"

    def __reduce__(self):
        raise VaultError("A token vault cannot be saved or copied to another process")
