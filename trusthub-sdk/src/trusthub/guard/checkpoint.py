"""Asks the gateway about one action. Anything but a clear yes is a no."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import ssl
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from trusthub.exceptions import TrustHubError

TIMEOUT = 10.0  # for one answer of the gateway
POLL_SECONDS = 10.0  # every look at a waiting approval is one check in the record
MAX_DETAILS = 4_000
MAX_ANSWER = 64 * 1024
WINDOWS = os.name == "nt"


class GuardError(TrustHubError):
    """The guard is not set up correctly, or the gateway gave no usable answer."""


@dataclass(frozen=True)
class Settings:
    """Kept in a file, never read from the environment: a project can change that."""

    url: str
    agent: str
    key: str
    ca_file: str = ""
    proxy: str = ""
    share_details: bool = True  # False: the gateway gets names only, and no commands or texts
    protect_settings: bool = True  # a person approves each change to the settings of an agent

    def __post_init__(self) -> None:
        parts = urlsplit(self.url)
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise GuardError("The gateway's address must start with https://")
        if not parts.hostname or parts.username or parts.query or parts.fragment:
            raise GuardError("Give the gateway's plain address, such as https://trust.example.com")
        if not self.agent or not self.key:
            raise GuardError("The agent's ID and its key are both needed")

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as e:
            raise GuardError(f"Cannot read {path}. Run: trusthub guard setup") from e

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = path.with_name(f"{path.name}.new")
        new.unlink(missing_ok=True)
        os.close(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        try:
            if WINDOWS:
                only_me(new)  # Windows ignores 0o600: lock it before the key goes in
            with open(new, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=1)
            new.replace(path)  # a renamed file keeps its permissions
        except BaseException:
            new.unlink(missing_ok=True)
            raise


def only_me(path: Path) -> None:
    """Windows: only the signed-in user may open the file, not other accounts or groups."""
    try:
        import ctypes  # Windows' own folder, not a variable that someone else could set

        buffer = ctypes.create_unicode_buffer(260)
        if not ctypes.windll.kernel32.GetSystemDirectoryW(buffer, 260):
            raise OSError("Windows' folder is unknown")
        system = Path(buffer.value)
        who = subprocess.run([str(system / "whoami.exe"), "/user", "/fo", "csv", "/nh"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        sid = who.strip().rsplit(",", 1)[-1].strip('"')
        if not re.fullmatch(r"S-1-[0-9-]+", sid):
            raise OSError("could not tell who is signed in")
        subprocess.run([str(system / "icacls.exe"), str(path), "/inheritance:r",
                        "/grant:r", f"*{sid}:F"], capture_output=True, check=True, timeout=30)
    except (OSError, AttributeError, subprocess.SubprocessError) as e:
        raise GuardError(f"Could not keep {path} private, so the key was not saved") from e


@dataclass(frozen=True)
class Answer:
    allowed: bool
    reason: str
    stopped: bool = False  # this agent may do nothing at all until a person releases it


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # the key is for the gateway only


def opener(settings: Settings) -> Callable:
    """Opens addresses without redirects, and with nothing taken from the environment."""
    # These would let a project name who to trust, or write down the connection's keys
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "SSLKEYLOGFILE"):
        os.environ.pop(name, None)
    return urllib.request.build_opener(
        _NoRedirects,
        urllib.request.ProxyHandler({"https": settings.proxy} if settings.proxy else {}),
        urllib.request.HTTPSHandler(
            context=ssl.create_default_context(cafile=settings.ca_file or None)),
    ).open


class Checkpoint:
    def __init__(self, settings: Settings, wait: float = 0.0, config: Path | None = None) -> None:
        """``wait`` is how many seconds to wait for a person, if one has to approve.

        ``config`` is the file with these settings, which the guard then protects as well.
        """
        self._settings = settings
        self.config = config
        self._wait = wait
        self._open = opener(settings)

    @property
    def protects_settings(self) -> bool:
        return self._settings.protect_settings

    def ask(self, action: str, resource: str, facts: object, session: str = "", *,
            person: str = "", tool: str = "", tool_says: str = "",
            tool_text: str = "") -> Answer:
        """Whether this may happen now. ``facts`` is everything the action will do.

        With ``person``, only a person's approval is a yes, and this says why. ``tool`` is the
        fingerprint of a tool's description, which begins with ``tool_says``. A person sees
        ``tool_text``, all that the tool says, when the gateway knows it differently.
        """
        try:
            request = {
                "identity_did": self._settings.agent, "entity_type": "agent", "action": action,
                "resource": resource, "details": self.describe(facts),
                "session_id": session[:128] or None, "ask_person": person, "tool": tool,
            }
            if tool_says and self._settings.share_details:
                said = _visible(_Hider().text(tool_says))
                more = f" ... {len(said) - 250} more characters" if len(said) > 250 else ""
                request["facts"] = {"The tool says about itself": said[:250] + more}
            if tool_text and self._settings.share_details:
                said = _visible(_Hider().text(tool_text))
                more = f" ... {len(said) - 3_900} more characters are NOT SHOWN"
                request["tool_text"] = said[:3_900] + (more if len(said) > 3_900 else "")
            return self._decide(request, time.monotonic() + self._wait)
        except Exception as e:  # no answer is a no
            why = str(e) if isinstance(e, GuardError) else type(e).__name__
            return Answer(False, f"Trust Hub could not be asked, so this is refused: {why}")

    def _decide(self, request: dict, until: float) -> Answer:
        approval = None
        looked = False
        while True:
            got = self._post({**request, "approval_id": approval})
            decision, reason = got.get("decision"), str(got.get("reason", ""))[:1_000]
            if decision == "allow":
                if request["ask_person"] and not got.get("approval_id"):
                    return Answer(False, f"{request['ask_person']}, and this gateway is too old"
                                         " to ask a person. Update it, or make the change yourself")
                return Answer(True, reason)
            if decision == "quarantine":
                return Answer(False, f"{reason}. A person has to release it in Trust Hub.", True)
            if decision != "needs_approval":
                return Answer(False, reason or "refused")
            if approval and looked and time.monotonic() >= until:
                return Answer(False, f"{reason}. It waits in the Trust Hub console. After it is"
                                     " approved, do exactly the same again.")
            if looked:
                time.sleep(max(0.0, min(POLL_SECONDS, until - time.monotonic())))
            # An approval that was given since the last try is spent by sending its number
            approval, looked = got.get("approval_id"), True
            if not approval:
                return Answer(False, reason)

    def report(self, things: dict[str, str], every: int | None = None) -> int:
        """Tell the gateway how this computer is set up. Returns how many changes are new.

        ``every`` is how many seconds until the next report. None: the same as before.
        """
        got = self._post({"identity_did": self._settings.agent, "things": things,
                          "every": every}, "guards")
        return int(got.get("new_changes", 0))

    def _post(self, body: dict, what: str = "check") -> dict:
        url = f"{self._settings.url.rstrip('/')}/console/aarts/{what}"
        request = urllib.request.Request(url, json.dumps(body).encode(), {
            "Authorization": f"Bearer {self._settings.key}", "Content-Type": "application/json",
            "User-Agent": "trusthub-guard"})
        try:
            with self._open(request, timeout=TIMEOUT) as response:
                got = json.loads(response.read(MAX_ANSWER))
        except urllib.error.HTTPError as e:
            with e:
                raise GuardError(f"the gateway answered {e.code} {_detail(e)}".strip()) from None
        except (OSError, ValueError) as e:
            raise GuardError("the gateway did not answer") from e
        if not isinstance(got, dict):
            raise GuardError("the gateway's answer is not usable")
        return got

    def describe(self, facts: object) -> str:
        """What the person who approves will read, and what the approval is tied to.

        Values that look private are hidden before anything leaves this computer. The code at
        the end covers the full text, so a change in a hidden or cut part needs a new approval.
        """
        full = json.dumps(facts, sort_keys=True)
        code = hmac.new(self._settings.key.encode(), full.encode(), hashlib.sha256).hexdigest()
        end = f"\nCode of the full text: {code}"
        if not self._settings.share_details:
            return f"The agent's computer is set not to show what this does.{end}"
        shown = _visible(json.dumps(_Hider().copy(facts), sort_keys=True, ensure_ascii=False))
        room = MAX_DETAILS - len(end) - 60
        if len(shown) > room:
            shown = f"{shown[:room]}\n... {len(shown) - room} more characters are NOT SHOWN"
        return shown + end


class _Hider:
    """Copies facts without their private values. Very long texts are cut, to stay quick."""

    def __init__(self) -> None:
        from trusthub.vault.resolvers import FieldNameResolver, PatternResolver

        self._find = PatternResolver().find
        self._kinds = FieldNameResolver().classify_fields
        self._left = 4 * MAX_DETAILS  # characters that can still end up in front of a person

    def copy(self, value: object) -> object:
        if isinstance(value, dict):
            return {self.text(str(k)): self._field(str(k), v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.copy(v) for v in value]
        # A number can be private too, such as a card number
        return self.text(value) if isinstance(value, str) else self._number(value)

    def _field(self, name: str, value: object) -> object:
        """A field called "password" is private, whatever is in it."""
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            kind = self._kinds([f"$.{name[:200]}"])
            if kind:
                return f"[{next(iter(kind.values()))}]"
        return self.copy(value)

    def _number(self, value: object) -> object:
        return self.text(str(value)) if has_private(str(value)) else value

    def text(self, text: str) -> str:
        text = _LOGIN.sub(_hide_login, text)
        if self._left <= 0:
            return f"({len(text)} characters)" if text else text
        show = min(len(text), self._left)
        self._left -= show
        out, at = [], 0
        # Looks past the cut, so that half a private value is not shown there
        found = sorted(self._find(text[:show + 500]), key=lambda f: (f.start, -f.end))
        for f in found:
            if f.start >= show:
                break
            if f.start >= at:
                out += [text[at:f.start], f"[{f.kind}]"]
            at = max(at, f.end)
        rest = len(text) - max(at, show)
        out.append(text[at:show])
        if rest > 0:
            out.append(f" ... ({rest} more characters)")
        return "".join(out)


_LOGIN = re.compile(r"(://)([^/\\\s@]{1,500})@")


def _hide_login(m: re.Match[str]) -> str:
    # A shell runs what is in these signs, so the person who approves has to see it
    runs = re.search(r"[`|<>{}]|\$\(", m.group(2))
    return m.group() if runs else f"{m.group(1)}[LOGIN]@"


def web_name(address: object) -> str:
    """An address for a rule: without login, question and private values."""
    if not isinstance(address, str) or re.search(r"[\s\\\x00-\x1f\x7f]", address):
        raise ValueError("the address is unclear")  # programs read these in different ways
    parts = urlsplit(address)
    mark = "://" if "://" in address else ":" if parts.scheme else ""
    name = f"{parts.scheme}{mark}{parts.netloc.rpartition('@')[2]}{parts.path}"
    return _Hider().text(name)


def has_private(text: str) -> bool:
    from trusthub.vault.resolvers import PatternResolver

    return next(iter(PatternResolver().find(text)), None) is not None


def _visible(text: str) -> str:
    """Show marks that could hide or turn around text in front of the person who approves."""
    return "".join(
        f"\\u{ord(c):04x}" if unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co", "Zl", "Zp") else c
        for c in text)


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(error.read(4_096)).get("detail")
    except (OSError, ValueError, AttributeError):
        return ""
    return detail[:300] if isinstance(detail, str) else ""
