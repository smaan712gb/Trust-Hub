"""Whose data a hidden value is, and who may therefore get it without asking a person."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple
from urllib.parse import unquote

from trusthub.vault.tokens import TOKEN

# One plain address. A display name or a list could name somebody else as well
_ADDRESS = re.compile(r"[^\s<>()\[\],;:\"\\@]+@[^\s<>()\[\],;:\"\\@]+")

_SPACE = r"[ \t\r\n]"
# Markup that can only change how text looks. Nothing in it has an attribute
_PLAIN_TAG = re.compile(
    rf"</?(?:html|head|body|p|br|hr|b|i|u|em|strong|small|sub|sup|span|div|ul|ol|li|blockquote|pre"
    rf"|code|table|thead|tbody|tfoot|tr|td|th|h[1-6]){_SPACE}*/?>|</a>|<!doctype html>", re.I)
_INLINE = re.compile(r"</?(?:b|i|u|em|strong|small|sub|sup|span|code|a)\b", re.I)
_LINK_TAG = re.compile(rf"<a{_SPACE}+href=([\"'])((?:https?://|mailto:|tel:)[\w/.~?=&%#+,;:@-]+)\1"
                       rf"{_SPACE}*>", re.I | re.A)
_TAG_START = re.compile(r"<(?=[a-z/!?])", re.I | re.A)  # a browser reads any other < as text

# Names that end like this are files: no top-level domain has these names
_FILES = frozenset("pdf doc docx xls xlsx ppt pptx csv txt rtf odt jpg jpeg png gif html htm js json "
                   "xml log".split())
_NAME = re.compile(r"[\w.-]+")
_ENDING = re.compile(r"xn--|[^\W\d_]{2}")  # "a.m.", "3.50" and "2.5mg" are not sites
_NUMBERS = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")
# What follows is a site, also without a dot, such as //localhost or http:/2130706433
_HOST = re.compile(r"(?:(?<=[\w+.-]{2}):[\\/]+|[\\/]{2,})([^\\/?#\s\"'<>]*)(?=(\S?))")
# Links without a site that send something, or run something, when the reader clicks
_OTHER_LINK = re.compile(
    r"\b(?:https?|wss?|ftp|file|smsto|sms|mmsto|mms|tel|callto|facetime|facetime-audio|sips?|skype"
    r"|whatsapp|tg|viber|line|signal|sgnl|slack|msteams|zoommtg|data|blob|javascript|vbscript"
    r"|intent|market|xmpp|matrix|bitcoin|ethereum|shortcuts):(?=[^\s\\/])")
_PHONE_LINK = re.compile(r"\btel:\+?[\d().-]{3,20}(?=[\s\"'<>,)]|$)")
_MAIL_LINK = re.compile(r"\bmailto:([^\s\"'<>)]*)")
_MARKDOWN_LINK = re.compile(r"\]\(\s*([^\s)]*)|\]:\s*(\S*)")
_MARKDOWN_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


@dataclass(frozen=True)
class RecordOwner:
    """Says which records are about one person, and where that person can be reached.

    A record is a JSON object that has the field ``id``. ``addresses`` are fields in the same
    object. ``RecordOwner("id", ["email"])`` fits ``{"id": 7, "email": "a@b.org", "ssn": ...}``.

    Name in ``free_text`` the fields that can be about somebody else, such as ``["note"]``. An
    object inside a record, such as an emergency contact, can be as well. So its values count as
    this person's only if you name it in ``parts``, such as ``["address", "accounts"]``.

    Use it only for what your own systems return. Someone who can write such a record, or change
    the address in it, decides where the values in it may go.
    """

    id: str
    addresses: Sequence[str]
    parts: Sequence[str] = ()
    free_text: Sequence[str] = ()


class Owner(NamedTuple):
    """One person, as one record showed them. The same id in two tables can be two people."""

    id: str
    addresses: frozenset[str]


def owned_values(data: Any, clean: Any, owner: RecordOwner) -> Iterator[tuple[str, Owner]]:
    """(token, whose) for each hidden field of each record.

    ``clean`` is ``data`` after its values were hidden, in the same shape. A value inside a
    longer text is left out: a note in Ann's record can be about somebody else. So is a field
    that held a code before: an agent can write Ann's code into somebody else's record.
    """
    def walk(real: Any, hidden: Any, who: Owner | None, part: bool) -> Iterator:
        if isinstance(real, Mapping):
            addresses = frozenset(a for f in owner.addresses for a in _addresses(real.get(f)))
            if not (part and not addresses):
                known = real.get(owner.id) not in (None, "")
                who = Owner(f"{owner.id}:{real[owner.id]}", addresses) if known else None
            if len(real) != len(hidden):
                return  # two names became one when hidden: no telling which value is which
            for name, value, code in zip(real, real.values(), hidden.values(), strict=True):
                yield from walk(value, code, None if name in owner.free_text else who,
                                name in owner.parts)
        elif isinstance(real, (list, tuple)):
            for value, code in zip(real, hidden, strict=True):
                yield from walk(value, code, who, part)
        elif (who and isinstance(hidden, str) and TOKEN.fullmatch(hidden)
              and not TOKEN.search(str(real))):
            yield hidden, who

    yield from walk(data, clean, None, False)


def _addresses(field: Any) -> Iterator[str]:
    for text in field if isinstance(field, (list, tuple)) else [field]:
        if address := plain(text):
            yield address


def plain(address: Any) -> str | None:
    """The address in one spelling, or None if it is not exactly one ordinary address."""
    if not isinstance(address, str) or not _ADDRESS.fullmatch(address := address.strip(" ")):
        return None
    # Other alphabets have letters that look the same, or become the same in small letters
    return address.lower() if address.isascii() else None


def other_sites(text: str, own: Iterable[str], recipients: Iterable[str]) -> set[str]:
    """What in a message could carry it somewhere else. Empty if nothing could.

    A link is sent by the reader's click, or at once by the mail program. Every program reads
    links and markup in its own way, so this does not look for what is bad. It allows ordinary
    text, markup without attributes, and links to your own sites that hold no private value.
    Any other site counts, in a link or not. It fits plain text, Markdown and simple HTML.
    """
    own = [site.lower().strip(".") for site in own]

    def ours(site: str) -> bool:
        return any(site == o or site.endswith(f".{o}") for o in own)

    found = set()
    for m in _TAG_START.finditer(text):
        if not (_PLAIN_TAG.match(text, m.start()) or _LINK_TAG.match(text, m.start())
                or any(text[m.start():m.start() + len(a) + 2].lower() == f"<{a}>" for a in recipients)):
            found.add("(markup that is more than simple text)")
            break
    text = _LINK_TAG.sub(lambda m: f" {m.group(2)} ", text)
    text = _PLAIN_TAG.sub(lambda m: "" if _INLINE.match(m.group()) else "\n", text)

    for step in range(4):  # a link can be written in codes, and those in codes again
        if step:
            text = unquote(html.unescape(text))
        # Your own site could pass a value on, such as with a redirect
        if any(TOKEN.search(word) and (_HOST.search(word) or any(_sites(TOKEN.sub(" ", word))))
               for word in re.split(_SPACE, text)):
            found.add("(a private value inside a link)")
    text = unicodedata.normalize("NFKC", text).replace("\u3002", ".")  # browsers read it as a dot
    # Marks that nobody sees, and accents on their own: they are part of names of sites
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn", "Mc", "Me"))
    text = TOKEN.sub("x", text).lower()
    for address in recipients:
        text = re.sub(rf"(?<![\w.+/\\@-]){re.escape(address)}(?![\w-]|\.\w)", " ", text)
    text = _PHONE_LINK.sub(" ", text)  # an agent does not know the digits of a hidden value

    for m in _MARKDOWN_LINK.finditer(text):
        target = m.group(1) or m.group(2) or ""
        if target and not re.match(r"https?://|mailto:", target):
            found.add("(an unusual link)")
    for m in _MAIL_LINK.finditer(text):
        address = plain(m.group(1))
        if m.group(1) and not (address and ours(address.partition("@")[2].rstrip("."))):
            found.add("mailto:")
    # Markdown drops these signs, and the mail program then sees a link
    for reading in {text, _MARKDOWN_ESCAPE.sub(r"\1", text), re.sub(r"[*`~]", "", text)}:
        found |= {m.group() for m in _OTHER_LINK.finditer(reading)}
        found |= {site for site in _sites(reading) if not ours(site)}
        for m in _HOST.finditer(reading):
            # What is before an @ is a login, not the site
            host = m.group(1).rpartition("@")[2].partition(":")[0].rstrip(".,;!)]}*_")
            if not ours(host) and (host or m.group(2)):
                found.add(host or "(an unusual link)")
    return found


def _sites(text: str) -> Iterator[str]:
    """Every name of a site, such as ``evil.example``, and every address made of numbers."""
    for run in _NAME.findall(text):
        yield from _NUMBERS.findall(run)
        for name in re.split(r"\.{2,}", run):
            labels = name.strip(".-").lower().split(".")
            for n in range(len(labels) - 1, 0, -1):
                if labels[n] in _FILES and n == len(labels) - 1:
                    continue
                if _ENDING.match(labels[n]):
                    yield ".".join(labels[:n + 1])
                    break
