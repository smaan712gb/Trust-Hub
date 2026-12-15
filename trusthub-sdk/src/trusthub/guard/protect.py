"""Files that decide what an agent may do or what starts with it. A person approves each change.

Otherwise an agent that follows somebody else's instructions could switch off its own guard, or
leave a command behind that runs the next time someone starts Claude Code.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

_PACKAGE = Path(__file__).parents[1]
WHY = "this can change the settings of an agent or of its guard"

_GUARD = r"/\.trusthub(/|$)"  # also to read: the agent's key is in there
_SETTINGS = re.compile("|".join((
    _GUARD, r"/\.claude$", r"/\.claude/settings[^/]*\.json$",
    # An agent, a command or a skill can bring programs that start by themselves
    r"/\.claude/(hooks|plugins|agents|commands|skills)(/|$)",
    r"/\.claude\.json$", r"/\.mcp\.json$", r"/(claudecode|claude-code)/managed-[^/]*(/|$)",
    r"/claude/claude_desktop_config\.json$", r"/\.cursor/(mcp|hooks|cli|cli-config)\.json$",
    r"/(code|code - insiders|vscodium|cursor|windsurf)/user/(profiles/[^/]+/)?"
    r"(mcp|settings|tasks)\.json$",
    r"/\.vscode/(mcp|settings|tasks|launch)\.json$", r"\.code-workspace$",
    r"/(\.codeium/windsurf|\.windsurf)/(mcp_config|hooks)\.json$",
    r"/\.codex/((config|hooks)\.(toml|json)$|rules(/|$))",
    r"/\.gemini/(settings\.json$|extensions(/|$))")))
_KEY = re.compile(_GUARD)
# In a command nobody can tell for sure which file it means, so a mention is enough
_MENTIONED = re.compile(
    r"\.trusthub|\.claude(\.json|/*($|[\s\"'`;&|)*])|/+(settings|hooks|plugins|agents|commands|skills))"
    r"|\.mcp\.json|managed-settings|claude_desktop_config|mcp_config\.json|\.code-workspace"
    r"|\.(cursor|codex|gemini|vscode|windsurf)(/|\s|$)|disableallhooks|--add-mcp"
    r"|\b(claude|codex|gemini)(\.exe|\.cmd)?\s+(mcp|plugins?|config|extensions?)\b"
    r"|\btrusthub\W+guard\W+(setup|accept|status)"
    r"|\b(pip[\d.]*|pipx|uv|conda|poetry)\b[^;&|]{0,200}\btrusthub|site-packages/(trusthub|[^/\s]*\.pth)")


def protected(action: str, resource: str, config: Path | None = None) -> bool:
    """Whether a person has to approve this use of a file, whatever the rules say.

    ``config`` is the file with the guard's settings. It can be kept anywhere.
    """
    if not resource.startswith("file:"):
        return False
    name = _plain(resource[5:])
    keys = [_plain(str(p)) for p in _both(config)] if config else []
    if _KEY.search(name) or any(_inside(name, key) for key in keys):
        return True
    if action == "search":  # a search of the folders above finds the key as well
        return any(_inside(key, name) for key in [*keys, _plain(str(Path.home() / ".trusthub"))])
    tools = [f"{key.rpartition('/')[0]}/tools" for key in keys]
    return action == "write" and bool(
        _SETTINGS.search(name) or any(_inside(name, place) for place in (*tools, *_program())))


def mentions_settings(given: object, config: Path | None = None) -> bool:
    """The same for a command, or for anything given to another program's tool.

    It can be written so that this does not see it.
    """
    # Not all of Python: ordinary commands name it
    places = [_plain(str(p)) for path in (_PACKAGE, config) if path for p in _both(path)]
    for text in _texts(given):
        text = re.sub("/+", "/", unicodedata.normalize("NFKC", text).casefold().replace("\\", "/"))
        if _MENTIONED.search(text) or _SETTINGS.search(f"/{text}") or any(
                place in text for place in places):
            return True
    return False


def _texts(given: object) -> Iterator[str]:
    if isinstance(given, str):
        yield given
    elif isinstance(given, dict):
        yield from (text for item in given.items() for part in item for text in _texts(part))
    elif isinstance(given, (list, tuple)):
        yield from (text for part in given for text in _texts(part))


@lru_cache(maxsize=1)
def _program() -> tuple[str, ...]:
    """Where this program and the Python under it are kept."""
    places = [_PACKAGE, Path(sys.prefix), Path(sys.base_prefix)]
    return tuple({_plain(str(p)) for place in places for p in _both(place)})


def _both(path: Path) -> tuple[Path, Path]:
    """As it is written, and where it really is, after links."""
    return Path(os.path.abspath(path)), Path(os.path.realpath(path))


def _inside(name: str, folder: str) -> bool:
    return name == folder or name.startswith(folder.rstrip("/") + "/") or folder == "/"


def _plain(path: str) -> str:
    """One spelling for all the ways to write the same path."""
    path = unicodedata.normalize("NFKC", path.replace("\\", "/")).casefold()
    path = "".join(c for c in path if unicodedata.category(c) != "Cf")  # old Macs ignore these
    path = re.sub(r"^/*[a-z]:(?=/|$)", "", path)
    # Windows takes "settings.json." and "settings.json::$DATA" for the same file
    parts = [re.sub(r"[. ]+$", "", part.partition(":")[0]) or part for part in path.split("/")]
    return re.sub("/+", "/", "/" + "/".join(parts)).rstrip("/") or "/"
