"""What decides how the agents on this computer behave, as one code for each thing.

The gateway keeps the codes it got first. Any difference later is shown to a person, and so is a
computer that stops reporting. This computer cannot hide a change by editing its own files.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import trusthub
from trusthub.guard.checkpoint import GuardError, Settings
from trusthub.guard.find import _managed, _read, _servers, find, other_programs
from trusthub.guard.mcp import Pins

MAX_THINGS = 200
# People change these often, and none of them starts a program or allows anything
_HARMLESS = {"$schema", "model", "theme", "effortLevel", "language", "alwaysThinkingEnabled",
             "spinnerTipsEnabled", "cleanupPeriodDays", "includeCoAuthoredBy", "attribution"}
# ~/.claude.json is mostly notes that Claude Code keeps for itself
_IN_STATE = ("env", "apiKeyHelper", "hooks", "permissions", "enabledMcpjsonServers")
_SERVER_LISTS = ("mcpServers", "mcp_servers", "servers")
_OWN_HOOKS = re.compile(r"^\s*hooks\s*:", re.MULTILINE)


def collect(settings: Settings, config: Path, home: Path, project: Path | None = None,
            managed: Path | None = None) -> dict[str, str]:
    """Name of each thing and its code. The names hold no commands and no secrets."""
    managed = managed or _managed()

    def code(value: object) -> str:
        # With the key, so that somebody who only sees the codes cannot find a command by trying
        text = json.dumps(value, sort_keys=True, default=str)
        return hmac.new(settings.key.encode(), text.encode(), hashlib.sha256).hexdigest()[:32]

    found = {"The guard's own program": code(_program()),
             "The guard's settings": code({**asdict(settings), "key": ""})}
    for f in find(home, project, managed):
        state = {True: "guarded", False: "NOT GUARDED", None: "cannot be guarded"}[f.guarded]
        found[f"{f.program}: {f.what} ({_short(f.file, home)})"] = state
    files = [managed / "managed-settings.json", home / ".claude" / "settings.json",
             home / ".claude.json", *other_programs(home).values()]
    extra = managed / "managed-settings.d"
    files += sorted(extra.glob("*.json")) if extra.is_dir() else []
    if project:
        files += [project / ".claude" / "settings.json",
                  project / ".claude" / "settings.local.json", project / ".mcp.json"]
    for path in files:
        try:
            data = _read(path) or {}
        except (OSError, ValueError, RecursionError):
            continue  # find has already said so
        where = _short(str(path), home)
        for name, server in _servers(data):
            found[f"MCP server {name} in {where}"] = code(server)
        hooks = data.get("hooks")
        for event, programs in hooks.items() if isinstance(hooks, dict) else ():
            found[f"Programs at {event} in {where}"] = code(programs)
        if path.name in ("settings.json", "settings.local.json", "managed-settings.json") or (
                path.parent == extra):
            others = set(data) - _HARMLESS - {"hooks", *_SERVER_LISTS}
        else:
            others = {name for name in _IN_STATE if name != "hooks" and data.get(name)}
        for name in others:
            value = data[name]
            if name == "permissions" and isinstance(value, dict):
                # Not the list of allowed tools: it grows with every "always allow", and the
                # guard is asked about those as well
                value = {k: v for k, v in value.items() if k != "allow"}
            if value not in ({}, [], None):
                found[f"{name} in {where}"] = code(value)
        projects = data.get("projects")
        for folder, its in projects.items() if isinstance(projects, dict) else ():
            for name, server in _servers(its if isinstance(its, dict) else {}):
                found[f"MCP server {name} for {_short(str(folder), home)}"] = code(server)
    for base in (home, project) if project else (home,):
        for path, text in _with_hooks(base / ".claude"):
            found[f"Programs in {_short(str(path), home)}"] = code(text)
    folder = config.with_name("tools")
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        try:
            Pins(folder, path.stem, settings.key)
        except GuardError:
            found[f"Remembered tools of {path.stem}"] = "NOT WRITTEN BY THIS GUARD WITH THIS KEY"
    if len(found) > MAX_THINGS:
        rest = sorted(found)[MAX_THINGS - 1:]
        found = {k: v for k, v in found.items() if k not in rest} | {
            "More than fits": code({k: found[k] for k in rest})}
    return {name[:300]: state for name, state in found.items()}


def _short(path: str, home: Path) -> str:
    return path.replace("\\", "/").replace(str(home).replace("\\", "/"), "~")


def _with_hooks(folder: Path) -> Iterator[tuple[Path, str]]:
    """Agents, commands and skills that bring programs which start by themselves."""
    for kind in ("agents", "commands", "skills"):
        for path in sorted(islice((folder / kind).rglob("*.md"), 2_000)):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")[:100_000]
            except OSError:
                continue
            if _OWN_HOOKS.search(text):
                yield path, text


def _program() -> dict[str, str]:
    """The files that make up the guard, and those that Python runs before it."""
    package = Path(trusthub.__file__).parent
    files = [*package.rglob("*.py"), Path(sys.prefix) / "pyvenv.cfg"]
    for folder in {p for p in map(Path, sys.path) if p.is_dir()}:
        files += [*folder.glob("*.pth"), folder / "sitecustomize.py", folder / "usercustomize.py"]
    found = {}
    for path in files:
        try:
            found[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
    return found
