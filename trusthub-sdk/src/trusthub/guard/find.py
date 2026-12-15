"""Finds AI agents and MCP servers set up on this computer, and which have no guard.

Reads the settings files of known programs. Reports names only: these files can hold secrets.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from trusthub.guard.claude_code import is_hook


@dataclass(frozen=True)
class Found:
    program: str
    what: str  # "agent", or the name of an MCP server
    file: str
    guarded: bool | None  # None: this program has no place for a guard that we support
    note: str = ""


def _apps(home: Path) -> Path:
    if sys.platform == "win32":
        return home / "AppData" / "Roaming"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".config"


def _managed() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "ClaudeCode"
    if sys.platform == "darwin":
        return Path("/Library/Application Support/ClaudeCode")
    return Path("/etc/claude-code")


def _read(path: Path) -> dict | None:
    """None if there is no such file. Raises ValueError if it cannot be understood."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    if path.suffix == ".toml":
        try:
            import tomllib
        except ImportError:
            raise ValueError("needs Python 3.11 or newer") from None
        return tomllib.loads(text)
    data = json.loads(text) if text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError("not a list of settings")
    return data


def _servers(data: dict) -> Iterator[tuple[str, dict]]:
    for field in ("mcpServers", "mcp_servers", "servers"):
        servers = data.get(field)
        for name, server in servers.items() if isinstance(servers, dict) else ():
            yield str(name), server if isinstance(server, dict) else {}


_MCP = (["guard", "mcp"], ["-m", "trusthub.guard", "mcp"], ["-I", "-m", "trusthub.guard", "mcp"])


def _has_guard(server: dict) -> bool:
    args, program = server.get("args"), Path(str(server.get("command", ""))).stem.lower()
    if not isinstance(args, list):
        return False
    if program == "trusthub":
        return args[:2] == _MCP[0]
    return program.startswith("python") and (args[:3] == _MCP[1] or args[:4] == _MCP[2])


def _has_hook(settings: dict) -> bool:
    """Only our hook, complete and for every tool. It must come from this installation."""
    hooks = settings.get("hooks")
    groups = hooks.get("PreToolUse") if isinstance(hooks, dict) else None
    return any(
        isinstance(group, dict) and set(group) <= {"matcher", "hooks"}
        and group.get("matcher", "*") in ("", "*") and isinstance(group.get("hooks"), list)
        and any(map(is_hook, group["hooks"]))
        for group in (groups if isinstance(groups, list) else ()))


def other_programs(home: Path) -> dict[str, Path]:
    """Where the programs other than Claude Code keep their MCP servers."""
    apps = _apps(home)
    return {
        "Claude Desktop": apps / "Claude" / "claude_desktop_config.json",
        "Cursor": home / ".cursor" / "mcp.json",
        "VS Code": apps / "Code" / "User" / "mcp.json",
        "Windsurf": home / ".codeium" / "windsurf" / "mcp_config.json",
        "Codex": home / ".codex" / "config.toml",
        "Gemini CLI": home / ".gemini" / "settings.json",
    }


def find(home: Path, project: Path | None = None, managed: Path | None = None) -> list[Found]:
    managed = managed or _managed()
    found: list[Found] = []

    def read(program: str, path: Path) -> dict | None:
        try:
            return _read(path)
        except (OSError, ValueError, RecursionError) as e:
            # Not "nothing found": a person has to look at this one
            found.append(Found(program, "unreadable settings", str(path), False, type(e).__name__))
            return None

    claude = {"managed": managed / "managed-settings.json",
              "user": home / ".claude" / "settings.json"}
    if project:
        claude["project"] = project / ".claude" / "settings.json"
        claude["local"] = project / ".claude" / "settings.local.json"
    settings = {where: read("Claude Code", path) for where, path in claude.items()}
    user_state = read("Claude Code", home / ".claude.json")
    by_admin, user = settings["managed"] or {}, settings["user"] or {}
    kept = _has_hook(by_admin) and not by_admin.get("disableAllHooks")
    only_admin = by_admin.get("allowManagedHooksOnly") is True

    def covered(*settings: dict) -> bool:
        off = any(s.get("disableAllHooks") for s in (by_admin, *settings))
        return kept or (not off and not only_admin and any(map(_has_hook, settings)))

    here = [s for s in (settings.get("project"), settings.get("local")) if s]
    everywhere = covered(user)
    if by_admin or user or here or user_state is not None or settings["user"] is not None:
        note = "" if kept or not everywhere else "a user or a project can remove this guard"
        found.append(Found("Claude Code", "agent", str(claude["managed" if kept else "user"]),
                           everywhere, note))
    if here and covered(user, *here) != everywhere:
        found.append(Found("Claude Code", "agent in this project", str(claude["project"]),
                           not everywhere, "differs from the rest of this computer"))

    # The hook covers Claude Code's MCP tools as well
    states = [(home / ".claude.json", user_state or {}, everywhere)]
    for folder, its in ((user_state or {}).get("projects") or {}).items():
        if isinstance(its, dict):
            states.append((Path(folder), its, everywhere))
    if project:
        path = project / ".mcp.json"
        states.append((path, read("Claude Code", path) or {}, covered(user, *here)))
    for path, state, hook in states:
        for name, server in _servers(state):
            wrapped = _has_guard(server)
            found.append(Found(
                "Claude Code", name, str(path), hook or wrapped, "" if wrapped or not hook else
                "each use is checked, but a changed tool description is not noticed"))

    for program, path in other_programs(home).items():
        data = read(program, path)
        if data is None:
            continue
        found.append(Found(program, "agent", str(path), None,
                           "its own tools, such as files and commands, are not checked"))
        for name, server in _servers(data):
            remote = not server.get("command")
            found.append(Found(program, name, str(path), None if remote else _has_guard(server),
                               "a remote server: not supported yet" if remote else ""))
    return found
