"""Claude Code asks this before every tool call (a ``PreToolUse`` hook).

Claude Code can carry on when a hook crashes or prints something odd, so every problem here has
to end in exit code 2, which refuses. A yes from Trust Hub is never passed on as one: Claude Code
then asks the user as it would have without this hook.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from trusthub.guard.checkpoint import Answer, Checkpoint, Settings, has_private, web_name
from trusthub.guard.mcp import SERVER_NAME
from trusthub.guard.protect import WHY, mentions_settings, protected

REFUSE = 2
SHELLS = ("Bash", "PowerShell", "Monitor")
# The action, and the field that says which file
FILES = {"Read": ("read", "file_path"), "Write": ("write", "file_path"),
         "Edit": ("write", "file_path"), "MultiEdit": ("write", "file_path"),
         "NotebookEdit": ("write", "notebook_path"), "LSP": ("search", "filePath")}
FOLDERS = ("Glob", "Grep")
# Nothing here can join, hide or expand commands in any shell
_SIMPLE = re.compile(r"[A-Za-z0-9_./][A-Za-z0-9 _./:@,+=-]*")
# The model words these differently each time, and they do not change what happens
_NOT_PART_OF_IT = ("description", "timeout", "timeout_ms")
_NETWORK = re.compile(r"[\\/]{2}")


def name_action(tool: str, given: dict, cwd: str) -> tuple[str, str]:
    """The action and resource that rules are written for. ValueError: refuse it."""
    if tool in SHELLS:
        return "run", f"shell:{_command(given.get('command'))}"
    if tool in FILES:
        action, field = FILES[tool]
        return action, f"file:{_real(given.get(field), cwd)}"
    if tool in FOLDERS:
        return "search", f"file:{_searched(tool, given, cwd)}"
    if tool == "WebFetch":
        return "fetch", web_name(given.get("url"))
    if tool == "ReadMcpResourceTool":
        return "read", f"mcp:{_server(given.get('server'))}/resource/{web_name(given.get('uri'))}"
    if tool.startswith("mcp__"):
        server, mark, name = tool[5:].partition("__")
        # With more underscores nobody can tell where the server's name ends
        if mark and "__" not in name and not name.startswith("_"):
            return "call", f"mcp:{server}/{name}"
        return "call", f"mcp-unclear:{tool[5:]}"
    return "use", f"tool:{tool}"


def _server(name: object) -> str:
    if not isinstance(name, str) or not SERVER_NAME.fullmatch(name):
        raise ValueError("the MCP server's name is unclear")
    return name


def _searched(tool: str, given: dict, cwd: str) -> str:
    folder = given.get("path") or "."
    if tool == "Grep":
        only = given.get("glob")
        return _real(folder, cwd) + (f"/{only}" if isinstance(only, str) and only else "")
    # A Glob pattern can point out of its folder
    pattern = given.get("pattern")
    if not isinstance(pattern, str):
        raise ValueError("the pattern is missing")
    start = re.split(r"[*?\[{]", pattern)[0]
    if ".." in pattern[len(start):] or re.search(r"[{,]([\\/~]|[A-Za-z]:)", pattern):
        raise ValueError("the pattern is unclear")
    if start != pattern:
        start = start[:max(start.rfind("/"), start.rfind("\\")) + 1]
    if os.path.isabs(os.path.expanduser(start)) or start.startswith(("/", "\\")):
        return _real(start, cwd)
    return _real(os.path.join(_real(folder, cwd), start), cwd)


def _real(path: object, cwd: str) -> str:
    """Where a file really is, after links, so a harmless name cannot stand for another file."""
    return os.path.realpath(_written(path, cwd)).replace("\\", "/")


def _written(path: object, cwd: str) -> str:
    if not isinstance(path, str) or not path or path != path.strip():
        raise ValueError("the file's name is unclear")
    if _NETWORK.match(path) and not path.startswith(cwd):
        # Even a look at it would tell another computer who is signed in here
        raise ValueError("files on other computers are not supported")
    if os.name == "nt" and path[0] in "/\\":
        drive = re.match(r"[\\/]([A-Za-z])(?=[\\/]|$)", path)  # /c/work in Git Bash
        if not drive:
            raise ValueError("give the file's drive, such as C:/")
        path = f"{drive[1]}:{path[2:] or '/'}"
    return os.path.join(cwd, os.path.expanduser(path))


def _command(command: object) -> str:
    text = re.sub(" +", " ", command).strip(" ") if isinstance(command, str) else ""
    first = text.partition(" ")[0]
    if _SIMPLE.fullmatch(text) and "=" not in first and len(text) < 500 and not has_private(text):
        return text
    return "(complex)"


def check(event: dict, checkpoint: Checkpoint) -> Answer:
    tool, given, cwd = event["tool_name"], event["tool_input"], event["cwd"]
    if not (isinstance(tool, str) and tool and isinstance(given, dict) and isinstance(cwd, str)):
        raise ValueError("Claude Code sent something unexpected")
    action, resource = name_action(tool, given, cwd)
    facts = {"tool": tool, "folder": cwd,
             "input": {k: v for k, v in given.items()
                       if not (tool in SHELLS and k in _NOT_PART_OF_IT)}}
    own = checkpoint.protects_settings and _changes_settings(
        tool, given, cwd, action, resource, checkpoint.config)
    got = checkpoint.ask(action, resource, facts, str(event.get("session_id", "")),
                         person=WHY if own else "")
    if got.allowed and name_action(tool, given, cwd) != (action, resource):
        return Answer(False, "a link was changed while this was checked")
    return got


def _changes_settings(tool: str, given: dict, cwd: str, action: str, resource: str,
                      config: Path | None) -> bool:
    if tool in SHELLS:
        return mentions_settings(given.get("command"), config)
    if tool in FILES:
        # ~/.claude can be a link to a folder with another name
        written = os.path.abspath(_written(given.get(FILES[tool][1]), cwd))
        return any(protected(action, name, config) for name in (resource, f"file:{written}"))
    if tool == "Grep":  # shows what is in the files, not only their names
        return protected(action, f"file:{_real(given.get('path') or '.', cwd)}", config)
    if tool == "Glob":
        return protected("read", resource, config)
    return tool.startswith("mcp__") and mentions_settings(given, config)


def run(config: Path, wait: float, stdin: TextIO | None = None,
        make: Callable[..., Checkpoint] = Checkpoint) -> int:
    """Answer one hook call. Returns the exit code.

    A refusal is an exit code and not JSON: Claude Code goes on when it cannot read the JSON.
    Only ending the whole session needs JSON, so nothing else may be printed.
    """
    try:
        with contextlib.redirect_stdout(sys.stderr):
            text = stdin.read() if stdin else sys.stdin.buffer.read().decode("utf-8")
            got = check(json.loads(text), make(Settings.load(config), wait, config))
        if got.allowed:
            return 0
        if got.stopped:
            why = f"Trust Hub stopped this agent: {got.reason}"
            print(json.dumps({"continue": False, "stopReason": why, "hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny",
                "permissionDecisionReason": why}}), flush=True)
            return 0
        why = f"Trust Hub: {got.reason}"
    except BaseException as e:
        why = f"Trust Hub refused this because its check failed: {type(e).__name__}: {e}"
    print(why.encode("ascii", "backslashreplace").decode(), file=sys.stderr, flush=True)
    return REFUSE


# -I: the project's folder and environment cannot change which Python code runs
START = ["-I", str(Path(__file__).with_name("start.py")), "claude-code-hook"]


def is_hook(hook: object) -> bool:
    """Whether this is the hook below, complete. Any other field could weaken it."""
    return (isinstance(hook, dict) and isinstance(hook.get("args"), list)
            and set(hook) == {"type", "command", "args", "timeout", "onFailure"}
            and hook["type"] == "command" and hook["command"] == sys.executable
            and hook["args"][:3] == START and hook["onFailure"] == "block")


def hook_settings(config: Path, wait: float) -> dict:
    """What to put in Claude Code's settings."""
    return {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{
        "type": "command",
        "command": sys.executable,
        "args": [*START, "--config", str(config.resolve()), "--wait", str(int(wait))],
        # Longer than this hook ever needs, because Claude Code may go on after a timeout
        "timeout": int(wait) + 60,
        "onFailure": "block",
    }]}]}}


def managed_settings(config: Path, wait: float) -> dict:
    """The same for an administrator: users and projects cannot switch it off."""
    return {"allowManagedHooksOnly": True,
            "permissions": {"disableBypassPermissionsMode": "disable"},
            **hook_settings(config, wait)}
