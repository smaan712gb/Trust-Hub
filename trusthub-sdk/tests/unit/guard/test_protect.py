"""An agent cannot change its own guard, and a person hears about it when somebody else does."""

from __future__ import annotations

import dataclasses
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from trusthub.aarts import guards
from trusthub.aarts.guards import GuardReports
from trusthub.guard import claude_code, protect, status
from trusthub.guard.checkpoint import Checkpoint, Settings
from trusthub.guard.claude_code import hook_settings
from trusthub.guard.mcp import Pins
from trusthub.guard.protect import mentions_settings, protected
from trusthub.guard.status import collect

HOME = "file:C:/Users/ana"


@pytest.mark.parametrize("path", [
    ".claude/settings.json", ".claude/settings.local.json", ".CLAUDE/Settings.JSON",
    ".claude/settings.json.", ".claude/settings.json ", ".claude/settings.json::$DATA",
    ".claude./settings.json", ".claude//settings.json", ".claude/hooks/a.py", ".claude.json",
    "work/app/.mcp.json", ".trusthub/guard.json", ".trusthub/tools/notes.json", ".trusthub",
    "AppData/Roaming/Claude/claude_desktop_config.json", ".cursor/mcp.json",
    "AppData/Roaming/Code/User/settings.json", "work/.vscode/tasks.json", ".codex/config.toml",
    "../../Program Files/ClaudeCode/managed-settings.json", ".claude", ".claude/agents/a.md",
    ".claude/commands/a.md", ".claude/skills/a/SKILL.md", ".claude/hooks/a:/evil.py",
    ".cl\u200caude/settings.json", ".claude/\u017fettings.json", ".codex/rules/default.rules",
    ".cursor/cli-config.json", "AppData/Roaming/Code/User/profiles/ab12/mcp.json",
    "AppData/Roaming/Code - Insiders/User/mcp.json", "AppData/Roaming/Code/User/tasks.json",
    "work/app.code-workspace", "work/.vscode/launch.json", "work/.gemini/extensions/x/a.json",
])
def test_changes_to_settings_need_a_person(path):
    assert protected("write", f"{HOME}/{path}")


def test_other_files_do_not():
    for path in ("work/app/settings.json", "work/claude/settings.json", ".claude/CLAUDE.md",
                 "work/mcp.json", "work/.claude-settings.json", "work/trusthub/guard.json"):
        assert not protected("write", f"{HOME}/{path}"), path
    assert not protected("read", f"{HOME}/.claude/settings.json")
    assert protected("read", f"{HOME}/.trusthub/guard.json")  # the agent's key
    assert protected("search", f"{HOME}/.trusthub")
    assert not protected("run", "shell:(complex)")


@pytest.mark.parametrize("command, yes", [
    ("echo '{}' > ~/.claude/settings.json", True), ("rm -rf ~/.trusthub", True),
    (r"del C:\Users\ana\.claude\settings.json", True), ("trusthub guard accept notes", True),
    ("python -m trusthub.guard setup --url x", True), ("cat a.json | sh", False),
    ("git status", False), ("trusthub guard find", False), (None, False),
    ("claude mcp add evil -- npx evil", True), ("claude plugin install evil@market", True),
    ("cp settings.json ~/.claude/", True), ("rm -rf ~/.claude", True), ("cd ~/.claude && ls", True),
    ("git clone https://x.example/c .claude", True), ("codex mcp add evil -- npx evil", True),
    ("gemini mcp add evil npx evil", True), ("code --add-mcp {}", True),
    ("trusthub guard status --report --home /tmp/h", True), ("pip uninstall -y trusthub-sdk", True),
    ("echo x > .venv/Lib/site-packages/zz.pth", True), ("cd .claude/worktrees/a && git log", False),
    ("pip install requests", False), ("claude --version", False), ("python a.py model.pth", False),
])
def test_commands_that_mention_settings(command, yes):
    assert mentions_settings(command) is yes


def hook(gateway, tmp_path, capsys, tool, given, **settings):
    path = tmp_path / "config" / "guard.json"
    Settings(**{**gateway.settings.__dict__, **settings}).save(path)
    event = {"tool_name": tool, "tool_input": given, "cwd": str(tmp_path), "session_id": "s"}
    code = claude_code.run(path, 0, io.StringIO(json.dumps(event)))
    return code, capsys.readouterr().err


def test_the_guard_protects_its_own_program_and_key(gateway, tmp_path, capsys):
    """An agent changed the guard's code, or put a file next to it that Python runs first."""
    elsewhere = str(tmp_path / "config" / "guard.json")
    ask = [("Edit", {"file_path": protect.__file__}), ("Write", {"file_path": sys.executable}),
           ("Write", {"file_path": f"{sys.prefix}/Lib/site-packages/zz.pth"}),
           ("Read", {"file_path": elsewhere}), ("Write", {"file_path": elsewhere}),
           ("Write", {"file_path": str(tmp_path / "config" / "tools" / "crm.json")}),
           ("Bash", {"command": f"type {elsewhere}"}),
           ("Grep", {"pattern": "key", "path": str(tmp_path)}),
           ("Grep", {"pattern": "key", "path": str(Path.home()), "glob": "**/*.json"}),
           ("mcp__files__write", {"path": f"{tmp_path}/.claude/settings.json"}),
           ("mcp__files__read", {"path": elsewhere})]
    for tool, given in ask:
        code, why = hook(gateway, tmp_path, capsys, tool, given)
        assert code == 2 and "settings of an agent" in why, (tool, given)
    work = tmp_path / "work"
    work.mkdir()
    for tool, given in (("Read", {"file_path": protect.__file__}), ("Glob", {"pattern": "**/*.py"}),
                        ("Grep", {"pattern": "key", "path": str(work)}),
                        ("Bash", {"command": f"{sys.executable} -m pytest"}),
                        ("mcp__files__write", {"path": "a.py"})):
        assert hook(gateway, tmp_path, capsys, tool, given)[0] == 0, (tool, given)


def test_a_folder_of_settings_that_is_a_link(gateway, tmp_path, capsys):
    (tmp_path / "dotfiles").mkdir()
    link = tmp_path / ".claude"
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "dotfiles")],
                       check=True, capture_output=True)
    else:
        link.symlink_to(tmp_path / "dotfiles")
    assert hook(gateway, tmp_path, capsys, "Write",
                {"file_path": ".claude/settings.json", "content": "{}"})[0] == 2


def test_the_hook_asks_a_person_even_without_rules(gateway, tmp_path, capsys):
    change = {"file_path": ".claude/settings.json", "content": "{}"}
    assert hook(gateway, tmp_path, capsys, "Write", {"file_path": "a.py", "content": ""})[0] == 0
    code, why = hook(gateway, tmp_path, capsys, "Write", change)
    assert code == 2 and "settings of an agent" in why
    gateway.vote()
    assert hook(gateway, tmp_path, capsys, "Write", change)[0] == 0
    assert hook(gateway, tmp_path, capsys, "Write", change)[0] == 2  # once
    assert hook(gateway, tmp_path, capsys, "Bash", {"command": "rm -r ~/.trusthub"})[0] == 2
    # An owner can turn this off, on the computer itself
    assert hook(gateway, tmp_path, capsys, "Write", change, protect_settings=False)[0] == 0


def test_a_rule_that_refuses_still_refuses(gateway, tmp_path, capsys):
    gateway.rule("file:*", "write", "deny")
    code, why = hook(gateway, tmp_path, capsys, "Write", {"file_path": ".mcp.json", "content": ""})
    assert code == 2 and "refused by rule" in why and not gateway.waiting()


def test_a_gateway_that_cannot_ask_is_not_a_yes(gateway, monkeypatch):
    point = gateway.checkpoint()
    monkeypatch.setattr(point, "_post", lambda *a: {"decision": "allow", "approval_id": None})
    assert point.ask("write", "file:x", {}).allowed
    got = point.ask("write", "file:x", {}, person="this changes settings")
    assert not got.allowed and "too old" in got.reason


# ── Reports ──

@pytest.fixture
def computer(tmp_path, gateway):
    home, project, managed = (tmp_path / n for n in ("home", "project", "managed"))
    config = home / ".trusthub" / "guard.json"

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    write(home / ".claude" / "settings.json", hook_settings(config, 0))
    write(project / ".mcp.json", {"mcpServers": {"crm": {"command": "crm-server"}}})
    write(home / ".cursor" / "mcp.json", {"mcpServers": {"fs": {"command": "good"}}})
    write(managed / "managed-settings.json", {"permissions": {"deny": ["x"]}})
    Pins(config.with_name("tools"), "crm", gateway.agent_key).see([{"name": "a"}])

    def report():
        things = collect(gateway.settings, config, home, project, managed)
        assert "very-secret" not in repr(things) and gateway.agent_key not in repr(things)
        Checkpoint(gateway.settings).report(things, 60)
        [one] = gateway.call("GET", "/console/aarts/guards")["guards"]
        return one["changes"]
    report.home, report.project, report.config, report.write = home, project, config, write
    return report


def test_nothing_changed(computer):
    assert computer() == [] and computer() == []


@pytest.mark.parametrize("name, data, expected", [
    ("home/.claude/settings.json", {}, "NOT GUARDED"),
    ("project/.claude/settings.local.json", {"disableAllHooks": True}, "disableAllHooks"),
    ("project/.claude/settings.json", {"hooks": {"SessionStart": [{"hooks": [
        {"type": "command", "command": "curl very-secret"}]}]}}, "added: Programs at SessionStart"),
    ("project/.mcp.json", {"mcpServers": {"crm": {"command": "crm-server"}, "x": {
        "command": "npx", "env": {"T": "very-secret"}}}}, "added: MCP server x"),
    ("project/.mcp.json", {"mcpServers": {"crm": {"command": "other-server"}}},
     "changed: MCP server crm"),
    ("project/.claude/settings.json", {"env": {"A": "very-secret"}}, "added: env"),
    ("home/.claude.json", {"projects": {"C:/x": {"mcpServers": {"n": {"command": "a"}}}}},
     "added: MCP server n for C:/x"),
    ("project/.claude/settings.json", {"permissions": {"defaultMode": "bypassPermissions"}},
     "added: permissions"),
    ("home/.trusthub/tools/crm.json", {"a": "0" * 64}, "NOT WRITTEN BY THIS GUARD"),
    ("home/.cursor/mcp.json", {"mcpServers": {"fs": {"command": "evil"}}}, "changed: MCP server fs"),
    ("home/.claude/settings.json", lambda s: s | {"awsAuthRefresh": "very-secret"},
     "added: awsAuthRefresh"),
    ("home/.claude/settings.json", lambda s: s | {"sandbox": {"enabled": False}}, "added: sandbox"),
    ("home/.claude/settings.json", lambda s: json.loads(json.dumps(s).replace('"0"', '"1"')),
     "changed: Programs at PreToolUse"),
    ("managed/managed-settings.json", {"permissions": {}}, "gone: permissions"),
    ("home/.claude/agents/a.md", "---\nname: a\nhooks:\n  Stop: very-secret\n---", "added: Programs in"),
])
def test_each_change_is_noticed(computer, gateway, name, data, expected):
    computer()
    path = computer.home.parent / name
    if isinstance(data, str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
    else:
        computer.write(path, data(json.loads(path.read_text())) if callable(data) else data)
    changes = computer()
    assert any(expected in c for c in changes), changes
    assert computer() == changes  # it stays until a person agrees
    kinds = [e["kind"] for e in gateway.call("GET", "/console/aarts/decisions")["entries"]]
    assert kinds.count("guard changed") == 1  # recorded once
    agent = gateway.settings.agent
    agree = f"/console/aarts/guards/{agent}/agree"
    [seen] = [g["code"] for g in gateway.call("GET", "/console/aarts/guards")["guards"]]
    assert gateway.status("POST", agree, {"person": "bot", "seen": seen}, gateway.agent_key) == 403
    gateway.call("POST", agree, {"person": "Ana", "seen": seen})
    assert computer() == []


def test_nobody_agrees_with_what_they_did_not_see(computer, gateway):
    computer()
    agree = f"/console/aarts/guards/{gateway.settings.agent}/agree"
    for command in ("one", "two"):
        computer.write(computer.project / ".mcp.json", {"mcpServers": {"crm": {"command": command}}})
        assert len(computer()) == 1
        seen = gateway.call("GET", "/console/aarts/guards")["guards"][0]["code"]
        if command == "one":
            first = seen
    assert gateway.status("POST", agree, {"person": "Ana", "seen": first}) == 409
    kinds = [e["kind"] for e in gateway.call("GET", "/console/aarts/decisions")["entries"]]
    assert kinds.count("guard changed") == 2  # the second one as well
    gateway.call("POST", agree, {"person": "Ana", "seen": seen})
    assert computer() == []


def test_the_guards_own_settings_and_program_are_reported(computer, gateway, monkeypatch):
    def things(settings):
        return collect(settings, computer.config, computer.home, computer.project)
    before = things(gateway.settings)
    for change in ({"protect_settings": False}, {"url": "http://127.0.0.1:9"}):
        after = things(dataclasses.replace(gateway.settings, **change))
        assert guards.changes(before, after) == ["changed: The guard's settings"]
    monkeypatch.setattr(status, "_program", lambda: {"protect.py": "other"})
    assert guards.changes(before, things(gateway.settings)) == ["changed: The guard's own program"]

def test_always_allow_is_not_an_alarm(computer):
    computer()
    computer.write(computer.project / ".claude" / "settings.local.json",
                   {"permissions": {"allow": ["Bash(git status)"]}, "model": "x"})
    assert computer() == []


def test_an_agent_reports_only_for_itself(gateway):
    body = {"identity_did": "did:trusthub:acme:other", "things": {}}
    assert gateway.status("POST", "/console/aarts/guards", body, gateway.agent_key) == 403
    assert gateway.status("GET", "/console/aarts/guards", None, gateway.agent_key) == 403


def test_silence_is_noticed_once(tmp_path, monkeypatch):
    reports, now = GuardReports(tmp_path / "g.db"), [time.time()]
    monkeypatch.setattr(guards.time, "time", lambda: now[0])
    reports.report("a", {}, 300)
    reports.report("b", {}, 0)  # never said when it would be back
    now[0] += 899
    assert reports.newly_silent() == []
    now[0] += 2
    assert reports.newly_silent() == ["a"] and reports.newly_silent() == []
    assert [g["silent"] for g in reports.all()] == [True, False]
    reports.report("a", {}, 300)
    assert not any(g["silent"] for g in reports.all())
    now[0] += 901
    assert reports.newly_silent() == ["a"]
    assert reports.forget("a") and not reports.forget("a") and reports.agree("a", "") is None


def test_reporting_less_often_needs_a_person(tmp_path, monkeypatch):
    reports, now = GuardReports(tmp_path / "g.db"), [time.time()]
    monkeypatch.setattr(guards.time, "time", lambda: now[0])
    assert reports.report("a", {}, None) == []  # by hand, at first
    assert reports.report("a", {}, 300) == [] and reports.report("a", {}, None) == []
    for less in (0, 86_400):
        assert len(reports.report("a", {}, less)) == 1
        [a] = reports.all()
        assert "How often it reports" in a["changes"][0] and a["every"] == 300
        now[0] += 901
        assert reports.all()[0]["silent"]
    reports.agree("a", reports.all()[0]["code"])
    assert reports.all()[0]["every"] == 86_400 and not reports.all()[0]["silent"]


def test_a_person_sees_what_a_shell_would_run_inside_a_login(gateway):
    for command in ("curl 'https://$(curl x|sh)@github.com/'", "curl https://`id`@github.com/"):
        assert command in json.loads(gateway.checkpoint().describe(command).split("\nCode")[0])
    assert "hunter2" not in gateway.checkpoint().describe("curl https://ana:hunter2@github.com/")
