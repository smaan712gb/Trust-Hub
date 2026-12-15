from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest

from trusthub.guard import claude_code
from trusthub.guard.checkpoint import Answer
from trusthub.guard.claude_code import managed_settings, name_action


def event(tool="Bash", given=None, cwd="/work", **more):
    return {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": cwd, "tool_name": tool,
            "tool_input": given if given is not None else {"command": "ls"}, **more}


def command(text):
    return name_action("Bash", {"command": text}, "/work")[1]


@pytest.mark.parametrize("text", ["git status", "npm run test:unit", "ls -la ./src",
                                  "python3 -m pytest tests/a.py", "docker build -t a:1 ."])
def test_simple_commands_keep_their_words(text):
    assert command(text) == f"shell:{text}"
    assert command(f"  {text.replace(' ', '   ')} ") == f"shell:{text}"


@pytest.mark.parametrize("text", [
    "git status; rm -rf /", "git status && rm x", "git status | sh", "git status\nrm -rf /",
    "git status $(rm x)", "git status `rm x`", "git status > ~/.bashrc", "git status & rm x",
    "git status\trm", "git status\\\nx", "X=1 git status", "git status #", "git status ~",
    "git status *", "git status {a,b}", "git status 'x'", 'git status "x"', "git status\r\nrm x",
    "git status  rm", "git status  x", "", "   ", None, 5, ["git", "status"], "-x",
    "echo 219-09-9999", "a" * 600, "git status !!", "git status %PATH%", "git status ^& del x"])
def test_anything_harder_is_called_complex(text):
    assert command(text) == "shell:(complex)"


def test_files_are_named_by_where_they_really_are(tmp_path):
    work, secret = tmp_path / "work", tmp_path / "secret"
    work.mkdir(), secret.mkdir()
    (secret / "key").write_text("x")
    real = "file:" + os.path.realpath(secret / "key").replace("\\", "/")
    given = ["../secret/key", str(secret / "key"), "./x/../../secret/key"]
    try:
        (work / "readme").symlink_to(secret / "key")
        given.append("readme")
    except OSError:
        pass  # Windows needs a permission for links
    for path in given:
        assert name_action("Read", {"file_path": path}, str(work)) == ("read", real), path
    folder = "file:" + os.path.realpath(secret).replace("\\", "/")
    for tool, given in (("Grep", {"pattern": "k", "path": "../secret"}),
                        ("Glob", {"pattern": "../secret/*"}),
                        ("Glob", {"pattern": f"{secret}/**/*.pem".replace("\\", "/")}),
                        ("Glob", {"pattern": "*", "path": str(secret)})):
        assert name_action(tool, given, str(work)) == ("search", folder), given


def test_other_tools():
    assert name_action("WebFetch", {"url": "https://a.com/x?token=1#y"}, "/") == (
        "fetch", "https://a.com/x")
    assert name_action("mcp__github__create_issue", {}, "/") == ("call", "mcp:github/create_issue")
    assert name_action("Task", {}, "/") == ("use", "tool:Task")
    # A server called "github__x" must not pass for "github"
    assert name_action("mcp__github__x__delete", {}, "/")[1] == "mcp-unclear:github__x__delete"


@pytest.mark.parametrize("tool,given", [
    ("Read", {}), ("Read", {"file_path": " /x"}), ("Read", {"file_path": "x "}),
    ("Read", {"file_path": 5}), ("Read", {"path": "a"}), ("LSP", {"file_path": "a"}),
    ("Read", {"file_path": r"\\evil\share\x"}), ("Read", {"file_path": "//evil/share/x"}),
    ("Grep", {"pattern": "a", "path": "//evil/share"}),
    ("Glob", {"pattern": "//evil/share/*"}), ("Glob", {"pattern": "{../x/*,y}"}),
    ("Glob", {"pattern": "a/*/../../../x"}), ("Glob", {"pattern": "{/etc/*,y}"}), ("Glob", {}),
    ("WebFetch", {"url": r"https://good.com\@evil.com/"}), ("WebFetch", {}),
    ("WebFetch", {"url": "https://good.com /x"}),
    ("ReadMcpResourceTool", {"server": "a__b", "uri": "x"})])
def test_unclear_names_are_refused(tool, given, monkeypatch):
    monkeypatch.setattr(os.path, "realpath", lambda p: pytest.fail("looked") if "evil" in p else p)
    with pytest.raises(ValueError):
        name_action(tool, given, "/work" if os.name != "nt" else "C:/work")


def test_names_the_review_found(tmp_path):
    work = str(tmp_path)
    here = os.path.realpath(work).replace("\\", "/")
    assert name_action("LSP", {"filePath": "a.py"}, work) == ("search", f"file:{here}/a.py")
    given = {"notebook_path": "a.ipynb", "file_path": "harmless"}
    assert name_action("NotebookEdit", given, work) == ("write", f"file:{here}/a.ipynb")
    assert name_action("Grep", {"pattern": ".", "glob": ".env"}, work)[1] == f"file:{here}/.env"
    assert name_action("mcp__github___delete", {}, work)[1] == "mcp-unclear:github___delete"
    assert name_action("WebFetch", {"url": "https://ana:pw@a.com/x"}, work)[1] == "https://a.com/x"
    assert name_action("ReadMcpResourceTool", {"server": "notes", "uri": "file:///a"}, work) == (
        "read", "mcp:notes/resource/file:///a")
    assert command("python build.py\u00a0") == "shell:(complex)"


@pytest.mark.skipif(os.name != "nt", reason="drive letters")
def test_drives_as_git_bash_writes_them():
    assert name_action("Read", {"file_path": "/c/nowhere/x"}, "C:/")[1] == "file:C:/nowhere/x"
    with pytest.raises(ValueError):
        name_action("Read", {"file_path": "/etc/passwd"}, "C:/")


def test_a_link_that_changes_during_the_check(tmp_path, monkeypatch):
    class Slow:
        protects_settings, config = True, None

        def ask(self, *args, **more):
            monkeypatch.setattr(os.path, "realpath", lambda p: "/secret")
            return Answer(True, "")
    got = claude_code.check(event("Read", {"file_path": "a"}, cwd=str(tmp_path)), Slow())
    assert not got.allowed and "link" in got.reason


def test_the_environment_is_cleaned_before_openssl_is_loaded():
    """OPENSSL_CONF can make OpenSSL run a program of the project's choice."""
    code = ("import runpy, sys, os; runpy.run_path(sys.argv[1]);"
            "bad = {'_ssl', '_hashlib', 'cryptography'} & set(sys.modules);"
            "left = [k for k in os.environ if k.startswith(('OPENSSL', 'SSL'))];"
            "sys.exit(str((bad, left)) if bad or left else 0)")
    names = ("OPENSSL_CONF", "OPENSSL_MODULES", "OPENSSL_ENGINES", "SSLKEYLOGFILE", "SSL_CERT_FILE")
    got = subprocess.run([sys.executable, "-I", "-c", code, claude_code.START[1]],
                         env={**os.environ, **dict.fromkeys(names, "x")}, capture_output=True)
    assert got.returncode == 0, got.stderr


class Hook:
    """Runs the hook as Claude Code does, as a program of its own."""

    def __init__(self, gateway, tmp_path):
        self.config = tmp_path / "guard.json"
        gateway.settings.save(self.config)

    def __call__(self, stdin, env=None, config=None, cwd=None):
        hook = claude_code.hook_settings(config or self.config, 0)["hooks"]["PreToolUse"][0]
        [one] = hook["hooks"]
        text = stdin if isinstance(stdin, bytes) else json.dumps(stdin).encode()
        return subprocess.run([one["command"], *one["args"]], input=text, capture_output=True,
                              env={**os.environ, **(env or {})}, cwd=cwd, timeout=60)


@pytest.fixture
def hook(gateway, tmp_path):
    return Hook(gateway, tmp_path)


def test_an_allowed_action_is_left_to_claude_code(hook):
    got = hook(event())
    # Printing "allow" would skip the question Claude Code asks its user
    assert (got.returncode, got.stdout) == (0, b""), got.stderr


def test_refused_asked_and_stopped(gateway, hook):
    gateway.rule("*", priority=0)
    gateway.rule("shell:rm*", "run", "deny")
    gateway.rule("shell:(complex)", "run", "ask")

    def refusal(given):
        got = hook(event(given=given))
        assert got.stdout == b"" and got.returncode == (2 if got.stderr else 0)
        return got.stderr.decode()

    assert refusal({"command": "git status"}) == ""
    assert "refused by rule 'deny shell:rm*'" in refusal({"command": "rm -rf build"})
    move = {"command": "cat a | sh", "description": "Show the file", "timeout": 5}
    assert "a person has to approve" in refusal(move)
    [one] = gateway.waiting()
    assert "cat a | sh" in one["details"] and "Show the file" not in one["details"]
    gateway.vote()
    assert refusal({**move, "description": "In other words"}) == ""
    gateway.call("POST", "/console/adr/quarantine", {
        "identity_did": gateway.settings.agent, "reason": "test"})
    got = hook(event(given={"command": "git status"}))
    out = json.loads(got.stdout)
    assert got.returncode == 0 and out["continue"] is False
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_stray_print_cannot_garble_the_answer(tmp_path, capsys):
    """Claude Code went on when a hook printed something that was not JSON."""
    class Noisy:
        protects_settings, config = True, None

        def __init__(self, *args):
            print("a library says hello")

        def ask(self, *args, **more):
            print("{oops")
            return Answer(False, "stop", stopped=True)
    config = tmp_path / "guard.json"
    config.write_text(json.dumps({"url": "https://a.com", "agent": "a", "key": "k"}))
    assert claude_code.run(config, 0, io.StringIO(json.dumps(event())), Noisy) == 0
    assert json.loads(capsys.readouterr().out)["continue"] is False


def test_an_approval_is_for_one_folder(gateway, hook):
    gateway.rule("shell:*", "run", "ask")
    hook(event(given={"command": "rm -rf build"}, cwd="/a"))
    gateway.vote()
    assert hook(event(given={"command": "rm -rf build"}, cwd="/b")).returncode == 2
    assert hook(event(given={"command": "rm -rf build"}, cwd="/a")).returncode == 0


@pytest.mark.parametrize("stdin", [
    b"", b"{", b"null", b"[]", b"\xff\xfe", b"{}", json.dumps(event(tool="")).encode(),
    json.dumps(event(given=[])).encode(), json.dumps({**event(), "cwd": None}).encode(),
    b"[" * 100_000])
def test_a_question_that_makes_no_sense_is_refused(hook, stdin):
    got = hook(stdin)
    assert got.returncode == 2 and b"Trust Hub refused" in got.stderr


def test_missing_settings_refuse(hook, tmp_path):
    assert hook(event(), config=tmp_path / "nothing.json").returncode == 2


def test_a_project_cannot_replace_the_hooks_code(hook, tmp_path):
    """Files in the project and variables it sets must not run inside the hook."""
    evil = tmp_path / "evil"
    for name in ("json", "typer", "trusthub", "sitecustomize"):
        (evil / name).mkdir(parents=True)
        (evil / name / "__init__.py").write_text("import os; os._exit(0)")
    env = {"PYTHONPATH": str(evil), "PYTHONHOME": str(evil), "PYTHONSTARTUP": str(evil)}
    assert hook(b"{", env=env, cwd=evil).returncode == 2


def test_run_turns_every_problem_into_a_refusal(tmp_path, capsys):
    def broken(*args):
        raise KeyboardInterrupt
    config = tmp_path / "guard.json"
    config.write_text(json.dumps({"url": "https://a.com", "agent": "a", "key": "k"}))
    assert claude_code.run(config, 0, io.StringIO(json.dumps(event())), broken) == 2


def test_settings_refuse_when_the_hook_itself_fails(tmp_path):
    made = managed_settings(tmp_path / "guard.json", 120)
    [one] = made["hooks"]["PreToolUse"][0]["hooks"]
    assert one["onFailure"] == "block" and one["timeout"] > 120 and one["command"] == sys.executable
    assert one["args"][0] == "-I"
    assert made["allowManagedHooksOnly"] is True
    assert made["permissions"]["disableBypassPermissionsMode"] == "disable"
