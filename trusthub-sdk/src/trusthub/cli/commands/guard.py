"""CLI for the guard: ask Trust Hub before a coding agent or an MCP client uses a tool."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)

FOLDER = Path.home() / ".trusthub"
CONFIG = typer.Option(FOLDER / "guard.json", help="The guard's settings")
WAIT = typer.Option(0, min=0, max=3600, help="Seconds to wait when a person has to approve")


@app.command()
def setup(
    url: str = typer.Option(..., help="The gateway's address"),
    agent: str = typer.Option(..., help="The agent's ID, such as did:trusthub:acme:ana-laptop"),
    key: str = typer.Option(..., prompt="The agent's key", hide_input=True,
                            help="An agent key. Leave this out and you are asked for it"),
    ca_file: Path | None = typer.Option(None, exists=True, help="Your own certificate authority"),
    proxy: str = typer.Option("", help="Your network's proxy, such as http://proxy:8080"),
    share_details: bool = typer.Option(
        True, help="Send what an action does, with private values hidden, for the person who"
                   " approves"),
    protect_settings: bool = typer.Option(
        True, help="A person approves each change to the settings of an agent or of this guard"),
    config: Path = CONFIG,
):
    """Save the gateway's address and this agent's key, and try them."""
    from trusthub.guard.checkpoint import Checkpoint, GuardError, Settings

    try:
        settings = Settings(url, agent, key.strip(), str(ca_file.resolve()) if ca_file else "",
                            proxy, share_details, protect_settings)
        answer = Checkpoint(settings).ask("use", "trusthub:guard-setup", {})
        settings.save(config)
    except (GuardError, OSError) as e:
        raise typer.BadParameter(str(e)) from None
    typer.echo(f"Saved in {config}")
    typer.echo("The gateway " + ("answers, and allows actions that no rule names."
                                 if answer.allowed else f"said: {answer.reason}"))


@app.command("claude-code")
def claude_code(
    config: Path = CONFIG, wait: int = WAIT,
    managed: bool = typer.Option(False, help="For an administrator: users cannot turn it off"),
):
    """Print the settings that make Claude Code ask first. Changes nothing itself."""
    from trusthub.guard.claude_code import hook_settings, managed_settings
    from trusthub.guard.find import _managed

    typer.echo(json.dumps((managed_settings if managed else hook_settings)(config, wait), indent=2))
    place = _managed() / "managed-settings.json" if managed else "~/.claude/settings.json"
    typer.echo(f"Add this to {place}. Needs Claude Code 2.1.295 or newer.", err=True)


@app.command("claude-code-hook", hidden=True)
def claude_code_hook(config: Path = CONFIG, wait: int = WAIT):
    """Answer one question from Claude Code."""
    from trusthub.guard.claude_code import run

    raise typer.Exit(run(config, wait))


@app.command("mcp", context_settings={"ignore_unknown_options": True})
def mcp(
    command: list[str] = typer.Argument(..., help="After --, the command that starts the server"),
    name: str = typer.Option(..., help="The server's name in your rules"),
    config: Path = CONFIG, wait: int = WAIT,
):
    """Start an MCP server, and check every use of it first."""
    from trusthub.guard.checkpoint import Checkpoint, GuardError, Settings
    from trusthub.guard.mcp import Pins, run

    try:
        settings = Settings.load(config)
        run(name, command, Checkpoint(settings, wait, config),
            Pins(config.with_name("tools"), name, settings.key))
    except (GuardError, OSError) as e:
        typer.echo(f"trusthub guard: {e}", err=True)
        raise typer.Exit(1) from None


@app.command()
def accept(name: str = typer.Argument(...), config: Path = CONFIG):
    """After a server changed its tools, and you read them: trust them as they are now."""
    from trusthub.guard.checkpoint import GuardError
    from trusthub.guard.mcp import Pins

    try:
        known = Pins.forget(config.with_name("tools"), name)
    except GuardError as e:
        raise typer.BadParameter(str(e)) from None
    typer.echo("Restart the server. Its tools are remembered again at the next start."
               if known else f"Nothing is remembered about {name}.")


@app.command()
def status(
    report: bool = typer.Option(False, help="Send it to the gateway, which shows any change"),
    every: int | None = typer.Option(
        None, min=0, max=1440, help="With --report: the minutes until you run this again. After"
        " three times that long, the gateway says so. Leave it out and it stays as it was"),
    project: Path | None = typer.Option(None, exists=True, file_okay=False),
    home: Path = typer.Option(Path.home(), exists=True, file_okay=False, help="Whose settings"),
    config: Path = CONFIG,
):
    """Show what decides how the agents on this computer behave."""
    from trusthub.guard.checkpoint import Checkpoint, GuardError, Settings
    from trusthub.guard.status import collect

    try:
        settings = Settings.load(config)
        things = collect(settings, config, home, project)
        if not report:
            for name, state in things.items():
                typer.echo(f"{name}: {state}")
            return
        new = Checkpoint(settings).report(things, None if every is None else every * 60)
    except (GuardError, OSError) as e:
        typer.echo(f"trusthub guard: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Reported {len(things)} things. New changes: {new}")


@app.command()
def find(
    project: Path = typer.Option(Path("."), exists=True, file_okay=False),
    home: Path = typer.Option(Path.home(), exists=True, file_okay=False, help="Whose settings"),
    as_json: bool = typer.Option(False, "--json"),
):
    """List AI agents and MCP servers set up on this computer, and which have no guard."""
    from dataclasses import asdict

    from trusthub.guard.find import find as look

    found = look(home, project)
    if as_json:
        typer.echo(json.dumps([asdict(f) for f in found], indent=1))
    else:
        words = {True: "guarded     ", False: "NOT GUARDED ", None: "cannot guard"}
        for f in found:
            typer.echo(f"{words[f.guarded]}  {f.program}: {f.what}  ({f.file})"
                       + (f"  {f.note}" if f.note else ""))
        typer.echo("This looks only at the settings of programs it knows: Claude Code, Claude"
                   " Desktop, Cursor, VS Code, Windsurf, Codex and Gemini CLI.")
    if any(f.guarded is not True for f in found):
        sys.exit(1)
