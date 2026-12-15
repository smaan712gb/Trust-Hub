"""CLI commands for signing and verification."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("message")
def sign_message(
    text: str = typer.Option(None, help="Text to sign"),
    input: Path = typer.Option(None, help="File to sign"),
):
    """Sign a message with a TrustAgent identity."""
    if not text and not input:
        console.print("[red]Provide --text or --input[/red]")
        raise typer.Exit(1)

    message = text.encode() if text else input.read_bytes()  # type: ignore[union-attr]

    from trusthub.agent.trust_agent import TrustAgent

    agent = TrustAgent.create(org="cli-user", entity_type="human")
    signed = agent.sign_message(message)

    console.print("[green]Message signed successfully![/green]")
    console.print(f"  DID:         {agent.did}")
    console.print(f"  Algorithm:   {signed.algorithm}")
    console.print(f"  Fingerprint: {signed.signer_fingerprint}")
    console.print(f"  Sig length:  {len(signed.signature)} bytes")
