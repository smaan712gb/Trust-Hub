"""CLI commands for secure MCP transport."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("test")
def test_handshake(
    level: int = typer.Option(3, help="Security level: 3 or 5"),
):
    """Run a local PQuAKE handshake test between two agents."""
    from trusthub.transport.secure_mcp import perform_local_handshake

    console.print(f"[bold]Running PQuAKE handshake test (level {level})...[/bold]")

    try:
        init_sess, resp_sess = perform_local_handshake(
            "did:trusthub:test:alice",
            "did:trusthub:test:bob",
            security_level=level,
        )

        # Test encrypted communication
        test_messages = [
            b"Hello from Alice",
            b"Hello from Bob",
            b'{"tool": "payment_api", "amount": 1000}',
        ]

        for msg in test_messages:
            encrypted = init_sess.encrypt(msg)
            decrypted = resp_sess.decrypt(encrypted)
            assert decrypted == msg

        console.print("[green]Handshake successful![/green]")
        console.print(f"  Session ID:  {init_sess.session_id}")
        console.print(f"  Messages:    {len(test_messages)} exchanged and verified")
        console.print("  Encryption:  AES-256-GCM with ML-KEM derived keys")
    except Exception as e:
        console.print(f"[red]Handshake failed: {e}[/red]")
        raise typer.Exit(1)
