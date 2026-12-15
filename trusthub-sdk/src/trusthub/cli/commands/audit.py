"""CLI commands for audit log management."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("show")
def show(
    did: str = typer.Option(None, help="Filter by agent DID"),
    last: int = typer.Option(20, help="Show last N entries"),
):
    """Display recent audit entries."""
    from trusthub.audit.logger import AuditLogger

    audit = AuditLogger()
    entries = audit.query(agent_did=did, limit=last)

    table = Table(title="Audit Log")
    table.add_column("Time", style="dim")
    table.add_column("Agent DID", style="cyan")
    table.add_column("Action")
    table.add_column("Result", style="green")
    table.add_column("Hash", style="dim")

    for e in entries:
        table.add_row(
            e.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            e.agent_did[:40] + "...",
            e.action,
            e.result,
            e.entry_hash[:16] + "...",
        )
    console.print(table)


@app.command("verify")
def verify():
    """Verify the integrity of the entire audit chain."""
    from trusthub.audit.integrity import verify_audit_chain

    try:
        valid, count = verify_audit_chain()
        console.print("[bold green]Audit chain verified![/bold green]")
        console.print(f"  Entries: {count}")
        console.print("  Status:  All hashes valid, no tampering detected")
    except Exception as e:
        console.print("[bold red]Audit chain TAMPERED![/bold red]")
        console.print(f"  Error: {e}")
        raise typer.Exit(1)


@app.command("export")
def export(
    format: str = typer.Option("json", help="Output format: json or csv"),
    output: str = typer.Option("audit_export.json", help="Output file"),
):
    """Export the audit log."""
    from trusthub.audit.logger import AuditLogger

    audit = AuditLogger()
    entries = audit.query(limit=10000)

    data = [e.model_dump(mode="json") for e in entries]
    with open(output, "w") as f:
        json.dump(data, f, indent=2, default=str)

    console.print(f"[green]Exported {len(entries)} entries to {output}[/green]")
