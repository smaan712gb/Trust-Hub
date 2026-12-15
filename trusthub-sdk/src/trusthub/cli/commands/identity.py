"""CLI commands for DID management."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from trusthub.agent.trust_agent import TrustAgent
from trusthub.identity.registry import DIDRegistry

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("generate")
def generate(
    org: str = typer.Option(..., help="Organization identifier"),
    type: str = typer.Option("agent", help="Entity type: human, agent, organization, orchestrator"),
    level: int = typer.Option(3, help="NIST security level: 2, 3, or 5"),
    capabilities: str = typer.Option("", help="Comma-separated capabilities"),
    no_hybrid: bool = typer.Option(False, help="Disable hybrid ECC mode"),
):
    """Generate a new DID with PQC keypair."""
    caps = [c.strip() for c in capabilities.split(",") if c.strip()] if capabilities else None

    agent = TrustAgent.create(
        org=org,
        entity_type=type,
        security_level=level,
        capabilities=caps,
        hybrid_mode=not no_hybrid,
    )

    # Store in registry
    registry = DIDRegistry()
    registry.store(agent.did_document)

    console.print("\n[bold green]DID created successfully![/bold green]")
    console.print(f"  DID:    {agent.did}")
    console.print(f"  Type:   {type}")
    console.print(f"  Level:  {level}")
    console.print(f"  Hybrid: {not no_hybrid}")
    if caps:
        console.print(f"  Caps:   {', '.join(caps)}")


@app.command("show")
def show(did: str = typer.Argument(..., help="The DID to display")):
    """Display a DID document as JSON."""
    registry = DIDRegistry()
    try:
        doc = registry.get(did)
        doc_json = doc.model_dump(by_alias=True, mode="json")
        console.print_json(json.dumps(doc_json, indent=2, default=str))
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command("list")
def list_dids(
    org: str = typer.Option(None, help="Filter by organization"),
    format: str = typer.Option("table", help="Output format: table or json"),
):
    """List all DIDs in the registry."""
    registry = DIDRegistry()
    dids = registry.list_dids(org=org)

    if format == "json":
        console.print_json(json.dumps(dids))
        return

    table = Table(title="Trust Hub DIDs")
    table.add_column("DID", style="cyan")
    table.add_column("Status", style="green")
    for did in dids:
        table.add_row(did, "active")
    console.print(table)


@app.command("export")
def export(
    did: str = typer.Argument(..., help="The DID to export"),
    output: Path = typer.Option("did_document.json", help="Output file path"),
):
    """Export a DID document to a JSON file."""
    registry = DIDRegistry()
    try:
        doc = registry.get(did)
        doc_json = doc.model_dump(by_alias=True, mode="json")
        output.write_text(json.dumps(doc_json, indent=2, default=str))
        console.print(f"[green]Exported to {output}[/green]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
