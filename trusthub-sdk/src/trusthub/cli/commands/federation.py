"""CLI commands for federation management."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("config")
def config_show():
    """Show current federation configuration."""
    console.print("[bold]Federation Configuration[/bold]")
    console.print("  No active federations configured.")
    console.print("  Use the gateway console API to establish federation agreements.")


@app.command("trust")
def trust(
    org: str = typer.Argument(..., help="Remote organization to check"),
    url: str = typer.Option("http://localhost:8000", help="Gateway URL"),
):
    """Check trust level with a federated organization."""
    import httpx

    try:
        resp = httpx.get(f"{url.rstrip('/')}/console/org/{org}/stats")
        resp.raise_for_status()
        data = resp.json()
        console.print(f"[bold]Organization:[/bold] {org}")
        console.print(f"  DIDs:        {data.get('total_dids', 0)}")
        console.print(f"  Credentials: {data.get('credential_count', 0)}")
        console.print(f"  Delegations: {data.get('delegation_count', 0)}")
    except Exception:
        console.print(f"[yellow]Could not connect to gateway at {url}[/yellow]")


@app.command("resolve")
def resolve(
    did: str = typer.Argument(..., help="DID to resolve via federation"),
    url: str = typer.Option("http://localhost:8000", help="Gateway URL"),
):
    """Resolve a DID through the federated resolver."""
    import httpx

    try:
        resp = httpx.get(f"{url.rstrip('/')}/console/identity/dids/{did}")
        if resp.status_code == 200:
            doc = resp.json()
            console.print(f"[green]Resolved:[/green] {doc['id']}")
        elif resp.status_code == 404:
            console.print(f"[red]DID not found:[/red] {did}")
        else:
            console.print(f"[yellow]Unexpected response: {resp.status_code}[/yellow]")
    except Exception:
        console.print(f"[yellow]Could not connect to gateway at {url}[/yellow]")
