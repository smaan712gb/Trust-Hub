"""CLI commands for Trust Hub Console management."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(no_args_is_help=True)
console = Console()

DEFAULT_URL = "http://localhost:8000"


def _url(base: str, path: str) -> str:
    return f"{base.rstrip('/')}{path}"


# --- Identity ---

identity_app = typer.Typer(no_args_is_help=True)
app.add_typer(identity_app, name="identity", help="Manage identities via console API")


@identity_app.command("list")
def identity_list(
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """List all registered DIDs."""
    import httpx

    resp = httpx.get(_url(url, "/console/identity/dids"))
    resp.raise_for_status()
    data = resp.json()

    table = Table(title="Registered DIDs")
    table.add_column("DID", style="cyan")
    table.add_column("Entity Type")
    table.add_column("Status", style="green")

    for d in data.get("dids", []):
        table.add_row(d.get("did", ""), d.get("entity_type", ""), d.get("status", ""))
    console.print(table)
    console.print(f"Total: {data.get('total', 0)}")


@identity_app.command("create")
def identity_create(
    org: str = typer.Argument(..., help="Organization ID"),
    entity_type: str = typer.Option("agent", help="Entity type"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Create a new DID."""
    import httpx

    resp = httpx.post(
        _url(url, "/console/identity/dids"),
        json={"org": org, "entity_type": entity_type},
    )
    resp.raise_for_status()
    data = resp.json()
    console.print(f"[green]Created DID:[/green] {data['did']}")


@identity_app.command("stats")
def identity_stats(
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Show identity statistics."""
    import httpx

    resp = httpx.get(_url(url, "/console/identity/stats"))
    resp.raise_for_status()
    data = resp.json()
    console.print(f"Total DIDs: {data['total']}")
    for k, v in data.get("by_type", {}).items():
        console.print(f"  {k}: {v}")


# --- Policy ---

policy_app = typer.Typer(no_args_is_help=True)
app.add_typer(policy_app, name="policy", help="Manage policies via console API")


@policy_app.command("list")
def policy_list(
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """List policy rules."""
    import httpx

    resp = httpx.get(_url(url, "/console/policy/rules"))
    resp.raise_for_status()
    data = resp.json()

    table = Table(title="Policy Rules")
    table.add_column("Name", style="cyan")
    table.add_column("Subject")
    table.add_column("Effect", style="green")
    table.add_column("Priority")

    for r in data.get("rules", []):
        table.add_row(r["name"], r.get("subject", "*"), r["effect"], str(r.get("priority", 0)))
    console.print(table)


@policy_app.command("add")
def policy_add(
    name: str = typer.Argument(..., help="Rule name"),
    subject: str = typer.Option("*", help="Subject pattern"),
    effect: str = typer.Option("allow", help="Effect: allow or deny"),
    priority: int = typer.Option(0, help="Rule priority"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Add a policy rule."""
    import httpx

    resp = httpx.post(
        _url(url, "/console/policy/rules"),
        json={"name": name, "subject": subject, "effect": effect, "priority": priority},
    )
    resp.raise_for_status()
    console.print(f"[green]Rule '{name}' added[/green]")


@policy_app.command("test")
def policy_test(
    agent_did: str = typer.Argument(..., help="Agent DID to test"),
    action: str = typer.Option("tool_call", help="Action to test"),
    resource: str = typer.Option("*", help="Resource to test"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Test a policy decision."""
    import httpx

    resp = httpx.post(
        _url(url, "/console/policy/test"),
        json={"agent_did": agent_did, "action": action, "resource": resource},
    )
    resp.raise_for_status()
    data = resp.json()
    effect = data["effect"]
    color = "green" if effect == "allow" else "red"
    console.print(f"Effect: [{color}]{effect}[/{color}]")


@policy_app.command("export")
def policy_export(
    output: str = typer.Option("policy_export.json", help="Output file"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Export policy configuration."""
    import httpx

    resp = httpx.get(_url(url, "/console/policy/export"))
    resp.raise_for_status()
    with open(output, "w") as f:
        json.dump(resp.json(), f, indent=2)
    console.print(f"[green]Policy exported to {output}[/green]")


# --- Audit ---

audit_app = typer.Typer(no_args_is_help=True)
app.add_typer(audit_app, name="audit", help="View audit log via console API")


@audit_app.command("list")
def audit_list(
    limit: int = typer.Option(20, help="Max entries"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """List audit entries."""
    import httpx

    resp = httpx.get(_url(url, f"/console/audit/entries?limit={limit}"))
    resp.raise_for_status()
    data = resp.json()

    table = Table(title="Audit Entries")
    table.add_column("Time", style="dim")
    table.add_column("Agent DID", style="cyan")
    table.add_column("Action")
    table.add_column("Result", style="green")

    for e in data.get("entries", []):
        table.add_row(
            e.get("timestamp", "")[:19],
            (e.get("agent_did", "") or "")[:40],
            e.get("action", ""),
            e.get("result", ""),
        )
    console.print(table)


@audit_app.command("verify")
def audit_verify(
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Verify audit chain integrity."""
    import httpx

    resp = httpx.get(_url(url, "/console/audit/verify"))
    resp.raise_for_status()
    data = resp.json()
    if data["valid"]:
        console.print(f"[bold green]Audit chain verified![/bold green] ({data['count']} entries)")
    else:
        console.print("[bold red]Audit chain INVALID![/bold red]")


# --- Ledger ---

ledger_app = typer.Typer(no_args_is_help=True)
app.add_typer(ledger_app, name="ledger", help="View trust ledger via console API")


@ledger_app.command("list")
def ledger_list(
    limit: int = typer.Option(20, help="Max entries"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """List ledger entries."""
    import httpx

    resp = httpx.get(_url(url, f"/console/ledger/entries?limit={limit}"))
    resp.raise_for_status()
    data = resp.json()

    table = Table(title="Ledger Entries")
    table.add_column("ID", style="dim")
    table.add_column("Type", style="cyan")
    table.add_column("Issuer")
    table.add_column("Subject")

    for e in data.get("entries", []):
        table.add_row(
            e.get("entry_id", "")[:16],
            e.get("entry_type", ""),
            (e.get("issuer_did", "") or "")[:30],
            (e.get("subject_did", "") or "")[:30],
        )
    console.print(table)
    console.print(f"Total: {data.get('count', 0)}")


@ledger_app.command("score")
def ledger_score(
    did: str = typer.Argument(..., help="DID to check trust score"),
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Get trust score for a DID."""
    import httpx

    resp = httpx.get(_url(url, f"/console/ledger/scores/{did}"))
    resp.raise_for_status()
    data = resp.json()
    score = data["score"]
    color = "green" if score >= 0.7 else "yellow" if score >= 0.4 else "red"
    console.print(f"Trust Score for {did}: [{color}]{score:.2f}[/{color}]")
    for k, v in data.get("components", {}).items():
        console.print(f"  {k}: {v:.3f}")


@ledger_app.command("verify")
def ledger_verify(
    url: str = typer.Option(DEFAULT_URL, help="Gateway URL"),
):
    """Verify ledger chain integrity."""
    import httpx

    resp = httpx.get(_url(url, "/console/ledger/verify"))
    resp.raise_for_status()
    data = resp.json()
    if data["valid"]:
        console.print(f"[bold green]Ledger chain verified![/bold green] ({data['count']} entries)")
    else:
        console.print("[bold red]Ledger chain INVALID![/bold red]")
