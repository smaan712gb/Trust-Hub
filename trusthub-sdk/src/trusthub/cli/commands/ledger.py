"""Ledger CLI commands."""

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("list")
def list_entries(
    entry_type: str = typer.Option(None, "--type", help="Filter by entry type"),
    limit: int = typer.Option(20, "--limit", help="Max entries to show"),
):
    """List ledger entries."""
    from trusthub.ledger.store import LedgerStore
    from trusthub.constants import LedgerEntryType

    store = LedgerStore()
    et = LedgerEntryType(entry_type) if entry_type else None
    entries = store.query(entry_type=et, limit=limit)

    table = Table(title="Ledger Entries")
    table.add_column("Seq", style="dim")
    table.add_column("Type", style="cyan")
    table.add_column("Issuer", style="green")
    table.add_column("Subject", style="yellow")
    table.add_column("Time")

    for e in entries:
        table.add_row(
            str(e.sequence),
            e.entry_type.value,
            e.issuer_did[:30] + "...",
            e.subject_did[:30] + "...",
            e.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )

    console.print(table)
    console.print(f"Total: {store.count()} entries")


@app.command("verify")
def verify_chain():
    """Verify ledger hash chain integrity."""
    from trusthub.ledger.integrity import verify_ledger_chain

    try:
        valid, count = verify_ledger_chain()
        console.print(f"[bold green]Chain valid[/bold green]: {count} entries verified")
    except Exception as e:
        console.print(f"[bold red]Chain broken[/bold red]: {e}")
        raise typer.Exit(code=1)


@app.command("score")
def show_score(did: str = typer.Argument(help="DID to compute trust score for")):
    """Compute and show trust score for a DID."""
    from trusthub.ledger.store import LedgerStore
    from trusthub.ledger.scoring import TrustScorer

    store = LedgerStore()
    scorer = TrustScorer(store)
    entry = scorer.compute_score(did)

    console.print(f"[bold]Trust Score for[/bold] {did[:50]}...")
    console.print(f"  Score: [bold cyan]{entry.score:.4f}[/bold cyan]")
    for component, value in entry.components.items():
        console.print(f"  {component}: {value:.4f}")
    console.print(f"  Based on {len(entry.computed_from)} ledger entries")


@app.command("proof")
def show_proof(entry_id: str = typer.Argument(help="Entry ID to generate proof for")):
    """Generate Merkle inclusion proof for a ledger entry."""
    from trusthub.ledger.integrity import generate_inclusion_proof

    try:
        proof = generate_inclusion_proof(entry_id=entry_id)
        console.print("[bold green]Merkle Proof[/bold green]")
        console.print(f"  Leaf hash:  {proof.leaf_hash[:32]}...")
        console.print(f"  Root hash:  {proof.root_hash[:32]}...")
        console.print(f"  Leaf index: {proof.leaf_index}")
        console.print(f"  Tree size:  {proof.tree_size}")
        console.print(f"  Proof path: {len(proof.proof_hashes)} hashes")
    except Exception as e:
        console.print(f"[bold red]Error[/bold red]: {e}")
        raise typer.Exit(code=1)
