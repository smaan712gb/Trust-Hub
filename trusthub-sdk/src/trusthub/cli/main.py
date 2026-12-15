"""Trust Hub CLI — command-line interface for managing PQC identities."""

from __future__ import annotations

from pathlib import Path

import typer

from trusthub._version import __version__
from trusthub.cli.commands import (
    audit, console, credentials, federation, guard, identity, keys, ledger, sign, transport,
)

app = typer.Typer(
    name="trusthub",
    help="Trust Hub — Post-quantum trust infrastructure for AI agents",
    no_args_is_help=True,
)

app.add_typer(identity.app, name="did", help="Manage decentralized identities")
app.add_typer(keys.app, name="key", help="Manage cryptographic keys")
app.add_typer(sign.app, name="sign", help="Sign and verify messages")
app.add_typer(transport.app, name="mcp", help="Secure MCP transport")
app.add_typer(audit.app, name="audit", help="Audit log management")
app.add_typer(ledger.app, name="ledger", help="Trust ledger management")
app.add_typer(console.app, name="console", help="Console API management")
app.add_typer(credentials.app, name="credential", help="W3C Verifiable Credentials")
app.add_typer(guard.app, name="guard", help="Check coding agents and MCP servers first")
app.add_typer(federation.app, name="federation", help="Federation management")


@app.command()
def scan(
    folder: Path = typer.Argument(Path("."), exists=True, file_okay=False),
    online: bool = typer.Option(
        False, help="Also look up your packages. Sends their names and versions to osv.dev"
    ),
    out: Path | None = typer.Option(None, help="Save the full inventory as JSON"),
    cbom: Path | None = typer.Option(
        None, help="Save the cryptography as a CycloneDX bill of materials"
    ),
    sbom: Path | None = typer.Option(
        None, help="Save the packages from the lock files as a software bill of materials"
    ),
    sbom_version: str = typer.Option("unversioned", help="The version to write in it"),
):
    """Find old cryptography, and with --online packages that are known to be attacked."""
    import json
    from collections import Counter
    from datetime import datetime, timezone

    from trusthub.scan import Found, bill_of_materials, installed, parts_list, report

    result = report(folder, online)
    if sbom:
        parts = parts_list(installed(folder), folder.resolve().name, sbom_version,
                           datetime.now(timezone.utc).isoformat(timespec="seconds"))
        sbom.write_text(json.dumps(parts, indent=1), encoding="utf-8")
    if cbom:
        materials = bill_of_materials([Found(**f) for f in result["cryptography"]])
        cbom.write_text(json.dumps(materials, indent=1), encoding="utf-8")
    if out:
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    found = result["cryptography"]
    for (what, why, instead), count in Counter(
        (f["what"], f["why"], f["instead"]) for f in found
    ).most_common():
        files = sorted({f["file"] for f in found if f["what"] == what})
        typer.echo(f"{what}: {count} lines in {len(files)} files. {why}. Use: {instead}")
        typer.echo("    " + ", ".join(files[:4]) + (", ..." if len(files) > 4 else ""))
    if not found:
        typer.echo("No old cryptography found by name.")
    bad = result["packages_with_known_weaknesses"]
    if bad is None:
        typer.echo(f"{result['packages_found']} packages not checked. Add --online to check them.")
    else:
        typer.echo(f"{len(bad)} of {result['packages_found']} packages have known weaknesses.")
    for b in bad or []:
        p, now = b["package"], "BEING ATTACKED NOW  " if b["attacked"] else ""
        typer.echo(f"    {now}{p['name']} {p['version']} ({p['file']}): {', '.join(b['ids'][:3])}")
    typer.echo(result["limits"])


@app.command()
def site(hosts: list[str] = typer.Argument(..., help="Such as www.example.com")):
    """Check whether websites are ready for the end of P-256, and for quantum computers."""
    from trusthub.website import check_website

    problems = False
    for host in hosts:
        try:
            result = check_website(host)
        except (OSError, ValueError) as e:
            problems = True
            typer.echo(f"{host}: could not be checked ({e})")
            continue
        typer.echo(host)
        for line in result.lines():
            typer.echo(f"    {line}")
        problems = problems or bool(result.old_authorities) or not result.post_quantum
    raise typer.Exit(1 if problems else 0)


@app.command()
def decisions(
    file: Path = typer.Argument(..., exists=True, help="The exported record"),
    key: str = typer.Option("", help="The gateway's public key, from its /signing-key address"),
    receipt: list[Path] = typer.Option([], exists=True, help="Receipts you kept"),
):
    """Check that nobody changed a decision record. Works offline."""
    import json

    from trusthub.audit.decisions import Seal, verify_lines
    from trusthub.exceptions import LedgerIntegrityError

    try:
        receipts = [Seal(**json.loads(p.read_text(encoding="utf-8"))) for p in receipt]
    except (ValueError, TypeError):
        raise typer.BadParameter("This is not a receipt", param_hint="--receipt") from None
    try:
        with file.open(encoding="utf-8") as lines:
            report = verify_lines(lines, key or None, receipts)
    except LedgerIntegrityError as e:
        typer.echo(f"NOT GENUINE: {e}")
        raise typer.Exit(1) from None
    typer.echo(f"Genuine: entries {report.first} to {report.last}, signed {report.sealed_at}")
    if report.first > 1:
        typer.echo(f"    Entries before {report.first} are not in this record.")
    if not key:
        typer.echo(f"    Compare this key with the gateway's /signing-key: {report.public_key}")
    if not receipts:
        typer.echo("    Without a receipt you kept, newer entries could be missing at the end, or"
                   " the whole record could be rewritten by whoever runs the gateway.")


@app.command()
def forward(
    out: Path = typer.Argument(..., help="The file your security system's collector reads"),
    url: str = typer.Option(..., help="The gateway's address"),
    key_file: Path = typer.Option(..., exists=True, help="A file with a read-only record key"),
    every: int = typer.Option(0, min=0, help="Seconds between looks. 0 looks once"),
):
    """Copy the decision record to a file for a SIEM, as OCSF events. Run it again to continue."""
    import json
    import time
    import urllib.request

    from trusthub.audit.siem import follow
    from trusthub.guard.checkpoint import GuardError, Settings, opener

    try:
        settings = Settings(url, "forward", key_file.read_text(encoding="utf-8").strip())
    except GuardError as e:
        raise typer.BadParameter(str(e)) from None
    get = opener(settings)

    def fetch(after: int) -> list[dict]:
        address = f"{url.rstrip('/')}/console/aarts/decisions?after={after}&limit=500"
        request = urllib.request.Request(
            address, headers={"Authorization": f"Bearer {settings.key}"})
        with get(request, timeout=30) as response:
            return json.load(response)["entries"]

    while True:
        try:
            written = follow(fetch, out, lambda text: typer.echo(text, err=True))
            if written or not every:
                typer.echo(f"{written} new entries")
        except (OSError, ValueError, KeyError) as e:
            typer.echo(f"Not copied: {e}", err=True)
            if not every:
                raise typer.Exit(1) from None
        if not every:
            return
        time.sleep(every)


@app.command()
def fips():
    """Check whether this program runs on the FIPS 140-3 validated OpenSSL module."""
    from trusthub.crypto.fips import CERTIFICATE, VALIDATED, problems

    found = problems()
    for problem in found:
        typer.echo(f"NOT VALIDATED: {problem}")
    if found:
        raise typer.Exit(1)
    typer.echo(f"Signatures, key exchange and hashes run in OpenSSL FIPS provider {VALIDATED}.")
    typer.echo(f"    Certificate: {CERTIFICATE}")
    typer.echo("    Trust Hub itself is not validated. AES-GCM encryption is not an approved service"
               " here: its nonces come from outside the module.")


@app.command()
def version():
    """Show Trust Hub SDK version."""
    from rich.console import Console

    console = Console()
    console.print(f"[bold green]Trust Hub SDK[/bold green] v{__version__}")
    console.print("  PQC Signing: ML-DSA-44/65/87 (OpenSSL)")
    console.print("  PQC KEM:     ML-KEM-768/1024 (OpenSSL), ML-KEM-512 (kyber-py)")
    console.print("  Symmetric:   AES-256-GCM")
    console.print("  Hybrid:      ECC P-384 + ML-DSA")


if __name__ == "__main__":
    app()
