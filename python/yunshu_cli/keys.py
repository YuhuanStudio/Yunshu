"""``yunshu keys``: the API keys from a terminal on the Mac, the way back when a key is lost.

It writes the key file the server uses, under the same file lock; a running server picks the change up within a
second.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import typer

from ._output import emit, fail

keys_app = typer.Typer(
    help="API keys: list, create and revoke them on this Mac.", no_args_is_help=True
)


def _store():
    from yunshu_gateway.security.key_store import KeyStore

    store = KeyStore()
    _refuse_root_on_another_home(store.path)
    return store


def _refuse_root_on_another_home(path: Path) -> None:
    """``sudo`` keeps HOME on macOS: a key file written as root could no longer be read by the user's server."""
    if os.geteuid() != 0:
        return
    folder = next(p for p in (path.parent, *path.parent.parents) if p.exists())
    if folder.stat().st_uid != 0:
        fail(
            f"Run this without sudo: {folder} belongs to another user, and files written as root there would "
            "lock that user's server out of the keys.",
            code=2,
        )


def _to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["pbcopy"], input=text.encode(), check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


@keys_app.command("list")
def list_keys() -> None:
    """Every key: id, name, scopes, whether it is enabled. Never the secret."""
    rows = _store().list_keys()

    def human() -> None:
        if not rows:
            typer.echo("No API keys.")
        for row in rows:
            state = (
                ""
                if row["enabled"] and not row["expired"]
                else "  (disabled or expired)"
            )
            if row["class"] == "background":
                state = "  (background)" + state
            typer.echo(
                f"{row['id']}  {','.join(row['scopes']):11}  {row['name']}{state}"
            )

    emit({"keys": rows}, human=human)


@keys_app.command("create")
def create_key(
    name: str = typer.Argument(help="A name to recognise it by."),
    scope: str = typer.Option(
        "infer",
        "--scope",
        help="infer (use the models) or admin (also manage the server).",
    ),
    background: bool = typer.Option(
        False,
        "--background",
        help="For batch jobs and worker agents: runs only while no interactive request is served.",
    ),
    copy: bool = typer.Option(
        False, "--copy", help="Also put the secret on the clipboard (pbcopy)."
    ),
) -> None:
    """Create a key. The secret is shown once."""
    try:
        rec, secret = _store().create(
            name,
            scopes=[scope],
            request_class="background" if background else "interactive",
        )
    except ValueError as exc:
        fail(str(exc), code=2)
    except OSError as exc:
        fail(f"Cannot write the key file: {exc}")
    copied = copy and _to_clipboard(secret)

    def human() -> None:
        # only the secret on stdout: a note selected and pasted with it must not become part of the key
        typer.echo(secret)
        typer.echo(f"(shown once; id {rec.id})", err=True)
        if copy:
            typer.echo(
                "Copied to the clipboard."
                if copied
                else "Could not copy: select the key above.",
                err=True,
            )

    emit(
        {
            "id": rec.id,
            "name": rec.name,
            "scopes": list(rec.scopes),
            "class": rec.request_class,
            "secret": secret,
        },
        human=human,
    )


@keys_app.command("revoke")
def revoke_key(
    key: str = typer.Argument(help="The key's id, or its name when only one has it."),
) -> None:
    """Delete a key."""
    store = _store()
    found = [r for r in store.list_keys() if key in (r["id"], r["name"])]
    if len(found) != 1:
        why = "No key" if not found else "More than one key"
        fail(f"{why} matches {key!r}; see `yunshu keys list`.", code=2)
    try:
        store.delete(found[0]["id"])
    except OSError as exc:
        fail(f"Cannot write the key file: {exc}")
    emit(
        {"revoked": found[0]["id"]},
        human=lambda: typer.echo(f"Revoked {found[0]['name']} ({found[0]['id']})."),
    )
