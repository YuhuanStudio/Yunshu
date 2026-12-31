"""Shared CLI output layer for agent-facing use.

Every command renders through here so a single global ``--json`` flag switches the WHOLE
CLI between human (Rich) output and machine-readable JSON on stdout. Agents set ``--json``,
parse stdout, and branch on the process exit code (0 = ok, non-zero = failure).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any, Never

from rich.console import Console

from yunshu_common.local_address import is_this_machine
from yunshu_engine import settings

console = Console()

_json_mode = False
_real_stdout = (
    sys.stdout
)  # the true stdout; the ONLY thing that emits JSON in --json mode


def set_json_mode(enabled: bool) -> None:
    """Enable machine-readable mode. In --json mode ALL human/progress output (Rich tables,
    spinners, prints) is routed to stderr by swapping sys.stdout, so stdout carries nothing
    but the final JSON that emit()/fail() write to the saved real stdout."""
    global _json_mode, _real_stdout
    _json_mode = enabled
    if enabled:
        _real_stdout = sys.stdout
        sys.stdout = sys.stderr


def client_key(url: str, api_key: str | None = None) -> str:
    """The key to send to ``url``: the one given, else ``YUNSHU_API_KEY``, else, for a server on
    this Mac only, its ``YUNSHU_AUTH_TOKEN`` (the admin token never leaves the machine by itself)."""
    key = api_key or settings.get("YUNSHU_API_KEY")
    if (
        not key
        and (token := settings.get("YUNSHU_AUTH_TOKEN"))
        and is_this_machine(url)
    ):
        key = token
    return key or ""


def token_withheld(url: str, api_key: str | None = None) -> str:
    """Why no key is sent although ``YUNSHU_AUTH_TOKEN`` is set; "" when that is not the case."""
    if client_key(url, api_key) or not settings.get("YUNSHU_AUTH_TOKEN"):
        return ""
    return (
        "YUNSHU_AUTH_TOKEN is this Mac's server token and is not sent to another machine; "
        "pass --api-key or export YUNSHU_API_KEY."
    )


def auth_headers(url: str, api_key: str | None = None) -> dict[str, str]:
    """``Authorization`` for a request to ``url``; empty when there is no key for it."""
    tok = client_key(url, api_key)
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def refused_key(url: str, api_key: str | None = None) -> str:
    """What a person does about a 401: the server asks for a key as soon as one exists, also on this Mac."""
    if client_key(url, api_key):
        return (
            "The server did not accept this API key (401): it is wrong, expired or deleted. "
            "Export another one as YUNSHU_API_KEY; `yunshu keys list` on the server's Mac shows what exists."
        )
    return token_withheld(url, api_key) or (
        "The server asks for an API key (401): a key was created or a token was set on it. "
        "Export yours: `export YUNSHU_API_KEY=<key>`. A key is shown only once; "
        "`yunshu keys create <name>` on the server's Mac makes a new one."
    )


def is_json() -> bool:
    return _json_mode


def emit(data: Any, human: Callable[[], None] | None = None) -> None:
    """Emit a successful result.

    In ``--json`` mode, print ``data`` as pretty JSON to stdout. Otherwise call ``human``
    (the Rich renderer). ``data`` should be JSON-serializable; non-serializable values fall
    back to ``str``.
    """
    if _json_mode:
        print(
            json.dumps(data, indent=2, ensure_ascii=False, default=str),
            file=_real_stdout,
        )
    elif human is not None:
        human()


def fail(message: str, code: int = 1, **extra: Any) -> Never:
    """Emit an error and raise typer.Exit(code).

    JSON mode → ``{"error": message, ...extra}`` on stdout; human mode → red text on stderr.
    """
    import typer

    # an address may carry user:password
    message = settings.mask_url_userinfo(message)
    extra = {k: settings.mask_url_userinfo(v) for k, v in extra.items()}
    if _json_mode:
        print(
            json.dumps({"error": message, **extra}, ensure_ascii=False, default=str),
            file=_real_stdout,
        )
    else:
        Console(stderr=True).print(f"[red]{message}[/]")
    raise typer.Exit(code)
