"""``yunshu mcp``: the MCP tool servers the models may use, and signing in to them.

It reads and writes the same configuration file and the same private token files as the server. A running server sees
a sign-in within seconds; a changed list of servers needs a restart.
"""

from __future__ import annotations

import asyncio
import getpass
import json
import shutil
import webbrowser
from pathlib import Path
from typing import Any

import typer

from ._output import emit, fail

mcp_app = typer.Typer(
    help="MCP tool servers: list, add, remove, sign in and out.", no_args_is_help=True
)

_CONFIG = typer.Option(
    None,
    "--config",
    help="The MCP configuration file. Default: YUNSHU_MCP_CONFIG, else ~/.yunshu/mcp.json.",
)


def _config_path(given: Path | None) -> Path:
    from yunshu_engine import settings
    from yunshu_engine.mcp_client import default_config_path

    configured = settings.get("YUNSHU_MCP_CONFIG")
    return (given or Path(configured or default_config_path())).expanduser()


def _servers(config: Path | None):
    from yunshu_engine.mcp_client import configured_servers

    return configured_servers(str(config) if config else None)


def _server(name: str, config: Path | None):
    servers = {s.server_id: s for s in _servers(config)}
    if name not in servers:
        known = ", ".join(servers) or "none"
        fail(
            f"No MCP server named {name} in {_config_path(config)} (there: {known}).",
            code=2,
        )
    found = servers[name]
    if found.problem:
        fail(f"MCP server {name}: {found.problem}.", code=2)
    return found


def _signed_in(server) -> str:
    """none, fixed, signed_in, renewable or expired."""
    import time

    from yunshu_engine.mcp_oauth import TokenStore

    if any(k.lower() == "authorization" for k in server.headers):
        return "fixed"
    made = (
        TokenStore().load(server.server_id, server.url)
        if server.transport != "stdio"
        else None
    )
    if made is None or not made.access_token:
        return "none"
    if made.usable(time.time()):
        return "signed_in"
    return "renewable" if made.refresh_token else "expired"


_SAYS = {
    "none": "",
    "fixed": "fixed Authorization header",
    "signed_in": "signed in",
    "renewable": "signed in",
    "expired": "sign-in expired",
}


@mcp_app.command("list")
def list_servers(config: Path | None = _CONFIG) -> None:
    """The configured servers and whether you are signed in. Nothing is connected."""
    rows = [
        {
            "name": s.server_id,
            "transport": s.transport,
            "target": s.command if s.transport == "stdio" else _shown(s.url),
            "enabled": s.enabled,
            "sign_in": _signed_in(s),
            **({"problem": s.problem} if s.problem else {}),
        }
        for s in _servers(config)
    ]

    def human() -> None:
        if not rows:
            typer.echo("No MCP servers. Add one with: yunshu mcp add NAME URL")
        for r in rows:
            says = r.get("problem") or _SAYS[str(r["sign_in"])]
            if not r["enabled"]:
                says = "off"
            typer.echo(
                f"{r['name']}  {r['transport']}  {r['target']}"
                + (f"  ({says})" if says else "")
            )

    emit({"servers": rows}, human)


def _shown(url: str) -> str:
    return url.split("?")[0]  # a query may hold a key


@mcp_app.command("status")
def status(
    name: str = typer.Argument(None, help="Only this server."),
    config: Path | None = _CONFIG,
) -> None:
    """Connect to the servers now and say what they answer."""
    from yunshu_engine.mcp_client import MCPServerConnection

    servers = [_server(name, config)] if name else _servers(config)

    async def look(s) -> dict[str, Any]:
        conn = MCPServerConnection(s)
        if conn.state == "connecting":
            await conn.connect()
        row = {
            "name": s.server_id,
            "state": conn.state,
            "reason": conn.reason,
            "tools": [t.name for t in conn.tools],
        }
        await conn.disconnect()
        return row

    async def all_of_them() -> list[dict]:
        return list(await asyncio.gather(*(look(s) for s in servers)))

    rows = asyncio.run(all_of_them())

    def human() -> None:
        for r in rows:
            says = (
                f"{len(r['tools'])} tools" if r["state"] == "connected" else r["reason"]
            )
            typer.echo(f"{r['name']}  {r['state']}" + (f"  {says}" if says else ""))

    emit({"servers": rows}, human)


@mcp_app.command("login")
def login(
    name: str = typer.Argument(..., help="The server's name in the configuration."),
    scopes: str = typer.Option(
        None,
        help="The rights to ask for, separated by spaces. Default: what the server asks for.",
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Print the address instead of opening it, and take the address the browser ended on.",
    ),
    config: Path | None = _CONFIG,
) -> None:
    """Sign in to a server in the browser. Yunshu keeps the token and renews it."""
    from yunshu_engine.mcp_client import MCPServerConnection
    from yunshu_engine.mcp_oauth import AuthSettings, SignIn, SignInError

    server = _server(name, config)
    if server.transport == "stdio":
        fail(
            f"MCP server {name} is a program on this Mac; it needs no sign-in.", code=2
        )
    if _signed_in(server) == "fixed":
        fail(
            f"MCP server {name} has a fixed Authorization header. Remove it to sign in instead.",
            code=2,
        )

    async def run() -> MCPServerConnection:
        sign_in = SignIn(
            name,
            server.url,
            AuthSettings.read(server.auth),
            scopes=scopes.split() if scopes is not None else None,
        )
        url = await sign_in.start()
        opened = not no_browser and webbrowser.open(url)
        typer.echo(
            "Sign in in the browser window that opened."
            if opened
            else "Open this address and sign in:",
            err=True,
        )
        if not opened:
            typer.echo(url, err=True)
        waiting = asyncio.ensure_future(sign_in.wait())
        if no_browser:
            # typed unseen: the address holds a one-time code
            pasted = await asyncio.to_thread(
                getpass.getpass,
                "Paste the address the browser ended on (or press Return if it says it is done): ",
            )
            if pasted.strip():
                try:
                    sign_in.submit(pasted)
                except SignInError:
                    waiting.cancel()
                    raise
        await waiting
        conn = MCPServerConnection(server)
        await conn.connect()
        return conn

    async def and_close() -> tuple[str, str, int]:
        conn = await run()
        found = conn.state, conn.reason, len(conn.tools)
        await conn.disconnect()
        return found

    try:
        state, reason, tools = asyncio.run(and_close())
    except SignInError as e:
        fail(f"Not signed in to {name}: {e}.")
    except KeyboardInterrupt:
        fail(f"Not signed in to {name}: stopped.", code=130)
    if state != "connected":
        fail(f"Signed in to {name}, but it does not answer as it should: {reason}.")
    emit(
        {"server": name, "signed_in": True, "tools": tools},
        lambda: typer.echo(f"Signed in to {name}: {tools} tools."),
    )


@mcp_app.command("logout")
def logout(
    name: str = typer.Argument(..., help="The server's name in the configuration."),
    config: Path | None = _CONFIG,
) -> None:
    """Sign out: tell the server and forget the token on this Mac."""
    from yunshu_engine.mcp_oauth import sign_out

    server = _server(name, config)
    told = asyncio.run(sign_out(name, server.url))
    says = {
        True: f"Signed out of {name}.",
        False: f"The token for {name} is gone from this Mac. The server could not be told, so the token may work "
        "until it expires: end it on the server's website too.",
        None: f"You were not signed in to {name}.",
    }[told]
    emit(
        {"server": name, "signed_out": told is not None, "revoked": bool(told)},
        lambda: typer.echo(says),
    )


def _edit(path: Path, change) -> None:
    """Change the servers of the file and keep everything else in it; the file before is kept beside it."""
    from yunshu_engine.private_files import atomic_write

    try:
        data = json.loads(path.read_text("utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        fail(f"{path} is not readable JSON; nothing was changed.")
    key = "servers" if "mcpServers" not in data and "servers" in data else "mcpServers"
    servers = data.setdefault(key, {}) if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        fail(f"{path} lists its servers in an array; change it by hand.")
    change(servers)
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    # headers and variables in it may be secrets
    atomic_write(
        path,
        (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode(),
        private=True,
    )


@mcp_app.command("add")
def add(
    name: str = typer.Argument(..., help="A name for the server."),
    url: str = typer.Argument(
        ..., help="Its address, e.g. https://mcp.example.com/mcp"
    ),
    transport: str = typer.Option("streamable_http", help="streamable_http or sse."),
    scopes: str = typer.Option(
        None, help="Rights to ask for when signing in, separated by spaces."
    ),
    client_id: str = typer.Option(
        None, help="A client registered by hand, for servers that register none."
    ),
    config: Path | None = _CONFIG,
) -> None:
    """Add a remote server to the configuration."""
    from yunshu_engine.mcp_client import parse_server
    from yunshu_engine.netguard import UrlNotAllowedError, parse_url

    try:
        parse_url(url)
    except UrlNotAllowedError as e:
        fail(f"This address cannot be used: {e}.", code=2)
    entry: dict[str, Any] = {"transport": transport, "url": url}
    auth = {
        **({"scopes": scopes.split()} if scopes else {}),
        **({"client_id": client_id} if client_id else {}),
    }
    if auth:
        entry["auth"] = {"type": "oauth", **auth}
    if problem := parse_server(name, entry).problem:
        fail(f"{problem}.", code=2)
    path = _config_path(config)

    def change(servers: dict) -> None:
        if name in servers:
            fail(f"There is a server named {name} already in {path}.", code=2)
        servers[name] = entry

    _edit(path, change)
    emit(
        {"server": name, "config": str(path)},
        lambda: typer.echo(
            f"Added {name} to {path}. If it wants a sign-in: yunshu mcp login {name}. "
            "Restart the server to use it."
        ),
    )


@mcp_app.command("remove")
def remove(
    name: str = typer.Argument(..., help="The server's name in the configuration."),
    config: Path | None = _CONFIG,
) -> None:
    """Remove a server from the configuration and forget its sign-in."""
    from yunshu_engine.mcp_oauth import sign_out

    server = {s.server_id: s for s in _servers(config)}.get(name)
    path = _config_path(config)

    def change(servers: dict) -> None:
        if name not in servers:
            fail(f"No MCP server named {name} in {path}.", code=2)
        del servers[name]

    _edit(path, change)
    if server is not None and server.url:
        asyncio.run(sign_out(name, server.url))
    emit(
        {"server": name, "config": str(path)},
        lambda: typer.echo(f"Removed {name} from {path}."),
    )
