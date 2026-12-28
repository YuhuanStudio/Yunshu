"""One private, serialized configuration editor for the terminal and the console."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import settings
from .mcp_client import (
    MCPServerConfig,
    default_config_path,
    parse_server,
    parse_servers,
)
from .mcp_oauth import TokenStore, sign_out
from .netguard import UrlNotAllowedError, parse_url
from .private_files import atomic_write


class ConfigError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def config_path(given: str | Path | None = None) -> Path:
    configured = given or settings.get("YUNSHU_MCP_CONFIG")
    return Path(configured or default_config_path()).expanduser()


def _read(path: Path) -> tuple[dict, str, dict | list]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError):
        raise ConfigError(
            "The MCP configuration is not readable JSON; nothing was changed."
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(
            "The MCP configuration must be an object; nothing was changed."
        )
    key = "servers" if "mcpServers" not in data and "servers" in data else "mcpServers"
    servers = data.setdefault(key, {})
    if not isinstance(servers, (dict, list)):
        raise ConfigError("The MCP configuration needs an object or array of servers.")
    return data, key, servers


def read_servers(path: Path) -> list[MCPServerConfig]:
    return parse_servers(_read(path)[2])


async def write_server(
    name: str,
    entry: dict[str, Any] | None,
    *,
    path: Path | None = None,
    replace: bool = False,
    allow_stdio: bool = True,
) -> None:
    """Add, replace or remove one entry; preserve the rest and a private backup. ``replace`` requires an existing
    entry. HTTP callers pass ``allow_stdio`` only when host execution was enabled by the operator."""
    if not name or len(name) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ConfigError("The server name must be 1–128 characters without controls.")
    path = path or config_path()
    # Same process lock implementation as credentials. No waiting thread can acquire a lock after cancellation.
    async with TokenStore(path.parent).lock("config", str(path.resolve())):
        data, key, servers = _read(path)
        configs = {c.server_id: c for c in parse_servers(servers)}
        old = configs.get(name)
        if old is not None and entry is not None and not replace:
            raise ConfigError("There is a server with this name already.", 409)
        if old is None and (entry is None or replace):
            raise ConfigError("No MCP server has this name.", 404)
        new = parse_server(name, entry) if entry is not None else None
        if not allow_stdio and any(c and c.transport == "stdio" for c in (old, new)):
            raise ConfigError(
                "A stdio server needs YUNSHU_ADMIN_WRITE_EXEC_SETTINGS=true on the host.",
                403,
            )
        if new is not None:
            if new.problem:
                raise ConfigError(new.problem)
            if new.transport != "stdio":
                try:
                    parse_url(new.url)
                except UrlNotAllowedError:
                    raise ConfigError(
                        "This MCP server address cannot be used."
                    ) from None
        if isinstance(servers, dict):
            if entry is None:
                del servers[name]
            else:
                servers[name] = entry
        else:
            index = next(
                (
                    i
                    for i, c in enumerate(parse_servers(servers))
                    if c.server_id == name
                ),
                None,
            )
            if entry is None:
                assert index is not None
                del servers[index]
            elif index is not None:
                servers[index] = {**entry, "id": name}
            else:
                servers.append({**entry, "id": name})
        data[key] = servers
        if path.exists():
            atomic_write(
                path.with_name(path.name + ".bak"), path.read_bytes(), private=True
            )
        atomic_write(
            path,
            (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode(),
            private=True,
        )
        if (
            old is not None
            and old.url
            and (new is None or old.url != new.url or old.auth != new.auth)
        ):
            await sign_out(name, old.url)


def read_entry(name: str, path: Path | None = None) -> dict[str, Any]:
    """The entry as it is written, for an editor that changes some of its fields and keeps the rest."""
    servers = _read(path or config_path())[2]
    if isinstance(servers, dict):
        entry = servers.get(name)
    else:
        entry = next(
            (
                raw
                for raw, c in zip(servers, parse_servers(servers), strict=False)
                if c.server_id == name
            ),
            None,
        )
    if not isinstance(entry, dict):
        raise ConfigError("No MCP server has this name.", 404)
    return dict(entry)


def credential_state(config: MCPServerConfig) -> str:
    """A public state only; never the saved credential or a configured header value."""
    import time

    if any(k.lower() == "authorization" for k in config.headers):
        return "fixed"
    made = (
        TokenStore().load(config.server_id, config.url)
        if config.transport != "stdio"
        else None
    )
    issuer = (config.auth or {}).get("issuer")
    if made is None or not made.access_token or (issuer and issuer != made.issuer):
        return "none"
    if made.usable(time.time()):
        return "signed_in"
    return "renewable" if made.refresh_token else "expired"
