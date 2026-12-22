"""The console's two credentials for a keyed engine on this Mac.

The collector reads the engine (history, discovery) with an admin key of its own, which is never sent for a browser
or given to an agent. What the person at this Mac and the agent are lent only ever has the ``infer`` scope; the
console's own pages need no key there (``local_operator.local_console_route``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from yunshu_common.keys import KeyFileReader, default_path

logger = logging.getLogger(__name__)

COLLECTOR_FILE = "console-collector-token"
BROWSER_FILE = "console-browser-token"


def _own_key(path: Path, filename: str, name: str, scope: str) -> str | None:
    """The secret of this console's ``name`` key, creating the key when the file's no longer works."""
    dest = path.with_name(filename)
    try:
        secret = dest.read_text().strip()
    except OSError:
        secret = ""
    reader = KeyFileReader(path)
    if secret and reader.has_scope(secret, scope):
        return secret
    from yunshu_gateway.security.key_store import KeyStore

    try:
        _rec, secret = KeyStore(path).create(name, scopes=[scope])
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, (secret + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        logger.warning("could not create the console's %s key", name, exc_info=True)
        return None
    return secret


def resolve(
    configured: str | None, static_token: str | None
) -> tuple[str | None, str | None]:
    """``(lent, collector)`` for an engine on this Mac. With no stored key, or with a static token (the only
    credential there is then), both are what was configured."""
    path = default_path()
    reader = KeyFileReader(path)
    if static_token or not reader.has_keys() or reader.locked:
        return configured, configured
    collector = _own_key(path, COLLECTOR_FILE, "console-collector", "admin")
    lent = configured
    if lent and (lent == collector or reader.has_scope(lent, "admin")):
        lent = _own_key(path, BROWSER_FILE, "console-browser", "infer")
    return lent, collector or configured
