"""The console's two credentials for a keyed engine on this Mac.

The collector reads the engine (history, discovery) with an admin key of its own, which is never sent for a browser
or given to an agent, and only to the engine this state directory belongs to (``engine_record``). What the person at
this Mac and the agent are lent only ever has the ``infer`` scope; the console's own pages need no key there.
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlsplit

from yunshu_common import engine_record
from yunshu_common.keys import KeyFileReader, default_path
from yunshu_common.local_address import is_this_machine

logger = logging.getLogger(__name__)

COLLECTOR_FILE = "console-collector-token"
BROWSER_FILE = "console-browser-token"


class Credentials:
    """``collector(url)`` and ``lent()``, both looked up again on every use: a key revoked while the console runs
    is replaced, and an engine that starts after the console gets its key then."""

    def __init__(self, configured: str | None, static_token: str | None) -> None:
        self.configured = configured
        self.static_token = static_token
        self._reader: KeyFileReader | None = None

    def _keys(self) -> KeyFileReader | None:
        """The key file, when two credentials apply: stored keys and no static token."""
        path = default_path()
        if self._reader is None or self._reader.path != path:
            self._reader = KeyFileReader(path)
        reader = self._reader
        if self.static_token or not reader.has_keys() or reader.locked:
            return None
        return reader

    @staticmethod
    def _is_own_engine(url: str) -> bool:
        return (
            is_this_machine(url)
            and urlsplit(url).port == engine_record.port() is not None
        )

    def _own_key(
        self, filename: str, name: str, scope: str, create: bool
    ) -> str | None:
        reader = self._reader
        assert reader is not None
        dest = reader.path.with_name(filename)
        try:
            secret = dest.read_text().strip()
        except OSError:
            secret = ""
        if secret and reader.has_scope(secret, scope):
            return secret
        if not create:
            return None
        from yunshu_gateway.security.key_store import KeyStore

        try:
            _rec, secret = KeyStore(reader.path).create(name, scopes=[scope])
            fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, (secret + "\n").encode())
            finally:
                os.close(fd)
        except OSError:
            logger.warning("could not create the console's %s key", name, exc_info=True)
            return None
        logger.warning("created the API key %r for the console", name)
        reader._next_check = 0.0
        return secret

    def collector(self, url: str) -> str | None:
        """What the recorder sends to the engine at ``url``."""
        if self._keys() is None or not self._is_own_engine(url):
            return self.configured
        return (
            self._own_key(COLLECTOR_FILE, "console-collector", "admin", True)
            or self.configured
        )

    def lent(self, url: str) -> str | None:
        """What a browser at this Mac and the agent get: never an admin key of a keyed engine."""
        reader = self._keys()
        if reader is None or not self.configured:
            return self.configured
        if not reader.has_scope(self.configured, "admin"):
            return self.configured
        return self._own_key(
            BROWSER_FILE, "console-browser", "infer", self._is_own_engine(url)
        )
