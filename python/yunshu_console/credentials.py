"""What the console sends to a keyed engine on this Mac.

The recorder needs no key for the console's own routes: a loopback caller without a credential reads them in full
(``local_operator.local_console_route``). What the person at this Mac and the agent are lent only ever has the
``infer`` scope, and nothing is written for the recorder.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from yunshu_common.keys import KeyFileReader, default_path

logger = logging.getLogger(__name__)

BROWSER_FILE = "console-browser-token"


class Credentials:
    """``recorder(url, path)`` and ``lent()``, looked up on every use. The two tokens may be callables: a token
    set in the settings file after the console started is then used without restarting it (B-039)."""

    def __init__(
        self,
        configured: str | Callable[[], str | None] | None,
        static_token: str | Callable[[], str | None] | None,
    ) -> None:
        self._configured = configured
        self._static_token = static_token
        self._reader: KeyFileReader | None = None

    @property
    def configured(self) -> str | None:
        value = self._configured
        return value() if callable(value) else value

    @property
    def static_token(self) -> str | None:
        value = self._static_token
        return value() if callable(value) else value

    def _keys(self) -> KeyFileReader | None:
        """The key file, when stored keys switch auth on and there is no static token."""
        path = default_path()
        if self._reader is None or self._reader.path != path:
            self._reader = KeyFileReader(path)
        reader = self._reader
        if self.static_token or not reader.has_keys() or reader.locked:
            return None
        return reader

    def recorder(self, url: str, path: str) -> str | None:
        """The recorder's credential for ``path``: none on the console's own routes of a keyed engine, where one
        would only narrow what it reads."""
        from yunshu_gateway.local_operator import is_console_path

        reader = self._keys()
        if reader is None:
            return self.configured
        if is_console_path(path):
            return None
        configured = self.configured
        if configured and reader.has_scope(configured, "admin"):
            return None
        return configured

    def lent(self) -> str | None:
        """What a browser at this Mac and the agent get: never an admin key of a keyed engine."""
        reader, configured = self._keys(), self.configured
        if reader is None or (configured and not reader.has_scope(configured, "admin")):
            return configured
        # no credential at all: a server started by hand whose first key was just made; its console must go on
        return self._browser_key(reader)

    def _browser_key(self, reader: KeyFileReader) -> str | None:
        """An ``infer`` key of the console's own, where it has none or only an admin one."""
        dest = reader.path.with_name(BROWSER_FILE)
        try:
            secret = dest.read_text().strip()
        except OSError:
            secret = ""
        if (
            secret
            and reader.has_scope(secret, "infer")
            and not reader.has_scope(secret, "admin")
        ):
            return secret
        from yunshu_gateway.security.key_store import KeyStore

        try:
            store = KeyStore(reader.path)
            _rec, secret = store.create("console-browser", scopes=["infer"])
            fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, (secret + "\n").encode())
            finally:
                os.close(fd)
        except OSError:
            logger.warning("could not create the console's browser key", exc_info=True)
            return None
        reader._next_check = 0.0
        return secret
