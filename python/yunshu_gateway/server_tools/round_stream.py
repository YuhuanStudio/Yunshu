"""One generation round of a server-tool loop, as wire dicts (both dialects)."""

from __future__ import annotations


class RoundStream:
    """One generation round as wire dicts: ``async for name, event in stream`` (``name`` is ``__comment__`` for a keep-alive).

    ``response`` is set instead when the round was answered early (an error the loop surfaces); ``aclose()`` stops the
    engine stream and releases everything the round held."""

    def __init__(self, source=None, response=None, rnd=None):
        self.response = response
        self._source = source
        self._rnd = rnd

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        async for item in self._source:
            if isinstance(item, str):
                yield "__comment__", item.strip()
            else:
                yield item.get("type", ""), item
        await (
            self.aclose()
        )  # a finished round releases its tracker / staged files / metrics at once

    async def aclose(self):
        src, rnd = self._source, self._rnd
        self._source = self._rnd = None
        try:
            close = getattr(src, "aclose", None)
            if close is not None:
                await close()
        finally:
            if rnd is not None:
                await rnd.aclose()
