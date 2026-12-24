"""A place only one request may be in: a picture, a speech reply, a clip."""

from __future__ import annotations

import asyncio

from .work_scheduler import WorkClass, current_class


class OneAtATime:
    """``async with``: interactive requests first, then in the order they came. A background request that holds the
    place does not pause while an interactive one waits for it (``WorkClass.turn``): each would wait for the other."""

    def __init__(self) -> None:
        self._taken = False
        self._holder: WorkClass | None = None
        self._waiting: list[tuple[asyncio.Future[None], WorkClass]] = []

    def wanted(self) -> bool:
        """An interactive request waits for the place."""
        return any(not work.background for _, work in self._waiting)

    async def __aenter__(self) -> OneAtATime:
        work = current_class.get() or WorkClass()
        if self._taken:
            turn = (asyncio.get_running_loop().create_future(), work)
            self._waiting.append(turn)
            try:
                await turn[0]
            except asyncio.CancelledError:
                if turn in self._waiting:
                    self._waiting.remove(turn)
                else:
                    self._next()  # it was given the place as it left
                raise
        self._taken = True
        self._holder = work
        work.places.append(self)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._holder is not None:
            self._holder.places.remove(self)
            self._holder = None
        self._next()

    def _next(self) -> None:
        live = [w for w in self._waiting if not w[0].done()]
        if not live:
            self._taken = False
            return
        turn = next((w for w in live if not w[1].background), live[0])
        self._waiting.remove(turn)
        turn[0].set_result(None)
