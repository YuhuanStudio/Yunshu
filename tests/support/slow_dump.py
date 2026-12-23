"""Where a test that does not end is waiting, written while it still waits.

``faulthandler`` stops after 100 threads, and in a long run the engines of earlier tests leave more writer threads than
that: the main thread, the oldest, is the one cut off. This writes the main thread first and folds identical stacks."""

from __future__ import annotations

import collections
import os
import sys
import tempfile
import threading
import traceback

LOG = os.path.join(tempfile.gettempdir(), "yunshu-slow-tests.log")


def stacks() -> str:
    """Every thread's stack, the main thread first, each distinct stack once with the number of threads in it."""
    main = threading.main_thread().ident
    names = {t.ident: t.name for t in threading.enumerate()}
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for ident, frame in sys._current_frames().items():
        text = "".join(traceback.format_stack(frame))
        if ident == main:
            first = f"main thread:\n{text}"
        else:
            groups[text].append(names.get(ident, str(ident)))
    rest = sorted(groups.items(), key=lambda item: len(item[1]))
    return first + "".join(
        f"\n{len(who)} thread(s), e.g. {who[0]}:\n{text}" for text, who in rest
    )


def arm(name: str, after: float, path: str = LOG) -> threading.Timer:
    """Write ``stacks()`` to ``path`` if the returned timer is not cancelled within ``after`` seconds."""

    def dump() -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(
                f"=== {name} still running after {after:.0f}s (pid {os.getpid()})\n{stacks()}\n"
            )
        print(
            f"\n{name} still running after {after:.0f}s: stacks in {path}",
            file=sys.__stderr__,
            flush=True,
        )

    timer = threading.Timer(after, dump)
    timer.daemon = True
    timer.start()
    return timer
