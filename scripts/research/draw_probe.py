"""Where do spec on and spec off first differ bit for bit: the HC state and the top logits at every decoded position.

``install()`` wraps ``RoundDriver._draw``: for each decode item (kind "d") it reads back the target's final HC states of the window and the
logits of the row-invariant head, and logs, per window position, ``PROBE pos=<cache position> w=<window width> h=<md5 of the HC state>
l=<md5 of the logits row> top=<token:value,...>``. A one-row run only (``row.n`` is the window's first cache position). ``compare()`` reads
two server logs: for each position the LAST occurrence of a position counts (a rejected window is rewritten by the next one), and the first
position whose hash differs between the runs is reported with its window width in each run. A counting run: every draw is serialised.
"""

from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

logger = logging.getLogger("draw_probe")
LINE = re.compile(r"PROBE pos=(\d+) w=(\d+) h=([0-9a-f]+) l=([0-9a-f]+) top=(\S+)")


def digest(array: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()[:12]


def top_values(row: np.ndarray, k: int = 3) -> str:
    idx = np.argsort(-row)[:k]
    return ",".join(f"{int(i)}:{float(row[i]):.6g}" for i in idx)


def parse(text: str) -> dict[int, tuple[int, str, str, str]]:
    """position -> (width, hidden hash, logits hash, top) of its last occurrence."""
    out: dict[int, tuple[int, str, str, str]] = {}
    for m in LINE.finditer(text):
        out[int(m[1])] = (int(m[2]), m[3], m[4], m[5])
    return out


def first_difference(on: dict, off: dict) -> dict | None:
    """The first position (ascending) present in both runs whose hidden state or logits differ."""
    for pos in sorted(set(on) & set(off)):
        a, b = on[pos], off[pos]
        if a[1] != b[1] or a[2] != b[2]:
            return {
                "pos": pos,
                "width_on": a[0],
                "width_off": b[0],
                "hidden_equal": a[1] == b[1],
                "logits_equal": a[2] == b[2],
                "top_on": a[3],
                "top_off": b[3],
            }
    return None


def install() -> None:
    import mlx.core as mx

    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.round_driver.driver import RoundDriver

    inner = RoundDriver._draw

    def wrapped(self, items, hidden, *a, **k):
        for it in items:
            if it.kind != "d" or hidden is None:
                continue
            states = hidden[it.at : it.at + it.count]
            lg = flashnext.logits(self.lm, states)
            mx.eval(states, lg)
            hs = np.array(states.astype(mx.float32))
            ls = np.array(lg.astype(mx.float32))
            for j in range(it.count):
                logger.warning(
                    "PROBE pos=%d w=%d h=%s l=%s top=%s",
                    it.row.n + j,
                    it.count,
                    digest(hs[j]),
                    digest(ls[j]),
                    top_values(ls[j]),
                )
        return inner(self, items, hidden, *a, **k)

    RoundDriver._draw = wrapped
