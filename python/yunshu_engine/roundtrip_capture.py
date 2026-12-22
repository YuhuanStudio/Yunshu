"""Round-trip token consistency for the generation capture (``YUNSHU_DEBUG_STREAM_CAPTURE``).

An agent client re-sends the conversation each turn, so the next prompt contains what the engine just
generated, re-rendered through the chat template. The engine can reuse its own decode-time state for
that span only where the re-rendered tokens equal the generated ones. This tracker keeps the last few
``prompt + generated`` token sequences in memory and, for each new prompt, reports the longest common
prefix against the best earlier sequence, so the share of generated tokens that a later request
reproduces is measurable without writing prompts anywhere. Numbers and token ids only. The
capture file it feeds also holds each reply's text (``append_capture``).
"""

from __future__ import annotations

import contextlib
import json
import os
from collections import deque

import numpy as np


def flatten_ids(ids) -> list[int]:
    """Token ids as a flat list of ints from a list (what the runner receives), a nested list or an array."""
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    out: list[int] = []
    for t in ids:
        if isinstance(t, (list, tuple)):
            out.extend(flatten_ids(t))
        else:
            out.append(int(t))
    return out


# The capture holds reply text, so it is bounded: at this size the file becomes ``<name>.1`` (replacing the last
# one) and a new one starts, so at most twice this stays on disk.
CAPTURE_MAX_BYTES = 64 * 1024 * 1024


def append_capture(path: str, row: dict, max_bytes: int = CAPTURE_MAX_BYTES) -> None:
    """Append one reply's record to the capture file (0600), rotating before it would pass ``max_bytes``."""
    line = json.dumps(row, ensure_ascii=False) + "\n"
    if len(line.encode()) > max_bytes:  # one oversize reply: keep its counts only
        kept = {k: row[k] for k in ("prompt_tokens", "finish", "i") if k in row}
        line = json.dumps({**kept, "omitted": "larger than the capture cap"}) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        if os.path.getsize(path) + len(line.encode()) > max_bytes:
            os.replace(path, path + ".1")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as fh:
        fh.write(line)


def common_prefix(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    diff = np.nonzero(a[:n] != b[:n])[0]
    return int(diff[0]) if len(diff) else n


class RoundTripTracker:
    def __init__(self, keep: int = 8) -> None:
        self._seqs: deque[tuple[int, np.ndarray, int]] = deque(maxlen=keep)
        self._n = 0

    def observe_prompt(self, prompt: list[int]) -> dict | None:
        """Match ``prompt`` against the remembered sequences; the best match as a record, else None.

        ``reusable`` is how many of the earlier response's generated tokens the new prompt reproduces in
        place (a prefix match that runs through the earlier prompt into its generation).
        """
        new = np.asarray(prompt, dtype=np.int32)
        best: tuple[int, int, np.ndarray, int] | None = None
        for e_idx, e_seq, e_plen in self._seqs:
            lcp = common_prefix(e_seq, new)
            # the same conversation keeps most of that earlier prompt (the tail may differ: the
            # generation prompt "assistant\n<think>\n" is re-rendered)
            if lcp * 2 < e_plen:
                continue
            if best is None or lcp > best[0]:
                best = (lcp, e_idx, e_seq, e_plen)
        if best is None:
            return None
        lcp, idx, seq, plen = best
        gen_len = len(seq) - plen
        rec: dict = {
            "prev_index": idx,
            "prev_prompt_len": plen,
            "prev_gen_len": gen_len,
            "lcp": lcp,
            "prompt_tail_lost": max(0, plen - lcp),
            "matched_gen": max(0, min(lcp - plen, gen_len)),
            "whole_gen_reproduced": lcp >= len(seq),
        }
        if lcp < len(seq) and lcp < len(prompt):
            # first divergence: a few ids from each side, enough to see what the template changed
            rec["diverge_at_gen"] = lcp - plen
            rec["prev_ids"] = seq[lcp : lcp + 6].tolist()
            rec["new_ids"] = new[lcp : lcp + 6].tolist()
        return rec

    def add(self, prompt: list[int], generated: list[int]) -> int:
        self._n += 1
        self._seqs.append(
            (self._n, np.asarray([*prompt, *generated], dtype=np.int32), len(prompt))
        )
        return self._n
