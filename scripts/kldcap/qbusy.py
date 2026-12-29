"""The busy server of the short suite: what it is asked and how it is upset. Its captures have a directory and a fingerprint (``sha``) of their own, so a change here
repeats neither the other servers nor the teacher.

* ``I`` (prefix cache with room for a few checkpoints only): the three turns of a conversation at once, so they share prefixes that are still being computed, beside
  a request that continues the conversation and is given up by its client (``shortbusy``); then the same again (``shortafter``), from checkpoints that a
  cancelled row, an eviction and rows of the same batch have had their hands on. A cache object two owners write to shows here (SPEC-67 passed 13 of 13 paths)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import qask, qplan

HOOKS = 1  # legacy marker; qidentity now fingerprints the capture dependencies
SERVER = "I"
GROUPS = ("shortbusy", "shortafter")
RECORDED = {"shortbusy": ("short_busy_decode",), "shortafter": ("short_after_decode",)}
# the busy server's client: how it gives up a request that continues the conversation. After its first tokens, or while its prompt is computed — which
# ``qleave`` waits for by asking the server for the row's phase, not by sleeping a fixed 0.25 s (a slow model is not admitted inside 0.25 s)
CUT = {"shortbusy": "tokens", "shortafter": "prompt"}
LEAVER = 12000  # characters of other text the request to give up adds to the conversation: its prompt takes several steps
MIN_REMOVED = 24  # rows the engine dropped in the middle of a reply, and as many in the middle of a prompt
MIN_EVICTED = 24
FILLS = 80  # requests with a text of their own that fill the cache before anything is scored, at most
# memory for a few checkpoints, the others go to the disk: a write that is still queued is served, adopted and evicted (the SPEC-67 faults)
# A client that leaves is a cancel here: by default the engine keeps such a reply for 120 s and hands it to the next identical request
SETTINGS = {
    **qask.SETTINGS["H"],
    "YUNSHU_APC_MEMORY_GB": "1",
    "YUNSHU_APC_DISK": "1",
    "YUNSHU_ORPHAN_GRACE_SECONDS": "0",
}


def sha(*, teacher: bool = False) -> str:
    from . import qidentity

    return qidentity.sha("busy", teacher=teacher)


def beside(short: Path) -> Path:
    """The directory of this server's captures of an arm, next to the arm's other short captures."""
    return short.with_name(f"{short.name.split('.short-')[0]}.busy-{sha()}")


def build(tok, rows: list[dict]) -> list[qplan.Group]:
    out = []
    for conv in rows:
        reqs = [
            qplan.Req(**{**r.__dict__, "record_prefill": False})
            for r in qask.prompts(tok, conv)
        ]
        out += [qplan.Group(g, reqs, concurrent=True) for g in GROUPS]
    return out


def filler(n: int) -> str:
    """The ``n``-th stretch of ``LEAVER`` characters of the main corpus, from another place for every ``n``."""
    text = "\n".join(r["text"] for r in qplan.corpus()[0])
    at = (n * 7919 * 13) % (len(text) - LEAVER)
    return text[at : at + LEAVER]


def fills() -> list[str]:
    """Texts of their own: more checkpoints than the busy server's budget holds."""
    return [f"Text {i}.\n{filler(i)}" for i in range(FILLS)]


def given_up(group: qplan.Group) -> tuple[str, str] | None:
    """The request a client gives up beside ``group``: its text (it continues the conversation and is longer than every scored prompt, so it matches none)
    and when."""
    when = CUT.get(group.name)
    if not when:
        return None
    # this suite's client only: qrun imports qbusy, so the link runs the other way and stays lazy
    from . import qleave

    qleave.install()
    last = group.reqs[-1]
    n = int(hashlib.sha256((last.wid + group.name).encode()).hexdigest()[:8], 16)
    return last.text + "Let me think about this text.\n" + filler(n), when


def busy_check(engaged: dict, cells: dict) -> None:
    """Fail closed: rows were dropped in the middle, checkpoints were evicted, and the second round still restored something."""
    reply, prompt = (engaged.get(f"removed_in_{x}", 0) for x in ("reply", "prompt"))
    evicted = engaged.get("ram_evictions", 0)
    if min(reply, prompt) < MIN_REMOVED or evicted < MIN_EVICTED:
        raise RuntimeError(
            f"short: the busy server dropped {reply} rows in a reply and {prompt} in a prompt (each {MIN_REMOVED}), and evicted {evicted} checkpoints ({MIN_EVICTED})"
        )
    again = [c["cached"] >= qask.MIN_CACHED for k, c in cells.items() if k.endswith(":shortafter")]  # fmt: skip
    if not again or np.mean(again) < 0.5:
        raise RuntimeError(
            f"short: only {sum(again)} of {len(again)} prompts restored anything on the busy server"
        )
