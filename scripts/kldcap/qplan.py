"""The request plan of the quality gate (CPU): which windows each serving path scores and how each request is shaped.

A WINDOW is a piece of text of the fixed corpus (``scripts/data/quality_corpus.jsonl``); its CANONICAL ids are the model tokenizer's ids of that
text. Every arm sees the same ids, and a scored token is named ``(window id, position)`` where position is the index of the INPUT token in the
canonical ids (the record at position p is the distribution of token p + 1). A request prefills ``ids[:cut]`` and then decodes with the true
continuation forced (``forced = ids[cut:]``), so every decode step is teacher-forced at a known position.

Paths (the categories of the gate; each must pass):
  prefill       cold single-row prefill, every position before ``cut``                       (server group A)
  decode        the same requests' forced decode steps, one row                              (A)
  rows          four rows decoding in one batch (one window of each domain per request set)  (A)
  chunk         cold prefill with a different chunk size, every position                    (A)
  long_prefill  16K-64K windows: cold prefill                                                (A)
  long_decode   the forced decode steps behind it (past the 16K keys where the decode attention kernel changes)  (A)
  spec          speculative verify windows of T > 1 with an ORACLE draft (the true continuation): the target verify is real, the drafter is not needed   (A)
  apc_prefill   the prefill of the uncached suffix after an APC restore                      (C; APC on)
  apc_decode    the decode behind it                                                         (C)
  apc_long_prefill / apc_long_decode   the same behind a RAM-tier restore of an 8K-32K-token prefix, past the 4096-token shared-prefix
                threshold (the long windows; D; APC on)
  apc_ssd_prefill / apc_ssd_decode     the same behind an SSD-tier hit of that prefix after a server restart on the same HOME (the
                promotion path; E; APC and its disk tier on)
  apc_shared_decode   the decode of three rows over ONE restored prefix at once (shared K/V rows; F; APC on); the prefill is not
                recorded (several requests of one group)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

DOMAINS = ("prose", "code", "math", "zh")
CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_corpus.jsonl"

STEPS = {
    "plain": 128,
    "rows": 512,
    "spec": 384,
    "apc": 128,
    "long": 768,
    # the D/E decode windows: 2 long windows x 768 forced steps = 1536 scored tokens, over
    # qstats' MEAN_MIN_TOKENS=1500 floor, so a NOT-bit-identical D/E decode comparison is
    # judgeable at all (lead ruling 12-19 option (b): "covered by siblings" would be the floor
    # hiding real changes forever). 768 is the long group's proven step count over these same
    # windows. Side effect: the cut moves 640 tokens earlier per window, so the D/E PREFILL
    # paths score ~640 fewer positions each (still far above the floor); both arms run this one
    # plan (the harness comes from the submitting tree), and the run ids now carry the plan
    # fingerprint so no stale-plan capture is ever reused (quality.py).
    "apclong": 768,
    "apcssd": 768,
    "apcshare": 128,
}
APC_LONG = (
    "apclong",
    "apcssd",
    "apcshare",
)  # APC cells over the long windows: the restored prefix is past the shared-prefix threshold
SHARE_ROWS = (
    0,
    512,
    1024,
)  # the rows of an apcshare set cut this many tokens before the first row's cut: one seed, three suffixes
MIN_SHARED_STEPS = (
    50  # decode steps with >= 2 rows live that the apcshare server must show
)
MIN_RESTORED = 4096  # a long-cell restore below this shares nothing (the family's two-segment threshold)
ROWS = 4  # rows of one concurrent set
PER_DOMAIN = {"plain": 7, "rows": 4, "chunk": 3, "spec": 3, "apc": 3}
CHUNK_VARIANT = 512  # prefill chunk of the ``chunk`` path (the served default is 2048)
SPEC_WIDTHS = (
    2,
    3,
    4,
    6,
    8,
)  # window sizes cycled by the oracle draft: the tile verify's window is at most MAX_WINDOW = 8 (MTP blocks are <= 7)
GROUPS = {
    "A": ("plain", "rows", "chunk"),
    "B": ("long", "spec"),
    "C": ("apc",),
    "D": ("apclong",),
    "E": ("apcssd",),
    "F": ("apcshare",),
}  # one server (one gpuq job) per group; APC is a server setting
PATHS = (
    "prefill",
    "decode",
    "rows",
    "chunk",
    "long_prefill",
    "long_decode",
    "spec",
    "apc_prefill",
    "apc_decode",
    "apc_long_prefill",
    "apc_long_decode",
    "apc_ssd_prefill",
    "apc_ssd_decode",
    "apc_shared_decode",
)
SCORED = {  # (request group, kind of record) -> the path the record is scored under
    ("plain", "prefill"): "prefill",
    ("plain", "decode"): "decode",
    ("rows", "decode"): "rows",
    ("chunk", "prefill"): "chunk",
    ("long", "prefill"): "long_prefill",
    ("long", "decode"): "long_decode",
    ("spec", "decode"): "spec",
    ("apc", "prefill"): "apc_prefill",
    ("apc", "decode"): "apc_decode",
    ("apclong", "prefill"): "apc_long_prefill",
    ("apclong", "decode"): "apc_long_decode",
    ("apcssd", "prefill"): "apc_ssd_prefill",
    ("apcssd", "decode"): "apc_ssd_decode",
    ("apcshare", "decode"): "apc_shared_decode",
    ("ref", "prefill"): "ref",
}
TAIL = 24  # ids of a prefix's end that name its request inside the engine


def corpus() -> tuple[list[dict], str]:
    """The windows (id, group, text) and the corpus sha; fails closed when the file is missing."""
    if not CORPUS_FILE.is_file():
        raise RuntimeError(f"quality corpus missing: {CORPUS_FILE}")
    raw = CORPUS_FILE.read_bytes()
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    return rows, hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class Req:
    wid: str
    text: str  # the prompt text of the request
    prompt_len: int  # canonical ids in the prompt
    ids: list[int]  # the canonical ids of the prompt
    forced: list[
        int
    ]  # true continuation: forced[0] replaces the first draw, then the decode steps
    tail: list[
        int
    ]  # the last TAIL ids of the prompt: how the engine's request is matched to this entry
    max_tokens: int
    record_prefill: bool = False
    chunk: int | None = None
    spec_widths: list[int] = field(default_factory=list)
    seed: bool = (
        False  # an APC seed request: nothing is recorded, it only fills the cache
    )


@dataclass
class Group:
    name: (
        str  # path (plain / rows / chunk / long / spec / apc) these requests belong to
    )
    reqs: list[Req]
    concurrent: bool = False

    def doc(self) -> dict:
        return dict(group=self.name, reqs=[r.__dict__ for r in self.reqs])


def stable_cut(tok, ids: list[int], cut: int) -> int:
    """The largest ``cut' <= cut`` such that the prefix text re-tokenizes to exactly ``ids[:cut']`` (a merge across the cut would shift every
    position)."""
    for c in range(cut, max(cut - 64, 1), -1):
        if list(tok.encode(tok.decode(ids[:c]), add_special_tokens=False)) == list(
            ids[:c]
        ):
            return c
    raise RuntimeError(f"no stable cut within 64 tokens of {cut}")


def canonical(tok, text: str) -> list[int]:
    return [int(t) for t in tok.encode(text, add_special_tokens=False)]


def windows_of(rows: list[dict], kind: str) -> list[dict]:
    """The corpus windows a path uses: ``long`` windows, or the first ``PER_DOMAIN[kind]`` of every domain (round-robin order)."""
    if kind == "long" or kind in APC_LONG:
        return [w for w in rows if w["group"] == "long"]
    per = {d: [w for w in rows if w["group"] == d] for d in DOMAINS}
    n = PER_DOMAIN[kind]
    if any(len(v) < n for v in per.values()):
        raise RuntimeError(
            f"corpus has fewer than {n} windows per domain: { ({d: len(v) for d, v in per.items()}) }"
        )
    return [per[d][i] for i in range(n) for d in DOMAINS]


def reference_requests(tok, rows: list[dict]) -> list[Req]:
    """The reference arm: every window cold, whole text, one token (the record of every position)."""
    out = []
    for w in rows:
        ids = canonical(tok, w["text"])
        out.append(
            Req(
                w["id"],
                w["text"],
                len(ids),
                ids,
                [],
                ids[-TAIL:],
                1,
                record_prefill=True,
            )
        )
    return out


def build(tok, rows: list[dict], kind: str) -> list[Group]:
    """The request groups of one path ``kind`` (plain / rows / chunk / long / spec / apc), in the order they are issued."""
    ws = windows_of(rows, kind)
    out: list[Group] = []
    steps = STEPS.get(kind, 1)
    for w in ws:
        ids = canonical(tok, w["text"])
        n = len(ids)
        if kind == "chunk":
            out.append(
                Group(
                    kind,
                    [
                        Req(
                            w["id"],
                            w["text"],
                            n,
                            ids,
                            [],
                            ids[-TAIL:],
                            1,
                            record_prefill=True,
                            chunk=CHUNK_VARIANT,
                        )
                    ],
                )
            )
            continue
        cut = stable_cut(tok, ids, n - steps - 1)
        steps_here = n - 1 - cut
        text = tok.decode(ids[:cut])
        req = Req(
            w["id"],
            text,
            cut,
            ids[:cut],
            ids[cut:],
            ids[cut - TAIL : cut],
            steps_here + 1,
            record_prefill=kind != "rows",
        )
        if kind == "spec":
            req.spec_widths = list(SPEC_WIDTHS)
        if kind in ("apc", *APC_LONG):
            seed_to = stable_cut(tok, ids, max(512, (cut // 2) // 64 * 64))
            seed = Req(
                w["id"] + "#seed",
                tok.decode(ids[:seed_to]),
                seed_to,
                ids[:seed_to],
                [],
                ids[seed_to - TAIL : seed_to],
                1,
                seed=True,
            )
            out.append(Group(kind, [seed]))
            if kind == "apcshare":
                req.record_prefill = False
                out.append(Group(kind, share_rows(tok, w, ids, req), concurrent=True))
                continue
        out.append(Group(kind, [req]))
    if kind == "rows":
        # concurrent sets: the i-th window of every domain decode together
        sets = [out[i : i + ROWS] for i in range(0, len(out), ROWS)]
        out = [Group(kind, [g.reqs[0] for g in s], concurrent=True) for s in sets]
    return out


def share_rows(tok, w: dict, ids: list[int], first: Req) -> list[Req]:
    """The rows of an apcshare set: the first row's request and ``len(SHARE_ROWS) - 1`` more over the same window, each cutting earlier, so
    they restore ONE seed prefix and have different suffixes (and different prompt tails for ``Plan.match``). A later row's record id is
    ``<window>@<letter>``; it joins the reference of the window."""
    rows = [first]
    for k, back in enumerate(SHARE_ROWS[1:], start=1):
        cut = stable_cut(tok, ids, first.prompt_len - back)
        forced = ids[cut : cut + len(first.forced)]
        rows.append(
            Req(
                f"{w['id']}@{'bcdefgh'[k - 1]}",
                tok.decode(ids[:cut]),
                cut,
                ids[:cut],
                forced,
                ids[cut - TAIL : cut],
                len(forced),
            )
        )
    return rows


def ref_wid(wid: str) -> str:
    """The reference window of a record id (``long-0@b`` is a second row over ``long-0``)."""
    return wid.split("@", 1)[0]


def reference_group(tok, rows: list[dict]) -> list[Group]:
    return [Group("ref", [r]) for r in reference_requests(tok, rows)]


def shard(groups: list[Group], k: int, n: int) -> list[Group]:
    """Shard ``k`` of ``n`` of the reference groups: every long window is a shard of its own (the cost of a window grows with its square), the
    short windows are dealt round-robin over the other ``n - longs`` shards."""
    longs = [g for g in groups if g.reqs[0].wid.startswith("long-")]
    short = [g for g in groups if not g.reqs[0].wid.startswith("long-")]
    parts = n - len(longs)
    if parts < 1:
        raise ValueError(
            f"{n} shards cannot hold {len(longs)} long windows and the short ones"
        )
    return short[k::parts] if k < parts else [longs[k - parts]]
