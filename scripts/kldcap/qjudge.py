"""Scoring and verdicts of the quality gate (CPU, numpy): capture records -> per-token scores -> paired comparison per path -> verdict.

Records are ``<arm dir>/<variant>/<path>/<window id>.npz`` (see ``qhooks``); the reference's are ``<ref dir>/id/ref/<window id>.npz`` (every
position of every window). A record joins the reference by ``(window id, position)`` and its input token must equal the reference's
(fail closed: a retokenized prompt or a shifted position is an error, never a silent mismatch).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics, qstats
from .qplan import DOMAINS, PATHS, STEPS, TEXT_IDS, ref_wid  # noqa: F401  (PATHS: re-exported for the orchestrator)

NAN = float("nan")


class RecordError(RuntimeError):
    pass


SHARED = 0.5  # of the smaller arm's tokens, where two arms may score different ones
STRATA = [*DOMAINS, "long", "tools", "chat"]
TEXT_STRIDE = 1_000_000  # ``ArmScores.text``: window index x this + block of positions


def load_ref(directory: Path) -> dict[str, metrics.Window]:
    """The reference arm's records (``<dir>/<server>/id/ref/*.npz``, one directory per shard server)."""
    out = {}
    for f in sorted(directory.glob("*/id/ref/*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            out[f.stem] = metrics.Window(z["ids"], z["lp"], z["next_lp"], z["tokens"])
    if not out:
        raise RecordError(f"no reference records under {directory}")
    return out


def load_path(directory: Path, variant: str, path: str) -> dict[str, dict]:
    """The records of ``path`` of an arm (``<dir>/<server>/<variant>/<path>/*.npz``; each path belongs to one server)."""
    out = {}
    for f in sorted(directory.glob(f"*/{variant}/{path}/*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            out[f.stem] = {k: z[k] for k in z.files}
    return out


COLD = ("prefill", "long_prefill")  # computed from position 0 up to the decode's first
WHOLE = ("chunk",)  # computed from position 0 to the end of the text
DECODES = {  # path -> the steps it is forced through (``qplan.STEPS``)
    "decode": "plain",
    "rows": "rows",
    "spec": "spec",
    "long_decode": "long",
    "long_spec": "longspec",
    "apc_decode": "apc",
    "apc_long_decode": "apclong",
    "apc_ssd_decode": "apcssd",
}


def check_whole(
    ref: dict[str, metrics.Window], directory: Path, paths: tuple[str, ...]
) -> None:
    """Every record of an arm holds every position its request computed. Both arms cut at the same place agree with each other, so a comparison
    cannot see it: what a record must hold is taken from the length of its text and from the plan."""
    for path in paths:
        recs = load_path(directory, "id", path)
        partner = path.removesuffix("prefill") + "decode"
        after = load_path(directory, "id", partner) if path.endswith("prefill") else {}
        for wid, rec in recs.items():
            if ref_wid(wid) not in ref:
                raise RecordError(f"{path}/{wid}: no reference record")
            n, pos = len(ref[ref_wid(wid)].ids), np.sort(rec["pos"].astype(np.int64))
            first, last = (int(pos[0]), int(pos[-1])) if len(pos) else (0, -1)
            why = None
            if not np.array_equal(pos, np.arange(first, last + 1)) or not len(pos):
                why = "holds gaps, doubles or nothing"
            elif path in (*WHOLE, *COLD) and first:
                why = f"starts at {first}, not at 0"
            elif path in WHOLE and last != n - 1:
                why = f"ends at {last}, its text at {n - 1}"
            elif path in DECODES and (
                len(pos) < STEPS[DECODES[path]] or ("@" not in wid and last != n - 2)
            ):
                why = f"holds {len(pos)} steps up to {last} of {n - 2}"
            elif wid.startswith(TEXT_IDS):
                why = None if last == n - 1 else f"ends at {last}, its text at {n - 1}"
            elif path.endswith("prefill") and (
                wid not in after or int(after[wid]["pos"].min()) != last + 1
            ):
                why = f"ends at {last}, not where the reply begins"
            if why:
                raise RecordError(f"{path}/{wid} {why}")


def marks(ids: np.ndarray, lp: np.ndarray, next_lp: np.ndarray) -> np.ndarray:
    """One number per token over every recorded field, bit by bit: two tokens with the same number hold the same record."""
    cols = np.concatenate(
        [
            ids.astype(np.int64).view(np.uint64),
            lp.astype(np.float64).view(np.uint64),
            next_lp.astype(np.float64).view(np.uint64)[:, None],
        ],
        axis=1,
    )
    odd = np.random.default_rng(7).integers(0, 2**63, cols.shape[1], np.uint64)
    mixed = cols ^ (cols >> np.uint64(29))
    out: np.ndarray = (mixed * (2 * odd + np.uint64(1))).sum(axis=1, dtype=np.uint64)
    return out


def _finite(wid: str, who: str, pos, lp, next_lp, last: int) -> None:
    """A number that is missing is a fault of the capture, never a token to leave out. Only the last position of a text has no next token."""
    bad = ~np.isfinite(lp).all(axis=1) | (~np.isfinite(next_lp) & (pos != last))
    if bad.any():
        raise RecordError(
            f"{wid}: {who} holds NaN or inf at {int(bad.sum())} positions, the first {int(pos[bad][0])}"
        )


def stratum_of(wid: str) -> str:
    return wid.split("-")[0]


def scores(
    ref: dict[str, metrics.Window], recs: dict[str, dict], strata: list[str] = STRATA
) -> qstats.ArmScores:
    """Per-token scores of one arm's records of one path against the reference, in (window id, position) order."""
    klds, regs, top1s, blocks, labels, keys, texts = [], [], [], [], [], [], []
    marked = []
    text_of = {w: i for i, w in enumerate(sorted(ref))}
    for wi, wid in enumerate(sorted(recs)):
        if ref_wid(wid) not in ref:
            raise RecordError(f"{wid}: no reference record")
        r, a = ref[ref_wid(wid)], recs[wid]
        pos = a["pos"].astype(np.int64)
        if not len(pos):
            raise RecordError(f"{wid}: an empty record")
        if pos.min() < 0 or pos.max() >= r.ids.shape[0]:
            raise RecordError(
                f"{wid}: positions {pos.min()}..{pos.max()} outside the reference's {r.ids.shape[0]}"
            )
        if not np.array_equal(a["tokens"], r.tokens[pos]):
            bad = int(np.flatnonzero(a["tokens"] != r.tokens[pos])[0])
            raise RecordError(
                f"{wid}: input token differs from the reference at position {pos[bad]} (retokenized prompt?)"
            )
        order = np.argsort(pos, kind="stable")
        pos = pos[order]
        a_ids, a_lp, a_next = a["ids"][order], a["lp"][order], a["next_lp"][order]
        last = r.ids.shape[0] - 1
        _finite(wid, "the record", pos, a_lp, a_next, last)
        _finite(wid, "the reference", pos, r.lp[pos], r.next_lp[pos], last)
        ref_win = metrics.Window(r.ids[pos], r.lp[pos], r.next_lp[pos], r.tokens[pos])
        arm_win = metrics.Window(a_ids, a_lp, a_next, r.tokens[pos])
        k = metrics.kld_per_position(ref_win, arm_win)
        reg = r.next_lp[pos] - a_next  # nll_arm - nll_ref
        t1 = (r.ids[pos, 0] == a_ids[:, 0]).astype(np.float64)
        ok = np.isfinite(reg)  # the last position of a text has no next token
        marked.append(marks(a_ids, a_lp, a_next)[ok])
        klds.append(k[ok])
        regs.append(reg[ok].astype(np.float64))
        top1s.append(t1[ok])
        p_ok = pos[ok]
        blocks.append(wi * 1_000_000 + p_ok // qstats.BLOCK)
        labels.append(np.full(len(p_ok), strata.index(stratum_of(wid)), dtype=np.int64))
        keys.append(wi * 10_000_000 + p_ok)
        texts.append(text_of[ref_wid(wid)] * TEXT_STRIDE + p_ok // qstats.BLOCK)
    if not klds:
        raise RecordError("no records")
    return qstats.ArmScores(
        np.concatenate(klds),
        np.concatenate(regs),
        np.concatenate(top1s),
        np.concatenate(blocks),
        np.concatenate(labels),
        np.concatenate(keys),
        np.concatenate(texts),
        np.concatenate(marked),
    )


def align(
    a: qstats.ArmScores, b: qstats.ArmScores
) -> tuple[qstats.ArmScores, qstats.ArmScores]:
    """Two arms of a path score the same tokens, or there is no comparison."""
    assert a.keys is not None and b.keys is not None
    if not np.array_equal(a.keys, b.keys):
        shared = len(np.intersect1d(a.keys, b.keys))
        raise RecordError(
            f"the arms share only {shared} of {len(a)} / {len(b)} scored tokens"
        )
    return a, b


def common(
    a: qstats.ArmScores, b: qstats.ArmScores
) -> tuple[qstats.ArmScores, qstats.ArmScores]:
    """The tokens both arms scored. At least ``SHARED`` of the smaller arm: what two arms hardly share says nothing about either (H127 N1)."""
    assert a.keys is not None and b.keys is not None
    shared = np.intersect1d(a.keys, b.keys)
    if not len(shared) or len(shared) < SHARED * min(len(a), len(b)):
        raise RecordError(
            f"the arms share only {len(shared)} of {len(a)} / {len(b)} scored tokens"
        )
    out = []
    for s in (a, b):
        m = np.isin(s.keys, shared)
        out.append(
            qstats.ArmScores(
                s.kld[m],
                s.reg[m],
                s.top1[m],
                s.block[m],
                s.stratum[m],
                s.keys[m],
                None if s.text is None else s.text[m],
                None if s.mark is None else s.mark[m],
            )
        )
    return out[0], out[1]


def compare_scores(
    b: qstats.ArmScores, c: qstats.ArmScores, boot: int = qstats.BOOT
) -> dict:
    """The paired comparison of one path from two arms' scores: cells, tmax, identical, plus the arms' own mean numbers."""
    b, c = align(b, c)
    if not len(b):
        raise RecordError("no token to compare")
    out = qstats.compare(b, c, STRATA, boot=boot)
    out["base"] = dict(
        kld=float(b.kld.mean()), top1=float(b.top1.mean()), nll=float(b.reg.mean())
    )
    out["cand"] = dict(
        kld=float(c.kld.mean()), top1=float(c.top1.mean()), nll=float(c.reg.mean())
    )
    out["moved"] = float(np.mean(b.kld != c.kld))  # share of the tokens that differ
    out["autocorr_kld"] = qstats.autocorrelation(b.kld, b.block)
    return out


def windows_of(directory: Path, variant: str, path: str) -> dict[str, dict]:
    """The records of the main corpus' windows on ``path``: the long texts beside them are judged by text (``qlong``)."""
    recs = load_path(directory, variant, path)
    return {w: r for w, r in recs.items() if not w.startswith(TEXT_IDS)}


def arm_scores(
    ref, directory: Path, variant: str, path: str, inherit: Path | None = None
) -> qstats.ArmScores | None:
    """One arm's scores on ``path``; an arm without records of a path inherits ``inherit``'s (an arm declared equal to the base there)."""
    recs = windows_of(directory, variant, path)
    if not recs and inherit is not None:
        recs = windows_of(inherit, "id", path)
    return scores(ref, recs) if recs else None
