"""Scoring and verdicts of the quality gate (CPU, numpy): capture records -> per-token scores -> paired comparison per path -> verdict.

Records are ``<arm dir>/<variant>/<path>/<window id>.npz`` (see ``qhooks``); the reference's are ``<ref dir>/id/ref/<window id>.npz`` (every
position of every window). A record joins the reference by ``(window id, position)`` and its input token must equal the reference's
(fail closed: a retokenized prompt or a shifted position is an error, never a silent mismatch).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics, qstats
from .qplan import DOMAINS, PATHS, ref_wid  # noqa: F401  (PATHS: re-exported for the orchestrator)

NAN = float("nan")
TOKEN_FLOOR = 0.98  # the share of tokens base and candidate must have in common


class RecordError(RuntimeError):
    pass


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


def stratum_of(wid: str) -> str:
    return wid.split("-")[0]


def scores(
    ref: dict[str, metrics.Window], recs: dict[str, dict], strata: list[str] = STRATA
) -> qstats.ArmScores:
    """Per-token scores of one arm's records of one path against the reference, in (window id, position) order."""
    klds, regs, top1s, blocks, labels, keys, texts = [], [], [], [], [], [], []
    text_of = {w: i for i, w in enumerate(sorted(ref))}
    for wi, wid in enumerate(sorted(recs)):
        if ref_wid(wid) not in ref:
            raise RecordError(f"{wid}: no reference record")
        r, a = ref[ref_wid(wid)], recs[wid]
        pos = a["pos"].astype(np.int64)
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
        ref_win = metrics.Window(r.ids[pos], r.lp[pos], r.next_lp[pos], r.tokens[pos])
        arm_win = metrics.Window(a_ids, a_lp, a_next, r.tokens[pos])
        k = metrics.kld_per_position(ref_win, arm_win)
        reg = r.next_lp[pos] - a_next  # nll_arm - nll_ref
        t1 = (r.ids[pos, 0] == a_ids[:, 0]).astype(np.float64)
        ok = np.isfinite(reg)  # the last position of a window has no next token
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
    )


def align(
    a: qstats.ArmScores, b: qstats.ArmScores
) -> tuple[qstats.ArmScores, qstats.ArmScores]:
    """The tokens two arms of a path share (the same key set in the normal case)."""
    assert a.keys is not None and b.keys is not None
    if np.array_equal(a.keys, b.keys):
        return a, b
    x, y = common(a, b)
    if len(x) < TOKEN_FLOOR * max(len(a), len(b)):
        raise RecordError(
            f"the arms share only {len(x)} of {len(a)} / {len(b)} scored tokens"
        )
    return x, y


def common(
    a: qstats.ArmScores, b: qstats.ArmScores
) -> tuple[qstats.ArmScores, qstats.ArmScores]:
    """The tokens both arms scored, however few (two capture levels of one path)."""
    assert a.keys is not None and b.keys is not None
    shared = np.intersect1d(a.keys, b.keys)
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
            )
        )
    return out[0], out[1]


def compare_scores(
    b: qstats.ArmScores, c: qstats.ArmScores, boot: int = qstats.BOOT
) -> dict:
    """The paired comparison of one path from two arms' scores: cells, tmax, identical, plus the arms' own mean numbers."""
    b, c = align(b, c)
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


def arm_scores(
    ref, directory: Path, variant: str, path: str, inherit: Path | None = None
) -> qstats.ArmScores | None:
    """One arm's scores on ``path``; an arm without records of a path inherits ``inherit``'s (an arm declared equal to the base there)."""
    recs = load_path(directory, variant, path)
    if not recs and inherit is not None:
        recs = load_path(inherit, "id", path)
    return scores(ref, recs) if recs else None
