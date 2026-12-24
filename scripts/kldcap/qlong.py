"""Twelve more long texts (``scripts/data/quality_long.jsonl``), a capture part of their own: server ``L``, one cold prefill of 16,000 tokens each (``long_texts``).

They are judged by text: every text gives one value, the arm's mean KLD on it above the base's. So a difference that belongs to a kernel shows as a mean over texts,
and one that belongs to a text as spread. The part has its own directory and fingerprint; adding or changing it touches no other capture."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from . import qjudge, qplan

CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_long.jsonl"
SERVER = "L"
GROUP = "longtexts"
GROUPS = (GROUP,)
PATH = "long_texts"
RECORDED = {GROUP: (PATH,)}
TEACHERS = 3
T95 = 2.201  # Student, 11 degrees of freedom, two-sided
# written down in the commit of the texts (2026-12-24), before any number
LOSS, T_LOSS = 0.022, 3.0


def corpus() -> list[dict]:
    return [json.loads(x) for x in CORPUS_FILE.read_text().splitlines() if x.strip()]


def sha() -> str:
    h = hashlib.sha256(CORPUS_FILE.read_bytes())
    h.update(inspect.getsource(qplan.canonical).encode())
    h.update(inspect.getsource(build).encode())
    return h.hexdigest()[:12]


def beside(arm: Path) -> Path:
    return arm.with_name(f"{arm.name.removesuffix('.ran')}.texts-{sha()}")


def build(tok) -> list[qplan.Group]:
    out = []
    for w in corpus():
        ids = qplan.canonical(tok, w["text"])
        out.append(
            qplan.Group(
                GROUP,
                [
                    qplan.Req(
                        w["id"],
                        w["text"],
                        len(ids),
                        ids,
                        [],
                        ids[-qplan.TAIL :],
                        1,
                        record_prefill=True,
                    )
                ],
            )
        )
    return out


def by_text(ref, base: Path, arm: Path) -> dict:
    """``texts``: text -> the arm's mean KLD over the base's, as a share of the base's mean over all texts. The mean of these, its t and its 95 % range."""
    recs = [qjudge.load_path(d, "id", PATH) for d in (base, arm)]
    names = [w["id"] for w in corpus()]
    if any(set(r) != set(names) for r in recs):
        raise qjudge.RecordError(f"{PATH}: not all {len(names)} texts were captured")
    k = np.array(
        [
            [qjudge.scores(ref, {n: r[n]}, ["text"]).kld.mean() for r in recs]
            for n in names
        ]
    )
    share = (k[:, 1] - k[:, 0]) / k[:, 0].mean()
    se = max(float(share.std(ddof=1) / np.sqrt(len(share))), 1e-15)
    mean = float(share.mean())
    return dict(
        texts=dict(zip(names, map(float, share), strict=True)),
        base=float(k[:, 0].mean()),
        mean=mean,
        spread=float(share.std(ddof=1)),
        t=mean / se,
        low=mean - T95 * se,
        high=mean + T95 * se,
        finding=finding(mean, mean / se, mean + T95 * se),
    )


def finding(mean: float, t: float, high: float) -> str:
    if mean >= LOSS and t >= T_LOSS:
        return "REAL LOSS"
    return "NO LOSS OF 2.2 %" if high < LOSS else "UNDECIDED"
