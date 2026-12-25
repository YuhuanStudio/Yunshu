"""Twelve more long texts (``scripts/data/quality_long.jsonl``), a capture part of their own: server ``L``, one cold prefill of 16,000 tokens each (``long_texts``).

Together with the 17K and the 65K window they decide ``long_prefill``. Every text gives one value, log(KLD of the arm / KLD of the base), and weighs the same: a
difference that belongs to the arithmetic shows as a mean over texts, one that belongs to a text as spread (``qrule.judge``). The part has its own directory and
fingerprint; adding or changing it touches no other capture."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from . import qjudge, qplan, qstats

CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_long.jsonl"
SERVER = "L"
GROUP = "longtexts"
GROUPS = (GROUP,)
PATH = "long_texts"
RECORDED = {GROUP: (PATH,)}
TEACHERS = 3
STRATA = [*qjudge.STRATA, "text"]
WINDOWS = {
    "long-0": "17K window",
    "long-1": "65K window",
}  # the main corpus' long texts
FLIPPED = (
    "top-1 changed on 2 % of the long texts"  # the positive control of the rule by text
)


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


def kinds() -> dict[str, str]:
    """Every text ``long_prefill`` is judged on, and what kind of text it is."""
    return WINDOWS | {w["id"]: w["kind"] for w in corpus()}


def records(arm: Path) -> dict[str, dict]:
    return qjudge.load_path(arm, "id", "long_prefill") | qjudge.load_path(
        beside(arm), "id", PATH
    )


def compare(ref, base: dict[str, dict], arm: dict[str, dict]) -> dict:
    """The comparison of ``long_prefill`` by text, in the shape ``qrule.judge`` reads: the cell ``kld`` is the mean of log(KLD arm / KLD base) over the texts, ``top1``
    the mean loss of top-1 agreement, their errors come from the spread between texts. The arms' own KLD is the geometric mean over texts."""
    names, rows, moved, tokens = kinds(), [], [], 0
    for name in names:
        mine = [
            {w: r for w, r in recs.items() if qplan.ref_wid(w) == name}
            for recs in (base, arm)
        ]
        if not all(mine):
            raise qjudge.RecordError(f"long_prefill: {name} was not captured")
        b, a = qjudge.align(*(qjudge.scores(ref, m, STRATA) for m in mine))
        rows.append([f(x) for x in (b, a) for f in (_kld, _top1, _nll)])
        moved.append(float(np.mean(b.kld != a.kld)))
        tokens += len(b)
    v = np.array(rows)
    loss = dict(kld=np.log(v[:, 3] / v[:, 0]), top1=v[:, 1] - v[:, 4])
    cells = {}
    for cell, x in loss.items():
        se = max(float(x.std(ddof=1) / np.sqrt(len(x))), qstats.SE_FLOOR)
        cells[cell] = dict(diff=float(x.mean()), se=se, t=float(x.mean()) / se)
    return dict(
        identical=not any(moved),
        cells=cells,
        tmax=max(c["t"] for c in cells.values()),
        tokens=tokens,
        moved=float(np.median(moved)),
        base=_means(v[:, :3]),
        cand=_means(v[:, 3:]),
        texts={
            n: dict(
                kind=k,
                base=float(r[0]),
                kld=float(np.expm1(loss["kld"][i])),
                top1=float(loss["top1"][i]),
            )
            for i, ((n, k), r) in enumerate(zip(names.items(), v, strict=True))
        },
    )


def _kld(x: qstats.ArmScores) -> float:
    return max(float(x.kld.mean()), 1e-12)


def _top1(x: qstats.ArmScores) -> float:
    return float(x.top1.mean())


def _nll(x: qstats.ArmScores) -> float:
    return float(x.reg.mean())


def _means(v: np.ndarray) -> dict:
    return dict(
        kld=float(np.exp(np.log(v[:, 0]).mean())),
        top1=float(v[:, 1].mean()),
        nll=float(v[:, 2].mean()),
    )


def lines(cmp: dict) -> list[str]:
    """Every text beside the mean: a loss in one kind of text is seen here even when the mean hides it."""
    by: dict[str, list[str]] = {}
    for name, x in cmp["texts"].items():
        by.setdefault(x["kind"], []).append(
            f"{name} {100 * x['kld']:+.1f}/{100 * x['top1']:+.2f}"
        )
    out = []
    for kind, texts in by.items():
        mine = [x for x in cmp["texts"].values() if x["kind"] == kind]
        mean = np.expm1(np.mean([np.log1p(x["kld"]) for x in mine]))
        base = np.mean([x["base"] for x in mine])
        out.append(
            f"  {kind:11} KLD base {base:.4f}  mean {100 * mean:+5.1f} %   "
            + "  ".join(texts)
        )
    return out
