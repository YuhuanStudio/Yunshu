"""The twelve long texts of the quality gate (scripts/kldcap/qlong.py): what they are, that they stand apart, and how a difference over them is read."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qhand, qjudge, qlong, qplan, qshort  # noqa: E402

from yunshu_verify import quality, quality_teacher  # noqa: E402


def test_the_texts_are_twelve_by_use_and_share_nothing_with_the_main_corpus():
    rows = qlong.corpus()
    kinds = collections.Counter(r["kind"] for r in rows)
    assert kinds == dict(code=4, agent=3, zh=2, prose=2, tables=1)
    assert len({r["id"] for r in rows}) == 12 and all(r["source"] for r in rows)
    old = {x.strip() for r in qplan.corpus()[0] for x in r["text"].splitlines()}
    for r in rows:
        assert (
            not {x.strip() for x in r["text"].splitlines() if len(x.strip()) >= 60}
            & old
        )


def test_the_part_stands_apart_from_every_other_capture(monkeypatch):
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
    main, short, texts = (
        quality_teacher.root(ctx, s) for s in ("main", "short", "texts")
    )
    assert len({main, short, texts}) == 3
    arm = Path("/q/abc")
    others = (qhand.beside(arm), qshort.qbusy.beside(Path("/q/abc.short-x")))
    here = qlong.beside(arm)
    assert here.name.startswith("abc.texts-") and here not in others
    assert qlong.SERVER not in (*quality.SERVERS, qhand.SERVER, "G", "H", "I")
    monkeypatch.setattr(qlong, "sha", lambda: "changed")
    assert qlong.beside(arm) != here
    assert (quality_teacher.root(ctx, "main"), quality_teacher.root(ctx, "short")) == (
        main,
        short,
    )
    assert quality_teacher.root(ctx, "texts") != texts
    assert (qhand.beside(arm), qshort.qbusy.beside(Path("/q/abc.short-x"))) == others


def test_what_counts_as_a_loss_was_fixed_before():
    assert (qlong.LOSS, qlong.T_LOSS) == (0.022, 3.0)
    assert qlong.finding(0.044, 4.0, 0.068) == "REAL LOSS"
    assert qlong.finding(0.044, 2.0, 0.09) == "UNDECIDED"
    assert qlong.finding(0.005, 0.5, 0.027) == "UNDECIDED"
    assert qlong.finding(-0.01, -1.0, 0.012) == "NO LOSS OF 2.2 %"
    assert qlong.finding(0.015, 5.0, 0.021) == "NO LOSS OF 2.2 %"


def _arm(root, rng, truth, noise):
    d = root / "L" / "id" / qlong.PATH
    d.mkdir(parents=True)
    for i, (w, lg) in enumerate(truth.items()):
        x = lg + rng.normal(0, noise[i], lg.shape)
        lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
        ids = np.argsort(-lp, axis=-1)[:, :32].astype(np.int32)
        n = len(lg)
        np.savez(d / f"{w}.npz", pos=np.arange(n), ids=ids, lp=np.take_along_axis(lp, ids, -1).astype(np.float32), next_lp=lp[:, 0].astype(np.float32), tokens=np.zeros(n, np.int32), width=np.ones(n, np.int8))  # fmt: skip
    return root


def test_a_kernel_that_is_worse_everywhere_is_a_loss_and_one_odd_text_is_not(tmp_path):
    rng = np.random.default_rng(1)
    names = [w["id"] for w in qlong.corpus()]
    truth = {w: rng.normal(size=(600, 80)) * 3 for w in names}
    exact = _arm(tmp_path / "exact", rng, truth, [0.0] * 12)
    ref = {w: metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"]) for w, r in qjudge.load_path(exact, "id", qlong.PATH).items()}  # fmt: skip
    base = _arm(tmp_path / "base", rng, truth, [0.3] * 12)
    worse = _arm(tmp_path / "worse", rng, truth, [0.32] * 12)
    odd = _arm(tmp_path / "odd", rng, truth, [0.4, *[0.3] * 11])
    got = qlong.by_text(ref, base, worse)
    assert got["finding"] == "REAL LOSS" and got["mean"] == pytest.approx(
        0.14, abs=0.04
    )
    got = qlong.by_text(ref, base, odd)
    assert got["finding"] == "UNDECIDED" and got["mean"] > qlong.LOSS
    assert qlong.by_text(ref, base, base)["finding"] == "NO LOSS OF 2.2 %"
    next((odd / "L" / "id" / qlong.PATH).glob("*.npz")).unlink()
    with pytest.raises(qjudge.RecordError, match="not all 12"):
        qlong.by_text(ref, base, odd)
    assert json.dumps(got)
