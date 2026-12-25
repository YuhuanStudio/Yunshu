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

from kldcap import metrics, qhand, qjudge, qlong, qplan, qrule, qshort  # noqa: E402

from yunshu_verify import quality, quality_teacher, quality_texts  # noqa: E402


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


def _arm(root, rng, truth, noise):
    """The records of an arm: the two windows in its own directory, the texts beside it."""
    for w, x in truth.items():
        x = x + rng.normal(0, noise[w], x.shape)
        lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
        ids = np.argsort(-lp, axis=-1)[:, :32].astype(np.int32)
        d = root / "B" / "id" / "long_prefill" if w in qlong.WINDOWS else qlong.beside(root) / "L" / "id" / qlong.PATH  # fmt: skip
        d.mkdir(parents=True, exist_ok=True)
        n = len(x)
        np.savez(d / f"{w}.npz", pos=np.arange(n), ids=ids, lp=np.take_along_axis(lp, ids, -1).astype(np.float32), next_lp=lp[:, 0].astype(np.float32), tokens=np.zeros(n, np.int32), width=np.ones(n, np.int8))  # fmt: skip
    return root


@pytest.fixture
def made(tmp_path):
    """The reference, and arms by their noise on each text. Three texts have 30 times the KLD of the others, as on Qwen4-35B-A3B."""
    rng = np.random.default_rng(1)
    names = list(qlong.kinds())
    usual = dict.fromkeys(names, 0.1) | {n: 0.55 for n in names[6:9]}
    truth = {w: rng.normal(size=(1500, 60)) * 3 for w in names}
    exact = qlong.records(_arm(tmp_path / "exact", rng, truth, dict.fromkeys(names, 0)))
    ref = {w: metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"]) for w, r in exact.items()}  # fmt: skip

    def arm(name, **factor):
        noise = {w: x * factor.get(w.replace("-", "_"), factor.get("every", 1.0)) for w, x in usual.items()}  # fmt: skip
        return _arm(tmp_path / name, rng, truth, noise)

    return ref, arm


def _judged(ref, base, arm):
    cmp = qlong.compare(ref, qlong.records(base), qlong.records(arm))
    return cmp, qrule.judge(cmp, "long_prefill")


def test_long_prefill_is_judged_on_fourteen_texts_at_the_limits_of_every_prefill_path():
    assert len(qlong.kinds()) == 14
    assert (qrule.C, qrule.FLOOR, qrule.MARGIN["prefill"]) == (3.5, 0.003, (0.10, 0.01))
    # Student, 13 degrees of freedom, two-sided 95 %
    assert pytest.approx(2.1604, abs=1e-3) == qrule.T_TEXTS


def test_a_loss_on_every_text_fails_and_the_same_arithmetic_passes(made):
    ref, arm = made
    base = arm("base")
    cmp, j = _judged(ref, base, arm("again"))
    assert j.verdict == "PASS" and not cmp["identical"], j
    cmp, j = _judged(ref, base, arm("worse", every=1.05))  # KLD goes with its square
    assert j.verdict == "FAIL" and j.cell == "kld", j
    said = float(j.reason.split("by ")[1].split()[0])  # per cent, not log points
    assert said == pytest.approx(100 * (cmp["cand"]["kld"] / cmp["base"]["kld"] - 1), abs=0.1)  # fmt: skip
    assert cmp["cells"]["kld"]["diff"] == pytest.approx(np.log(1.05**2), abs=0.04)
    cmp, j = _judged(ref, base, base)
    assert j.verdict == "PASS" and cmp["identical"]


def test_one_bad_text_is_no_pass_and_stands_beside_the_mean(made):
    ref, arm = made
    cmp, j = _judged(ref, arm("base"), arm("odd", text_08=2.0))
    assert j.verdict == "INCONCLUSIVE", j
    worst = max(cmp["texts"], key=lambda n: cmp["texts"][n]["kld"])
    assert worst == "text-08" and cmp["texts"][worst]["kld"] > 2
    (line,) = [x for x in qlong.lines(cmp) if "text-08" in x]
    assert line.split()[0] == "zh" and "text-09" in line


def test_texts_with_a_large_kld_do_not_carry_the_verdict(made):
    """12-24: three of twelve texts hold nine tenths of the KLD. A loss on all the others must be seen although the sum over tokens hardly moves."""
    ref, arm = made
    names = [n for n in qlong.kinds() if n not in ("text-05", "text-06", "text-07")]
    hurt = {n.replace("-", "_"): 1.1 for n in names}
    cmp, j = _judged(ref, arm("base"), arm("small", **hurt))
    assert j.verdict == "FAIL", (cmp["cells"], j)


def test_a_missing_text_is_refused_and_the_control_must_fail(made):
    ref, arm = made
    base, cand = arm("base"), arm("cand")
    assert quality_texts.control(ref, base)[qlong.FLIPPED]["ok"]
    both = {"base": base, "cand": cand}
    got = quality_texts.compare(ref, both, "cand", None)
    assert json.dumps(quality._slim(got)) and quality_texts.lines(got, qrule)
    next((qlong.beside(cand) / "L" / "id" / qlong.PATH).glob("*.npz")).unlink()
    with pytest.raises(qjudge.RecordError, match="was not captured"):
        quality_texts.compare(ref, both, "cand", None)


def test_the_texts_are_captured_with_the_long_windows_and_only_against_the_teacher():
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    assert quality_texts.wanted(ctx, ()) and quality_texts.wanted(ctx, ("long",))
    assert not quality_texts.wanted(ctx, ("plain",))
    ctx.older_ref = "too large"
    assert not quality_texts.wanted(ctx, ())
