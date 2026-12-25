"""The forty long texts of the quality gate (scripts/kldcap/qlong.py): what they are, that they stand apart, and how a difference over them is read."""

from __future__ import annotations

import collections
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import metrics, qhand, qjudge, qlong, qplan, qrule, qshort  # noqa: E402

from yunshu_verify import quality, quality_teacher, quality_texts  # noqa: E402


def test_the_texts_are_eight_of_each_kind_and_share_nothing_with_the_main_corpus():
    rows = qlong.corpus()
    kinds = collections.Counter(r["kind"] for r in rows)
    assert kinds == dict.fromkeys(("code", "agent", "zh", "prose", "tables"), 8)
    assert [r["id"] for r in rows] == [f"text-{i:02d}" for i in range(1, 41)]
    assert all(r["source"] for r in rows)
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
    long = {"long-1": 24_000}  # the one text that reaches behind token 16,384
    truth = {w: rng.normal(size=(long.get(w, 4500), 60)) * 3 for w in names}
    exact = qlong.records(_arm(tmp_path / "exact", rng, truth, dict.fromkeys(names, 0)))
    ref = {w: metrics.Window(r["ids"], r["lp"], r["next_lp"], r["tokens"]) for w, r in exact.items()}  # fmt: skip

    def arm(name, **factor):
        noise = {w: x * factor.get(w.replace("-", "_"), factor.get("every", 1.0)) for w, x in usual.items()}  # fmt: skip
        return _arm(tmp_path / name, rng, truth, noise)

    return ref, arm


def _judged(ref, base, arm):
    cmp = qlong.compare(ref, qlong.records(base), qlong.records(arm))
    return cmp, qrule.judge(cmp, "long_prefill")


def test_long_prefill_is_judged_on_forty_two_texts_at_the_limits_of_every_prefill_path():
    assert len(qlong.kinds()) == 42
    assert (qrule.C, qrule.FLOOR, qrule.MARGIN["prefill"]) == (3.5, 0.003, (0.10, 0.01))
    # Student, 41 degrees of freedom, two-sided 95 %
    assert pytest.approx(2.0195, abs=1e-3) == qrule.T_TEXTS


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
    assert j.verdict == "FAIL" and "text-08: KLD worse by" in j.reason, j
    worst = max(cmp["texts"], key=lambda n: cmp["texts"][n]["kld"])
    assert worst == "text-08" and cmp["texts"][worst]["kld"] > 2
    (line,) = [x for x in qlong.lines(cmp) if "text-08" in x]
    assert line.split()[0] == "zh" and "text-09" in line


def _spliced(ref, base, hurt, where):
    """The records of ``base`` with those of ``hurt`` where ``where(name, positions)`` says so (the reviewer's arms, H124)."""
    b, h = qlong.records(base), qlong.records(hurt)
    out = {}
    for w, r in b.items():
        at = where(w, r["pos"])
        out[w] = {k: np.where(at.reshape(-1, *[1] * (v.ndim - 1)), h[w][k], v) for k, v in r.items()}  # fmt: skip
    cmp = qlong.compare(ref, b, out)
    return cmp, qrule.judge(cmp, "long_prefill")


def test_a_loss_only_behind_16k_or_only_in_one_kind_does_not_pass(made):
    """H124 R1: rule 3 passed int8 activations behind token 16,000 (t 0.1) and in the three agent texts (t 0.7), because a mean over 14 texts dilutes them."""
    ref, arm = made
    base, hurt = arm("base"), arm("hurt", every=1.15)  # +32 % KLD
    cmp, j = _spliced(ref, base, hurt, lambda w, pos: pos >= 16_384)
    assert cmp["cells"]["kld"]["t"] < qrule.C  # the mean does not see it
    assert j.verdict == "FAIL" and "above 16K: KLD worse by" in j.reason, j
    agent = ("text-05", "text-06", "text-07")
    cmp, j = _spliced(ref, base, hurt, lambda w, pos: np.full(len(pos), w in agent))
    assert cmp["cells"]["kld"]["t"] < qrule.C
    assert j.verdict == "FAIL" and "agent: KLD worse by" in j.reason, j
    cmp, j = _spliced(ref, base, hurt, lambda w, pos: np.zeros(len(pos), bool))
    assert j.verdict == "PASS" and cmp["identical"]


def test_a_loss_only_at_the_end_of_the_prompts_does_not_pass(made):
    """H127: int8 activations in the last 2,048 tokens of every text passed, 40 % worse there. Other kernels compute them and the answer comes from there."""
    ref, arm = made
    base, hurt = arm("base"), arm("hurt", every=1.15)
    ends = {w: r["pos"].max() + 1 for w, r in qlong.records(base).items()}
    cmp, j = _spliced(ref, base, hurt, lambda w, pos: pos >= ends[w] - qlong.END)
    assert qlong.END == 2048 and cmp["parts"][qlong.LAST]["n"] == 42
    assert cmp["parts"][qlong.LAST]["kld"] > 1.5 * cmp["cells"]["kld"]["diff"]
    assert any(qlong.LAST in why for why, _ in qrule.beyond_cap(cmp["parts"]))
    assert j.verdict == "FAIL"


def test_a_loss_too_small_for_anybody_to_notice_does_not_count():
    """0.0002 nats: what can cost no more than the 1 point of top-1 a PASS may lose (Pinsker). For all models alike."""
    assert pytest.approx(2 * qrule.MARGIN["prefill"][1] ** 2) == qrule.NATS
    ok = {c: dict(diff=0.0, se=0.001, t=0.0) for c in ("top1", "nll")}

    def judge(kld, loss, t, part=0.0):
        cell = dict(diff=float(np.log1p(loss)), se=float(np.log1p(loss)) / t, t=t)
        parts = dict(zh=dict(of="kind", n=2, base=kld, kld=float(np.log1p(part)), kld_t=9.0, top1=0.0, top1_t=0.0))  # fmt: skip
        cmp = dict(identical=False, cells=ok | dict(kld=cell), tmax=t, base=dict(kld=kld), texts={}, parts=parts)  # fmt: skip
        return qrule.judge(cmp, "long_prefill").verdict

    assert judge(0.001, 0.15, 9.0) == "PASS"  # 0.00015 nats
    assert judge(0.001, 0.25, 9.0) == "FAIL"  # 0.00025 nats
    assert judge(0.015, 0.05, 9.0) == "FAIL"  # Qwen4: as before
    assert judge(0.001, 0.01, 9.0, part=0.15) == "PASS"
    assert judge(0.001, 0.01, 9.0, part=0.25) == "FAIL"


def test_the_caps_are_the_margins_that_were_there():
    assert dict(kind=(0.10, 0.010), band=(0.10, 0.010), text=(0.25, 0.020)) == qrule.CAP
    part = dict(of="kind", n=2, base=0.01, kld=float(np.log(1.12)), kld_t=2.0, top1=0.0, top1_t=0.0)  # fmt: skip
    ok = {c: dict(diff=0.0, se=0.001, t=0.0) for c in ("kld", "top1", "nll")}
    cmp = dict(identical=False, cells=ok, tmax=0.0, base=dict(kld=0.01), texts={})
    judge = lambda **x: qrule.judge(cmp | dict(parts=dict(zh=part | x)), "long_prefill")  # noqa: E731
    assert judge().verdict == "INCONCLUSIVE"  # beyond the cap, not sure
    assert judge(kld_t=4.0).verdict == "FAIL"
    assert judge(kld=float(np.log(1.09)), kld_t=9.0).verdict == "PASS"
    assert judge(kld=0.0, top1=0.011).verdict == "INCONCLUSIVE"


def test_another_probability_of_the_true_token_is_neither_identical_nor_a_pass(made):
    """H124 R3: every ``next_lp`` half a nat worse was "bit-identical on every scored token"."""
    ref, arm = made
    base = qlong.records(arm("base"))
    cand = {w: {**r, "next_lp": r["next_lp"] - 0.5} for w, r in base.items()}
    cmp = qlong.compare(ref, base, cand)
    assert not cmp["identical"] and cmp["cells"]["kld"]["diff"] == 0
    j = qrule.judge(cmp, "long_prefill")
    assert j.verdict == "FAIL" and j.cell == "nll", j
    # one text the same does not make the arm the same
    cand["text-01"] = base["text-01"]
    assert not qlong.compare(ref, base, cand)["identical"]


def test_both_arms_cut_short_or_equal_to_the_reference_are_refused(made):
    ref, arm = made
    base = qlong.records(arm("base"))
    short = {w: {k: v[:1000] for k, v in r.items()} for w, r in base.items()}
    with pytest.raises(qjudge.RecordError, match="holds 1000 of"):
        qlong.compare(ref, short, short)
    exact = {w: {**base[w], "ids": r.ids, "lp": r.lp, "next_lp": r.next_lp} for w, r in ref.items()}  # fmt: skip
    with pytest.raises(qjudge.RecordError, match="is the reference itself"):
        qlong.compare(ref, base, exact)


def _candidate(tmp_path, monkeypatch, capsys, ref, base, cand, where="long"):
    """The whole of ``judge_candidate`` on ``long_prefill``; the engine gained one function, which the capture ``where`` ran."""
    tree = {n: tmp_path / f"tree-{n}" for n in ("base", "cand")}
    for t in tree.values():
        (t / "python" / "yunshu_engine").mkdir(parents=True)
    new = "yunshu_engine/new.py"
    (tree["cand"] / "python" / new).write_text("def added(x):\n    return x + 1\n")
    for place, group in ((cand / "B", "long"), (qlong.beside(cand) / "L", "longtexts")):
        ran = {"lines": {new: [2] if group == where else []}, "counters": {}}
        load = {"lines": {new: [1]}, "counters": {}}
        (place / "_ran.json").write_text(json.dumps({"load": load, group: ran}))
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(qjudge, "PATHS", ("long_prefill",))
    monkeypatch.setattr(qrule, "positive_controls", lambda *a, **k: {})
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
    f = quality.noise_file(ctx)
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(dict(ok=True, failed=[])))
    specs = {
        n: quality.ArmSpec(n, SimpleNamespace(key=n, path=t, commit=n, dirty="", python=None))
        for n, t in tree.items()
    }  # fmt: skip
    a = SimpleNamespace(boot=60, paths="", base="b", cand="c", cand_mode="base", model="m")  # fmt: skip
    code = quality.judge_candidate(a, ctx, ref, dict(base=base, cand=cand), qjudge, qrule, **specs, texts=True)  # fmt: skip
    names = {v: k for k, v in quality.EXIT.items()}
    return names[code], capsys.readouterr().out


def test_the_verdict_on_a_candidate_is_the_one_by_text(made, tmp_path, monkeypatch, capsys):  # fmt: skip
    """The two windows are sound, every text is worse: only the rule by text can see it."""
    ref, arm = made
    names = {n.replace("-", "_"): 1.1 for n in qlong.kinds() if n not in qlong.WINDOWS}
    got, out = _candidate(tmp_path, monkeypatch, capsys, ref, arm("base"), arm("cand", **names))  # fmt: skip
    assert got == "FAIL" and "alone by blocks: PASS" in out, out


@pytest.mark.parametrize("where", ["long", "longtexts", "nowhere"])
def test_the_captures_of_the_texts_are_evidence_that_the_change_ran(made, tmp_path, monkeypatch, capsys, where):  # fmt: skip
    ref, arm = made
    got, out = _candidate(tmp_path, monkeypatch, capsys, ref, arm("base"), arm("cand"), where)  # fmt: skip
    assert got == ("INCONCLUSIVE" if where == "nowhere" else "PASS"), out


def test_a_pass_needs_the_two_windows_too_and_a_fail_does_not_come_from_them_alone(made, tmp_path, monkeypatch, capsys):  # fmt: skip
    """Lead, 12-25: until there are more texts of each kind. A sound arm can fail the windows, so a disagreement is read by hand."""
    ref, arm = made
    base = arm("base")
    cand = arm("cand", long_0=1.02, long_1=1.035)
    b, c = (qlong.records(x) for x in (base, cand))
    cmp = qlong.compare(ref, b, c)
    assert qrule.judge(cmp, "long_prefill").verdict == "PASS", cmp["parts"]
    got, out = _candidate(tmp_path, monkeypatch, capsys, ref, base, cand)
    assert got == "INCONCLUSIVE", out
    assert "the two rules disagree" in out and "alone by blocks: FAIL" in out


def test_windows_that_are_only_undecided_take_a_pass_away_too():
    ok = {c: dict(diff=0.0, se=0.001, t=0.0) for c in ("kld", "top1", "nll")}
    cmp = dict(identical=False, cells=ok, tmax=0.0, base=dict(kld=0.01), texts={}, parts={})  # fmt: skip
    wide = {c: dict(diff=0.0, se=0.01, t=0.0) for c in ("kld", "top1")}
    windows = dict(identical=False, cells=wide, tmax=0.0, base=dict(kld=0.01))
    assert qrule.judge(windows, "long_prefill").verdict == "INCONCLUSIVE"
    assert qrule.judge(cmp, "long_prefill").verdict == "PASS"
    got = qrule.judge(cmp | dict(windows=windows), "long_prefill")
    assert got.verdict == "INCONCLUSIVE" and "disagree" in got.reason


def test_other_long_texts_need_a_noise_check_of_their_own(monkeypatch):
    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    before = quality.noise_file(ctx)
    monkeypatch.setattr(qlong, "sha", lambda: "changed")
    assert quality.noise_file(ctx) != before


def test_the_anchor_is_compared_by_text_kind_and_band(made, tmp_path, monkeypatch):
    ref, arm = made
    old, sound = arm("old"), arm("sound")
    cmp, j = qrule.since(ref, old, sound, 200)["long_prefill"]
    assert j.verdict == "PASS" and len(cmp["texts"]) == 42 and "above 16K" in cmp["parts"]  # fmt: skip
    agent = dict.fromkeys(("text_05", "text_06", "text_07"), 1.15)
    j = qrule.since(ref, old, arm("agent", **agent), 200)["long_prefill"][1]
    assert j.verdict == "FAIL" and "agent: KLD worse" in j.reason, j
    # an anchor without the texts is compared on the windows it has
    shutil.rmtree(qlong.beside(old))
    cmp, j = qrule.since(ref, old, sound, 200)["long_prefill"]
    assert j.verdict == "PASS" and "texts" not in cmp


def test_an_anchor_whose_long_texts_changed_is_refused(made, tmp_path, monkeypatch):
    _, arm = made
    old = arm("old")
    entry = dict(name="x", commit="c", corpus="k", records="old", digest=qrule.digest(old), texts=qrule.digest(qlong.beside(old)))  # fmt: skip
    monkeypatch.setattr(quality, "ROOT", tmp_path)
    monkeypatch.setattr(quality, "ANCHORS", tmp_path / "anchors.json")
    (tmp_path / "anchors.json").write_text(json.dumps({"m": entry}))
    ctx = SimpleNamespace(model=Path("/x/m"), corpus_sha="k")
    assert quality.anchor_of(ctx, qrule) == (entry, old)
    next(qlong.beside(old).glob("*/id/*/*.npz")).unlink()
    assert "long texts are gone or changed" in quality.anchor_of(ctx, qrule)


def test_a_missed_control_by_text_is_not_a_pass(made, tmp_path, monkeypatch, capsys):
    ref, arm = made
    missed = {qlong.DEEP: dict(failed=[], need=1, ok=False)}
    monkeypatch.setattr(quality_texts, "control", lambda *a: missed)
    got, out = _candidate(tmp_path, monkeypatch, capsys, ref, arm("base"), arm("cand"))
    assert got == "INCONCLUSIVE" and "could not see a loss" in out


def test_texts_with_a_large_kld_do_not_carry_the_verdict(made):
    """12-24: three of twelve texts hold nine tenths of the KLD. A loss on all the others must be seen although the sum over tokens hardly moves."""
    ref, arm = made
    names = [n for n in qlong.kinds() if n not in ("text-05", "text-06", "text-07")]
    hurt = {n.replace("-", "_"): 1.1 for n in names}
    cmp, j = _judged(ref, arm("base"), arm("small", **hurt))
    assert j.verdict == "FAIL", (cmp["cells"], j)


def test_a_missing_text_is_refused_and_the_control_must_fail(made, monkeypatch):
    ref, arm = made
    base, cand = arm("base"), arm("cand")
    controls = quality_texts.control(ref, base)
    assert set(controls) == {qlong.FLIPPED, qlong.DEEP}
    assert all(c["ok"] for c in controls.values())
    flip = qrule.flip_top1
    with monkeypatch.context() as m:  # a deep loss that comes out as a PASS is a miss
        m.setattr(qrule, "flip_top1", lambda r, w, behind=0: r if behind else flip(r, w))  # fmt: skip
        controls = quality_texts.control(ref, base)
        assert controls[qlong.FLIPPED]["ok"] and not controls[qlong.DEEP]["ok"]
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
