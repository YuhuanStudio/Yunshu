"""The verdict rule of the quality gate (scripts/kldcap/qrule.py): size as well as significance, no PASS without power, the noise of concurrent
rows, decode paths judged together, and a positive control in every verdict."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import metrics, qjudge, qrule, qstats  # noqa: E402
from kldcap import qmontecarlo as mc  # noqa: E402

KLD = 0.018


def _cmp(kld=(0.0, 0.01), top1=(0.0, 0.001), **cells):
    """A comparison by hand: each cell (difference, SE); KLD cells as shares of the path's KLD."""
    out = {"kld": (kld[0] * KLD, kld[1] * KLD), "top1": top1, **cells}
    made = {n: dict(diff=d, se=s, t=d / s, n=9999) for n, (d, s) in out.items()}
    return dict(
        identical=False,
        cells=made,
        tmax=max(c["t"] for c in made.values()),
        base=dict(kld=KLD, top1=0.95),
    )


def test_a_significant_loss_fails_and_an_improvement_does_not():
    assert qrule.judge(_cmp(kld=(0.05, 0.01)), "prefill").verdict == "FAIL"
    assert qrule.judge(_cmp(kld=(-0.05, 0.01)), "prefill").verdict == "PASS"


def test_a_loss_of_the_size_the_old_threshold_let_through_fails():
    """R2-TRUST T1: at c = 8.63 a prefill loss of 16 % KLD (t 8.4) and a cache-restore loss of 37 % (t 7.66) passed their paths."""
    assert qrule.judge(_cmp(kld=(0.16, 0.019)), "prefill").verdict == "FAIL"
    assert qrule.judge(_cmp(kld=(0.37, 0.0483)), "apc_prefill").verdict == "FAIL"


def test_a_huge_t_of_a_tiny_difference_is_not_a_fail():
    tiny = _cmp(kld=(1e-5, 1e-6))
    assert tiny["tmax"] == pytest.approx(10)
    assert qrule.judge(tiny, "prefill").verdict == "PASS"


def test_no_significant_loss_from_too_few_tokens_is_not_a_pass():
    got = qrule.judge(_cmp(kld=(0.0, 0.2)), "decode")
    assert got.verdict == "INCONCLUSIVE" and "not excluded" in got.reason
    got = qrule.judge(_cmp(top1=(0.0, 0.02)), "decode")
    assert got.verdict == "INCONCLUSIVE"
    assert qrule.judge(_cmp(kld=(0.0, 0.08)), "decode").verdict == "PASS"


def test_a_missing_number_never_passes_and_the_texts_are_judged_with_student():
    """H124 R4: both weakenings left every test green."""
    cell = dict(diff=0.0, se=0.001, t=0.0)
    broken = dict(identical=False, cells=dict(kld=dict(diff=float("nan"), se=0.1, t=float("nan")), top1=cell), tmax=float("nan"), base=dict(kld=KLD))  # fmt: skip
    for path in ("prefill", "long_prefill"):
        assert qrule.judge(broken, path).verdict == "INCONCLUSIVE"
    # 5 % +- 2.3 % over 42 texts: the one-sided value of the other paths ends at 9.2 %, the two-sided one of Student at 10.1 %
    near = dict(identical=False, cells=dict(kld=dict(diff=0.05, se=0.023, t=2.17), top1=cell), tmax=2.17, base=dict(kld=KLD))  # fmt: skip
    got = qrule.judge(near | dict(texts={}, parts={}), "long_prefill")
    assert got.verdict == "INCONCLUSIVE" and got.upper[0] == pytest.approx(0.1013, abs=1e-3)  # fmt: skip


def test_a_path_without_the_two_headline_cells_is_inconclusive():
    c = _cmp()
    del c["cells"]["top1"]
    assert qrule.judge(c, "decode").verdict == "INCONCLUSIVE"
    empty = dict(identical=False, cells={}, tmax=float("nan"), base=dict(kld=KLD))
    assert qrule.judge(empty, "decode").verdict == "INCONCLUSIVE"


def test_concurrent_rows_are_judged_against_their_own_spread():
    c = _cmp(kld=(0.12, 0.024))  # t 5: batch composition alone reaches it
    assert qrule.judge(c, "rows").verdict != "FAIL"
    assert qrule.judge(c, "decode").verdict == "FAIL"


def test_the_smallest_loss_a_path_would_fail_is_reported():
    got = qrule.judge(_cmp(kld=(0.0, 0.02), top1=(0.0, 0.001)), "prefill")
    assert got.detects == pytest.approx((0.0868, 0.00434), rel=1e-3)
    assert got.upper == pytest.approx((0.0329, 0.001645), rel=1e-3)


def _arm(rng, raw, noise, shift=0.0, text=None, n=None):
    a = mc.make_arm(rng, raw, noise, shift)
    cut = slice(0, n)
    return qstats.ArmScores(
        a.kld[cut], a.reg[cut], a.top1[cut], a.block[cut], a.stratum[cut],
        np.arange(len(a.kld))[cut], (a.block if text is None else text)[cut],
    )  # fmt: skip


def test_decode_paths_together_see_a_loss_none_of_them_sees_alone():
    rng = np.random.default_rng(3)
    raw = mc.make_base(rng, 24)
    raw["stratum"] = raw["stratum"] * 0
    base = _arm(rng, raw, 0.0)
    pairs, alone = {}, []
    for i, p in enumerate(("decode", "long_decode", "spec", "apc_decode")):
        cut = slice(i * 8192, (i + 1) * 8192)
        b = qstats.ArmScores(*(getattr(base, f)[cut] for f in ("kld", "reg", "top1", "block", "stratum", "keys", "text")))  # fmt: skip
        part = {k: v[cut] for k, v in raw.items() if hasattr(v, "shape") and len(v) == len(base)}  # fmt: skip
        w = mc.make_arm(rng, {**raw, **part}, 0.9, 0.12)
        c = qstats.ArmScores(w.kld, w.reg, w.top1, b.block, b.stratum, b.keys, b.text)
        pairs[p] = (b, c)
        alone.append(qrule.judge(qjudge.compare_scores(b, c, boot=300), p).t)
    pooled = qrule.pooled(pairs, boot=300)
    got = qrule.judge(pooled, qrule.POOLED)
    assert pooled["tokens"] == 4 * 8192
    assert got.t > max(alone)


def test_the_pool_is_only_the_single_row_decode_paths_that_differ():
    rng = np.random.default_rng(4)
    raw = mc.make_base(rng, 8)
    b, c = _arm(rng, raw, 0.0), _arm(rng, raw, 0.3)
    assert qrule.pooled({"decode": (b, b), "prefill": (b, c), "rows": (b, c)}) is None
    got = qrule.pooled({"decode": (b, b), "spec": (b, c)}, boot=50)
    assert got["tokens"] == len(b)


def test_the_same_text_scored_by_two_paths_is_one_block():
    """Two paths over the same positions are not twice the evidence."""
    rng = np.random.default_rng(5)
    raw = mc.make_base(rng, 8)
    b, c = _arm(rng, raw, 0.0), _arm(rng, raw, 0.3, 0.1)
    one = qrule.pooled({"decode": (b, c)}, boot=400)["cells"]["kld"]
    two = qrule.pooled({"decode": (b, c), "apc_decode": (b, c)}, boot=400)["cells"][
        "kld"
    ]
    assert two["se"] == pytest.approx(one["se"], rel=0.15)


def _records(rng, n=6000, k=32, vocab=400):
    lg = rng.normal(size=(n, vocab)) * 2.5
    lg[np.arange(n), rng.integers(0, vocab, n)] += 9
    lp = lg - np.log(np.exp(lg).sum(1))[:, None]
    ids = np.argsort(-lp, axis=1)[:, :k]
    nxt = rng.integers(0, vocab, n)
    at = np.arange(n)
    return lp, dict(
        pos=at.astype(np.int32),
        ids=ids.astype(np.int32),
        lp=np.take_along_axis(lp, ids, 1).astype(np.float32),
        next_lp=lp[at, nxt].astype(np.float32),
        tokens=nxt.astype(np.int32),
        width=np.ones(n, np.int8),
    )


def test_a_scaled_record_is_what_scaled_logits_would_have_left():
    lp, rec = _records(np.random.default_rng(6))
    s = 0.97
    want = s * lp - np.log(np.exp(s * lp).sum(1))[:, None]
    got = qrule.scale_record(rec, s)
    want_k = np.take_along_axis(want, rec["ids"].astype(int), 1)
    assert np.abs(got["lp"] - want_k).max() < 0.01
    assert (got["ids"] == rec["ids"]).all() and rec["lp"].max() <= 0


def test_the_positive_control_is_missed_by_a_loose_threshold_and_by_too_few_tokens(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(7)
    ref = {}
    for name, n in (("full", 6000), ("short", 200)):
        for w in ("prose-0", "code-0", "math-0", "zh-0"):
            _, rec = _records(rng, n)
            ref[f"{w}{name}"] = metrics.Window(
                rec["ids"], rec["lp"], rec["next_lp"], rec["tokens"]
            )
            served = rec["lp"] + rng.normal(0, 0.02, rec["lp"].shape)
            for p in ("prefill", "chunk", "long_prefill", "decode", "spec"):
                d = tmp_path / name / "A" / "id" / p
                d.mkdir(parents=True, exist_ok=True)
                np.savez(
                    d / f"{w}{name}.npz",
                    **{**rec, "lp": served.astype(np.float32)},
                )
    full = qrule.positive_controls(ref, tmp_path / "full", boot=200)
    assert all(x["ok"] for x in full.values()), full
    short = qrule.positive_controls(ref, tmp_path / "short", boot=200)
    assert not any(x["ok"] for x in short.values()), short
    monkeypatch.setattr(qrule, "C", 1e6)
    loose = qrule.positive_controls(ref, tmp_path / "full", boot=200)
    assert not any(x["ok"] for x in loose.values()), loose


def _stored(tmp_path, rng, paths=("prefill", "chunk", "long_prefill"), n=6000):
    """A base directory of four texts on ``paths`` whose served logits are noisy enough to be a real arm, and the reference's windows."""
    ref, root = {}, tmp_path / "A" / "id"
    for w in ("prose-0", "code-0", "math-0", "zh-0"):
        _, rec = _records(rng, n)
        ref[w] = metrics.Window(rec["ids"], rec["lp"], rec["next_lp"], rec["tokens"])
        served = (rec["lp"] + rng.normal(0, 0.02, rec["lp"].shape)).astype(np.float32)
        for p in paths:
            d = root / p
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f"{w}.npz", **{**rec, "lp": served})
    return ref, tmp_path  # the arm directory: it holds one sub-directory per variant


def test_the_scaled_control_takes_the_first_scale_over_the_floor_on_every_path(
    tmp_path,
):
    """SPEC-165 point 1: the down-scaling control is not one fixed 0.985. Each prefill path takes the first scale of ``CONTROL_SCALES`` that costs at
    least ``CONTROL_OVER_FLOOR`` times its own floor, that scale must FAIL, and no earlier scale is enough."""
    ref, root = _stored(tmp_path, np.random.default_rng(11))
    got = qrule.positive_controls(ref, root, boot=200)["logits scaled per path"]
    assert got["ok"], got
    assert set(got["paths"]) == set(qrule.PREFILL_CONTROL)
    for p, one in got["paths"].items():
        assert one["scale"] in qrule.CONTROL_SCALES, (p, one)
        assert one["cost"] >= qrule.CONTROL_OVER_FLOOR * one["floor"], (p, one)
        assert one["verdict"] == "FAIL", (p, one)
        assert [t["enough"] for t in one["tried"]] == (
            [False] * (len(one["tried"]) - 1) + [True]
        ), (p, one)


def test_a_path_no_scale_can_hurt_enough_says_so_and_is_not_a_pass(
    tmp_path, monkeypatch
):
    """A checkpoint whose served logits are so close to the reference that even the last scale of the grid stays under the floor: the control says which
    scale and what it cost instead of missing quietly, which is what made every verdict of ``lead/q149full.out`` INCONCLUSIVE."""
    ref, root = _stored(tmp_path, np.random.default_rng(12))
    monkeypatch.setattr(qrule, "FLOOR", 10.0)  # a floor no scale of the grid can reach
    got = qrule.positive_controls(ref, root, boot=200)["logits scaled per path"]
    assert not got["ok"] and got["failed"] == []
    for p, one in got["paths"].items():
        assert one["scale"] is None and one["verdict"] == "NO SCALE", (p, one)
        assert one["cost"] < qrule.CONTROL_OVER_FLOOR * one["floor"]
        assert str(qrule.CONTROL_SCALES[-1]) in one["reason"]


def test_the_reason_of_a_control_that_missed_names_the_scale_the_cost_and_the_floor():
    paths = {
        "prefill": dict(
            scale=0.97,
            cost=0.021,
            floor=0.014,
            need_over_floor=1.5,
            verdict="FAIL",
            t=6.1,
        ),
        "chunk": dict(
            scale=None,
            cost=0.004,
            floor=0.014,
            need_over_floor=1.5,
            verdict="NO SCALE",
            reason="even x 0.96 is too small",
        ),
    }
    got = {
        "logits scaled per path": dict(
            failed=["prefill"], need=3, ok=False, paths=paths
        )
    }
    why = qrule.control_lines(got)[0]
    assert "chunk even x 0.96 is too small" in why
    assert (
        "prefill x 0.97" not in why
    )  # the path that did FAIL is not named as the one that missed
    costs = "\n".join(qrule.control_costs(got))
    assert "on prefill: x 0.97" in costs and "2.10 % of the KLD" in costs
    assert "a floor of 1.40 % (needs 1.5 x)" in costs and "FAIL at t 6.1" in costs


def test_the_noise_check_needs_an_arm_that_perturbs_and_none_that_fails():
    quiet = {**_cmp(kld=(1e-7, 1e-7)), "moved": 0.005}
    loud = {**_cmp(kld=(0.01, 0.02)), "moved": 0.99}
    bad = {**_cmp(kld=(0.2, 0.02)), "moved": 0.99}
    assert not qrule.noise_check({"n-a": {"prefill": quiet}})["ok"]
    got = qrule.noise_check({"n-a": {"prefill": quiet}, "n-b": {"prefill": loud}})
    assert not got["ok"] and got["perturbing"] == ["n-b"]
    got = qrule.noise_check({f"n{i}": {"prefill": loud} for i in range(3)})
    assert got["ok"] and len(got["perturbing"]) == 3
    got = qrule.noise_check({"n-b": {"prefill": loud}, "n-c": {"prefill": bad}})
    assert not got["ok"] and got["failed"][0].startswith("n-c/prefill")


def test_the_threshold_does_not_move_with_the_largest_neutral_arm():
    """The old critical value took the largest neutral t and multiplied it by its own ratio to the rest: 4.81 x 4.81 / 2.68 = 8.63."""
    arms = {
        f"n{i}": {"rows": {**_cmp(kld=(0.01, 0.01)), "moved": 0.9}} for i in range(4)
    }
    outlier = {"rows": {**_cmp(kld=(0.0481 * 1.0, 0.01)), "moved": 0.9}}
    qrule.noise_check({**arms, "n-qsa-dense": outlier})
    assert qrule.C == 3.5


@pytest.mark.parametrize("base", [0.0, 1e-12, 1e-7, 1e-5])
def test_near_zero_bases_use_the_existing_absolute_floor_and_keep_real_losses(base):
    def compare(delta):
        return dict(
            identical=False,
            tmax=10.0,
            base=dict(kld=base),
            cells={
                "kld": dict(diff=delta, se=delta / 10, t=10.0),
                "nll": dict(diff=delta, se=delta / 10, t=10.0),
                "top1": dict(diff=0.0, se=0.0, t=0.0),
            },
        )

    small = qrule.judge(compare(qrule.NATS / 10), "long_decode")
    assert small.verdict == "PASS"
    assert small.absolute["kld_change"] == pytest.approx(2e-5)
    assert small.absolute["kld_upper"] == pytest.approx(2e-5 * (1 + qrule.Z_UPPER / 10))
    hurt = qrule.judge(compare(qrule.NATS * 2), "long_decode")
    assert hurt.verdict == "FAIL"
    assert (
        "change +0.0004 nats" in hurt.reason and "absolute floor 0.0002" in hurt.reason
    )
    assert (qrule.C, qrule.FLOOR, qrule.NATS) == (3.5, 0.003, 0.0002)


def test_calibration_requires_movement_on_the_actual_path_and_three_arms():
    loud = {**_cmp(kld=(0.001, 0.01)), "moved": 0.9}
    quiet = {**_cmp(kld=(0.0, 0.01)), "moved": 0.0}
    # Median movement on other paths cannot certify decode.
    checked = qrule.noise_check(
        {f"n{i}": {"prefill": loud, "rows": loud, "decode": quiet} for i in range(3)}
    )
    assert checked["ok"]
    assert qrule.unreliable(checked, {"prefill"}) == []
    assert "0 neutrals move this path" in qrule.unreliable(checked, {"decode"})[0]
    checked = qrule.noise_check({f"n{i}": {"decode": loud} for i in range(2)})
    assert not checked["ok"]
    assert "2 neutrals move this path" in qrule.unreliable(checked, {"decode"})[0]
    checked = qrule.noise_check({f"n{i}": {"decode": loud} for i in range(3)})
    assert qrule.unreliable(checked, {"decode"}) == []
