"""The statistics of the quality gate (scripts/kldcap/qstats.py): paired block bootstrap, bit-identical arms."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from kldcap import qmontecarlo as mc  # noqa: E402
from kldcap import qstats  # noqa: E402

BOOT = 150


def _world(seed=0, windows=16):
    rng = np.random.default_rng(seed)
    raw = mc.make_base(rng, windows)
    base = qstats.ArmScores(
        raw["kld"], raw["reg"], raw["top1"], raw["block"], raw["stratum"]
    )
    return rng, raw, base


def test_bit_identical_arm_passes_without_nan():
    _, _, base = _world()
    same = qstats.ArmScores(
        base.kld.copy(), base.reg.copy(), base.top1.copy(), base.block, base.stratum
    )
    cmp = qstats.compare(base, same, mc.DOMAINS, boot=BOOT)
    assert cmp["identical"] and cmp["tmax"] == 0.0


def test_too_few_tokens_is_inconclusive():
    rng, raw, base = _world(windows=1)
    small = qstats.ArmScores(
        base.kld[:1000],
        base.reg[:1000],
        base.top1[:1000],
        base.block[:1000],
        base.stratum[:1000],
    )
    other = mc.make_arm(rng, {k: v[:1000] for k, v in raw.items()}, 0.15)
    cmp = qstats.compare(small, other, mc.DOMAINS, boot=BOOT)
    assert not cmp["cells"] and cmp["tmax"] != cmp["tmax"]


def test_tail_cells_need_enough_tokens():
    rng, raw, base = _world(windows=16)  # 32768 tokens: p99 testable, p99.9 not
    other = mc.make_arm(rng, raw, 0.15)
    names = set(qstats.compare(base, other, mc.DOMAINS, boot=BOOT)["cells"])
    assert "kld_p99" in names and "kld_p999" not in names


def test_improvement_has_negative_t_and_passes():
    rng, raw, base = _world()
    better = mc.make_arm(rng, raw, 0.0, shift=-0.2)
    cmp = qstats.compare(base, better, mc.DOMAINS, boot=BOOT)
    assert cmp["cells"]["kld"]["t"] < 0 and cmp["tmax"] < 3


def test_exceedance_threshold_is_the_bases_own_quantile():
    rng, raw, base = _world()
    cand = mc.make_arm(rng, raw, 0.15)
    cs = qstats.make_cells(base, cand, mc.DOMAINS)
    assert cs.thresholds["kld_p99"] == pytest.approx(np.quantile(base.kld, 0.99))


def test_block_resampling_is_stratified_and_deterministic():
    rng, raw, base = _world()
    cand = mc.make_arm(rng, raw, 0.15)
    a = qstats.compare(base, cand, mc.DOMAINS, boot=BOOT)
    b = qstats.compare(base, cand, mc.DOMAINS, boot=BOOT)
    assert a["cells"]["kld"]["se"] == b["cells"]["kld"]["se"] > 0
    assert any(name.startswith("kld[") for name in a["cells"])
