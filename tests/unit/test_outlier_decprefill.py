"""Pure helpers of scripts/research/outlier_decprefill.py (CPU only, numpy)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

_p = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "outlier_decprefill.py"
)
_spec = importlib.util.spec_from_file_location("outlier_decprefill", _p)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)  # type: ignore[union-attr]


def test_rel_l2_and_max_abs():
    b = np.array([3.0, 4.0])
    assert m.rel_l2(b, b) == 0.0
    assert math.isclose(m.rel_l2(b + np.array([0.0, 1.0]), b), 1 / 5)
    assert m.max_abs([1, 5], [2, 2]) == 3.0
    assert m.rel_l2([0, 0], [0, 0]) == 0.0
    assert m.rel_l2([1, 0], [0, 0]) == math.inf


def test_stage_order_and_kind():
    o = m.stage_order(2)
    assert o == ["in0", "mid0", "in1", "mid1", "final_in", "final_out"]
    lin = [True, False]
    assert m.stage_kind("mid0", lin) == "layer 0 GDN mixer"
    assert m.stage_kind("mid1", lin) == "layer 1 full attention mixer"
    assert m.stage_kind("in1", lin).startswith("layer 0 MLP")
    assert m.stage_kind("in0", lin) == "embedding"


def test_window_positions_and_valid():
    assert m.window_positions(10, 4, {11, 13, 20}) == [(1, 11), (3, 13)]
    gen = [7, 8, 9, 10]
    # n_prompt 5: window at n0=6 holds gen[1], gen[2], then a rejected draft
    assert m.window_valid(6, [8, 9, 99], gen, 5, 1)
    assert not m.window_valid(6, [8, 9, 99], gen, 5, 2)
    assert not m.window_valid(
        4, [1, 7], gen, 5, 1
    )  # a prompt position is not a generated one


def test_chunk_info():
    c = m.chunk_info(1000, 40)
    assert (
        c["a_mod"] == 1000 % 64
        and c["next_boundary"] == 1024
        and c["last_boundary"] == 960
    )
    assert c["gen_index"] == 961 and c["gen_mod"] == 961 % 64


def test_first_excess_uses_neighbour_noise():
    stages = ["in0", "mid0", "in1"]
    t = {
        s: {"rel_l2": v, "max_abs": 0.0}
        for s, v in zip(stages, [0.0, 1e-3, 5e-2], strict=False)
    }
    n1 = {
        s: {"rel_l2": v, "max_abs": 0.0}
        for s, v in zip(stages, [0.0, 9e-4, 1e-3], strict=False)
    }
    n2 = {
        s: {"rel_l2": v, "max_abs": 0.0}
        for s, v in zip(stages, [0.0, 8e-4, 2e-3], strict=False)
    }
    fe = m.first_excess(t, [n1, n2], stages)
    assert fe is not None and fe["stage"] == "in1" and fe["noise_max"] == 2e-3
    assert m.first_excess(n1, [n2], stages) is None


def test_stage_gaps_skips_missing_and_logprob():
    d = {"in0": np.ones(4), "mid0": np.ones(4)}
    p = {"in0": np.ones(4)}
    assert list(m.stage_gaps(d, p, ["in0", "mid0"])) == ["in0"]
    lp = m.logprob_of([0.0, 0.0, math.log(2.0)], 2)
    assert math.isclose(lp, math.log(0.5))


def test_summarize_calls_reports_what_the_tap_saw():
    assert m.summarize_calls([]) == {"calls": 0}
    got = m.summarize_calls(
        [
            {"n0": 10, "width": 1, "hit": 0},
            {"n0": 11, "width": 4, "hit": 2, "invalid": True},
        ]
    )
    assert got == {
        "calls": 2,
        "widths": [1, 4],
        "n0_min": 10,
        "n0_max": 11,
        "hit": 1,
        "invalid": 1,
    }
