"""bigmoe_calibrate: plan building (dedupe, decontamination, mixing) and the accumulator, with no model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "bigmoe_calibrate",
    Path(__file__).resolve().parents[2] / "scripts/research/bigmoe_calibrate.py",
)
bc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bc)


class Chars:
    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_clean_text_drops_repeats_and_kld_overlap():
    leak = (
        "kld window text that must never be calibrated on, long enough for a shingle "
        * 2
    )
    banned = {
        bc._h(leak[i : i + bc.SHINGLE]) for i in range(len(leak) - bc.SHINGLE + 1)
    }
    seen: set[bytes] = set()
    para = "a long agent system prompt paragraph " * 5
    assert bc.clean_text(para, seen, banned) == para
    assert bc.clean_text(para, seen, banned) == ""  # the second capture repeats it
    # short lines are never deduplicated
    assert bc.clean_text("short\n\nshort", seen, banned) == "short\n\nshort"
    mixed = bc.clean_text("keep me\n\n" + leak + "\n\ntail", seen, banned)
    assert mixed == "keep me\n\ntail"


def _sources(cat, rng):
    return [
        (f"{cat}{i}", f"{cat}-{i} " * 300 + "\n\n" + f"unique {cat} {i} " * 60)
        for i in range(40)
    ]


def test_plan_is_interleaved_exact_and_fails_closed():
    plan = bc.build_plan(
        Chars(), 20_000, 500, mix={"x": 0.5, "y": 0.5}, sources=_sources, banned=set()
    )
    assert len(plan) == 40 and all(len(w["text"]) == 500 for w in plan)
    assert [w["cat"] for w in plan[:4]] == ["x", "y", "x", "y"]
    assert len({w["id"] for w in plan}) == 40
    with pytest.raises(RuntimeError, match="clean text"):
        bc.build_plan(
            Chars(), 20_000_000, 500, mix={"x": 1.0}, sources=_sources, banned=set()
        )


def test_calib_accumulates_saves_and_resumes(tmp_path):
    cal = bc.Calib({0: 4, 1: 4})
    picks = np.array([[0, 1], [1, 2]])
    sal = np.array([[1.0, 2.0], [3.0, 4.0]])
    cal.add("code", "p", 0, picks, sal)
    cal.add("code", "d", 0, picks[:1], sal[:1])
    cal.done = ["code-0"]
    cal.windows = {"code-0": {"tokens": 2}}
    cal.save(str(tmp_path / "c.npz"), {"model": "m"})
    back = bc.Calib.load(str(tmp_path / "c.npz"))
    assert back.done == ["code-0"] and back.experts == {0: 4, 1: 4}
    assert back.c[("code", "p", 0)].tolist() == [1, 2, 1, 0] and back.s[
        ("code", "p", 0)
    ].tolist() == [1, 5, 4, 0]
    assert back.rows[("code", "p", 0)] == 2 and back.c[("code", "d", 0)].tolist() == [
        1,
        1,
        0,
        0,
    ]


def test_make_profile_from_calibration_weights_prefill_like_decode_and_means_saliency(
    tmp_path,
):
    spec = importlib.util.spec_from_file_location(
        "bigmoe_make_profile",
        Path(__file__).resolve().parents[2] / "scripts/research/bigmoe_make_profile.py",
    )
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    cal = bc.Calib({0: 3})
    # 10 prefill rows: expert 0 mass 2, 1 mass 4
    cal.add("code", "p", 0, np.array([[0, 1]] * 10), np.array([[2.0, 4.0]] * 10))
    cal.add("code", "d", 0, np.array([[1, 2]]), np.array([[6.0, 8.0]]))  # 1 decode row
    cal.add("prose", "p", 0, np.array([[2, 2]]), np.array([[100.0, 100.0]]))
    cal.save(str(tmp_path / "c.npz"), {})
    counts, sal, rows = mp.build_calib(str(tmp_path / "c.npz"), {"code"})
    # prefill total 20 picks scaled to the decode total 2: factor 0.1 -> counts [1, 1+1, 1]
    assert counts[0].tolist() == pytest.approx([1.0, 2.0, 1.0])
    assert sal[0].tolist() == pytest.approx([2.0, (6.0 + 4.0 * 10 * 0.1) / 2.0, 8.0])
    assert rows == 10
    all_counts, _, _ = mp.build_calib(str(tmp_path / "c.npz"))
    assert all_counts[0][2] > counts[0][2]
