"""ttft_prefix: a tail past one 64-token piece costs a second weight pass (+50 ms on 27B at 8k: 137 vs 185-200 ms), so the A/A read it as a per-process state."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402


def sampler(monkeypatch, prompt_tokens: int, cached: int = 8128):
    sent = []

    def fake_ask(client, model, text, max_tokens, timeout=600.0):
        sent.append(text)
        return {
            "ttft_ms": 137.0,
            "decode_tps": 0.0,
            "cached": cached,
            "wall_ms": 138.0,
            "completion_tokens": 1,
            "prompt_tokens": prompt_tokens,
        }

    monkeypatch.setattr(ps, "ask", fake_ask)
    s = ps.Sampler.__new__(ps.Sampler)
    s.client, s.model, s.bodies, s.warm = None, "m", {}, {8192: "warm prompt"}
    return s, sent


def test_prefix_tail_is_the_same_length_for_every_nonce():
    lens = {len(ps.prefix_tail(f"{i:08x}").split()) for i in range(500)}
    assert lens == {len(ps.prefix_tail("0").split())}


def test_prefix_tail_is_short_enough_to_stay_inside_one_piece():
    assert len(ps.prefix_tail("deadbeef").split()) <= 4


def test_a_prefix_sample_with_a_tail_over_one_piece_fails_closed(monkeypatch):
    s, _ = sampler(monkeypatch, prompt_tokens=8128 + 66)
    with pytest.raises(RuntimeError, match="64"):
        s.sample(ps.Workload("ttft_prefix", 8192, 40), "n1")


def test_a_prefix_sample_inside_one_piece_is_kept(monkeypatch):
    s, sent = sampler(monkeypatch, prompt_tokens=8128 + 60)
    s.sample(ps.Workload("ttft_prefix", 8192, 40), "n1")
    assert sent[0].startswith("warm prompt") and sent[0].endswith(ps.prefix_tail("n1"))


def test_fit_targets_leaves_room_for_the_tail_of_a_prefix_cell():
    def count(text):
        return len(text) // 4

    ws = [ps.Workload("ttft_prefix", 8192, 40), ps.Workload("ttft_cold", 1024, 8)]
    fitted = ps.fit_targets(ws, count, tail_margin=32)
    assert fitted[8192][1] <= 8192 - 32 and fitted[1024][1] > 1024 - 32 - 40


def test_a_tail_over_one_piece_is_not_applicable_not_a_failure(monkeypatch):
    """11-24: on families whose prefix cache restores at coarse checkpoints the fresh tail is thousands of tokens; that is a property of the
    model, so the cell is listed as not applicable and no longer makes every speed suite INCONCLUSIVE."""
    s, _ = sampler(monkeypatch, prompt_tokens=8128 + 2017)
    with pytest.raises(ps.NotApplicable, match="not applicable"):
        s.sample(ps.Workload("ttft_prefix", 8192, 40), "n1")

    class Arm:
        def sample(self, w, nonce):
            if w.kind == "ttft_prefix":
                raise ps.NotApplicable("ttft_prefix@8k: the fresh tail was 2017 tokens")
            return {"ttft_ms": 100.0, "decode_tps": 50.0, "cached": 0, "wall_ms": 101.0, "completion_tokens": 1, "prompt_tokens": 100}

        def enter(self):
            pass

    ws = [ps.Workload("ttft_prefix", 8192, 40)]
    run, rows = ps.run_pairs({"base": Arm(), "cand": Arm()}, ws, budget_s=5.0)
    assert rows[0]["verdict"] == "invalid" and rows[0]["na"] is True
    assert ps.overall(rows) == ("PASS", [])
    # a genuine failure of the same cell still makes the run INCONCLUSIVE
    rows[0].pop("na")
    assert ps.overall(rows)[0] == "INCONCLUSIVE"
