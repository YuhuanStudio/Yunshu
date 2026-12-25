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
    with pytest.raises(ps.NotApplicableError, match="not applicable"):
        s.sample(ps.Workload("ttft_prefix", 8192, 40), "n1")

    class Arm:
        def sample(self, w, nonce):
            if w.kind == "ttft_prefix":
                raise ps.NotApplicableError(
                    "ttft_prefix@8k: the fresh tail was 2017 tokens"
                )
            return {
                "ttft_ms": 100.0,
                "decode_tps": 50.0,
                "cached": 0,
                "wall_ms": 101.0,
                "completion_tokens": 1,
                "prompt_tokens": 100,
            }

        def enter(self):
            pass

    ws = [ps.Workload("ttft_prefix", 8192, 40)]
    run, rows = ps.run_pairs({"base": Arm(), "cand": Arm()}, ws, budget_s=5.0)
    assert rows[0]["verdict"] == "invalid" and rows[0]["na"] is True
    # nothing applies: the stage is N/A, neither a pass nor a failed measurement (B-589)
    verdict, why = ps.overall(rows)
    assert verdict == "N/A" and "ttft_prefix" in why[0]
    # a genuine failure of the same cell still makes the run INCONCLUSIVE
    rows[0].pop("na")
    assert ps.overall(rows)[0] == "INCONCLUSIVE"


def test_no_server_is_sent_the_same_tail_twice_and_both_arms_step_alike():
    """fv2-aa-27b-1205: 241 ttft_prefix@8k pairs over 256 possible tails repeated some, and a repeated tail is an exact cache hit (20-34 ms against 116 ms): the cell was bimodal and could not decide
    at its cap. 500 samples now get 500 distinct tails of one length, and two servers fed the same nonces get the same tails."""
    nonces = [f"{(i * 2654435761) % 2**32:08x}" for i in range(500)]
    a, b = set(), set()
    tails_a = [ps.prefix_tail(n, a) for n in nonces]
    tails_b = [ps.prefix_tail(n, b) for n in nonces]
    assert len(set(tails_a)) == 500 and tails_a == tails_b
    assert len({len(t.split()) for t in tails_a}) == 1
    old = {
        " ".join(
            ps.TAIL_WORDS[
                (int.from_bytes(n.encode()[-8:].ljust(8, b"0"), "big") >> (4 * i)) % 16
            ]
            for i in range(2)
        )
        for n in nonces
    }
    # the 2-word tail had 256 variants: 500 samples had to repeat
    assert len(old) <= 256
