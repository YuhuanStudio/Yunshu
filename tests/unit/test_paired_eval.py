"""Statistics and scorers of the Tier 3 paired evaluation harness."""

import importlib.util
import math
import sys

import pytest

from tests.support.harness_path import harness_path

_p = harness_path("accuracy/paired_eval.py")
_spec = importlib.util.spec_from_file_location("paired_eval", _p)
pe = importlib.util.module_from_spec(_spec)
sys.modules["paired_eval"] = pe
_spec.loader.exec_module(pe)


def test_mcnemar_known_values():
    assert pe.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(pe.mcnemar_exact(5, 5), 1.0)
    assert math.isclose(pe.mcnemar_exact(0, 8), 2 * 0.5**8)
    assert math.isclose(pe.loss_p(8, 0), 0.5**8)
    assert pe.loss_p(0, 8) == 1.0


def test_paired_stats():
    ref = [True] * 90 + [False] * 10
    cand = [True] * 85 + [False] * 15  # 5 lost
    s = pe.paired_stats(ref, cand)
    assert s["b_ref_only"] == 5 and s["c_cand_only"] == 0
    assert math.isclose(s["delta"], -0.05)
    lo, hi = s["ci95"]
    assert lo < -0.05 < hi < 0.0
    assert math.isclose(s["discordant"], 0.05)


def test_gsm8k_score():
    b = pe.BENCHES["gsm8k"]
    item = {"gold": "1234"}
    assert b.score(item, {"content": "<think>x</think>so\nAnswer: 1,234"})["correct"]
    assert b.score(item, {"content": "we get 1234."})["correct"]
    assert not b.score(item, {"content": "Answer: 12"})["correct"]


def _tc(name, args):
    return {"function": {"name": name, "arguments": args}}


def test_bfcl_score():
    b = pe.BENCHES["bfcl"]
    item = {
        "gold": [
            {"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
            {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}},
        ]
    }
    good = [
        _tc("spotify_play", '{"artist": "maroon 5", "duration": 15}'),
        _tc("spotify_play", '{"artist": "Taylor Swift", "duration": 20.0}'),
    ]
    assert b.score(item, {"tool_calls": good})["correct"]
    assert not b.score(item, {"tool_calls": good[:1]})["correct"]
    bad = [_tc("spotify_play", '{"artist": "x", "duration": 15}')] * 2
    assert not b.score(item, {"tool_calls": bad})["correct"]
    assert b.score(item, {"tool_calls": [_tc("spotify_play", "{oops")]})["parse_fail"]
    assert b.score(item, {"content": "text"})["parse_fail"]


def test_bfcl_optional_and_schema():
    gold = {"f": {"x": [1], "y": ["", 2]}}
    assert pe._call_matches(("f", {"x": 1}), gold)  # y optional
    assert not pe._call_matches(("f", {"x": 2}), gold)
    s = pe._schema({"type": "dict", "properties": {"a": {"type": "float"}}})
    assert s["type"] == "object" and s["properties"]["a"]["type"] == "number"


def test_needle_score():
    b = pe.BENCHES["needle"]
    multi = {"kind": "multivalue", "gold": ["1111111", "2222222", "3333333"]}
    assert b.score(multi, {"content": "1111111, 2222222 and 3333333"})["correct"]
    assert not b.score(multi, {"content": "1111111, 2222222"})["correct"]
    single = {"kind": "single", "gold": ["1111111"]}
    assert b.score(single, {"content": "1,111,111"})["correct"]
    assert not b.score(single, {"content": "1111111 or 2222222"})["correct"]


@pytest.mark.parametrize("arm", ["ref", "default"])
def test_busy_port_moves_server_and_requests_together(monkeypatch, tmp_path, arm):
    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def connect_ex(self, address):
            return 0 if address[1] == 18990 else 1

    launches = []
    real_popen = pe.subprocess.Popen

    def launch(command, *args, **kwargs):
        # pe.subprocess is the stdlib module: a process another test (or a leftover thread in this xdist worker) spawns
        # while the patch is active must reach the real Popen and never land in `launches`.
        if "--port" not in command:
            return real_popen(command, *args, **kwargs)
        launches.append(command)
        kwargs["stdout"].close()
        return object()

    monkeypatch.setattr(pe.socket, "socket", lambda: Probe())
    monkeypatch.setattr(pe.subprocess, "Popen", launch)
    server = pe.Server(arm, "/existing/model", 18990, {}, tmp_path / "server.log")
    assert server.port == 18991
    assert server.url == "http://127.0.0.1:18991"
    command = launches[0]
    assert command[command.index("--port") + 1] == "18991"


def test_attempt_counts_keep_timeouts_visible_after_successful_retries(
    monkeypatch, tmp_path
):
    import json

    monkeypatch.setattr(pe, "OUT", tmp_path)
    path = pe.result_path("mmlu_pro", "ref")
    path.parent.mkdir(parents=True)
    rows = [
        {"kind": "meta"},
        {"kind": "q", "id": "a", "error": "timeout"},
        {"kind": "q", "id": "a", "correct": True},
        {"kind": "q", "id": "b", "error": "timeout"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert pe.arm_attempt_counts("mmlu_pro", "ref") == {
        "attempts": 3,
        "error_attempts": 2,
        "attempted_items": 2,
        "unresolved_items": 1,
    }
    assert set(pe.load_arm("mmlu_pro", "ref")) == {"a"}


def test_ifeval_rows_are_scored_before_pairing(tmp_path, monkeypatch):
    """Regression: run stores correct=None; report used to find no paired items."""
    import json

    ds = {"ifeval-1": {"k": 1}, "ifeval-2": {"k": 2}}

    def fake(doc, resps):
        ok = resps[0] == "good"
        return {"prompt_level_strict_acc": ok, "prompt_level_loose_acc": ok}

    def row(i, text, finish="stop"):
        return {
            "kind": "q",
            "id": f"ifeval-{i}",
            "response": text,
            "finish": finish,
            "correct": None,
        }

    rows = [row(1, "<think>x</think>good"), row(2, "good", "length")]
    assert pe.ifeval_score_rows(rows, ds, fake) == 2
    assert rows[0]["correct"] is True
    assert rows[1]["correct"] is False  # truncated counts as failure
    assert pe.ifeval_score_rows(rows, ds, fake) == 0  # idempotent

    monkeypatch.setattr(pe, "OUT", tmp_path)
    d = tmp_path / "ifeval"
    d.mkdir()
    for arm in ("ref", "cand"):
        lines = [json.dumps(r) for r in (row(1, "good"), row(2, "bad"))]
        (d / f"{arm}.jsonl").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(pe, "ifeval_dataset", lambda: ds)
    monkeypatch.setattr(pe, "_ifeval_checker", lambda: fake)
    ref, cand = pe.load_arm("ifeval", "ref"), pe.load_arm("ifeval", "cand")
    assert ref["ifeval-1"]["correct"] is True and cand["ifeval-2"]["correct"] is False
