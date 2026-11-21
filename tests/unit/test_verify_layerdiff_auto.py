"""M33: the layer diff runs by itself after an identity failure between different arms (T0, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import layerdiff as ld  # noqa: E402

FAIL = [{"name": "identity", "status": "FAIL"}, {"name": "apc", "status": "PASS"}]


def test_trigger_only_on_an_identity_fail_between_different_arms():
    assert ld.wants_layerdiff(FAIL, "a", "b", {}, {})
    assert ld.wants_layerdiff(
        FAIL, "a", "a", {}, {"K": "1"}
    )  # same commit, another environment
    assert (
        ld.wants_layerdiff(FAIL, "a", "a", {}, {}) is None
    )  # A/A: nondeterminism, nothing to localize
    assert (
        ld.wants_layerdiff([{"name": "identity", "status": "PASS"}], "a", "b", {}, {})
        is None
    )
    assert (
        ld.wants_layerdiff([{"name": "speed", "status": "FAIL"}], "a", "b", {}, {})
        is None
    )


def rows(*shas):
    return [
        {"cls": "Qwen3_5DecoderLayer", "sha": s, "mean_abs": 1.0, "max_abs": 2.0}
        for s in shas
    ]


def test_pair_names_the_first_diverging_layer(tmp_path):
    tables = {"B": rows("a", "b", "c"), "C": rows("a", "x", "y")}
    res = ld.pair(
        "B",
        "C",
        "m",
        {},
        {"K": "1"},
        tmp_path,
        cap=lambda tree, model, env, out: tables[tree],
    )
    assert res["ok"] is False and res["first"] == 1


def test_capture_fails_closed_on_a_worker_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "yunshu_verify.refequiv.runner._library_root", lambda m: tmp_path
    )

    class R:
        returncode, stderr = 3, "boom"

    with pytest.raises(RuntimeError, match="rc=3"):
        ld.capture(
            str(tmp_path), "m", {}, tmp_path / "o.json", spawn=lambda *a, **k: R()
        )
