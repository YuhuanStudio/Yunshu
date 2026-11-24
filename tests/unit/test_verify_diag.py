"""P2: the engine's own numbers of correctness runs are recorded as diagnostic rows with the environment, in their own protocol (T0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import diag, runner, trend  # noqa: E402


def server(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(
            200,
            json={"usage": {"prompt_tokens": 1500, "completion_tokens": 64}},
            headers={
                "x-yunshu-decode-tps": "61.5",
                "x-yunshu-ttft-ms": "812",
                "x-yunshu-cached-tokens": "0",
            },
        )

    return handler


def client(calls):
    return httpx.Client(
        transport=httpx.MockTransport(server(calls)), base_url="http://t"
    )


def test_recorder_keeps_engine_numbers_prompt_output_cell_and_concurrency():
    rec = diag.Recorder({"current_cell": "smoke.chat"})
    c = rec.attach(client([]))
    c.post("/v1/chat/completions", json={})
    c.get("/health")  # no engine numbers: not a row
    (row,) = rec.rows
    assert row["decode_tps"] == 61.5 and row["ttft_ms"] == 812.0
    assert row["prompt_tokens"] == 1500 and row["completion_tokens"] == 64
    assert (
        row["cell"] == "smoke.chat"
        and row["concurrency"] == 1
        and row["path"] == "/v1/chat/completions"
    )


def test_run_cell_names_the_cell_for_the_recorder(monkeypatch):
    from yunshu_verify import executors
    from yunshu_verify.executors import Ctx, Outcome

    seen = {}
    monkeypatch.setattr(
        executors,
        "executor",
        lambda kind: (
            lambda cell, ctx: (
                seen.update(cell=ctx.notes.get("current_cell")) or Outcome()
            )
        ),
    )

    class Cell:
        est_s, id, kind, params, env, known_gaps = 1.0, "x.cell", "k", {}, (), {}

    runner.run_cell(Cell(), Ctx(client=None))
    assert seen["cell"] == "x.cell"


def test_flush_writes_session_record_with_environment_and_dirty_flag(
    tmp_path, monkeypatch
):
    rec = diag.Recorder()
    rec.attach(client([])).post("/v1/chat/completions", json={})
    monkeypatch.setattr(diag, "tree_state", lambda tree: ("c" * 40, 0))
    assert (
        diag.flush(
            rec,
            tmp_path,
            run_id="r1",
            source="ab",
            model="m",
            tree=tmp_path,
            arm="cand",
        )
        == 1
    )
    lines = [
        json.loads(x) for x in (tmp_path / "diag" / "r1.jsonl").read_text().splitlines()
    ]
    head = lines[0]
    assert (
        head["kind"] == "session"
        and head["label"] == "diagnostic"
        and head["public"] is False
    )
    assert head["commit"] == "c" * 40 and head["dirty"] == 0
    assert {"power", "thermal", "load1", "chip"} <= set(head["env"])
    assert lines[1]["kind"] == "req" and lines[1]["source"] == "ab"


def test_diag_is_its_own_protocol_in_the_trend_and_never_public(tmp_path, monkeypatch):
    monkeypatch.setattr(diag, "tree_state", lambda tree: ("d" * 40, 0))
    for i in range(3):
        rec = diag.Recorder({"current_cell": "smoke.chat"})
        rec.attach(client([])).post("/v1/chat/completions", json={})
        diag.flush(rec, tmp_path, run_id=f"r{i}", source="ab", model="m", tree=tmp_path)
    rows = trend.collect_diag(tmp_path)
    assert {r["protocol"] for r in rows} == {"diag"}
    assert all(
        r["metric"].startswith("diag:ab:smoke.chat:") and "@p2048c1" in r["metric"]
        for r in rows
    )
    assert len(rows) == 6  # decode_tps and ttft_ms of three runs
    assert trend.collect(tmp_path) == []  # the paired collector does not see them
    monkeypatch.setattr(diag, "tree_state", lambda tree: ("e" * 40, 1))
    rec = diag.Recorder()
    rec.attach(client([])).post("/v1/chat/completions", json={})
    diag.flush(rec, tmp_path, run_id="dirty", source="ab", model="m", tree=tmp_path)
    assert all(r["run"] != "dirty" for r in trend.collect_diag(tmp_path))


def test_a_diag_regression_never_wakes_the_lead(tmp_path):
    key = ("m", "diag:ab:c:decode_tps@p64c1", "{}", "pre-pin")
    flagged = {
        "k": {
            "status": "REGRESSION",
            "last_commit": "x",
            "key": list(key),
            "last": 1,
            "median": 2,
            "limit": 0.1,
        }
    }
    assert trend.events({}, {key: []}, flagged, seed=False) == []
