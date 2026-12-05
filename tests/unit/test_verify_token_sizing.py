"""Speed prompts are sized by measured tokens (a fake tokenizer at 23 tokens per reference fact), not by fact counts.

The wiring tests run the real code paths (``pairedspeed.worker`` with a fake server, the ``speed`` TTFT executor with a fake client) and
read what the server was sent, so a fact-sized path fails them even when the helpers are right.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun  # noqa: E402
from yunshu_verify import pairedspeed as ps  # noqa: E402
from yunshu_verify import tokensize as ts  # noqa: E402
from yunshu_verify.executors import (
    Ctx,  # noqa: E402
    speed,  # noqa: E402
)
from yunshu_verify.executors import _wire as wire  # noqa: E402
from yunshu_verify.executors.identity import facts  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

TOK_PER_FACT = 23
OVERHEAD = 7
QUESTION = "\nQuestion: which ledger volume is on shelf 12?"


def fake_count(text: str) -> int:
    """The fake served tokenizer: 23 tokens per 'Fact ' in the notes, a fixed overhead."""
    return TOK_PER_FACT * text.count("Fact ") + OVERHEAD


def notes_in(text: str) -> int:
    return text.count("Fact ")


# -- the fit ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("target", [1024, 8192, 32768, 131072])
def test_fit_lands_under_the_target_within_one_fact(target):
    n, text, tokens = ts.fit(target, fake_count, lambda k: facts(k) + QUESTION)
    assert fake_count(text) == tokens
    assert tokens <= target and target - tokens < TOK_PER_FACT
    assert n == (target - OVERHEAD) // TOK_PER_FACT


def test_fit_is_not_facts_times_fourteen():
    # 14.6 tokens per fact (the old estimate) would size 32K to about 2245 facts; the measured count gives 1424
    n, _, _ = ts.fit(32768, fake_count, lambda k: facts(k) + QUESTION)
    assert n == 1424 and n != round(32768 / 14.6)


def test_fit_refuses_a_target_below_one_fact():
    with pytest.raises(ValueError):
        ts.fit(5, fake_count, lambda k: facts(k) + QUESTION)


def test_metric_labels_round_tokens_and_parse_back():
    assert ts.fmt_tokens(32768) == "32k"
    assert ts.fmt_tokens(131072) == "128k"
    assert ts.fmt_tokens(1 << 20) == "1m"
    assert ts.fmt_tokens(70) == "70"
    assert ts.parse_tokens("32k") == 32768
    assert ts.parse_tokens("1m") == 1 << 20
    assert ts.parse_tokens("2300") == 2300
    with pytest.raises(ValueError):
        ts.parse_tokens("c32k")


# -- the paired speed stage ------------------------------------------------------------------------------------------------
def test_workload_names_are_the_token_targets():
    names = sorted(
        w.name for w in ps.default_workloads([32768]) if w.kind.startswith("ttft")
    )
    assert names == ["ttft_cold@32k", "ttft_prefix@32k", "ttft_warm@32k"]


def test_a_fact_sized_legacy_workload_keeps_its_old_name():
    assert ps.Workload("ttft_warm", 70, 60).name == "ttft_warm@70"


def test_ctx_sizes_are_tokens_and_default_to_1k_8k_and_32k():
    assert ps.ctx_sizes("1024,8192") == [1024, 8192]
    # long-requests-first: a default plan carries a long cell
    assert ps.ctx_sizes(None) == [1024, 8192, 32768]
    assert ps.ctx_sizes(None, short=True) == [1024, 8192]


def test_a_default_speed_plan_has_a_32k_ttft_and_decode_cell_and_short_only_is_labelled():
    names = {w.name for w in ps.default_workloads(ps.ctx_sizes(None), bodies=[])}
    assert {"ttft_cold@32k", "ttft_warm@32k", "decode_ctx@32k"} <= names
    # costed: budget, chunk and job timeout come from the long prefill
    assert ps.plan_long(ps.ctx_sizes(None), True)["budget_s"] > 0
    short = ps.ctx_sizes(None, short=True)
    assert ps.short_only(short) and not ps.short_only(ps.ctx_sizes(None))
    # an explicit short --ctx is short-only too
    assert ps.short_only(ps.ctx_sizes("1024,8192"))
    assert not any(
        w.name.endswith("@32k") for w in ps.default_workloads(short, bodies=[])
    )
    w = next(
        w
        for w in ps.default_workloads(ps.ctx_sizes(None), bodies=[])
        if w.kind == ps.DECODE_CTX_KIND
    )
    assert w.metric == "decode_tps" and w.higher_is_better


@pytest.mark.parametrize("bad", ["12,x", "32,8192", "1000,1024"])
def test_ctx_sizes_refuses_tiny_or_colliding_or_malformed_targets(bad):
    with pytest.raises(ValueError):
        ps.ctx_sizes(bad)


def test_fit_targets_fits_each_target_once():
    calls = []

    def count(text):
        calls.append(text)
        return fake_count(text)

    ws = [
        ps.Workload("ttft_cold", 8192, 8),
        ps.Workload("ttft_warm", 8192, 80),
        ps.Workload("ttft_cold", 1024, 8),
    ]
    fitted = ps.fit_targets(ws, count)
    assert set(fitted) == {8192, 1024} and fitted[8192][1] <= 8192
    assert len(calls) < 40


# -- the executor cells ----------------------------------------------------------------------------------------------------
def test_sized_notes_fits_a_token_target_not_a_fact_count():
    ((label, n, text),) = speed.sized_notes(fake_count, {"tokens": [32768]})
    assert (
        label == "32k"
        and fake_count(text) <= 32768
        and n == (32768 - OVERHEAD) // TOK_PER_FACT
    )


def test_sized_notes_keeps_the_facts_form_for_old_cells():
    ((label, n, text),) = speed.sized_notes(fake_count, {"facts": [2300]})
    assert label == "2300" and n == 2300 and text.startswith(facts(2300))


def test_sized_notes_tokens_win_over_facts_after_a_ctx_override():
    ((label, _, _),) = speed.sized_notes(
        fake_count, {"facts": [2300], "tokens": [1024]}
    )
    assert label == "1k"


def test_validate_accepts_tokens_for_ttft_followup_and_decode_prompts():
    base = {
        "covers": ["route:x"],
        "level": "L2",
        "kind": "speed",
        "target": ["server"],
        "est_s": 5,
        "timing": True,
    }
    for extra in (
        {"mode": "ttft", "tokens": [32768]},
        {"mode": "followup", "tokens": [32768]},
        {"mode": "decode", "prompts": [{"name": "c32k", "tokens": 32768, "ask": "go"}]},
    ):
        speed.validate(parse_cell("x", {**base, **extra}, "t.toml"))


# -- --ctx reaches speed_long ----------------------------------------------------------------------------------------------
def test_ctx_becomes_the_round_cell_overrides_of_the_speed_long_cells():
    ov = abrun.round_cell_overrides("1024,8192")
    assert ov == {
        "ab_speed_ttft_long": {"tokens": [1024, 8192]},
        "ab_speed_followup_long": {"tokens": [1024, 8192]},
    }
    assert abrun.round_cell_overrides(None) == {}


def test_the_round_overrides_reach_the_planned_cell_and_the_executor():
    plan = abrun.pick_cells(
        ["ab_speed_ttft_long"], frozenset({"chat"}), abrun.round_cell_overrides("1024")
    )
    (cell,) = plan.run
    assert cell.params["tokens"] == [1024]
    ((label, _, text),) = speed.sized_notes(fake_count, cell.params)
    assert label == "1k" and fake_count(text) <= 1024


def test_the_shipped_speed_long_cells_are_token_sized():
    from yunshu_verify import coverage as cov

    by_id = {c.id: c for c in cov.load_specs()}
    for cid in ("ab_speed_ttft_long", "ab_speed_followup_long"):
        assert "tokens" in by_id[cid].params and "facts" not in by_id[cid].params, cid
    assert all("tokens" in k for k in by_id["ab_speed_decode_long"].params["prompts"])


# -- wiring: the paired speed worker against a fake server ------------------------------------------------------------------
class FakeServer:
    """Answers the paired speed worker's requests: engine-side headers, a cache that hits on any repeated prompt, the count endpoint."""

    def __init__(self, *args, **kwargs):
        self.model_id = "fake"
        self.seen_cold: list[str] = []
        self.seen: set[str] = set()
        self._client = httpx.Client(
            base_url="http://t", transport=httpx.MockTransport(self.handle)
        )

    def wait_ready(self):
        return None

    def client(self):
        return self._client

    def stop(self):
        return None

    def handle(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if req.url.path == "/v1/messages/count_tokens":
            return httpx.Response(
                200, json={"input_tokens": fake_count(body["messages"][0]["content"])}
            )
        text = body["messages"][-1]["content"]
        if text.startswith("[cold "):
            self.seen_cold.append(text)
        cached = (
            64
            if any(
                s == text or (s.startswith("[p ") and text.startswith(s))
                for s in self.seen
            )
            else 0
        )
        self.seen.add(text)
        headers = {
            "x-yunshu-ttft-ms": "10",
            "x-yunshu-decode-tps": "50",
            "x-yunshu-cached-tokens": str(cached),
        }
        usage = {
            "prompt_tokens": fake_count(text),
            "completion_tokens": int(body.get("max_tokens", 1)),
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}}], "usage": usage},
            headers=headers,
        )


def _run_worker(tmp_path, resident: bool, server: list):
    events: list[dict] = []

    def factory(*args, **kwargs):
        s = FakeServer()
        server.append(s)
        return s

    spec = {
        "run_id": "t",
        "model_dir": str(tmp_path),
        "arms": [{"name": "base", "tree": None}, {"name": "cand", "tree": None}],
        "workloads": [{"kind": "ttft_cold", "size": 1024, "max_pairs": 4, "tag": ""}],
        "tol_pct": 2.0,
        "budget_s": 0.5,
        "resident": resident,
        "log_dir": str(tmp_path),
        "chunk": 2,
    }
    ps.worker(spec, events.append, server_factory=factory)
    return events


@pytest.mark.parametrize("resident", [True, False])
def test_the_worker_sends_notes_fitted_to_the_target_and_names_them_in_tokens(
    tmp_path, resident
):
    servers: list = []
    events = _run_worker(tmp_path, resident, servers)
    result = [e for e in events if e["t"] == "result"][-1]
    row = next(r for r in result["rows"] if r["metric"] == "ttft_cold@1k")
    assert row["n_pairs"] >= 1
    cold = [t for s in servers for t in s.seen_cold]
    assert cold, "no cold request reached a server"
    assert {notes_in(t) for t in cold} == {(1024 - OVERHEAD) // TOK_PER_FACT}
    assert all(fake_count(t) <= 1024 for t in cold)
    assert 1024 - TOK_PER_FACT - 16 < row["prompt_tokens"] <= 1024


def test_a_target_that_was_not_fitted_raises_instead_of_falling_back_to_facts():
    sampler = ps.Sampler(FakeServer().client(), "fake", [])
    with pytest.raises(RuntimeError):
        sampler.n_facts(4096)


# -- wiring: the speed TTFT executor against a fake client ------------------------------------------------------------------
def test_the_ttft_executor_sends_fitted_notes_and_labels_the_size_in_tokens(
    monkeypatch,
):
    sent: list[str] = []
    seen: set[str] = set()

    def timed(client, model, prompt, max_tokens=48, messages=None):
        sent.append(prompt)
        cached = 64 if prompt in seen else 0
        seen.add(prompt)
        return {
            "ttft_s": 0.01 if cached else 0.05,
            "decode_tps": 20.0,
            "cached": cached,
            "prompt_tokens": fake_count(prompt),
            "tokens": ["a"],
            "text": "a",
            "spec": {},
        }

    def count_route(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/messages/count_tokens"
        body = json.loads(req.content)
        return httpx.Response(
            200, json={"input_tokens": fake_count(body["messages"][0]["content"])}
        )

    client = httpx.Client(
        base_url="http://t", transport=httpx.MockTransport(count_route)
    )

    monkeypatch.setattr(wire, "timed_stream", timed)
    monkeypatch.setattr(
        wire, "card", lambda ctx: {"yunshu": {"prefix_cache": {"supported": True}}}
    )
    cell = parse_cell(
        "c",
        {"covers": ["route:x"], "level": "L2", "kind": "speed", "target": ["server"], "est_s": 5, "timing": True,
         "mode": "ttft", "tokens": [32768], "reps": 2, "max_reps": 2},
        "t.toml",
    )  # fmt: skip
    out = speed.run(cell, Ctx(client=client, model={}, vars={"model": "fake"}))
    cold = [m for m in out.metrics if m["name"] == "ttft_cold_s"]
    assert cold and cold[0]["size"] == "32k"
    cold_sent = [t for t in sent if t.startswith("[session ")]
    assert cold_sent
    assert max(fake_count(t) for t in cold_sent) <= 32768
    assert {notes_in(t) for t in cold_sent} == {(32768 - OVERHEAD) // TOK_PER_FACT}


def test_the_round_spec_written_for_the_worker_carries_the_ctx_overrides(
    tmp_path, monkeypatch
):
    """``Runner.submit`` writes the job spec before it reaches the queue: the spec's cell overrides are what the worker plans from."""
    from types import SimpleNamespace

    from yunshu_verify import queue as qmod

    monkeypatch.setattr(qmod, "mem_gb", lambda *a, **k: 1.0)

    class SubmitStopError(Exception):
        pass

    class GQ:
        def submit(self, *a, **k):
            raise SubmitStopError()

    d = tmp_path / "round"
    d.mkdir()
    fake = SimpleNamespace(
        dir=d,
        state={"jobs": {}},
        run_id="r",
        entry={"id": "m"},
        model_dir=tmp_path,
        arm_spec=lambda row: {"name": row["name"]},
        cells={},
        a=SimpleNamespace(label="x", priority=1, models_dir=tmp_path, ctx="1024,8192"),
        long_ctx=False,
        gq=GQ(),
        job_timeout_min=lambda arms, timing, fixed, spec_cells=None: (fixed, "fixed"),
        job_mem_gb=lambda arms, timing: (8.0, "test"),
        run_priority=lambda: 1,
        job_shape=lambda: {},
        log=lambda *a: None,
        lane="m5",
    )
    fake.job_spec = lambda key, arms, rnd: abrun.Runner.job_spec(fake, key, arms, rnd)
    with pytest.raises(SubmitStopError):
        abrun.Runner.submit(fake, "k", [{"name": "base", "cells": []}], 1, False)
    spec = json.loads((d / "k.spec.json").read_text())
    assert spec["cells"]["ab_speed_ttft_long"] == {"tokens": [1024, 8192]}
    assert spec["cells"]["ab_speed_followup_long"] == {"tokens": [1024, 8192]}


def test_a_resident_worker_reloads_both_servers_in_reversed_order_and_tags_the_pairs(
    tmp_path,
):
    """The half-way reload: base then cand load first, cand then base after; the pair events carry the residency index."""
    started: list[str] = []
    events: list[dict] = []

    def factory(model_dir, env, log, **kwargs):
        s = FakeServer()
        s.log = log
        started.append(str(log))
        return s

    spec = {
        "run_id": "t",
        "model_dir": str(tmp_path),
        "arms": [{"name": "base", "tree": None}, {"name": "cand", "tree": None}],
        "workloads": [{"kind": "ttft_cold", "size": 1024, "max_pairs": 40, "tag": ""}],
        "tol_pct": 2.0,
        "budget_s": 60,
        "resident": True,
        "log_dir": str(tmp_path),
    }
    ps.worker(spec, events.append, server_factory=factory)
    reloads = [e for e in events if e["t"] == "reload"]
    assert [e["order"] for e in reloads] == [
        ["cand", "base"],
        ["base", "cand"],
        ["cand", "base"],
    ]
    assert len(started) == 8 and len(set(started)) == 8, "every start has its own log"
    assert [e["arm"] for e in events if e["t"] == "arm"] == [
        "base",
        "cand",
        "cand",
        "base",
        "base",
        "cand",
        "cand",
        "base",
    ]
    res = [e["residency"] for e in events if e["t"] == "pair"]
    assert res and res[0] == 0 and res[-1] == 3


def test_the_worker_restarts_both_servers_as_many_times_as_the_spec_asks_for_residencies(
    tmp_path,
):
    """The many-residencies profile: ``spec["residencies"]`` (not the default four) sets how often both arms restart."""
    started: list[str] = []
    events: list[dict] = []

    def factory(model_dir, env, log, **kwargs):
        s = FakeServer()
        s.log = log
        started.append(str(log))
        return s

    spec = {
        "run_id": "t",
        "model_dir": str(tmp_path),
        "arms": [{"name": "base", "tree": None}, {"name": "cand", "tree": None}],
        "workloads": [{"kind": "ttft_cold", "size": 1024, "max_pairs": 96, "tag": ""}],
        "tol_pct": 2.0,
        "budget_s": 60,
        "resident": True,
        "residencies": 8,
        "log_dir": str(tmp_path),
    }
    ps.worker(spec, events.append, server_factory=factory)
    assert len([e for e in events if e["t"] == "reload"]) == 7 and len(started) == 16
