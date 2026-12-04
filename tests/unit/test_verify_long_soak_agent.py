"""long_ladder, soak and agent_session against fake servers: each seeded defect is caught, and the wiring runs end to end.

The soak's verdict is a pure function (``soak.judge``), so its rules are tested on synthetic records with no clock.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import agent_session as ag  # noqa: E402
from yunshu_verify.executors import long_ladder as ll  # noqa: E402
from yunshu_verify.executors import soak as sk  # noqa: E402
from yunshu_verify.spec import load_cells, parse_cell  # noqa: E402

GIB = 1 << 30
WINDOW = 8192


def card(window=WINDOW, claims=True, tools=True):
    return {
        "yunshu": {
            "context": {"length": window, "effective": window},
            "prefix_cache": {"supported": claims},
            "tools": {"supported": tools},
            "reasoning": {"supported": False},
        }
    }


class Ledger:
    """A memory ledger whose defects are switchable: unowned memory, growth that idle never returns."""

    def __init__(self, bugs):
        self.bugs = bugs
        self.served = 0
        self.active = 20 * GIB

    def body(self):
        # as the real ledger: "other" is Metal active no owner claims, so a leak shows up there
        other = (3 * GIB if self.bugs.get("unowned") else 0) + (
            3 * GIB * self.served if self.bugs.get("leak") else 0
        )
        active = self.active + other
        return {
            "total_gb": 128,
            "mlx": {"active_bytes": active, "peak_bytes": active, "cache_bytes": 0},
            "process": {"footprint_bytes": active},
            "owners": [
                {"kind": "apc_ram", "bytes": 0},
                {"kind": "other", "bytes": other},
            ],
        }

    def census(self):
        h = [
            {
                "holder": "(no python holder)"
                if self.bugs.get("unowned")
                else "Engine.weights",
                "mib": 3072.0,
            }
        ]
        return {"holders": h}


def sse(events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class LadderServer:
    """Answers the ladder: the shelf's volume, a decode of 80 lines, usage, a cache on repeats, and the memory routes."""

    def __init__(self, bugs=None, window=WINDOW):
        self.bugs = bugs or {}
        self.window = window
        self.ledger = Ledger(self.bugs)
        self.seen: set[str] = set()
        self.served = 0

    def handle(self, req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.startswith("/v1/models/"):
            return httpx.Response(200, json=card(self.window))
        if p == "/v1/yunshu/memory":
            return httpx.Response(200, json=self.ledger.body())
        if p == "/debug/memory-census":
            return httpx.Response(200, json=self.ledger.census())
        body = json.loads(req.content)
        text = "".join(m["content"] for m in body["messages"])
        n = len(text) // 4
        if p == "/v1/messages/count_tokens":
            return httpx.Response(200, json={"input_tokens": n})
        if self.bugs.get("crash") and n > 4096:
            raise httpx.ConnectError("dropped")
        if self.bugs.get("timeout") and n > 4096:
            raise httpx.ReadTimeout("slow", request=req)
        if self.bugs.get("http500") and n > 4096:
            return httpx.Response(500, json={"error": {"message": "Out of GPU memory"}})
        if self.bugs.get("refuse") and n > 4096:
            return httpx.Response(
                400,
                json={
                    "error": {"message": "cannot fit in memory", "code": "memory_limit"}
                },
            )
        if n + int(body.get("max_tokens", 0)) > self.window:
            return httpx.Response(
                400, json={"error": {"message": "context length exceeded"}}
            )
        self.served += 1
        self.ledger.served += 1
        import re

        m = re.findall(r"shelf (\d+)\?", text)
        shelf = int(m[-1]) if m else 1
        volume = shelf * 7 + 3 + (1 if self.bugs.get("wrong") else 0)
        reply = (
            ""
            if self.bugs.get("empty")
            else f"{volume}\n" + "\n".join(str(i) for i in range(1, 81))
        )
        repeat = text in self.seen
        self.seen.add(text)
        cached = 0 if (self.bugs.get("nocache") or not repeat) else n
        if self.bugs.get("cold_cached"):
            cached = n
        if self.bugs.get("cold_cached") is None and not repeat:
            cached = 0
        pieces = reply.split("\n")
        events = [
            {
                "choices": [
                    {
                        "delta": {
                            "content": (piece + "\n") if i < len(pieces) - 1 else piece
                        },
                        "finish_reason": None,
                    }
                ]
            }
            for i, piece in enumerate(pieces)
            if piece or i == 0
        ]
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": n,
                    "completion_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )
        if body.get("stream"):
            return httpx.Response(200, text=sse(events))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": n,
                    "completion_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            },
        )


def ladder_cell(**kw):
    params = {
        "covers": ["x"],
        "level": "L2",
        "kind": "long_ladder",
        "target": ["server"],
        "est_s": 1,
        "idle_s": 0,
        "rungs": [1024, 4096, 8192],
        "decode_tokens": 16,
        **kw,
    }
    return parse_cell("ll", params, "t.toml")


def ladder(tmp_path, bugs=None, window=WINDOW, served_name="m", **kw):
    srv = LadderServer(bugs, window)
    client = httpx.Client(
        transport=httpx.MockTransport(srv.handle), base_url="http://t"
    )
    ctx = Ctx(
        client=client, model={"id": "m"}, vars={"model": served_name, "nonce": "n"}
    )
    return executors.executor("long_ladder")(ladder_cell(**kw), ctx)


def expect_fail(out, text):
    assert out.status == "FAIL", out.reasons
    assert any(text in r for r in out.reasons), out.reasons


# ── long_ladder ─────────────────────────────────────────────────────────────────


def test_clean_ladder_passes(tmp_path):
    out = ladder(tmp_path, {})
    assert out.status == "PASS", out.reasons
    rows = out.evidence["rungs"]
    assert set(rows) == {1024, 4096, 8192}
    assert all(
        r["outcome"] == "ok" and r["recall_got"] == r["recall_expected"]
        for r in rows.values()
    )
    assert {
        "ttft_cold_s",
        "ttft_warm_s",
        "decode_tps_cold",
        "decode_noise_pct",
        "peak_gib",
    } <= set(rows[4096])


def test_rungs_above_the_card_window_are_na_and_say_why(tmp_path):
    out = ladder(tmp_path, {}, rungs=[1024, 16384, 524288])
    assert out.status == "PASS"
    assert out.evidence["window"] == WINDOW and set(out.evidence["rungs"]) == {1024}
    assert [s.split(":")[0] for s in out.evidence["skipped"]] == ["16384", "524288"]


def test_zero_runnable_rungs_is_na_never_pass(tmp_path):
    out = ladder(tmp_path, {}, rungs=[524288])
    assert out.status == "N/A"


def test_a_refusal_is_a_valid_rung(tmp_path):
    out = ladder(tmp_path, {"refuse": 1})
    assert out.status == "PASS"
    assert out.evidence["rungs"][8192]["outcome"] == "refusal"


def test_500_at_a_rung_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"http500": 1}), "HTTP 500")


def test_dropped_connection_is_a_crash_and_stops_the_ladder(tmp_path):
    out = ladder(tmp_path, {"crash": 1})
    expect_fail(out, "crash")
    assert out.evidence.get("stopped") is True


def test_a_client_timeout_is_its_own_reason_not_a_crash(tmp_path):
    out = ladder(tmp_path, {"timeout": 1})
    expect_fail(out, "client timeout")
    assert not any("crash" in r for r in out.reasons)


def test_wrong_recall_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"wrong": 1}), "recall wrong")


def test_wrong_recall_beyond_the_models_measured_ceiling_is_noted_not_failed(tmp_path):
    out = ladder(tmp_path, {"wrong": 1}, recall_ceiling={"m": 0})
    assert out.status == "PASS", out.reasons
    assert out.evidence["recall_notes"] and any(
        r.get("recall_beyond_ceiling") for r in out.evidence["rungs"].values()
    )
    # a ceiling of another model, or a rung at or below the ceiling, still judges recall
    expect_fail(
        ladder(tmp_path, {"wrong": 1}, recall_ceiling={"other": 0}), "recall wrong"
    )
    expect_fail(
        ladder(tmp_path, {"wrong": 1}, recall_ceiling={"m": 99999}), "recall wrong"
    )


def test_the_ceiling_is_keyed_on_the_catalog_id_not_the_served_name(tmp_path):
    # the session serves "Qwen3.8-27B-oQ4e-mtp" for the catalog id "qwen3.8-27b-oq4e-mtp" (release run 20261122-202406)
    out = ladder(
        tmp_path, {"wrong": 1}, recall_ceiling={"m": 0}, served_name="Served-M"
    )
    assert out.status == "PASS", out.reasons


def test_empty_reply_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"empty": 1}), "empty reply")


def test_a_cold_request_that_reports_cache_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"cold_cached": 1}), "not cold")


def test_a_repeat_that_never_hits_the_claimed_cache_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"nocache": 1}), "claims a prefix cache")


def test_unowned_memory_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"unowned": 1}), "no Python owner")


def test_memory_that_idle_never_returns_fails(tmp_path):
    expect_fail(ladder(tmp_path, {"leak": 1}), "above the post-load baseline")


def test_a_sized_prompt_that_counts_far_short_of_its_budget_fails_before_the_call(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        ll, "size_prompt", lambda ctx, nonce, budget: ("x", budget // 2, 3)
    )
    expect_fail(ladder(tmp_path, {}), "under 90%")


def test_plan_and_budget_fit_the_window_exactly():
    assert ll.plan([65536, 262144, 524288, 1048576], 262144, 128) == (
        [65536, 262144],
        [
            (524288, "above the declared window of 262144 tokens"),
            (1048576, "above the declared window of 262144 tokens"),
        ],
    )
    assert ll.plan([16384, 65536], None, 32)[0] == [
        16384
    ]  # under 48 GiB: 32K and below only, with no window
    assert (
        ll.prompt_budget(262144, 160) + 160 + 64 == 262144
    )  # the 256K rung holds its prompt and reply


def test_noise_and_verdict_classes():
    assert ll.noise_pct(10.0, 10.0) == 0.0
    assert ll.noise_pct(9.0, 11.0) == 10.0
    assert ll.noise_pct(None, 1.0) is None
    assert ll.verdict(
        {"timeout": True, "status": None, "err": None, "text": "", "ttft": None}
    ).startswith("client timeout")
    assert ll.verdict(
        {"timeout": False, "status": None, "err": None, "text": "", "ttft": None}
    ).startswith("no answer")
    assert (
        ll.verdict(
            {"timeout": False, "status": 200, "err": None, "text": "ok", "ttft": 1.0}
        )
        == "ok"
    )
    assert (
        ll.verdict(
            {
                "timeout": False,
                "status": 400,
                "err": {"error": {"message": "cannot fit in memory"}},
                "text": "",
                "ttft": None,
            }
        )
        == "refusal"
    )


# ── soak: the pure judge ────────────────────────────────────────────────────────

P = {
    **sk.KNOBS,
    "first_s": 60.0,
    "min_class": 3,
    "min_first_class": 3,
    "min_first": 5,
    "ttft_factor": 3.0,
    "idle_slack_gib": 1.5,
    "footprint_slack_gib": 2.0,
    "cache_slack_gib": 4.0,
    "unowned_gib": 1.0,
}


def rec(t, size, outcome="complete", ttft=0.1, kind="fresh"):
    return {
        "t": t,
        "size": size,
        "kind": kind,
        "ttft": ttft,
        "outcome": outcome,
        "cached": 0,
        "wall": 1.0,
    }


def mixed(first=12, later=12, ttft_late=0.1, cancels=2, follows=2):
    recs = []
    sizes = list(sk.SIZES)
    for i in range(first):
        recs.append(rec(1.0 + i, sizes[i % 4], ttft=0.1))
    for i in range(later):
        recs.append(rec(70.0 + i, sizes[i % 4], ttft=ttft_late))
    for i in range(cancels):
        recs.append(rec(80.0 + i, "1k", outcome="cancelled", ttft=None, kind="cancel"))
    for i in range(follows):
        recs.append(rec(81.0 + i, "2k", kind="followup"))
    return recs


def mem(**kw):
    start = {
        "active": 20 * GIB,
        "footprint": 22 * GIB,
        "retained": 0,
        "cache": 0,
        "other": 0,
    }
    idle = {**start, **kw}
    return {"start": start, "idle": idle, "census_unowned_gib": 0.0}


def judge(recs=None, memory=None, final_ok=True, elapsed=600.0, requested=600.0, **kw):
    return sk.judge(
        recs if recs is not None else mixed(),
        memory or mem(),
        {**P, **kw},
        elapsed,
        requested,
        final_ok,
    )


def test_judge_passes_a_clean_mixed_run():
    status, reasons, ev = judge()
    assert status == "PASS", reasons
    assert ev["kinds"]["cancel"] == 2 and ev["kinds"]["followup"] == 2


def test_a_5xx_during_the_soak_fails():
    status, reasons, _ = judge(mixed() + [rec(90.0, "1k", outcome="5xx", ttft=None)])
    assert status == "FAIL" and any("5xx" in r for r in reasons)


def test_an_incomplete_stream_fails_and_a_clean_refusal_does_not():
    assert judge(mixed() + [rec(90.0, "1k", outcome="incomplete")])[0] == "FAIL"
    assert judge(mixed() + [rec(90.0, "1k", outcome="refusal", ttft=None)])[0] == "PASS"


def test_a_dropped_connection_fails():
    assert (
        judge(mixed() + [rec(90.0, "1k", outcome="transport", ttft=None)])[0] == "FAIL"
    )


def test_memory_after_idle_outside_slack_fails():
    status, reasons, _ = judge(memory=mem(active=22 * GIB))
    assert status == "FAIL" and any("Metal active" in r for r in reasons)
    status, reasons, _ = judge(memory=mem(footprint=26 * GIB))
    assert status == "FAIL" and any("footprint" in r for r in reasons)


def test_owned_cache_growth_is_not_a_leak():
    assert judge(memory=mem(active=22 * GIB, retained=2 * GIB))[0] == "PASS"


def test_unowned_growth_over_the_soak_fails():
    m = mem(other=3 * GIB)
    status, reasons, _ = judge(memory=m)
    assert status == "FAIL" and any(
        "no Python owner" in r or "unowned" in r for r in reasons
    )
    m2 = mem()
    m2["census_unowned_gib"] = 2.5  # growth over the start census (0 here)
    assert judge(memory=m2)[0] == "FAIL"
    m3 = mem()
    m3["census_unowned_gib"] = 2.5
    m3["start_census_gib"] = 2.4  # the same holders as at the start: no growth
    assert judge(memory=m3)[0] == "PASS"


def test_a_p99_ttft_blowup_after_the_first_minute_fails():
    status, reasons, ev = judge(mixed(ttft_late=5.0))
    assert status == "FAIL" and any("p99 TTFT" in r for r in reasons)
    assert ev["ttft_p99"]["1k"]["later_n"] >= 3


def test_a_class_with_a_thin_first_minute_is_insufficient_baseline_not_fail():
    assert sk.KNOBS["min_first_class"] == 30
    status, reasons, ev = judge(
        mixed(first=40, ttft_late=5.0), min_first_class=sk.KNOBS["min_first_class"]
    )
    assert not any("p99 TTFT" in r for r in reasons)
    assert ev["ttft_p99"]["1k"]["verdict"] == "insufficient baseline"


def test_the_server_must_answer_after_the_soak():
    status, reasons, _ = judge(final_ok=False)
    assert status == "FAIL" and any("after the soak" in r for r in reasons)


def test_no_completes_fails():
    assert judge([rec(1.0, "1k", outcome="5xx", ttft=None)])[0] == "FAIL"


def test_a_short_run_fails():
    status, reasons, _ = judge(elapsed=100.0, requested=600.0)
    assert status == "FAIL" and any("ended after" in r for r in reasons)


def test_zero_cancels_or_follow_ups_is_inconclusive_never_pass():
    assert judge(mixed(cancels=0))[0] == "INCONCLUSIVE"
    assert judge(mixed(follows=0))[0] == "INCONCLUSIVE"


def test_thin_first_minute_is_inconclusive():
    status, reasons, _ = judge(mixed(first=2, later=6))
    assert status == "INCONCLUSIVE" and any(
        "first-minute" in r or "enough samples" in r for r in reasons
    )


def test_schedule_is_seeded_and_covers_every_size_in_the_first_jobs():
    import itertools

    a = list(itertools.islice(sk.schedule(7), 20))
    b = list(itertools.islice(sk.schedule(7), 20))
    assert a == b
    assert [j["size"] for j in a[:4]] == ["1k", "2k", "8k", "32k"]


def test_classify_reply_mapping():
    assert sk.classify_reply(200, "x", None, True) == "complete"
    assert sk.classify_reply(200, "x", None, False) == "incomplete"
    assert sk.classify_reply(500, "boom", None, False) == "5xx"
    assert sk.classify_reply(None, "", None, False) == "transport"
    assert sk.classify_reply(None, "", None, False, timeout=True) == "timeout"
    assert (
        sk.classify_reply(
            400, "", {"error": {"message": "cannot fit in memory"}}, False
        )
        == "refusal"
    )
    assert (
        sk.classify_reply(400, "", {"error": {"message": "bad"}}, False) == "http_400"
    )


# ── soak: wiring against a fake server ──────────────────────────────────────────


class SoakServer:
    """Answers chat instantly (a short SSE reply), and can 5xx a share or grow the active memory with each served request."""

    def __init__(self, bugs=None):
        self.bugs = bugs or {}
        self.ledger = Ledger(self.bugs)
        self.n = 0
        import threading

        self.lock = threading.Lock()

    def handle(self, req):
        p = req.url.path
        if p.startswith("/v1/models/"):
            return httpx.Response(200, json=card())
        if p == "/v1/yunshu/memory":
            return httpx.Response(200, json=self.ledger.body())
        if p == "/debug/memory-census":
            return httpx.Response(200, json=self.ledger.census())
        with self.lock:
            self.n += 1
            k = self.n
            if self.bugs.get("leak"):
                self.ledger.served += 1
        if self.bugs.get("five") and k % 4 == 0:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        if self.bugs.get("incomplete") and k % 5 == 0:
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}\n\n',
            )
        events = [
            {"choices": [{"delta": {"content": "7"}, "finish_reason": None}]}
        ] * 4 + [
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ]
        return httpx.Response(200, text=sse(events))


def soak_cell(**kw):
    return parse_cell(
        "soak",
        {
            "covers": ["x"],
            "level": "L2",
            "kind": "soak",
            "target": ["server"],
            "est_s": 1,
            "minutes": 0.05,
            "concurrency": 2,
            "first_s": 0.3,
            "min_class": 1,
            "min_first_class": 1,
            "min_first": 1,
            "ttft_factor": 1000.0,
            "cancel_p": 0.5,
            "followup_p": 0.9,
            "idle_s": 0,
            **kw,
        },
        "t.toml",
    )


def soak_run(bugs=None, **kw):
    srv = SoakServer(bugs)
    client = httpx.Client(
        transport=httpx.MockTransport(srv.handle), base_url="http://t"
    )
    ctx = Ctx(client=client, model={"id": "m"}, vars={"model": "m"})
    return executors.executor("soak")(soak_cell(**kw), ctx)


def test_soak_wiring_passes_on_a_clean_fake(tmp_path):
    out = soak_run()
    assert out.status == "PASS", out.reasons
    assert out.evidence["outcomes"].get("complete", 0) > 0
    assert out.evidence["kinds"]["cancel"] > 0 and out.evidence["kinds"]["followup"] > 0


def test_soak_5xx_fails(tmp_path):
    out = soak_run({"five": 1})
    assert out.status == "FAIL" and any("5xx" in r for r in out.reasons)


def test_soak_incomplete_stream_fails(tmp_path):
    out = soak_run({"incomplete": 1})
    assert out.status == "FAIL" and any("neither complete" in r for r in out.reasons)


def test_soak_memory_growth_fails(tmp_path):
    out = soak_run({"leak": 1})
    assert out.status == "FAIL" and any("Metal active" in r for r in out.reasons)


def test_soak_cell_lints_clean():
    assert executors.lint(soak_cell()) == []


def test_a_bad_soak_parameter_is_refused_on_cpu():
    assert executors.lint(soak_cell(minutes=0)) != []


# ── agent_session ───────────────────────────────────────────────────────────────


class AgentServer:
    def __init__(self, bugs=None, files=3):
        self.bugs, self.files = bugs or {}, files
        self.prev = 0

    def handle(self, req):
        p = req.url.path
        if p.startswith("/v1/models/"):
            return httpx.Response(200, json=card())
        body = json.loads(req.content)
        msgs = body["messages"]
        n = len(json.dumps(msgs)) // 4
        k = sum(1 for m in msgs if m["role"] == "tool") + 1
        cached = 0 if (self.bugs.get("nocache") or k == 1) else self.prev
        self.prev = n
        usage = {
            "prompt_tokens": n,
            "completion_tokens": 9,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        if k <= self.files:
            arg = (
                "{not json"
                if self.bugs.get("badjson")
                else json.dumps({"file_path": ag.path_of(k)})
            )
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{k}",
                        "type": "function",
                        "function": {"name": "Read", "arguments": arg},
                    }
                ],
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                    "usage": usage,
                },
            )
        codes = " ".join(ag.needle(i) for i in range(1, self.files + 1))
        text = "CODES: " + (codes if not self.bugs.get("nocodes") else "NONE")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
        )


def agent_cell(**kw):
    return parse_cell(
        "agent",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "agent_session",
            "target": ["server"],
            "est_s": 1,
            "gap_s": 0,
            "file_tokens": 50,
            **kw,
        },
        "t.toml",
    )


def agent(bugs=None, **kw):
    srv = AgentServer(bugs, files=kw.get("files", 3))
    client = httpx.Client(
        transport=httpx.MockTransport(srv.handle), base_url="http://t"
    )
    ctx = Ctx(client=client, model={"id": "m"}, vars={"model": "m"})
    return executors.executor("agent_session")(agent_cell(**kw), ctx)


def test_agent_session_passes_with_cache_hits_from_turn_two():
    out = agent()
    assert out.status == "PASS", out.reasons
    assert out.evidence["prompt_tokens"][0] >= ag.GRID
    assert all(c > 0 for c in out.evidence["cached"][1:])


def test_a_missing_cache_hit_fails():
    expect_fail_agent(agent({"nocache": 1}), "cached")


def test_unparseable_tool_arguments_fail():
    expect_fail_agent(agent({"badjson": 1}), "no valid Read call")


def test_a_final_answer_without_the_facts_fails():
    expect_fail_agent(agent({"nocodes": 1}), "lacks the needles")


def expect_fail_agent(out, text):
    assert out.status == "FAIL", out.reasons
    assert any(text in r for r in out.reasons), out.reasons


def test_no_tool_support_is_na():
    class NoTools(AgentServer):
        def handle(self, req):
            if req.url.path.startswith("/v1/models/"):
                return httpx.Response(200, json=card(tools=False))
            return super().handle(req)

    client = httpx.Client(
        transport=httpx.MockTransport(NoTools().handle), base_url="http://t"
    )
    out = executors.executor("agent_session")(
        agent_cell(), Ctx(client=client, model={"id": "m"}, vars={"model": "m"})
    )
    assert out.status == "N/A"


def test_a_short_first_prompt_is_inconclusive_not_a_pass():
    out = agent(rules=10)
    assert out.status == "INCONCLUSIVE", out.reasons


def test_the_judge_needs_no_cache_when_the_card_claims_none():
    turns = [
        {
            "k": 1,
            "tool_ok": True,
            "tool_markup": False,
            "text": "",
            "prompt_tokens": 3000,
            "cached": 0,
        },
        {
            "k": 2,
            "tool_ok": True,
            "tool_markup": False,
            "text": "",
            "prompt_tokens": 3100,
            "cached": 0,
        },
        {
            "k": 3,
            "tool_ok": True,
            "tool_markup": False,
            "text": "",
            "prompt_tokens": 3200,
            "cached": 0,
        },
        {
            "k": 4,
            "tool_ok": None,
            "tool_markup": False,
            "text": ag.needle(1) + " " + ag.needle(2) + " " + ag.needle(3),
            "prompt_tokens": 3300,
            "cached": 0,
        },
    ]
    assert ag.judge(turns, 3, False, 0)[0] == "PASS"
    assert ag.judge(turns, 3, True, 0)[0] == "FAIL"


def test_agent_cell_lints_clean_and_the_real_specs_lint():
    assert executors.lint(agent_cell()) == []
    for c in load_cells():
        if c.id in ("long_ladder_64k_1m", "soak_mixed", "agent_session_read"):
            assert executors.lint(c) == [], c.id


def test_the_slowest_first_tokens_are_kept_as_evidence():
    recs = mixed(ttft_late=0.1)
    recs.append(rec(300.0, "8k", ttft=59.0, kind="followup"))
    ev = judge(recs)[2]
    top = ev["slowest_ttft"]
    assert (
        top[0]["ttft"] == 59.0 and top[0]["t"] == 300.0 and top[0]["kind"] == "followup"
    )
    assert len(top) == sk.SLOWEST_N


def test_the_shipped_ladder_carries_a_recall_ceiling_for_every_catalog_model_stock_fails():
    import tomllib
    from pathlib import Path

    spec = tomllib.loads(
        (
            Path(__file__).parents[2] / "python/yunshu_verify/specs/long_ladder.toml"
        ).read_text()
    )
    ceil = spec["cell"]["long_ladder_64k_1m"]["recall_ceiling"]
    assert ceil["qwen3.5-2b-mlx-bf16"] == 0  # stock wrong at every rung (1123-023823)
