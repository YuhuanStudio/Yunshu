"""apc_fork_below_tip against a fake server with a longest-common-prefix cache: the cell's prompt construction (an edit shares exactly
the text before it), its numbers (cached tokens, reuse share, gap, TTFT ratio) and each seeded defect."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import apc_fork as af  # noqa: E402
from yunshu_verify.spec import load_cells, parse_cell  # noqa: E402

ALIGN = 64
CARD = {
    "yunshu": {"reasoning": {"supported": False}, "prefix_cache": {"supported": True}}
}


def sse(events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class Server:
    """Tokens are characters / 4; the cache keeps every prompt served and reuses the longest common prefix, aligned down to 64."""

    def __init__(self, **bugs):
        self.bugs = bugs
        self.seen: list[str] = []
        self.calls = 0

    def handle(self, req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        body = json.loads(req.content)
        text = "".join(m["content"] for m in body["messages"])
        n = len(text) // 4
        if req.url.path == "/v1/messages/count_tokens":
            return httpx.Response(200, json={"input_tokens": n})
        self.calls += 1
        if self.bugs.get("http500") and self.calls == 3:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        best = 0
        for old in self.seen:
            i = 0
            while i < min(len(old), len(text)) and old[i] == text[i]:
                i += 1
            best = max(best, i // 4)
        cached = min(best // ALIGN * ALIGN, n - 1)
        self.seen.append(text)
        if self.bugs.get("no_cache"):
            cached = 0
        if self.bugs.get("cold_cached") and self.calls == 1:
            cached = 128
        if self.bugs.get("over_reuse") and self.calls >= 3:
            cached = (
                n - 1
            )  # reports the whole prompt cached after an edit: stale KV beyond it
        events = [
            {"choices": [{"delta": {"content": "7"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": n,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            },
        ]
        return httpx.Response(200, text=sse(events))


def cell(**kw):
    params = {
        "covers": ["x"],
        "level": "L2",
        "kind": "apc_fork_below_tip",
        "target": ["server"],
        "est_s": 1,
        "tokens": 8192,
        **kw,
    }
    return parse_cell("af", params, "t.toml")


def run(server=None, **kw):
    srv = server or Server()
    ctx = Ctx(
        client=httpx.Client(
            transport=httpx.MockTransport(srv.handle), base_url="http://t"
        ),
        model={"id": "m"},
        vars={"model": "m"},
    )
    return executors.executor("apc_fork_below_tip")(cell(**kw), ctx)


def test_an_edit_shares_exactly_the_text_before_it():
    full, shared = af.build("nn", 100)
    edited, shared_e = af.build("nn", 100, edit=40)
    assert edited.startswith(shared_e) and full.startswith(shared_e)
    assert edited != full
    assert (
        full[len(shared_e) :].lstrip().startswith("Fact 40:")
    )  # the cold prompt continues with the original fact
    assert edited[len(shared_e) :].lstrip().startswith("Amended entry 40:")
    assert shared == full[: len(shared)]  # no edit: the shared text is the whole notes
    # everything after the edit is the cold prompt's text again
    assert edited.endswith(full[full.index("Fact 41:") :])


def test_fact_lines_round_trip_the_identity_facts():
    from yunshu_verify.executors.identity import facts

    assert "Reference notes. " + " ".join(af.fact_lines(30)) == facts(30)


def test_edit_index_stays_inside_the_notes():
    assert af.edit_index(1000, 0.25) == 250
    assert af.edit_index(1000, 0.9) == 900
    assert af.edit_index(10, 0.01) == 2 and af.edit_index(10, 0.99) == 9


def test_clean_run_reports_the_reuse_of_each_edit():
    out = run()
    assert out.status == "PASS", out.reasons
    ev = out.evidence
    assert ev["cold"]["cached"] == 0
    assert ev["tip_repeat"]["cached"] > 0.9 * ev["prompt_tokens_counted"]
    assert set(ev["edits"]) == {"edit_25", "edit_50", "edit_90"}
    for name, frac in (("edit_25", 0.25), ("edit_50", 0.5), ("edit_90", 0.9)):
        row = ev["edits"][name]
        # the fake cache reuses the whole shared prefix, aligned down: nearly 100 %, the gap is the rest of the prompt
        assert row["reuse_pct"] >= 97.0
        assert row["cached"] <= row["shared_tokens"]
        assert row["gap_tokens"] == row["prompt_tokens"] - row["cached"]
        assert row["gap_tokens"] > (1 - frac) * ev["prompt_tokens_counted"] * 0.9
    assert ev["edits"]["edit_90"]["cached"] > ev["edits"]["edit_25"]["cached"]
    names = {m["name"] for m in out.metrics}
    assert {
        "ttft_cold_s",
        "ttft_tip_repeat_s",
        "edit_50_cached_tokens",
        "edit_50_gap_tokens",
        "edit_50_ttft_vs_cold",
    } <= names


def test_the_prompt_is_sized_to_the_requested_tokens():
    out = run(tokens=12000)
    assert 0.9 * 12000 <= out.evidence["prompt_tokens_counted"] <= 12000


def test_a_cold_request_that_reports_cached_tokens_fails():
    out = run(Server(cold_cached=True))
    assert out.status == "FAIL" and any("not cold" in r for r in out.reasons)


def test_cached_tokens_beyond_the_shared_prefix_fail_as_stale_kv():
    out = run(Server(over_reuse=True))
    assert out.status == "FAIL"
    assert sum("KV beyond the edit was reused" in r for r in out.reasons) == 3


def test_a_server_error_names_the_request_and_stops():
    out = run(Server(http500=True))
    assert out.status == "FAIL" and out.reasons[0].startswith("edit_25: HTTP 500")
    assert out.evidence["stopped_at"] == "edit_25"


def test_report_only_by_default_a_floor_makes_no_reuse_fail():
    out = run(Server(no_cache=True))
    assert out.status == "PASS" and out.evidence["edits"]["edit_50"]["reuse_pct"] == 0.0
    failed = run(Server(no_cache=True), min_reuse_pct=50)
    assert failed.status == "FAIL" and any("(floor 50" in r for r in failed.reasons)


def test_judge_is_pure():
    cold = {"cached": 0}
    rows = {"edit_50": {"cached": 100, "shared_tokens": 100, "reuse_pct": 100.0}}
    assert af.judge(cold, rows, 64, 0) == []
    rows["edit_50"]["cached"] = 165
    assert len(af.judge(cold, rows, 64, 0)) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"edits": []},
        {"edits": [0.0]},
        {"edits": [1.0]},
        {"edits": [0.5, 0.5]},
        {"tokens": 100},
        {"slack_tokens": "x"},
    ],
)
def test_a_malformed_spec_is_rejected(bad):
    with pytest.raises(ValueError):
        af.validate(cell(**bad))


def test_the_shipped_cell_loads_and_is_a_bringup_timing_cell():
    cells = {c.id: c for c in load_cells()}
    c = cells["apc_fork_below_tip"]
    af.validate(c)
    assert c.kind == "apc_fork_below_tip" and c.timing
    assert c.params["tokens"] == 60000 and c.params["edits"] == [0.25, 0.5, 0.9]
    assert list(c.tiers) == ["bringup"]


def test_the_registered_kind_fails_a_cold_request_that_claims_cache():
    srv = Server(cold_cached=True)
    ctx = Ctx(
        client=httpx.Client(
            transport=httpx.MockTransport(srv.handle), base_url="http://t"
        ),
        model={"id": "m"},
        vars={"model": "m"},
    )
    out = executors.executor("apc_fork_below_tip")(cell(), ctx)
    assert out.status == "FAIL"
