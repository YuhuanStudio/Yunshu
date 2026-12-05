"""The model-behaviour executors against a mock model (an httpx transport, CPU only), each with negative controls:
a seeded bug that the check must report. The shipped cells' expectations on a real model are the session's job."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx, reasoning_split, tool_parse  # noqa: E402
from yunshu_verify.executors import _wire as w  # noqa: E402
from yunshu_verify.spec import Cell, parse_cell  # noqa: E402

CARD = {
    "id": "mock",
    "capabilities": {"tools": True, "image_input": {"supported": False}},
    "yunshu": {
        "reasoning": {
            "supported": True,
            "toggle": "enable_thinking",
            "effort_levels": ["low"],
            "default_enabled": True,
        },
        "tools": {
            "supported": True,
            "parallel": True,
            "tool_choice": ["auto", "required"],
        },
        "prefix_cache": {"supported": True},
    },
}
THINK = "Let me think about it carefully"
ANSWER = "42"


class Mock:
    """A tiny deterministic model behind the wire: words are tokens, the reasoning is a fixed sentence."""

    def __init__(self, card=None, **bugs):
        self.card = json.loads(json.dumps(card or CARD))
        self.bugs = bugs
        self.cache: set[str] = set()
        self.disk: set[str] = (
            set()
        )  # the persistent tier: only the tiers/clear route empties it
        self.tier_calls = 0
        self.live = 0
        self.lock = threading.Lock()

    # -- helpers
    def gen_tokens(
        self, prompt: str, n: int = 6, body: dict | None = None
    ) -> list[str]:
        seed = sum(map(ord, prompt)) % 97
        if (body or {}).get("temperature", 0) > 0:  # sampled: the seed is the stream
            if self.bugs.get("unseeded"):
                with self.lock:
                    self.draws = getattr(self, "draws", 0) + 1
                    seed += 7 * self.draws
            else:
                seed += 13 * int(body.get("seed", 0))
        toks = [f"t{(seed + i) % 50}" for i in range(n)]
        if self.bugs.get("concurrent_mix") and self.live > 1:
            toks[-1] = "XX"
        if self.bugs.get("cache_corrupt") and prompt in self.cache:
            toks[2] = "XX"
        return toks

    def usage(self, prompt: str, ct: int, rt: int = 0, cached: int = 0) -> dict:
        return {"prompt_tokens": len(prompt.split()), "completion_tokens": ct, "total_tokens": ct,
                "completion_tokens_details": {"reasoning_tokens": rt}, "prompt_tokens_details": {"cached_tokens": cached}}  # fmt: skip

    def split(self, body: dict) -> tuple[str, str]:
        thinking = (
            self.card["yunshu"]["reasoning"]["supported"]
            and body.get("enable_thinking") is not False
        )
        if not thinking:
            return "", ANSWER
        budget = body.get("thinking_budget")
        reasoning = (
            THINK
            if (budget or self.bugs.get("closes"))
            else THINK + " and then some " * 20
        )
        if self.bugs.get("no_budget") and budget:
            reasoning = THINK + " and more " * 30
        return reasoning, (ANSWER if (budget or self.bugs.get("closes")) else "")

    # -- routes
    def handle(self, req: httpx.Request) -> httpx.Response:
        path, body = req.url.path, (json.loads(req.content) if req.content else {})
        if path.startswith("/v1/models/"):
            return httpx.Response(200, json=self.card)
        if path == "/v1/yunshu/cache/tiers/clear":
            if self.bugs.get("no_tiers_route"):
                return httpx.Response(404)
            self.cache.clear()
            self.disk.clear()
            self.tier_calls += 1
            busy = 1 if (self.bugs.get("busy_once") and self.tier_calls == 1) else 0
            return httpx.Response(
                200,
                json={
                    "cleared": []
                    if self.bugs.get("no_clear")
                    else [{"model": "mock", "busy": busy}]
                },
            )
        if path == "/v1/yunshu/cache/clear":
            self.cache.clear()
            return httpx.Response(
                200, json={"models": [] if self.bugs.get("no_clear") else ["mock"]}
            )
        if path == "/v1/apply-template":
            return httpx.Response(200, json={"prompt": body["messages"][-1]["content"]})
        if path == "/v1/tokenize":
            return httpx.Response(
                200, json={"tokens": body["prompt"].split(), "count": 1}
            )
        if path == "/v1/completions":
            r, c = self.split(body)
            text = (r + "\n\n" + c).strip()
            if self.bugs.get("lose_text"):
                text = r
            fin = "length"
            if body.get("stop") and c and not body.get("thinking_budget"):
                text, fin = r, "stop"
            return httpx.Response(
                200,
                json={"choices": [{"text": text, "finish_reason": fin}], "usage": {}},
            )
        if path == "/v1/messages":
            r, c = self.split(
                {"thinking_budget": body["thinking"]["budget_tokens"]}
                if "thinking" in body
                else {}
            )
            blocks = ([{"type": "thinking", "thinking": r}] if r else []) + [
                {"type": "text", "text": c}
            ]
            if self.bugs.get("anthropic_split"):
                blocks = [{"type": "text", "text": r + c}]
            return httpx.Response(200, json={"content": blocks})
        if path == "/v1/responses":
            r, c = self.split({"thinking_budget": body.get("thinking_budget")})
            out = ([{"type": "reasoning", "summary": [{"type": "summary_text", "text": r}]}] if r else []) + [
                {"type": "message", "content": [{"type": "output_text", "text": c}]}]  # fmt: skip
            return httpx.Response(200, json={"output": out})
        if path == "/v1/chat/completions":
            return self.chat(body)
        return httpx.Response(404, json={"error": path})

    def chat(self, body: dict) -> httpx.Response:
        prompt = body["messages"][-1]["content"]
        if isinstance(prompt, list):
            prompt = " ".join(p.get("text", "") for p in prompt)
        if body.get("tools"):
            return self.tool_chat(body, prompt)
        with self.lock:
            self.live += 1
        if self.bugs.get("concurrent_mix"):
            # rendezvous, not a fixed sleep: the planted bug needs two requests in flight at once,
            # whatever the thread start-up jitter of a loaded host (a solo call pays the bounded wait)
            end = time.monotonic() + 0.3
            while self.live < 2 and time.monotonic() < end:
                time.sleep(0.002)
        else:
            time.sleep(0.03)
        try:
            if "logprobs" in body or "nonce" in prompt or "session" in prompt:
                toks = self.gen_tokens(prompt, body=body)
                cached = 0
                if self.cache_hit(prompt):
                    cached = 64
                self.cache.add(prompt)
                self.cache.add(prompt.rsplit("Question", 1)[0])
                if self.bugs.get("persist"):
                    self.disk.add(prompt.rsplit("Question", 1)[0])
                content = " ".join(toks)
                lp = {
                    "content": [
                        {
                            "token": t,
                            "logprob": 0.0
                            if self.bugs.get("flat_logprob")
                            else -0.1 * i,
                            "top_logprobs": [],
                        }
                        for i, t in enumerate(toks)
                    ]
                }
                msg = {"role": "assistant", "content": content}
                res = {
                    "choices": [
                        {"message": msg, "finish_reason": "stop", "logprobs": lp}
                    ],
                    "usage": self.usage(prompt, len(toks), 0, cached),
                }
                return httpx.Response(200, json=res)
        finally:
            with self.lock:
                self.live -= 1
        r, c = self.split(body)
        ct = len((r + " " + c).split())
        rt = 0 if self.bugs.get("rt_zero") else len(r.split())
        content = c + (" <think>" if self.bugs.get("leak") else "")
        if self.bugs.get("cut"):
            r = r[:3]  # the split lands in the wrong place
        msg = {
            "role": "assistant",
            "content": content,
            **({"reasoning_content": r} if r else {}),
        }
        if body.get("stream"):
            return self.sse(r, content, self.usage("p", ct, rt))
        fin = "stop" if c else "length"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg, "finish_reason": fin}],
                "usage": self.usage("p", ct, rt),
            },
        )

    def cache_hit(self, prompt: str) -> bool:
        if (
            self.bugs.get("never_hits")
            or not self.card["yunshu"]["prefix_cache"]["supported"]
        ):
            return False
        prefix = prompt.rsplit("Question", 1)[0]
        return prompt in self.cache or prefix in self.cache or prefix in self.disk

    def sse(self, reasoning: str, content: str, usage: dict) -> httpx.Response:
        evs = []
        if reasoning:
            evs.append({"choices": [{"delta": {"reasoning_content": reasoning}}]})
        evs.append({"choices": [{"delta": {"content": content}}]})
        evs.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        evs.append({"choices": [], "usage": usage})
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in evs) + "data: [DONE]\n\n"
        return httpx.Response(
            200, content=text.encode(), headers={"content-type": "text/event-stream"}
        )

    def tool_chat(self, body: dict, prompt: str) -> httpx.Response:
        n = 2 if ("Tokyo" in prompt) else (1 if "weather" in prompt.lower() else 0)
        if self.bugs.get("extra_call"):
            n += 1
        cities = ["Paris", "Tokyo", "Rome"][:n]
        args = "{city: Paris}" if self.bugs.get("bad_args") else None
        calls = [{"id": f"call_{i}", "type": "function", "function": {"name": "get_weather", "arguments": args or json.dumps({"city": c})}}
                 for i, c in enumerate(cities)]  # fmt: skip
        content = (
            "<tool_call>" if self.bugs.get("markup") and n else ("" if n else "Hello!")
        )
        finish = (
            ("stop" if self.bugs.get("bad_finish") else "tool_calls") if n else "stop"
        )
        if body.get("stream"):
            evs = []
            for i, tc in enumerate(calls):
                evs.append({"choices": [{"delta": {"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                            "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]}}]})  # fmt: skip
            evs.append({"choices": [{"delta": {"content": content}}]})
            evs.append({"choices": [{"delta": {}, "finish_reason": finish}]})
            text = (
                "".join(f"data: {json.dumps(e)}\n\n" for e in evs) + "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=text.encode())
        msg = {
            "role": "assistant",
            "content": content,
            **({"tool_calls": calls} if calls else {}),
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": msg, "finish_reason": finish}], "usage": {}},
        )


def ctx_for(mock: Mock) -> Ctx:
    client = httpx.Client(
        transport=httpx.MockTransport(mock.handle), base_url="http://mock"
    )
    return Ctx(client=client, vars={"model": "mock", "nonce": "n0nce"})


def cell(kind: str, **params) -> Cell:
    return parse_cell(
        "t",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": kind,
            "target": ["server"],
            "est_s": 5,
            **params,
        },
        "t.toml",
    )


def run(c: Cell, mock: Mock):
    out, _ = runner.run_cell(c, ctx_for(mock))
    return out


# ---------------------------------------------------------------- reasoning split
RS = cell("reasoning_split", prompt="What is 17 plus 25?", max_tokens=64, budget=24)


def test_reasoning_split_passes_on_a_consistent_model():
    out = run(RS, Mock())
    assert out.status == "PASS", out.reasons
    assert "natural-close" not in str(
        out.evidence
    )  # the default case never closes, so only the budget case is judged by it


def test_a_model_that_closes_its_thinking_is_also_checked_against_the_stop_oracle():
    out = run(RS, Mock(closes=True))
    assert out.status == "PASS", out.reasons
    assert "natural-close" in str(out.evidence)


@pytest.mark.parametrize(
    ("bug", "needle"),
    [
        ("leak", "marker leaked into content"),
        ("rt_zero", "no reasoning tokens"),
        ("cut", "tokens but usage counts"),
        ("lose_text", "differ from the markerless generation"),
        ("no_budget", "exceed thinking_budget"),
        ("anthropic_split", "Anthropic"),
    ],
)
def test_reasoning_split_reports_each_seeded_bug(bug, needle):
    out = run(RS, Mock(**{bug: True}))
    assert out.status == "FAIL" and needle in " ".join(out.reasons), out.reasons


def test_a_model_that_claims_no_reasoning_must_not_produce_any():
    card = json.loads(json.dumps(CARD))
    card["yunshu"]["reasoning"] = {"supported": False}
    assert (
        run(RS, Mock(card)).status == "PASS"
    )  # `split` honours the card: no thinking, plain answer


def test_check_split_pure_controls():
    g = w.Gen(
        content="a",
        reasoning="b",
        usage={
            "completion_tokens": 3,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    )
    assert any(
        "exceed completion_tokens" in m
        for m in reasoning_split.check_split(g, "x", claimed=True)
    )
    g = w.Gen(
        content="x",
        reasoning="why",
        usage={
            "completion_tokens": 3,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    )
    assert any(
        "no reasoning tokens" in m
        for m in reasoning_split.check_split(g, "x", claimed=True)
    )
    g = w.Gen(
        content="",
        reasoning="why",
        usage={
            "completion_tokens": 3,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    )
    assert not reasoning_split.check_split(g, "x", claimed=True)
    assert any(
        "claims no reasoning" in m
        for m in reasoning_split.check_split(g, "x", claimed=False)
    )


def _g(reasoning="think a b", content="42", rt=3):
    return w.Gen(reasoning=reasoning, content=content,
                 usage={"completion_tokens": rt + 1, "completion_tokens_details": {"reasoning_tokens": rt}})  # fmt: skip


def test_sampled_rows_keep_their_split_when_batched():
    solo = [_g(), _g("other thought", "7")]
    assert reasoning_split.check_rows(solo, [_g(), _g("other thought", "7")]) == []
    # negative controls: a row whose reasoning moved to another row, and a leaked marker
    bad = reasoning_split.check_rows(solo, [_g("other thought", "7"), _g()])
    assert len(bad) == 2 and all("solo and concurrent" in b for b in bad)
    assert any(
        "leaked" in b
        for b in reasoning_split.check_rows(solo[:1], [_g(content="42 </think>")])
    )


def test_sampled_rows_run_inside_the_oracle_and_reach_the_server_with_seeds():
    seeds = []
    m = Mock()
    base = m.chat
    m.chat = lambda body: (
        seeds.append((body.get("temperature"), body.get("seed"))),
        base(body),
    )[1]
    out = run(RS, m)
    assert out.status == "PASS", out.reasons
    assert out.evidence["sampled_rows"]["rows"] == 3
    assert {s for s in seeds if s[1]} >= {(0.8, 100), (0.8, 101), (0.8, 102)}
    assert (
        "sampled_rows"
        not in run(
            cell(
                "reasoning_split", prompt="p", max_tokens=64, budget=24, sampled_rows=0
            ),
            Mock(),
        ).evidence
    )


def test_reasoning_split_spec_lint():
    assert executors.lint(cell("reasoning_split", prompt="")) != []
    assert executors.lint(RS) == []


# ---------------------------------------------------------------- tool parse
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
TP = cell("tool_parse", tools=TOOLS, case=[
    {"name": "one", "prompt": "What is the weather in Paris?", "expect_calls": 1},
    {"name": "two", "prompt": "weather in Paris and Tokyo", "expect_calls": 2, "parallel": True},
    {"name": "none", "prompt": "Say hello", "expect_calls": 0},
])  # fmt: skip


def test_tool_parse_passes_on_a_consistent_model():
    out = run(TP, Mock())
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize(
    ("bug", "needle"),
    [
        ("extra_call", "tool call(s), expected"),
        ("bad_finish", "does not match"),
        ("bad_args", "not JSON"),
        ("markup", "raw tool-call markup"),
    ],
)
def test_tool_parse_reports_each_seeded_bug(bug, needle):
    out = run(TP, Mock(**{bug: True}))
    assert out.status == "FAIL" and needle in " ".join(out.reasons), out.reasons


def test_tool_parse_is_na_when_the_card_declares_no_tools():
    card = json.loads(json.dumps(CARD))
    card["yunshu"]["tools"] = {"supported": False}
    out = run(TP, Mock(card))
    assert out.status == "N/A" and "no tool support" in out.reasons[0]


def test_check_calls_pure_controls():
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": 3}'},
    }
    g = w.Gen(tool_calls=[call], finish="tool_calls")
    assert any("not a string" in m for m in tool_parse.check_calls(g, TOOLS, 1, "x"))
    g = w.Gen(
        tool_calls=[{**call, "function": {"name": "nope", "arguments": "{}"}}],
        finish="tool_calls",
    )
    assert any(
        "not a declared tool" in m for m in tool_parse.check_calls(g, TOOLS, 1, "x")
    )
    g = w.Gen(
        tool_calls=[{**call, "function": {"name": "get_weather", "arguments": "{}"}}],
        finish="tool_calls",
    )
    assert any(
        "required argument" in m for m in tool_parse.check_calls(g, TOOLS, 1, "x")
    )


# ---------------------------------------------------------------- identity
APC = cell("identity", mode="apc", max_tokens=6)
CONC = cell("identity", mode="concurrent", n=4, max_tokens=6)


def test_apc_identity_passes_and_proves_engagement():
    out = run(APC, Mock())
    assert out.status == "PASS", out.reasons
    assert out.evidence["cached_tokens"]["repeat"] > 0


@pytest.mark.parametrize(
    ("bug", "needle"),
    [("never_hits", "never hit"), ("cache_corrupt", "tokens differ")],
)
def test_apc_identity_reports_each_seeded_bug(bug, needle):
    out = run(APC, Mock(**{bug: True}))
    assert out.status == "FAIL" and needle in " ".join(out.reasons), out.reasons


def test_apc_claiming_no_cache_passes_when_nothing_is_cached():
    card = json.loads(json.dumps(CARD))
    card["yunshu"]["prefix_cache"] = {"supported": False}
    assert run(APC, Mock(card)).status == "PASS"


def test_an_engine_whose_cache_cannot_be_cleared_is_inconclusive_not_green():
    out = run(APC, Mock(no_clear=True))
    assert (
        out.status == "INCONCLUSIVE"
        and "partial-hit identity is unproven" in out.reasons[0]
    )
    assert (
        out.evidence["cached_tokens"]["repeat"] > 0
    )  # what could be proven is still recorded


def test_the_apc_cell_clears_the_persistent_tier_so_the_cold_reference_is_cold():
    out = run(APC, Mock(persist=True))
    assert out.status == "PASS", (
        out.reasons
    )  # a RAM-only clear would leave a disk hit and be INCONCLUSIVE
    out = run(APC, Mock(persist=True, no_tiers_route=True))
    assert out.status == "INCONCLUSIVE" and "persistent tier restored" in out.reasons[0]


def test_a_clear_racing_write_behind_is_repeated_until_nothing_is_busy():
    m = Mock(busy_once=True)
    assert run(APC, m).status == "PASS" and m.tier_calls == 3


def test_without_the_tiers_route_the_ram_clear_is_used():
    assert run(APC, Mock(no_tiers_route=True)).status == "PASS"


def test_a_persistent_tier_that_survives_the_clear_makes_the_partial_hit_unproven():
    m = Mock()
    base = m.cache_hit
    m.cache_hit = lambda prompt: (
        base(prompt) or "Question: which ledger volume is on shelf 40" in prompt
    )  # restored from disk after the clear
    out = run(APC, m)
    assert out.status == "INCONCLUSIVE" and "persistent tier restored" in out.reasons[0]


def test_a_card_that_claims_no_cache_but_hits_is_reported():
    card = json.loads(json.dumps(CARD))
    m = Mock(card)
    card["yunshu"]["prefix_cache"] = {"supported": False}
    m.card = card
    m.cache_hit = lambda prompt: (
        prompt in m.cache
    )  # the engine caches although the card says it does not
    out = run(APC, m)
    assert out.status == "FAIL" and "claims no prefix cache" in " ".join(out.reasons)


def test_concurrent_identity_passes_and_reports_a_mix_up():
    assert run(CONC, Mock()).status == "PASS"
    out = run(CONC, Mock(concurrent_mix=True))
    assert out.status == "FAIL" and "concurrent vs solo" in " ".join(out.reasons)


SAMPLED = cell("identity", mode="concurrent", n=4, max_tokens=6, temperature=0.8)


def test_sampled_concurrent_identity_passes_and_reports_each_bug():
    out = run(SAMPLED, Mock())
    assert out.status == "PASS", out.reasons
    out = run(SAMPLED, Mock(concurrent_mix=True))
    assert out.status == "FAIL" and "concurrent vs solo" in " ".join(out.reasons)
    out = run(SAMPLED, Mock(unseeded=True))  # a seed that does not pin the stream
    assert out.status == "FAIL" and "repeated" in " ".join(out.reasons), out.reasons


def test_sampled_rows_share_no_seed():
    class SameSeed(Mock):
        def gen_tokens(self, prompt, n=6, body=None):
            return super().gen_tokens(prompt, n, {**(body or {}), "seed": 0})

    out = run(
        cell("identity", mode="concurrent", n=2, max_tokens=6, temperature=0.8, span=0),
        SameSeed(),
    )
    assert out.status == "FAIL" and "different seed" in " ".join(out.reasons), (
        out.reasons
    )


def test_sampled_rows_of_a_degenerate_distribution_are_inconclusive_not_failed():
    """A sharpened tiny checkpoint (top-1 probability 0.9997) draws the same token for every seed: the cell cannot tell a blind seed from a sharp
    distribution, so equality is still judged and the seed check is INCONCLUSIVE; with ordinary logprobs the same repeat stays a FAIL."""

    class Sharp(Mock):
        def gen_tokens(self, prompt, n=6, body=None):
            return super().gen_tokens(prompt, n, {**(body or {}), "seed": 0})

    c = cell("identity", mode="concurrent", n=2, max_tokens=6, temperature=0.8, span=0)
    out = run(c, Sharp(flat_logprob=True))
    assert out.status == "INCONCLUSIVE" and "cannot draw another token" in " ".join(
        out.reasons
    ), out.reasons
    assert run(c, Sharp()).status == "FAIL"


def test_sampled_temperature_lint():
    assert executors.lint(cell("identity", mode="concurrent", n=2, temperature=0)) != []
    assert (
        executors.lint(cell("identity", mode="concurrent", n=2, temperature=0.7)) == []
    )


def test_identity_spec_lint():
    assert executors.lint(cell("identity", mode="nope")) != []
    assert executors.lint(cell("identity", mode="concurrent", n=1)) != []


# ---------------------------------------------------------------- card probe
PROBES = [
    {"name": "logprobs", "flag": "yunshu.logprobs.supported",
     "step": [{"method": "POST", "path": "/v1/chat/completions", "json": {"model": "${model}", "messages": [{"role": "user", "content": "x"}], "logprobs": True}}],
     "success": [{"status": 200}, {"json": "choices.0.logprobs.content", "len_gte": 1}]},
]  # fmt: skip


def probe_cell(**kw):
    return cell("card_probe", probe=[{**PROBES[0], **kw}])


def with_flag(value):
    card = json.loads(json.dumps(CARD))
    card["yunshu"]["logprobs"] = {"supported": value}
    return card


def test_card_probe_agreement_passes_in_both_states():
    assert (
        run(probe_cell(), Mock(with_flag(True))).status == "PASS"
    )  # claimed and works
    no = probe_cell(
        success=[{"status": 200}, {"json": "choices.0.logprobs.content", "len_gte": 99}]
    )
    out = run(no, Mock(with_flag(False)))  # not claimed, and the probe does not work
    assert out.status == "PASS" and out.evidence["claimed_x_measured"] == [
        ["logprobs", False, False]
    ]


def test_card_probe_fails_when_claimed_but_broken():
    broken = probe_cell(
        success=[{"status": 200}, {"json": "choices.0.logprobs.content", "len_gte": 99}]
    )
    out = run(broken, Mock(with_flag(True)))
    assert out.status == "FAIL" and "claims it" in out.reasons[0]


def test_card_probe_fails_when_it_works_but_is_not_claimed():
    out = run(probe_cell(), Mock(with_flag(False)))
    assert out.status == "FAIL" and "does not claim it" in out.reasons[0]


def test_card_probe_server_error_is_not_read_as_unsupported():
    bad = probe_cell(step=[{"method": "POST", "path": "/boom", "json": {}}])
    m = Mock(with_flag(False))
    m.handle = lambda req: (
        httpx.Response(500, json={}) if req.url.path == "/boom" else Mock.handle(m, req)
    )
    out = run(bad, m)
    assert out.status == "FAIL" and "500" in out.reasons[0]


def test_card_probe_list_flag_uses_contains():
    c = probe_cell(flag="yunshu.tools.tool_choice", contains="required")
    m = Mock()
    out = run(
        c, m
    )  # claimed (required is listed), measured: the probe's logprobs success holds
    assert out.status == "PASS"


def test_card_probe_precondition_decides_whether_the_capability_exists():
    toggle = probe_cell(
        step=[{"method": "POST", "path": "/v1/chat/completions", "json": {"model": "${model}", "messages": [{"role": "user", "content": "x"}], "logprobs": True},
               "require": [{"json": "choices.0.logprobs.content", "len_gte": 99}]},
              {"method": "POST", "path": "/v1/chat/completions", "json": {"model": "${model}", "messages": [{"role": "user", "content": "x"}], "logprobs": True}}],
    )  # fmt: skip
    out = run(toggle, Mock(with_flag(True)))
    assert (
        out.status == "FAIL" and "precondition" in out.reasons[0]
    )  # claimed, but the precondition never held
    assert (
        run(toggle, Mock(with_flag(False))).status == "PASS"
    )  # unclaimed, and the precondition shows it does not exist


def test_card_probe_and_tool_cases_skip_models_without_the_trait():
    c = probe_cell(trait="parallel_tools")
    ctx = ctx_for(Mock(with_flag(True)))
    ctx.model = {"traits": ["chat"]}
    out, _ = runner.run_cell(c, ctx)
    assert out.status == "PASS" and out.evidence["claimed_x_measured"][0][2].startswith(
        "skipped"
    )
    tp = cell(
        "tool_parse",
        tools=TOOLS,
        case=[
            {
                "name": "two",
                "prompt": "weather in Paris and Tokyo",
                "expect_calls": 2,
                "trait": "parallel_tools",
            }
        ],
    )
    ctx = ctx_for(Mock())
    ctx.model = {"traits": ["chat"]}
    out, _ = runner.run_cell(tp, ctx)
    assert out.status == "PASS" and out.evidence["cases"][0][1] == "skipped"


def test_card_probe_spec_lint():
    assert executors.lint(cell("card_probe")) != []
    assert (
        executors.lint(
            cell(
                "card_probe",
                probe=[
                    {
                        "name": "a",
                        "flag": "f",
                        "step": [{"method": "GET", "path": "/x"}],
                    }
                ],
            )
        )
        != []
    )
    assert executors.lint(probe_cell()) == []


def test_shipped_behaviour_cells_lint_clean():
    from yunshu_verify.spec import load_cells

    mine = [c for c in load_cells() if c.file == "model_behaviour.toml"]
    assert len(mine) >= 7
    assert [p for c in mine for p in executors.lint(c)] == []
