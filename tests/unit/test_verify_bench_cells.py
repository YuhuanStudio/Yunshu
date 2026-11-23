"""Cells that take over the legacy bench / realmodel checks (python/yunshu_verify/specs/bench_realmodel.toml), against fake servers.

Each test loads the shipped cell by name, runs it against a good fake (PASS) and against a seeded defect (FAIL), so a cell
that cannot fail is caught. The DeltaNet inversion tests port the error bounds of scripts/realmodel/test_inversion.py that
tests/unit/test_deltanet_inversion.py does not assert (vector g, high beta, bf16 round trip).
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import httpx
import mlx.core as mx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_engine.deltanet_inversion import DeltaNetInversionEntry, DeltaNetInverter  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

SPEC = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_verify"
    / "specs"
    / "bench_realmodel.toml"
)
CARD = {
    "yunshu": {"prefix_cache": {"supported": True}, "reasoning": {"supported": False}}
}


def shipped(name: str):
    doc = tomllib.loads(SPEC.read_text(encoding="utf-8"))
    return parse_cell(name, doc["cell"][name], str(SPEC))


def run(name: str, handle):
    client = httpx.Client(base_url="http://t", transport=httpx.MockTransport(handle))
    out, _ = runner.run_cell(
        shipped(name), Ctx(client=client, model={"id": "fake"}, vars={"model": "fake"})
    )
    return out


def sse(chunks: list[dict]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200, content=body.encode(), headers={"content-type": "text/event-stream"}
    )


# ── speed_ttft_long: cold requests must be cold, warm repeats must hit (the same engagement proof as speed_ttft) ──────


class VirtualClock:
    """Stands in for ``time`` inside the wire layer: the fake server advances it instead of sleeping, so a loaded
    machine cannot move a measured TTFT."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch):
    from yunshu_verify.executors import _wire

    c = VirtualClock()
    monkeypatch.setattr(_wire, "time", c)
    return c


class TTFTFake:
    def __init__(self, clock=None, **bugs):
        self.bugs, self.seen, self.clock = bugs, set(), clock

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        body = json.loads(req.content)
        prompt = body["messages"][0]["content"]
        if (
            req.url.path == "/v1/messages/count_tokens"
        ):  # the cell sizes its prompts by served tokens
            return httpx.Response(200, json={"input_tokens": len(prompt) // 4})
        hit = prompt in self.seen and not self.bugs.get("never_hits")
        self.seen.add(prompt)
        self.clock.now += (
            0.1 if hit else 0.3
        )  # virtual time: a hit is 3x faster, whatever the machine load
        cached = 64 if (hit or self.bugs.get("cold_cached")) else 0
        n = min(int(body.get("max_tokens", 8)), 8)
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": n,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "x x"}, "finish_reason": "length"}
                    ],
                    "usage": usage,
                },
            )
        chunks = [{"choices": [{"delta": {"content": "t "}}]} for _ in range(n)]
        return sse(chunks + [{"choices": [], "usage": usage}])


def test_speed_ttft_long_passes_a_cache_that_behaves(clock):
    out = run("speed_ttft_long", TTFTFake(clock))
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize(
    ("bug", "needle"),
    [("never_hits", "reported cached_tokens 0"), ("cold_cached", "was not cold")],
)
def test_speed_ttft_long_catches_cache_engagement_defects(
    bug, needle, clock
):  # negative control
    out = run("speed_ttft_long", TTFTFake(clock, **{bug: True}))
    assert out.status == "FAIL" and needle in " ".join(out.reasons), out.reasons


def test_speed_ttft_long_is_a_timed_long_context_cell():
    c = shipped("speed_ttft_long")
    assert c.timing and c.params["tokens"] == [16384, 32768] and c.est_s >= 120


# ── request_id_echo: X-Request-Id echoed and the x_yunshu timing objects on a non-streamed answer ─────────────────────


def chat_fake(
    echo: bool = True,
    timing: bool = True,
    content: str = "5",
    finish: str = "stop",
    status: str = "completed",
):
    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        headers = {"x-request-id": req.headers.get("x-request-id", "")} if echo else {}
        body = json.loads(req.content) if req.content else {}
        if req.url.path == "/v1/responses":
            return httpx.Response(
                200,
                headers=headers,
                json={"status": status, "model": body.get("model"), "output": []},
            )
        obj = {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        }
        if timing:
            obj["x_yunshu"] = {
                "latency": {  # the real server nests the timing dicts here (found on a real model by E1)
                    "durations_ms": {"prefill": 1.0},
                    "milestones_ms": {"first_token": 2.0},
                }
            }
        return httpx.Response(200, headers=headers, json=obj)

    return handle


def test_request_id_echo_passes_when_the_id_comes_back_with_timing():
    out = run("request_id_echo", chat_fake())
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize("bad", [dict(echo=False), dict(timing=False)])
def test_request_id_echo_catches_a_missing_echo_or_timing(bad):  # negative control
    out = run("request_id_echo", chat_fake(**bad))
    assert out.status == "FAIL", out.reasons


# ── text_arithmetic_answer: 2 + 3 answered with the digit, finish reason stop ───────────────────────────────────────


def test_text_arithmetic_answer_passes_and_catches_a_wrong_answer():
    assert run("text_arithmetic_answer", chat_fake()).status == "PASS"
    out = run("text_arithmetic_answer", chat_fake(content="six"))  # negative control
    assert out.status == "FAIL", out.reasons
    out = run("text_arithmetic_answer", chat_fake(finish="length"))  # negative control
    assert out.status == "FAIL", out.reasons


# ── anthropic_tool_round_trip: the tool_result is read and the final text answers from it ───────────────────────────


def anthropic_fake(
    stop: str = "end_turn", text: str = "It is sunny and 24 C in Tokyo."
):
    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "stop_reason": stop,
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 80, "output_tokens": 9},
            },
        )

    return handle


def test_anthropic_tool_round_trip_passes_and_catches_a_second_tool_call():
    assert run("anthropic_tool_round_trip", anthropic_fake()).status == "PASS"
    out = run(
        "anthropic_tool_round_trip", anthropic_fake(stop="tool_use")
    )  # negative control
    assert out.status == "FAIL", out.reasons
    out = run(
        "anthropic_tool_round_trip", anthropic_fake(text="No idea.")
    )  # negative control
    assert out.status == "FAIL", out.reasons


# ── responses_ignore_eos: the Responses route runs to max_output_tokens (status incomplete) ─────────────────────────


def test_responses_ignore_eos_passes_and_catches_an_early_stop():
    assert run("responses_ignore_eos", chat_fake(status="incomplete")).status == "PASS"
    out = run("responses_ignore_eos", chat_fake(status="completed"))  # negative control
    assert out.status == "FAIL", out.reasons


def test_bench_realmodel_cells_are_server_cells_with_tiers_and_estimates():
    for name in (
        "speed_ttft_long",
        "request_id_echo",
        "text_arithmetic_answer",
        "anthropic_tool_round_trip",
        "responses_ignore_eos",
    ):
        c = shipped(name)
        assert (
            c.target == ("server",) and "chat" in c.requires and c.est_s and c.tiers
        ), name


# ── DeltaNet inversion error bounds of scripts/realmodel/test_inversion.py that tests/unit do not assert ────────────────


def _forward(state_old, g_exp, k, v, beta, g):
    state_decayed = state_old * g_exp
    kv_mem = (state_decayed * k[:, :, None, :]).sum(axis=-1)
    delta = (v - kv_mem) * beta[..., None]
    return state_decayed + k[:, :, None, :] * delta[..., None]


def test_inversion_vector_g_error_bound():
    B, Hv, Dv, Dk = 1, 2, 3, 4
    mx.random.seed(123)
    state_old = mx.random.normal((B, Hv, Dv, Dk))
    k = mx.random.normal((B, Hv, Dk)) * 0.1
    v = mx.random.normal((B, Hv, Dv))
    g = mx.random.uniform(shape=(B, Hv, Dk), low=0.5, high=1.0)
    beta = mx.random.uniform(shape=(B, Hv), low=0.1, high=0.8)
    state_new = _forward(state_old, g[..., None, :], k, v, beta, g)
    entry = DeltaNetInversionEntry(
        gate=g, beta=beta, key=k, value=v, state_after=state_new
    )
    err = mx.abs(DeltaNetInverter().invert_state(entry) - state_old).max().item()
    assert err < 1e-4, f"vector g inversion error {err}"


def test_inversion_high_beta_error_bound():
    B, Hv, Dv, Dk = 1, 2, 3, 4
    mx.random.seed(99)
    state_old = mx.random.normal((B, Hv, Dv, Dk)) * 0.1
    k = mx.random.normal((B, Hv, Dk))
    k = k / mx.sqrt((k * k).sum(axis=-1, keepdims=True))
    v = mx.random.normal((B, Hv, Dv))
    g = mx.ones((B, Hv)) * 0.95
    beta = mx.ones((B, Hv)) * 0.95
    state_new = _forward(state_old, g[..., None, None], k, v, beta, g)
    entry = DeltaNetInversionEntry(
        gate=g, beta=beta, key=k, value=v, state_after=state_new
    )
    err = mx.abs(DeltaNetInverter().invert_state(entry) - state_old).max().item()
    assert err < 1e-2, f"high-beta inversion error {err}"


def test_inversion_bf16_roundtrip_bound():
    B, Hv, Dv, Dk = 1, 4, 8, 16
    mx.random.seed(77)
    state_old = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.bfloat16)
    k = (mx.random.normal((B, Hv, Dk)) * 0.1).astype(mx.bfloat16)
    v = mx.random.normal((B, Hv, Dv)).astype(mx.bfloat16)
    g = mx.full((B, Hv), 0.9).astype(mx.bfloat16)
    beta = mx.full((B, Hv), 0.5).astype(mx.bfloat16)
    g_exp = g[..., None, None]
    state_new = _forward(state_old, g_exp, k, v, beta, g)
    entry = DeltaNetInversionEntry(
        gate=g, beta=beta, key=k, value=v, state_after=state_new
    )
    recovered = DeltaNetInverter().invert_state(entry)
    state_new2 = _forward(recovered, g_exp, k, v, beta, g)
    roundtrip_err = mx.abs(state_new2 - state_new).max().item()
    assert roundtrip_err < 0.02, f"bf16 round-trip error {roundtrip_err}"
