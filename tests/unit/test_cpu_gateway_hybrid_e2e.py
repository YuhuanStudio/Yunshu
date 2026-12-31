"""The VLM serving path end to end on CPU: gateway app -> Engine -> BatchRunner (APC prefix
cache, continuous batching, per-row sampling, constrained JSON) over a tiny RANDOM-weight hybrid
``qwen3_5`` (gated-delta-net + attention layers, vision tower) in fp32, with the real Qwen tokenizer
and the repo's qwen35 chat template.

Outputs are meaningless; identities are exact. Needs the vocab-only GGUF
(``python -m tests.support.cpu_models``); skipped without it. What cannot run here is in
docs/archive/reviews/CPU_VERIFICATION_2026-10-26.md."""

from __future__ import annotations

import json
import threading
import time

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("transformers")
pytest.importorskip("gguf")

from tests.support.cpu_models import (
    build_qwen35_dir,
    qwen_vocab_gguf,
    session_dir,
)
from tests.support.cpu_serve import (
    cached_tokens,
    chat,
    install_cpu_bitmask,
    logprob_rows,
    serve,
    sse_events,
    user,
)
from tests.support.gateway_snapshot import snapshot  # noqa: E402
from yunshu_engine.utils import hardware  # noqa: E402

pytestmark = [
    pytest.mark.slow,
    # one worker runs every model-loading test (xdist_group): eight workers on the 36 GB M3
    # helper exhaust the Metal working set when these pile up (zeroadapt suite failures
    # 12-13/12-14); needs --dist loadgroup (in addopts)
    pytest.mark.xdist_group("metal-serve"),
    pytest.mark.skipif(
        qwen_vocab_gguf() is None,
        reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
    ),
]

# the APC disk tier is a separate feature with its own e2e tests; keep RAM-only here
WARM = {"YUNSHU_APC_DISK": 0}
COLD = {"YUNSHU_APC_DISK": 0, "YUNSHU_APC_MEMORY_GB": 0}  # prefix cache off


@pytest.fixture(autouse=True)
def small_prefill_atoms(monkeypatch):
    """The generic layer's APC checkpoints sit on its prefill atom grid (PREFILL_STEP tokens, MS-045); the tiny prompts here are
    far shorter than the production 2048, so the grid is shrunk to keep the reuse these tests assert."""
    from yunshu_engine import memory_admission

    monkeypatch.setattr(memory_admission, "PREFILL_STEP", 64)


@pytest.fixture(scope="module")
def model_dir():
    return build_qwen35_dir(session_dir("qwen35"))


@pytest.fixture
def cpu_bitmask(monkeypatch):
    install_cpu_bitmask(monkeypatch)


def test_tiny_model_serves_a_long_prompt_with_125_gib_of_working_set_left(
    model_dir, monkeypatch
):
    from yunshu_engine.memory_admission import ESTIMATE_MARGIN

    with serve(model_dir, **WARM) as (client, engine):
        gate = engine._batch_runner.memory_gate
        room = 5 * (1 << 30) // 4
        # The CI worker can already occupy ~4 GiB of its 5.25 GiB working set.
        # That must not make the tiny model's 64-token atom cost the workspace
        # of a 2048-token probe. The same headroom occurs on a small real Mac.
        monkeypatch.setattr(gate, "_ceiling_free", lambda: room)
        assert gate.estimate(1024, 4) * (1 + ESTIMATE_MARGIN) < room
        reply = chat(client, user("word " * 900), max_tokens=4)
        assert reply.status_code == 200, reply.text
        assert reply.json()["usage"]["prompt_tokens"] > 600


def _tool_turn(i):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"p": str(i)}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": f"c{i}",
            "content": f"result {i} " + "lorem ipsum " * 20,
        },
    ]


def agent_conversation(turns: int, note: bool = True) -> list[dict]:
    """System + user, then ``turns`` tool round trips, each followed by a late system note (the
    hook/reminder Claude Code sends after a tool result; kept in place by 5a0a15a7)."""
    msgs = [
        {"role": "system", "content": "You are an agent. " * 8},
        {"role": "user", "content": "Fix the bug in module foo. " * 4},
    ]
    for t in range(turns):
        msgs += _tool_turn(t)
        if note:
            msgs.append({"role": "system", "content": f"hook note {t}"})
    return msgs


# fp32 on this CPU stack: a different prefill split (APC checkpoints vs one pass) moves a logprob
# by about one ulp (~1e-6 at |lp| ~ 9). The split-invariant kernels that make it bit-exact are
# Metal-only, so tokens (and their order) are exact and logprobs are held to 1e-5.
LP_ATOL = 1e-5


def assert_same(a, b, msg=""):
    (ta, fa, ra), (tb, fb, rb) = snapshot(a), snapshot(b)
    assert (ta, fa) == (tb, fb), msg
    assert [(x[0], [t[0] for t in x[2]]) for x in ra] == [
        (x[0], [t[0] for t in x[2]]) for x in rb
    ], msg
    for x, y in zip(ra, rb, strict=True):
        assert x[1] == pytest.approx(y[1], abs=LP_ATOL), msg
        for t, u in zip(x[2], y[2], strict=True):
            assert t[1] == pytest.approx(u[1], abs=LP_ATOL), msg


LP = dict(logprobs=True, top_logprobs=3, max_tokens=6)


def run_turns(client, turns=(0, 1, 2), **extra):
    out = []
    for n in turns:
        r = chat(client, agent_conversation(n), **LP, **extra)
        assert r.status_code == 200, r.text
        out.append(r)
    return out


def test_apc_hit_equals_miss_over_an_agent_conversation_with_late_system_notes(
    model_dir,
):
    virtual = hardware.is_paravirtual_metal()
    with serve(model_dir, **WARM) as (client, eng):
        assert (eng._apc_backend is None) is virtual
        warm = run_turns(client)
        repeat = chat(client, agent_conversation(2), **LP)  # the identical turn again
        # the rendered prompts really are prefix-stable turn to turn (note stays in place)
        ids = [
            eng._tokenizer.encode(
                eng._format_prompt(agent_conversation(n)), add_special_tokens=False
            )
            for n in (0, 1, 2)
        ]
        # the prompt ends with the generation prompt; history replaces it next turn
        gen = len(eng._tokenizer.encode("<|im_start|>assistant\n<think>\n"))
        for a, b in zip(ids, ids[1:], strict=False):
            assert b[: len(a) - gen] == a[: len(a) - gen]
        assert "hook note 1" in eng._format_prompt(agent_conversation(2))
    with serve(model_dir, **COLD) as (client, _):
        cold = run_turns(client)
    assert [cached_tokens(r) for r in cold] == [0, 0, 0]
    assert cached_tokens(warm[0]) == 0
    if virtual:
        # The VM's stock-forward driver deliberately offers no prefix reuse.
        assert [cached_tokens(r) for r in [*warm, repeat]] == [0, 0, 0, 0]
    else:
        assert all(cached_tokens(r) > 0 for r in warm[1:]), "later turns reuse the head"
        assert (
            cached_tokens(repeat) > cached_tokens(warm[2]) or cached_tokens(repeat) > 0
        )
    for w, c in zip(warm, cold, strict=True):
        assert_same(w, c, "APC hit != miss")
    assert_same(repeat, warm[2])


def test_stream_equals_non_stream_and_a_cached_repeat(model_dir):
    msgs = agent_conversation(1)
    with serve(model_dir, **WARM) as (client, _):
        plain = chat(client, msgs, **LP)
        streamed = chat(client, msgs, stream=True, **LP)
    assert plain.status_code == streamed.status_code == 200
    events = sse_events(streamed)
    text = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in events if e["choices"]
    )
    lps = [
        t
        for e in events
        if e["choices"] and e["choices"][0].get("logprobs")
        for t in e["choices"][0]["logprobs"]["content"]
    ]
    body = plain.json()["choices"][0]
    assert text == body["message"]["content"] and text
    assert [(t["bytes"], t["logprob"]) for t in lps] == [
        (e["bytes"], e["logprob"]) for e in body["logprobs"]["content"]
    ]


def _argsort_top_logprobs(log_probs, k):
    """What upstream mlx-vlm's GenerationBatch does (sort the whole vocabulary), with the text path's tie order."""
    idx = mx.argsort(-log_probs, axis=-1)[:, :k].astype(
        mx.int32
    )  # stable: ties by ascending id
    return idx, mx.take_along_axis(log_probs, idx, axis=-1)


def test_top_logprobs_device_path_equals_the_upstream_argsort(model_dir, monkeypatch):
    from yunshu_engine.blocks import head as text_logprobs
    from yunshu_engine.round_driver import driver as round_driver

    assert text_logprobs.device_topk_supported(), "the device path runs on this device"
    msgs = agent_conversation(1)
    with serve(model_dir, **COLD) as (client, _):
        device = chat(client, msgs, logprobs=True, top_logprobs=5, max_tokens=8)
        calls = []

        def spy(lp, k):
            calls.append(k)
            return _argsort_top_logprobs(lp, k)

        # the round driver binds the function by name (``from ..blocks.head import top_logprobs_device``)
        monkeypatch.setattr(round_driver, "top_logprobs_device", spy)
        upstream = chat(client, msgs, logprobs=True, top_logprobs=5, max_tokens=8)
    assert calls, "the runner asked the (replaced) device path for top-k"
    assert_same(device, upstream)
    assert snapshot(device) == snapshot(upstream), (
        "same config, same prefill: bit-exact"
    )
    assert len(logprob_rows(device)[0]["top_logprobs"]) == 5


def test_batched_row_equals_the_row_alone_and_a_dead_end_fails_only_its_row(
    model_dir, cpu_bitmask, monkeypatch
):
    from yunshu_engine.round_driver.driver import RoundDriver

    pa, pb = agent_conversation(1), user("a completely different prompt " * 6)
    # llguidance refuses every unsatisfiable schema when compiling it, so a real runtime dead end
    # cannot be built from a schema; the guide of the one constrained request is made to dead-end
    # on its 3rd mask, which is where a grammar with no valid next token would raise.
    bad = {
        "type": "json_schema",
        "json_schema": {
            "name": "o",
            "schema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
            },
        },
    }
    from yunshu_engine import constrained_spec as cs

    masks = []
    real_mask = cs.ConstraintGuide.mask

    def mask(self):
        masks.append(1)
        if len(masks) == 3:
            raise cs.GrammarDeadEndError("Grammar constraint has no valid next token")
        return real_mask(self)

    monkeypatch.setattr(cs.ConstraintGuide, "mask", mask)
    impossible = {
        "type": "json_schema",
        "json_schema": {
            "name": "o",
            "schema": {"type": "integer", "minimum": 10, "maximum": 5},
        },
    }
    # no admission gate: on a host short of memory it rightly queues the rows this test needs together
    with serve(model_dir, **COLD, YUNSHU_MEMORY_ADMISSION=0) as (client, _):
        widest = [0]
        step = RoundDriver._decode_step

        gate = {"open": False, "slept": 0.0}

        def watching(self):
            widest[0] = max(widest[0], len(self.rows))
            # Concurrent phase only: while a lone row decodes, give the other requests time to be admitted. On a
            # loaded xdist worker they arrive late and the first row used to finish its 24 tokens alone.
            if gate["open"] and widest[0] < 2 and gate["slept"] < 20.0:
                time.sleep(0.05)
                gate["slept"] += 0.05
            return step(self)

        mp = pytest.MonkeyPatch()
        mp.setattr(RoundDriver, "_decode_step", watching)
        try:
            alone_a = chat(client, pa, **dict(LP, max_tokens=24))
            alone_b = chat(client, pb, **dict(LP, max_tokens=24))
            assert widest[0] == 1
            results: dict[str, object] = {}
            barrier = threading.Barrier(4)

            def post(name, msgs, **kw):
                barrier.wait()
                results[name] = chat(client, msgs, **kw)

            jobs = {
                "a": (pa, dict(LP, max_tokens=24)),
                "b": (pb, dict(LP, max_tokens=24)),
                "dead_end": (pb, dict(max_tokens=24, response_format=bad)),
                "impossible": (pb, dict(max_tokens=24, response_format=impossible)),
            }
            threads = [
                threading.Thread(target=post, args=(n, m), kwargs=kw)
                for n, (m, kw) in jobs.items()
            ]
            gate["open"] = True
            [t.start() for t in threads]
            [t.join(120) for t in threads]
            assert widest[0] >= 2, "the requests really shared a decode batch"
            # the batch can only widen by running the next step with more rows
            after = chat(client, pa, **dict(LP, max_tokens=24))
        finally:
            mp.undo()
    assert results["a"].status_code == results["b"].status_code == 200
    assert results["impossible"].status_code == 400  # refused when compiled
    assert len(masks) >= 3
    assert results["dead_end"].status_code != 200  # failed in the runner, alone
    # same prefill split, so even the logprobs are bit-identical (max |d| measured: 0.0)
    assert snapshot(results["a"]) == snapshot(alone_a), "batched row != row alone"
    assert snapshot(results["b"]) == snapshot(alone_b)
    assert snapshot(after) == snapshot(alone_a), "the engine is healthy afterwards"


def test_json_schema_output_validates_on_the_vlm_path(model_dir, cpu_bitmask):
    jsonschema = pytest.importorskip("jsonschema")
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": ["alpha", "beta"]},
            "n": {"type": "integer"},
            "ok": {"type": "boolean"},
        },
        "required": ["name", "n", "ok"],
        "additionalProperties": False,
    }
    with serve(model_dir, **COLD) as (client, _):
        for seed in (1, 2):
            r = chat(
                client,
                user(f"give me json {seed}"),
                max_tokens=80,
                temperature=1.0,
                seed=seed,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "o", "schema": schema, "strict": True},
                },
            )
            assert r.status_code == 200, r.text
            jsonschema.validate(
                json.loads(r.json()["choices"][0]["message"]["content"]), schema
            )


def test_cache_store_off_writes_no_apc_entry_but_still_reuses_the_earlier_prefix(
    model_dir,
):
    off = {"X-Yunshu-Cache-Store": "off"}
    base, longer = agent_conversation(1), agent_conversation(2)
    virtual = hardware.is_paravirtual_metal()
    with serve(model_dir, **WARM) as (client, eng):
        apc = eng._apc_backend
        assert (apc is None) is virtual

        def entries():
            return [] if virtual else sorted(apc.snapshot()["entry_tokens"])

        first = chat(client, base, **LP)
        stored = entries()
        assert not stored if virtual else stored, "a normal physical request stores"
        r3 = chat(client, longer, headers=off, **LP)
        assert entries() == stored, "nothing was stored"
        hit = cached_tokens(r3)
        assert hit == 0 if virtual else hit > 0, "the physical lookup still ran"
        r4 = chat(client, longer, headers=off, **LP)
        assert cached_tokens(r4) == hit and entries() == stored
        r5 = chat(client, longer, **LP)  # now it stores
        assert (entries() == stored) is virtual
        assert cached_tokens(r5) == hit
        r6 = chat(client, longer, **LP)
        assert cached_tokens(r6) == 0 if virtual else cached_tokens(r6) > hit
    for r in (r4, r5, r6):
        assert_same(r, r3)
    assert first.status_code == 200


def test_cache_store_off_leaves_no_trace_in_any_store_of_the_process(model_dir):
    """One opted-out request through the whole server (a tool call's schema, an earlier conversation): every store that outlives
    a request holds exactly what it held before; the same request without the header is then kept."""
    from yunshu_engine import orphan_adoption
    from yunshu_engine.round_driver import replay
    from yunshu_gateway import token_budget, tool_echo
    from yunshu_gateway.server_tools import replay_texts

    replay.clear()
    virtual = hardware.is_paravirtual_metal()
    earlier, secret = agent_conversation(1), agent_conversation(2)
    with serve(model_dir, **WARM) as (client, eng):
        assert (eng._apc_backend is None) is virtual
        prompts = eng._text_prompt_cache

        def held():
            features = getattr(eng._batch_runner, "feature_store", None)
            return {
                "apc": []
                if virtual
                else sorted(eng._apc_backend.snapshot()["entry_tokens"]),
                "prompt ends": list(replay._STORE),
                "prompt ids": list(prompts._cache),
                "templates": list(prompts._template_cache),
                "token prefixes": list(prompts.prefix_tokens.entries),
                "counts": sorted(eng._guard_token_counts._counts),
                "budget counts": sorted(token_budget._PROMPT_COUNTS._counts),
                "features": [] if features is None else list(features._entries),
                "tool calls": list(tool_echo._calls),
                "tool results": list(replay_texts._entries),
                "orphans": list(orphan_adoption.get_registry()._orphans),
            }

        assert chat(client, earlier, **LP).status_code == 200
        before = held()
        for _ in range(2):
            r = chat(client, secret, headers={"X-Yunshu-Cache-Store": "off"}, **LP)
            assert r.status_code == 200, r.text
            assert held() == before
        assert chat(client, secret, **LP).status_code == 200
        after = held()
    replay.clear()
    changed = {k for k in before if after[k] != before[k]}
    # (the generic layer keeps no prompt ends: tests/unit/test_round_driver_apc.py has them)
    expected = {"prompt ids", "token prefixes"} | (set() if virtual else {"apc"})
    assert expected <= changed, changed
    if virtual:
        assert before["apc"] == after["apc"] == []
