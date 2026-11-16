"""The shipped server cells against the real routers with a scripted engine (CPU): proves the expectations are
consistent with the gateway's wire format before a model session spends time on them. Cells that need a real
tokenizer, template or model behaviour are left to the model sessions and listed in MODEL_ONLY."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

from .wire_harness import Script, install  # noqa: E402

SERVER_CELLS = [c for c in load_cells() if "server" in c.target]
# A whitespace tokenizer and no chat template cannot answer these; a model session does.
MODEL_ONLY = {
    "tokenizer_wire",
    "responses_input_tokens",
    # model behaviour: needs real template/tokenizer/reasoning, judged by a model session (executors: test_verify_behaviour.py)
    "vision_colour",
    "card_vs_measured",
    "reasoning_split_oracle",
    "tool_call_parse",
    "apc_hit_equals_cold",
    "solo_equals_concurrent",
    # the scripted engine cannot emit a tool call, a seed-dependent text or a guided choice: judged by a model session
    "anthropic_tool_use_wire",
    "seed_differs",
    "grammar_choice_regex",
    # timing and golden comparisons need a real stream and a model's scores (executors: test_verify_speed_golden.py)
    "forced_tool_uncompilable",  # needs the grammar compiler of a real text engine
    "ollama_native_routes",  # the scripted engine has no embeddings route behind /api/embed
    "speed_ttft",
    "speed_decode",
    "speed_concurrent4",
    "identity_digest",
    "logprob_drift",
    # real tokenizer / chat template (props.chat_template, input_tokens == usage, stored text)
    "model_and_introspection_routes",
    "sdk_openai_stored_completions",
    "sdk_openai_responses",
    "sdk_openai_conversations",
    "sdk_anthropic_wire",
    "sdk_anthropic_file_document",
}
# the matrix rows speak raw HTTP to a real port (their own client), which a TestClient does not have
MODEL_ONLY |= {c.id for c in SERVER_CELLS if c.kind == "capmatrix"}
# non-chat engines, token-accounting contracts and the memory ledger (real Metal counters) need the real model behind them (tests/unit/test_verify_modality.py has stand-ins)
MODEL_ONLY |= {c.id for c in SERVER_CELLS if c.kind in ("modality", "chat_contract", "memory_ladder")}
# the scripted engine honours neither min_tokens nor prompt_logprobs; the real engine is checked by these cells on a model
MODEL_ONLY |= {"sampled_top_p_contract", "prompt_logprobs_echo"}


@pytest.fixture
def served(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    with client:
        yield client


@pytest.mark.parametrize(
    "cell", [c for c in SERVER_CELLS if c.id not in MODEL_ONLY], ids=lambda c: c.id
)
def test_server_cell_holds_against_the_real_routers(cell, served):
    out, _ = runner.run_cell(cell, Ctx(client=served, vars={"model": "scripted"}))
    assert out.status == "PASS", out.reasons


def test_the_model_only_list_names_real_cells():
    assert {c.id for c in SERVER_CELLS} >= MODEL_ONLY


def test_every_in_process_cell_passes_on_the_real_app():
    """What `yunshu-verify run` runs without a model, minus the console cells that need node or a browser."""
    from yunshu_verify import coverage as cov
    from yunshu_verify import manifest, session

    items = manifest.build()
    cells = [c for c in load_cells() if c.kind not in ("node_test", "playwright")]
    plan = runner.select(cells, target="inproc")
    events: list[dict] = []
    statuses = session.run_inproc(
        plan, lambda cell: cov.items_of(cell, items), events.append, run_id="t"
    )
    bad = [
        (e["cell_id"], e["reasons"])
        for e in events
        if e["t"] == "cell" and e["status"] != "PASS"
    ]
    assert not bad, bad
    assert len(statuses) == len(plan.run) > 10
