"""Negative controls for the cell expectations corrected by the VERIFICATION_EVIDENCE run.

Each corrected expectation must hold on the response shape the gateway really sends and must FAIL on the shape the
old expectation assumed (a wrong path), so a path that cannot match is caught before a model session spends time on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import expect as ex  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

CELLS = {c.id: c for c in load_cells()}


def _expects(cell_id: str) -> list[dict]:
    return next(s for s in CELLS[cell_id].params["step"] if "expect" in s)["expect"]


def _failures(cell_id: str, body) -> list[str]:
    return [
        msg
        for exp in _expects(cell_id)
        if (msg := ex.check(exp, 200, {}, body, "")) is not None
    ]


def test_request_id_echo_reads_the_latency_block_under_x_yunshu():
    good = {
        "x_yunshu": {
            "latency": {
                "durations_ms": {"prefill": 1.0},
                "milestones_ms": {"gateway_receive": 0.0},
            }
        }
    }
    old_shape = {
        "x_yunshu": {
            "durations_ms": {"prefill": 1.0},
            "milestones_ms": {"gateway_receive": 0.0},
        }
    }
    assert not [m for m in _failures("request_id_echo", good) if "x_yunshu" in m]
    assert any("x_yunshu.latency" in m for m in _failures("request_id_echo", old_shape))


def test_prompt_logprobs_echo_reads_them_per_choice_not_at_the_top_level():
    good = {"choices": [{"prompt_logprobs": [None, {"top_logprobs": [1, 2, 3]}]}]}
    top_level = {"prompt_logprobs": [None, {"top_logprobs": [1, 2, 3]}]}
    assert _failures("prompt_logprobs_echo", good) == []
    assert _failures("prompt_logprobs_echo", top_level) != []


def test_embeddings_on_a_chat_model_answer_with_a_vector_and_a_refusal_fails():
    good = {"data": [{"embedding": [0.1, 0.2]}]}
    refused = {
        "error": {"message": "not an embedding model", "type": "invalid_request_error"}
    }
    assert _failures("embeddings_hidden_state_fallback_on_chat_models", good) == []
    assert _failures("embeddings_hidden_state_fallback_on_chat_models", refused) != []
