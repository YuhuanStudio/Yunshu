"""Stackability census: every attention block kind either stacks decode rows (``native_rows``) or carries a stated reason it does not.

A decoder layer runs stacked across rows (``kernels.layer_rows``) only when its attention is a bound block with ``native_rows``; a family whose
attention binds to a kind without it silently keeps the per-projection lockstep. This test makes that visible: a new attention kind with no
``native_rows`` and no entry below fails; an entry whose kind gains ``native_rows`` fails (strict xfail) until the row is removed."""

from __future__ import annotations

import pytest

from tests.support import zeroadapt_binding_census as census
from yunshu_engine.blocks import registry

# kind -> why its layers keep the per-projection lockstep (each one is an open row in ISSUES_1130 C12)
NO_NATIVE_ROWS = {
    "mla_attention": "latent-KV attention (compressed cache, absorbed projections): rows need the MLA kernel's own batched form",
    "gated_delta": "linear attention: a per-row recurrent state, stacking rows needs the GDN step kernel over row states",
}


def attention_kinds() -> list[str]:
    return sorted(kind for (block, kind) in registry.MODULES if block == "attention")


@pytest.mark.parametrize("kind", attention_kinds())
def test_attention_kind_stacks_rows_or_states_why_not(kind):
    cls = registry.get("attention", kind)
    if cls is None:
        pytest.skip(f"{kind}: block module not present")
    if kind in NO_NATIVE_ROWS:
        pytest.xfail(NO_NATIVE_ROWS[kind]) if not hasattr(
            cls, "native_rows"
        ) else pytest.fail(f"{kind} now has native_rows: remove it from NO_NATIVE_ROWS")
    assert hasattr(cls, "native_rows"), (
        f"{kind} has no native_rows and no NO_NATIVE_ROWS reason"
    )


def test_the_listed_reasons_name_registered_kinds():
    assert set(NO_NATIVE_ROWS) <= set(attention_kinds())


def test_stack_gaps_lists_architectures_with_unstacked_layers():
    rows = {
        "a": {"status": "ok", "stack": {"layers": 4, "stacked": 4, "refused": {}}},
        "b": {
            "status": "ok",
            "stack": {
                "layers": 4,
                "stacked": 1,
                "refused": {"gated_delta has no native_rows": 3},
            },
        },
        "c": {"status": "skip", "why": "no builder"},
        "d": {"status": "ok"},
    }
    assert census.stack_gaps(rows) == {
        "b": {
            "layers": 4,
            "stacked": 1,
            "refused": {"gated_delta has no native_rows": 3},
        }
    }


def test_a_type_with_no_decoder_layers_found_is_a_gap_not_a_pass():
    rows = {
        "molmo": {"status": "ok", "stack": {"layers": 0, "stacked": 0, "refused": {}}}
    }
    assert census.stack_gaps(rows) == {
        "molmo": {"layers": 0, "stacked": 0, "refused": {}}
    }
