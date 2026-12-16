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
        # registry.get swallows a ModuleNotFoundError naming the module itself, so None means
        # either the tree really lacks the module or its lazy first import failed transiently
        # (one run of the 12-16 tip gate hit the latter under eight-worker pressure; the skip
        # is legitimate, but it counts against the skip budget and must stay diagnosable).
        import importlib.util

        module = registry.MODULES.get(("attention", kind))
        present = False
        if module is not None:
            try:
                present = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError):
                present = False
        pytest.skip(
            f"{kind}: block module not present"
            if not present
            else f"{kind}: {module} is in the tree but did not register (transient import failure?)"
        )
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


# Sliding-window architectures whose attention the staged block cannot read, from the binding census (M3, ISSUES_1130 C12): each needs its own
# native_rows because the attention is not GQA-with-stages. spark2_5 stacks (2 of 2 layers) and is not listed.
UNSTACKED_SLIDING_ARCHS = {
    "baichuan_m1": "fused projection plus a short convolution on K / V: no q_proj / k_proj / v_proj for the staged block to read",
    "gpt_oss": "attention sinks (a per-head parameter passed to sdpa) and the scale named sm_scale; its MoE block (router + experts) is not a switch_mlp block either, so the layer keeps the lockstep",
    "inkling": "the attention takes a conv_mask argument and runs a convolutional mix the staged block does not compute",
    "inkling2": "the attention takes key_input, value_input and conv_mask arguments (loop architecture)",
    "muse_spark": "fused projection like baichuan_m1 on its sliding layers, and one layer whose attention is not bound at all",
}


def test_every_unstacked_sliding_arch_states_a_reason():
    assert UNSTACKED_SLIDING_ARCHS and all(
        len(r) > 20 for r in UNSTACKED_SLIDING_ARCHS.values()
    )
