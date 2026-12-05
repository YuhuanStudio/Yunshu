"""Block catalog: every block kind has a structure test and a way it runs, derived from the registry and the adapters' binds."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from yunshu_engine.blocks.catalog import CATALOG, execution, unsupported_reason

GUARD_STEMS = ("qwen", "gemma", "glm", "deepseek", "llama", "mistral")
REPO = Path(__file__).resolve().parents[2]


def _truth():
    """Code truth: the registry's executable kinds and the union of every adapter's ``binds``."""
    from yunshu_engine.arch import registry as arch_registry
    from yunshu_engine.blocks import registry as block_registry

    bound = set()
    for adapter in arch_registry.adapters():
        bound |= set(adapter.binds)
    return dict(registered=set(block_registry.MODULES), bound=bound)


def test_every_row_has_structure_and_a_way_it_runs():
    truth = _truth()
    assert CATALOG, "catalog must not be empty"
    for (block, kind), spec in CATALOG.items():
        assert spec.block == block and spec.kind == kind
        assert spec.structure.strip(), f"{block}:{kind} has no structure test"
        how = execution(block, kind, **truth)
        assert how in ("bound", "executable", "declared", "none")
        if how == "none":
            assert spec.reason.strip(), (
                f"{block}:{kind} runs as nothing and has no reason"
            )
        if how in ("bound", "executable"):
            assert not spec.served_by, (
                f"{block}:{kind} has a registered block and a served_by"
            )
        if how == "declared":
            assert spec.served_by.strip()
        assert spec.split_invariant is False, (
            f"{block}:{kind} must start split_invariant=False"
        )


def test_every_bound_kind_is_registered_and_in_the_catalog():
    truth = _truth()
    for key in truth["bound"]:
        assert key in truth["registered"], (
            f"{key} is bound by an adapter but has no registered block"
        )
        assert key in CATALOG
    for key in truth["registered"]:
        assert key in CATALOG, f"{key} is registered but not in the catalog"


def test_code_truth_of_the_rows_the_audit_named():
    truth = _truth()
    assert execution("attention", "plain_gqa", **truth) == "bound"
    assert execution("attention", "sliding_window_attention", **truth) == "bound"
    assert execution("attention", "mla_attention", **truth) == "executable"
    assert execution("mlp", "routed_moe", **truth) == "executable"
    assert execution("kv", "compressed", **truth) == "executable"
    assert execution("attention", "gated_qk_norm_gqa", **truth) == "declared"
    assert execution("kv", "mla_latent", **truth) == "none"


def test_structure_and_reason_do_not_name_model_families():
    for (block, kind), spec in CATALOG.items():
        for text in (spec.structure, spec.reason):
            lowered = text.lower()
            for stem in GUARD_STEMS:
                assert stem not in lowered, (
                    f"{block}:{kind} names family {stem!r} outside validated_on"
                )


def test_unsupported_reason_is_empty_when_something_runs_the_kind():
    truth = _truth()
    for key in (
        ("attention", "plain_gqa"),
        ("mlp", "swiglu_dense"),
        ("kv", "recurrent_state"),
        ("attention", "mla_attention"),
    ):
        assert unsupported_reason(*key, **truth) == ""


def test_unsupported_reason_none_returns_row_reason():
    truth = _truth()
    assert unsupported_reason("attention", "other", **truth) == "no structural block"
    assert unsupported_reason("mlp", "other", **truth) != ""
    assert "latent slots" in unsupported_reason("kv", "mla_latent", **truth)


def test_unsupported_reason_unknown_pair():
    truth = _truth()
    assert (
        unsupported_reason("attention", "no_such_kind", **truth)
        == "unknown block attention:no_such_kind"
    )
    assert (
        unsupported_reason("nope", "plain_gqa", **truth)
        == "unknown block nope:plain_gqa"
    )


def test_plan_probe_kinds_are_catalog_keys():
    literal_kinds: set[str] = set()
    for name in ("attention", "mlp", "kv"):
        module = pytest.importorskip(f"yunshu_engine.arch.plan_probes.{name}")
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "BlockChoice"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                literal_kinds.add(node.args[0].value)
    assert literal_kinds, "no BlockChoice(kind) literals found in plan_probes"
    catalog_kinds = {kind for (_block, kind) in CATALOG}
    missing = sorted(
        k for k in literal_kinds if k not in catalog_kinds and k != "other"
    )
    assert not missing, f"plan probe kinds missing from the catalog: {missing}"


def test_gated_attention_is_a_declared_patcher_served_block():
    """The 27B gated attention has no executable block class by decision (it is the model's own class routed through
    blocks.kv's patcher registry): the catalog says declared, and a family must register the patcher that serves it."""
    assert execution("attention", "gated_qk_norm_gqa", **_truth()) == "declared"
    from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention

    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks
    from yunshu_engine.blocks import kv

    saved = list(kv._PATCHERS)
    kv._PATCHERS.clear()
    try:
        Qwen35Hooks().install_kernels()
        found = kv._patcher_for(Qwen3_5Attention)
    finally:
        kv._PATCHERS[:] = saved
    assert found is not None and found[1] is kv.patch_qwen35_attention
