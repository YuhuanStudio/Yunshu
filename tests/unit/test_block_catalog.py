"""Block catalog: every block kind has a structure test, a status and (when not engaged) a reason."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from yunshu_engine.blocks.catalog import CATALOG, unsupported_reason

GUARD_STEMS = ("qwen", "gemma", "glm", "deepseek", "llama", "mistral")
REPO = Path(__file__).resolve().parents[2]


def test_every_row_has_structure_and_status_reason_contract():
    assert CATALOG, "catalog must not be empty"
    for (block, kind), spec in CATALOG.items():
        assert spec.block == block and spec.kind == kind
        assert spec.structure.strip(), f"{block}:{kind} has no structure test"
        assert spec.status in ("engaged", "planned"), (
            f"{block}:{kind} bad status {spec.status!r}"
        )
        if spec.status == "planned":
            assert spec.reason.strip(), f"{block}:{kind} is planned but has no reason"
        else:
            assert spec.reason == "", f"{block}:{kind} is engaged but has a reason"
        assert spec.split_invariant is False, (
            f"{block}:{kind} must start split_invariant=False"
        )


def test_structure_and_reason_do_not_name_model_families():
    for (block, kind), spec in CATALOG.items():
        for text in (spec.structure, spec.reason):
            lowered = text.lower()
            for stem in GUARD_STEMS:
                assert stem not in lowered, (
                    f"{block}:{kind} names family {stem!r} outside validated_on"
                )


def test_unsupported_reason_engaged_is_empty():
    assert unsupported_reason("attention", "plain_gqa") == ""
    assert unsupported_reason("mlp", "swiglu_dense") == ""
    assert unsupported_reason("kv", "recurrent_state") == ""


def test_unsupported_reason_planned_returns_row_reason():
    assert (
        unsupported_reason("attention", "mla_attention")
        == "MLA block not shared yet (M-6)"
    )
    assert (
        unsupported_reason("attention", "sliding_window_attention")
        == "window block not shared yet (M-8)"
    )
    assert (
        unsupported_reason("kv", "compressed")
        == "compressor not span invariant (P-2.1-dsv4-compress)"
    )
    assert unsupported_reason("attention", "other") == "no structural block"
    assert unsupported_reason("mlp", "other") != ""


def test_unsupported_reason_unknown_pair():
    assert (
        unsupported_reason("attention", "no_such_kind")
        == "unknown block attention:no_such_kind"
    )
    assert unsupported_reason("nope", "plain_gqa") == "unknown block nope:plain_gqa"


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
