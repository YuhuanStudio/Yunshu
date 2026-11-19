"""Arch skeleton (A1): manifest schema, registry resolution and lazy import, manifest == layer caps."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from yunshu_engine.arch import manifest as mf
from yunshu_engine.arch import registry
from yunshu_engine.arch.qwen4.layer import FlashNextLayer
from yunshu_engine.arch.qwen35.layer import PackedLayer
from yunshu_engine.round_driver.layer import DenseLayer, GenericLayer

LAYERS = {
    "qwen35": PackedLayer,
    "qwen4": FlashNextLayer,
    "generic": GenericLayer,
    "dense": DenseLayer,
}


@pytest.mark.parametrize("name", [e.name for e in registry.ENTRIES])
def test_every_manifest_is_valid(name: str) -> None:
    assert mf.validate(name, registry.load(name).MANIFEST) == []


@pytest.mark.parametrize("name", sorted(LAYERS))
def test_manifest_matches_the_layer_caps(name: str) -> None:
    caps = dataclasses.asdict(LAYERS[name].caps)
    assert mf.caps_view(registry.load(name).MANIFEST) == caps


def test_validate_rejects_missing_feature_and_bare_unsupported() -> None:
    m = dict(registry.load("generic").MANIFEST)
    del m[mf.Feature.FN_TRACE]
    m[mf.Feature.KV_INT8] = mf.Support(False)
    m[mf.Feature.LAZY_HEAD] = mf.Support(False, reason="r")
    m[mf.Feature.PER_TOKEN_ROWS] = mf.Support(True, reason="should not be here")
    bad = mf.validate("x", m)
    assert len(bad) == 3
    assert any("fn_trace not declared" in b for b in bad)
    assert any("kv_int8 unsupported without a reason" in b for b in bad)


def test_resolve_aliases_and_fallback() -> None:
    assert registry.resolve("qwen3_5") == "qwen35"
    assert registry.resolve("qwen3_5_text") == "qwen35"
    assert registry.resolve("qwen3_5_moe") == "qwen35"
    assert registry.resolve("qwen4_exp") == "qwen4"
    assert registry.resolve("gemma4") is None  # caller falls back to registry.FALLBACK
    assert registry.resolve(None) is None
    with pytest.raises(KeyError):
        registry.load("nope")


def test_registry_imports_no_arch_package() -> None:
    code = (
        "import sys, yunshu_engine.arch.registry as r;"
        "assert not [m for m in sys.modules if m.startswith('yunshu_engine.arch.q') "
        "or m == 'yunshu_engine.arch.generic'], 'eager import'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Blocks engaged by exactly one arch today (shrink-only: adopt the block in another arch, then remove the entry).
OUTLIER_ALLOWLIST = {
    "lane_matmul",
    "fused_swiglu_xsum",
    "attn_prep",
    "int8_kv",
    "slot_kv",
    "gdn_rows",
}


@pytest.mark.parametrize("name", [e.name for e in registry.ENTRIES])
def test_every_block_declaration_is_valid(name: str) -> None:
    assert mf.validate_blocks(name, registry.load(name).BLOCKS) == []


@pytest.mark.parametrize("name", [e.name for e in registry.ENTRIES])
def test_int8_block_implies_the_feature(name: str) -> None:
    # the generic layer serves int8 rows through DequantKVCache (no shared int8 block), so only block => feature
    m = registry.load(name)
    if m.BLOCKS[mf.Block.INT8_KV].supported:
        assert m.MANIFEST[mf.Feature.KV_INT8].supported


def test_model_specific_blocks_only_shrink() -> None:
    per_arch = registry.all_blocks()
    found = {b.value for b in mf.outliers(per_arch)}
    assert found <= OUTLIER_ALLOWLIST, (
        f"new model-specific block(s): {found - OUTLIER_ALLOWLIST}"
    )
    assert "outliers (one arch only)" in mf.report(per_arch)
