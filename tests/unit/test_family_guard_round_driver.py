"""Family-branch guard for ``yunshu_engine/round_driver``.

``test_family_branch_guard.py`` exempts the whole round driver (it has its own adapter registry and family
forwards). This test guards it separately: every ``*.py`` under ``round_driver/`` is scanned with the same detector
and its total family-reference count is compared with ``ALLOW``. The allowlist may only shrink: a file above its
count fails, and a file below its count fails until the entry is lowered, so the list always matches the code.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.test_family_branch_guard import _known_stems, _scan

PY = Path(__file__).resolve().parents[2] / "python"
ROUND_DRIVER = PY / "yunshu_engine" / "round_driver"

LAYER_REASON = (
    "adapter registry: the layer classes name their families by design (MODV2 registry decision)"
)
MOVE_REASON = "family reference moves behind LoadHooks / Traits (REF-GUARD-RD)"

# "yunshu_engine/round_driver/<file>.py" -> (total references, reason). Files with zero references are not listed.
ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/round_driver/draftlm.py": (5, MOVE_REASON),
    "yunshu_engine/round_driver/dspark.py": (4, MOVE_REASON),
    "yunshu_engine/round_driver/layer.py": (23, LAYER_REASON),
}


def _actual() -> dict[str, int]:
    stems = _known_stems()
    actual: dict[str, int] = {}
    for p in sorted(ROUND_DRIVER.rglob("*.py")):
        rel = p.relative_to(PY).as_posix()
        n = sum(_scan(p, stems).values())
        if n:
            actual[rel] = n
    return actual


def test_round_driver_family_references_only_shrink() -> None:
    pytest.importorskip("mlx_vlm")
    actual = _actual()
    allowed = {k: v[0] for k, v in ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, (
        "new family reference: ask the registry (declare it in yunshu_engine/arch, or allowlist with a reason): "
        f"{new}"
    )
    assert not stale, f"lower the entry (allowlist no longer matches the code): {stale}"


def test_every_allow_entry_has_a_reason() -> None:
    assert all(r.strip() for _, r in ALLOW.values())


def test_driver_and_batch_carry_no_family_reference() -> None:
    pytest.importorskip("mlx_vlm")
    actual = _actual()
    assert "yunshu_engine/round_driver/driver.py" not in actual
    assert "yunshu_engine/round_driver/batch.py" not in actual


def test_default_layer_keeps_the_old_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlx_vlm")
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.round_driver import layer as layer_mod

    flash = SimpleNamespace(args=SimpleNamespace(model_type="qwen4"))
    lm = SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))
    monkeypatch.setattr(flashnext, "is_flash_next", lambda m: m is flash)
    assert type(layer_mod.default_layer(flash)) is layer_mod.FlashNextLayer
    assert type(layer_mod.default_layer(lm)) is layer_mod.PackedLayer
    # a model the registry would route elsewhere (dense / generic) still gets the packed default, as before
    dense = SimpleNamespace(args=SimpleNamespace(model_type="llama"))
    assert type(layer_mod.default_layer(dense)) is layer_mod.PackedLayer


def test_packed_layer_batch_uses_the_qwen35_verifier() -> None:
    pytest.importorskip("mlx_vlm")
    from types import SimpleNamespace

    from mlx_vlm.models.qwen3_5 import language as q35

    from yunshu_engine.arch.manifest import LoadHooks
    from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks
    from yunshu_engine.round_driver.batch import DecodeBatch

    assert Qwen35Hooks().exact_speculative_verifier() is q35._EXACT_SPECULATIVE_VERIFIER
    assert LoadHooks().exact_speculative_verifier() is None  # the generic family keeps no verifier
    lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(is_linear=False)]))
    sentinel = object()
    assert DecodeBatch(lm, "bf16", sentinel).verifier is sentinel
    with pytest.raises(ValueError, match="exact speculative verifier"):
        DecodeBatch(lm, "bf16")


def test_verify_hooks_have_no_family_default() -> None:
    import inspect

    from yunshu_engine.round_driver import verify

    for fn, name in ((verify.forward, "verifier"), (verify.native_chain_forward, "native")):
        p = inspect.signature(fn).parameters[name]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty


def test_flashnext_chain_forward_passes_its_native_class(monkeypatch) -> None:
    from types import SimpleNamespace

    import mlx.core as mx

    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.round_driver import verify

    seen: dict = {}

    def fake(lm, tokens, caches, *, native):
        seen["native"] = native
        return [("hidden", "tx")]

    monkeypatch.setattr(flashnext, "_fused_ready", lambda lm, dtype: False)
    monkeypatch.setattr(flashnext, "_compute_dtype", lambda lm: mx.bfloat16)
    monkeypatch.setattr(flashnext, "_note_unfused", lambda lm, dtype: None)
    monkeypatch.setattr(verify, "native_chain_forward", fake)
    lm = SimpleNamespace(model=object())
    got = flashnext.chain_forward(lm, [mx.zeros((1, 2), dtype=mx.int32)], [object()])
    assert got == [("hidden", [], "tx")]
    assert seen["native"] is qwen4_first_module("language").Qwen4ExpBatchInvariantForward


def test_default_layer_does_not_depend_on_registry_order(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlx_vlm")
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.round_driver import layer as layer_mod

    flash = SimpleNamespace(args=SimpleNamespace(model_type="qwen4"))
    monkeypatch.setattr(flashnext, "is_flash_next", lambda m: m is flash)
    reg = layer_mod.REGISTRY
    monkeypatch.setattr(reg, "layers", tuple(reversed(reg.layers)))
    assert type(layer_mod.default_layer(flash)) is layer_mod.FlashNextLayer
