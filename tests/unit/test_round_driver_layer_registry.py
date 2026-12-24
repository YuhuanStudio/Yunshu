"""Round-driver layer registry (M1 C1): ``select`` picks the right layer for the three CPU fixtures the driver
tests use (generic tiny, tiny Qwen3.5, tiny Flash-Next), and each ``supports`` agrees with the predicate the
driver and engine use today. Nothing in the driver calls the registry yet, so this is the only consumer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen35 import forward  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import build_layer  # noqa: E402

FLASH = registry.adapter("flash_next")
PACKED = registry.adapter("qwen3_5")
GENERIC = registry.adapter("generic")
DENSE = registry.adapter("dense")


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.fixture(scope="module")
def generic_lm():
    from tests.support.round_driver_generic_support import TinyLM

    return TinyLM()


@pytest.fixture(scope="module")
def packed_lm():
    # the tiny Qwen3.5 config only: no kernel install, so no process-global state leaks into other tests
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from scripts.research.phaseb_verify import tiny_config

    return LanguageModel(tiny_config())


@pytest.fixture(scope="module")
def flash_lm():
    from tests.support.round_driver_flashnext_support import make_tiny

    lm, _head = make_tiny()
    return lm


def test_select_picks_the_layer_for_each_fixture(generic_lm, packed_lm, flash_lm):
    assert type(build_layer(generic_lm)) is ComposedLayer
    assert build_layer(generic_lm).name in ("generic", "dense")
    assert build_layer(packed_lm).name == PACKED.name
    assert build_layer(flash_lm).name == FLASH.name


def test_select_unwraps_a_model_with_a_language_model(packed_lm):
    wrapper = SimpleNamespace(language_model=packed_lm)
    assert build_layer(wrapper).name == PACKED.name
    assert build_layer(wrapper).lm is packed_lm


def test_supports_agrees_with_the_existing_predicates(generic_lm, packed_lm, flash_lm):
    for lm in (generic_lm, packed_lm, flash_lm):
        assert PACKED.probe(lm) is forward.supports(lm)
        assert FLASH.probe(lm) is flashnext.is_flash_next(lm)
    # Flash-Next and packed claim disjoint models; generic is the fallback behind them in select order
    first_two = registry.adapters()[:2]
    assert [a.probe(flash_lm) for a in first_two] == [True, False]
    assert [a.probe(packed_lm) for a in first_two] == [False, True]
    assert [a.probe(generic_lm) for a in first_two] == [False, False]


def test_flash_next_probe_is_structural_not_the_model_type_string():
    """The probe reads the class the model comes from (the family's upstream language module), never ``args.model_type``."""
    cls = type("LanguageModel", (), {"__module__": "mlx_vlm.models.qwen4_exp.language"})
    lm = cls()
    assert FLASH.probe(lm) is flashnext.is_flash_next(lm) is True
    assert PACKED.probe(lm) is False
    # a config that names the family but a model of another class is not Flash-Next
    named = SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp_text"))
    assert FLASH.probe(named) is False


def test_generic_is_the_fallback_for_any_model(generic_lm):
    assert GENERIC.probe(generic_lm) is True
    assert GENERIC.probe(SimpleNamespace()) is True


def test_adapters_return_the_drivers_cache_and_logits(generic_lm, packed_lm, flash_lm):
    assert isinstance(build_layer(generic_lm).new_cache(), list)
    assert len(build_layer(packed_lm).new_cache()) == len(packed_lm.model.layers)
    # generic: the rows already are logits, so the adapter is the identity (driver.py _logits)
    rows = mx.zeros((2, 8))
    assert build_layer(generic_lm).logits(rows) is rows
    assert build_layer(flash_lm).lm is flash_lm


def test_declared_caps_match_the_census():
    assert PACKED.caps.slot_decode and not PACKED.caps.identity_logits
    assert FLASH.caps.lazy_head and not FLASH.caps.slot_decode
    assert GENERIC.caps.identity_logits and GENERIC.caps.ngram
    assert not GENERIC.caps.per_token_rows


def test_driver_builds_the_layer_its_flags_name(generic_lm, packed_lm, flash_lm):
    # M1 C2: the old flags build the same layer, and the layer sets the driver's head, batch and draft width
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.round_driver.generic import GenericBatch

    generic_driver = drv.RoundDriver(
        generic_lm, layer=ComposedLayer(GENERIC, generic_lm)
    )
    assert generic_driver.layer.name == "generic"
    assert isinstance(generic_driver.batch, GenericBatch)
    assert generic_driver.layer.caps.ngram and not generic_driver.layer.caps.slot_decode
    assert generic_driver.max_draft == 0 and generic_driver.head is None

    packed_driver = drv.RoundDriver(packed_lm, layer=build_layer(packed_lm))
    assert packed_driver.layer.name == PACKED.name
    assert not packed_driver.layer.caps.ngram and packed_driver.layer.caps.slot_decode
    assert packed_driver.max_draft == 7

    wrapper = SimpleNamespace(language_model=flash_lm)
    flash_driver = drv.RoundDriver(wrapper, layer=build_layer(wrapper))
    assert flash_driver.layer.name == FLASH.name
    assert flash_driver.layer.caps.lazy_head and flash_driver.max_draft == 1

    explicit = drv.RoundDriver(generic_lm, layer=ComposedLayer(GENERIC, generic_lm))
    assert explicit.layer.name == "generic" and isinstance(explicit.batch, GenericBatch)


def test_layer_arguments_are_checked(generic_lm, packed_lm):
    from yunshu_engine.round_driver import driver as drv

    with pytest.raises(ValueError, match="another language model"):
        drv.RoundDriver(packed_lm, layer=ComposedLayer(PACKED, generic_lm))
    with pytest.raises(TypeError):  # the layer is a required keyword: no bare driver
        drv.RoundDriver(packed_lm)


def test_drafters_contract_per_layer(generic_lm, packed_lm):
    plain = dict(
        drafter=None, dflash_drafter=None, plain_verify=False, kv_format="bf16"
    )
    assert (
        ComposedLayer(GENERIC, generic_lm).drafters(generic_lm, **plain).max_draft == 0
    )
    with pytest.raises(ValueError, match="generic layer"):
        ComposedLayer(GENERIC, generic_lm).drafters(
            generic_lm, **{**plain, "drafter": object()}
        )
    packed = ComposedLayer(PACKED, packed_lm).drafters(packed_lm, **plain)
    assert packed.head is None and packed.dflash is None and packed.max_draft == 7


def test_prefill_dispatches_to_each_family_forward(
    generic_lm, packed_lm, flash_lm, monkeypatch
):
    """C5: each adapter's ``prefill`` calls its family's own forward (the driver's old branches)."""
    from yunshu_engine.round_driver import generic

    calls: list[str] = []
    monkeypatch.setattr(
        forward, "lane_forward", lambda lm, seg, **kw: calls.append("lane") or "h"
    )
    monkeypatch.setattr(
        flashnext, "prefill", lambda lm, seg, **kw: calls.append("flash") or "h"
    )
    monkeypatch.setattr(
        generic,
        "prefill",
        lambda lm, row, s, e, only=None, split=False: calls.append("generic") or None,
    )
    seg = SimpleNamespace()
    row = SimpleNamespace()
    assert ComposedLayer(PACKED, packed_lm).prefill(row, seg, 0, 4) == "h"
    assert ComposedLayer(FLASH, flash_lm).prefill(row, seg, 0, 4) == "h"
    assert ComposedLayer(GENERIC, generic_lm).prefill(row, seg, 0, 4) is None
    assert calls == ["lane", "flash", "generic"]


def test_c6_caps_and_hooks_match_the_census(
    generic_lm, packed_lm, flash_lm, monkeypatch
):
    """C6: replay / lazy head / fn_trace caps, and the APC suffix and step hooks per layer."""
    monkeypatch.delenv("YUNSHU_JUMP_FORWARD", raising=False)
    assert PACKED.caps.replay  # the one layer whose tail does not depend on the cut
    assert not FLASH.caps.replay and not GENERIC.caps.replay
    assert PACKED.caps.lazy_head and FLASH.caps.lazy_head
    assert not GENERIC.caps.lazy_head
    assert FLASH.caps.fn_trace and not PACKED.caps.fn_trace
    assert not GENERIC.caps.fn_trace
    assert ComposedLayer(PACKED, packed_lm).apc_suffix() == ""
    assert ComposedLayer(FLASH, flash_lm).apc_suffix() == ""
    assert ComposedLayer(GENERIC, generic_lm).apc_suffix() == ":resume-rope-v2"
    monkeypatch.setenv("YUNSHU_JUMP_FORWARD", "1")
    assert (
        ComposedLayer(GENERIC, generic_lm).apc_suffix()
        == ":resume-rope-v2:jump-forward"
    )


def test_c7_release_cut_out_is_the_decode_set_method():
    from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
    from yunshu_engine.round_driver.generic import GenericBatch

    # M1 C7: the release path calls cut_out on the decode set; only packed layers take the slot cut-out
    assert callable(DecodeBatch.cut_out) and callable(GenericBatch.cut_out)
    assert not hasattr(DecodeBatch, "restore") and not hasattr(GenericBatch, "restore")
    assert PACKED.caps.slot_decode and not GENERIC.caps.slot_decode
    assert not FLASH.caps.slot_decode


def test_c8_driver_reads_only_layer_caps_and_hooks():
    """M1 C8: driver.py has no ``self.flash`` / ``self.generic`` (row-level ``row.generic`` is per-row state)."""
    # source-scan: structure guard, the driver reads layer caps and hooks and never names a layer kind (absence in source)
    import re
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "python/yunshu_engine/round_driver/driver.py"
    ).read_text()
    assert not re.search(r"self\.(flash|generic)\b", src)
    assert "generic_layer" not in src


def test_a_sibling_layer_keeps_the_init_kwargs_and_shares_the_bound_blocks(generic_lm):
    """The background driver's layer is built from the main layer's recipe: same init kwargs (the
    prefill-only admission room), the same bound blocks / installed model-call hooks (no second bind)."""
    room = lambda: 123  # noqa: E731
    main = ComposedLayer(GENERIC, generic_lm, prefill_only_room=room)
    aux = ComposedLayer(GENERIC, generic_lm, share_bound=main, **main.init_kw)
    assert main.init_kw == {"prefill_only_room": room} and aux.init_kw == main.init_kw
    assert aux.bound is main.bound and aux.native is main.native
    assert aux.native_mlp is main.native_mlp
