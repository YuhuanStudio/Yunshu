"""Flash-Next engages split-invariant prefill (NAX atoms, chunked GDN, prompt-row scopes) when its projections are lane."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_vlm")
import mlx.core as mx  # noqa: E402

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4 import hooks as q4hooks  # noqa: E402
from yunshu_engine.arch.qwen4 import mtp as q4mtp  # noqa: E402
from yunshu_engine.kernels import gdn_prefill, nax_prefill  # noqa: E402


@pytest.fixture(autouse=True)
def _restore():
    saved = dict(gdn_prefill._STATE)
    yield
    gdn_prefill._STATE.clear()
    gdn_prefill._STATE.update(saved)


def _lm():
    return SimpleNamespace(model=SimpleNamespace(layers=[]))


def _wire(monkeypatch, *, lane: bool, nax: bool):
    from yunshu_engine.kernels import nax_raw

    calls: list = []
    monkeypatch.setattr(q4hooks, "ENGAGE_SPLIT_PREFILL", True)
    monkeypatch.setattr(
        q4mtp,
        "configure_lane",
        lambda lm, d, b: ({"lane_linear": 40} if lane else {}, 2),
    )
    from yunshu_engine.arch.qwen35.kernels.omlx_q4 import qwen35_gdn_prework as q4gdn

    monkeypatch.setattr(q4gdn, "apply_qwen35_gdn_prework_patch", lambda: True)
    monkeypatch.setattr(nax_prefill, "enable", lambda: calls.append("nax") or nax)
    monkeypatch.setattr(
        gdn_prefill, "install", lambda **kw: calls.append(("gdn_install", kw)) or True
    )
    monkeypatch.setattr(
        gdn_prefill, "install_split_hooks", lambda lm, cls: calls.append("hooks")
    )
    monkeypatch.setattr(
        gdn_prefill, "configure_split", lambda on, **kw: calls.append(("split", on, kw))
    )
    monkeypatch.setattr(
        nax_raw, "install", lambda modules: calls.append("nax_raw") or {"nax_raw": 7}
    )
    return calls


@pytest.mark.parametrize("lane", [True, False])
def test_nax_engages_split_prefill_with_or_without_lane_projections(
    monkeypatch, lane
) -> None:
    calls = _wire(monkeypatch, lane=lane, nax=True)
    kernels, block = q4hooks.Qwen4Hooks().configure_serving(_lm(), None, None)
    assert calls == [
        "nax",
        ("gdn_install", {"chunked": False, "family": "qwen4"}),
        "hooks",
        ("split", True, {"apc_aligned": False, "family": "qwen4"}),
        "nax_raw",
    ]
    assert kernels["split_prefill"] == "split64-fn-v1-partial" and block == 2


def test_flash_next_installs_the_q4_gdn_prework_patch(monkeypatch) -> None:
    _wire(monkeypatch, lane=False, nax=False)
    kernels, _ = q4hooks.Qwen4Hooks().configure_serving(_lm(), None, None)
    assert kernels["gdn_q4_prework"] is True


def test_without_nax_prefill_stays_stock(monkeypatch) -> None:
    calls = _wire(monkeypatch, lane=False, nax=False)
    kernels, _ = q4hooks.Qwen4Hooks().configure_serving(_lm(), None, None)
    assert calls == ["nax"] and "split_prefill" not in kernels


def test_span_scope_is_a_noop_until_split_is_engaged() -> None:
    gdn_prefill._STATE.update(enabled=True, split=False)
    with flashnext._span_scope(5):
        assert not gdn_prefill.in_prefill_math()


def test_span_scope_picks_the_tail_or_the_prefill_scope_by_rows() -> None:
    gdn_prefill._STATE.update(enabled=True, split=True)
    with flashnext._span_scope(flashnext.TAIL_ROWS):
        assert gdn_prefill.in_tail() and not gdn_prefill.in_prefill()
    with flashnext._span_scope(flashnext.TAIL_ROWS + 1):
        assert gdn_prefill.in_prefill() and not gdn_prefill.in_tail()
    assert not gdn_prefill.in_prefill_math()


def _seg(n, embeds=False):
    return SimpleNamespace(
        tokens=mx.arange(n, dtype=mx.int32),
        embeds=mx.zeros((n, 4)) if embeds else None,
        position_ids=mx.zeros((3, n), dtype=mx.int64) if embeds else None,
        cache=["c"],
    )


class _Model:
    layers = [object()]

    def __init__(self, calls):
        self.calls = calls

    def __call__(
        self, inputs, cache=None, capture_layer_ids=None, hidden_sink=None, **kw
    ):
        self.calls.append(
            (
                "model",
                tuple(inputs.shape),
                gdn_prefill.in_tail(),
                gdn_prefill.in_prefill(),
            )
        )
        hidden_sink.append(mx.zeros((1, inputs.shape[1], 8)))


class _LM:
    def __init__(self):
        self.calls = []
        self.model = _Model(self.calls)
        self.args = SimpleNamespace(hc_count=4, hidden_size=8)

    def __call__(self, inputs, **kw):
        self.calls.append(
            (
                "call",
                tuple(inputs.shape),
                gdn_prefill.in_tail(),
                gdn_prefill.in_prefill(),
            )
        )
        return SimpleNamespace(hidden_states=[mx.zeros((1, inputs.shape[1], 8))])

    def _batch_invariant_decode(self, inputs, **kw):
        self.calls.append("decode_forward")
        return SimpleNamespace(hidden_states=[mx.zeros((1, 1, 8))])


def test_a_one_token_span_never_takes_the_decode_forward_in_split_mode() -> None:
    gdn_prefill._STATE.update(enabled=True, split=True)
    lm = _LM()
    flashnext.prefill(lm, _seg(1, embeds=True))
    assert "decode_forward" not in lm.calls
    assert lm.calls == [
        ("model", (1, 1), True, False)
    ]  # the tail scope, the model's own prefill call


def test_a_plain_span_runs_inside_its_scope() -> None:
    gdn_prefill._STATE.update(enabled=True, split=True)
    lm = _LM()
    flashnext.prefill(lm, _seg(3))
    flashnext.prefill(lm, _seg(60))
    assert lm.calls == [("call", (1, 3), True, False), ("call", (1, 60), False, True)]


def test_without_split_a_one_token_media_span_keeps_the_decode_forward() -> None:
    gdn_prefill._STATE.update(enabled=True, split=False)
    lm = _LM()
    flashnext.prefill(lm, _seg(1, embeds=True))
    assert lm.calls == ["decode_forward"]


def test_the_partial_chain_is_not_the_manifest_split_install() -> None:
    """Declared off until hit == cold: the hooks do not override install_split_prefill and the manifest says no."""
    from yunshu_engine.arch import registry
    from yunshu_engine.arch.manifest import Feature, LoadHooks

    arch = registry.load("qwen4")
    assert arch.LOAD_HOOKS.install_split_prefill is LoadHooks.install_split_prefill
    support = arch.MANIFEST[Feature.SPLIT_INVARIANT_PREFILL]
    assert not support.supported and "not yet" in support.reason


def test_split_state_keeps_apc_checkpoints_unaligned_for_flashnext(monkeypatch) -> None:
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    gdn_prefill.configure_split(True, apc_aligned=False)
    assert gdn_prefill.split_enabled() and not gdn_prefill.apc_aligned()
    gdn_prefill.configure_split(True)
    assert gdn_prefill.apc_aligned()
    gdn_prefill.configure_split(False)
    assert not gdn_prefill.apc_aligned()


def test_split_prefill_is_off_by_default_on_flashnext(monkeypatch) -> None:
    calls = _wire(monkeypatch, lane=False, nax=True)
    monkeypatch.setattr(q4hooks, "ENGAGE_SPLIT_PREFILL", False)
    kernels, _ = q4hooks.Qwen4Hooks().configure_serving(_lm(), None, None)
    assert calls == [] and "split_prefill" not in kernels
