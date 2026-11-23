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
    monkeypatch.setattr(
        q4mtp,
        "configure_lane",
        lambda lm, d, b: ({"lane_linear": 40} if lane else {}, 2),
    )
    from yunshu_engine.kernels.omlx_q4 import gdn_prework as q4gdn

    monkeypatch.setattr(q4gdn, "apply_qwen35_gdn_prework_patch", lambda: True)
    monkeypatch.setattr(nax_prefill, "enable", lambda: calls.append("nax") or nax)
    from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence

    monkeypatch.setattr(
        GDNWindowRecurrence,
        "install",
        staticmethod(lambda **kw: calls.append(("gdn_install", kw)) or True),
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
    hooks = q4hooks.Qwen4Hooks()
    kernels, block = hooks.configure_serving(_lm(), None, None)
    assert calls == [] and "split_prefill" not in kernels and block == 2
    assert hooks.install_split_prefill(_lm()) == "split64-fn-v1"
    assert calls == [
        "nax",
        ("gdn_install", {"chunked": False, "family": "qwen4"}),
        "hooks",
        ("split", True, {"family": "qwen4"}),
        "nax_raw",
    ]


def test_flash_next_installs_the_q4_gdn_prework_patch(monkeypatch) -> None:
    _wire(monkeypatch, lane=False, nax=False)
    kernels, _ = q4hooks.Qwen4Hooks().configure_serving(_lm(), None, None)
    assert kernels["gdn_q4_prework"] is True


def test_without_nax_prefill_stays_stock(monkeypatch) -> None:
    calls = _wire(monkeypatch, lane=False, nax=False)
    assert q4hooks.Qwen4Hooks().install_split_prefill(_lm()) is None
    assert calls == ["nax"]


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


def test_the_manifest_declares_the_split_install() -> None:
    """The manifest says yes exactly because the hooks override install_split_prefill (interfaces rule)."""
    from yunshu_engine.arch import registry
    from yunshu_engine.arch.manifest import Feature, LoadHooks

    arch = registry.load("qwen4")
    assert arch.LOAD_HOOKS.install_split_prefill is not LoadHooks.install_split_prefill
    assert arch.MANIFEST[Feature.SPLIT_INVARIANT_PREFILL].supported


def test_the_engine_installs_an_own_forward_family_split_prefill(monkeypatch) -> None:
    """serving_kernels.install calls the family's install_split_prefill after configure_serving and reports its label."""
    from yunshu_engine import serving_kernels

    seen: list = []

    class _Hooks:
        own_forward = True

        def configure_serving(self, lm, drafter, block):
            seen.append("configure")
            return {"a": 1}, block

        def install_split_prefill(self, lm):
            seen.append("split")
            return "lbl"

    hooks = _Hooks()
    model = SimpleNamespace(language_model=_lm())
    kernels, _ = serving_kernels.install(
        model,
        {},
        drafter=None,
        draft_kind="",
        spec_family=False,
        model_path="",
        tokenizer=None,
        hooks=hooks,
    )
    assert seen == ["configure", "split"]
    assert kernels["a"] == 1 and kernels["split_prefill"] == "lbl"
    assert (
        hooks.split_label == "lbl"
    )  # the engine's 64-aligned checkpoints follow this label alone


def test_a_family_without_the_hook_gets_no_split_chain(monkeypatch) -> None:
    """A family on the default LoadHooks reports no split_prefill and never reaches the shared split installers."""
    from yunshu_engine import serving_kernels
    from yunshu_engine.arch.manifest import LoadHooks

    calls = _wire(monkeypatch, lane=False, nax=True)

    class _Plain(LoadHooks):
        own_forward = True

    kernels, _ = serving_kernels.install(
        SimpleNamespace(language_model=_lm()),
        {},
        drafter=None,
        draft_kind="",
        spec_family=False,
        model_path="",
        tokenizer=None,
        hooks=_Plain(),
    )
    assert "split_prefill" not in (kernels or {})
    assert not any(c in ("hooks", "nax_raw") for c in calls)
    assert not any(isinstance(c, tuple) and c[0] == "split" for c in calls)


def test_the_generic_route_reports_its_split_label_to_the_engine() -> None:
    """The route that returns no kernels dict still tells the engine whether split-invariant prefill engaged."""
    from yunshu_engine import serving_kernels

    for label in ("generic-split", None):

        class _Hooks:
            own_forward = False

            def install_split_prefill(self, lm):
                return label

        hooks = _Hooks()
        serving_kernels.install(
            SimpleNamespace(language_model=_lm()),
            {},
            drafter=None,
            draft_kind="",
            spec_family=False,
            model_path="",
            tokenizer=None,
            hooks=hooks,
        )
        assert hooks.split_label == label
