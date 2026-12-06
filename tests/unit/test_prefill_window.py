"""CPU checks of kernels.prefill_window: the class swap, the prompt-span threshold and the two-layers-in-flight order."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.kernels import prefill_window as pw


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def __call__(self, x, mask=None, cache=None):
        return self.lin(x) + x, (
            x,
            3,
        )  # a tuple with a non-array, as a shared-KV layer returns


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Layer() for _ in range(4)]


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Body()


@pytest.fixture
def lm():
    model = _LM()
    yield model
    pw.uninstall()


def test_install_swaps_once_and_uninstall_restores(lm):
    assert (
        pw.install(lm) == 3
    )  # the last layer's output is dead in a prompt span: never pushed
    assert pw.install(lm) == 0
    assert all(isinstance(layer, pw._Bounded) for layer in lm.model.layers[:3])
    assert not isinstance(lm.model.layers[3], pw._Bounded)
    assert type(lm.model.layers[0]).__name__ == "_Layer"
    pw.uninstall()
    assert not any(isinstance(layer, pw._Bounded) for layer in lm.model.layers)


def test_prompt_span_waits_for_previous_layer(lm, monkeypatch):
    pw.install(lm)
    log: list[tuple[str, int]] = []
    monkeypatch.setattr(pw.mx, "async_eval", lambda *a: log.append(("async", len(a))))
    monkeypatch.setattr(pw.mx, "eval", lambda *a: log.append(("eval", len(a))))
    x = mx.ones((1, pw.MIN_ROWS, 8))
    for layer in lm.model.layers:
        x = layer(x)[0]
    # layer 0 only submits; every later layer submits, then waits for the one before it
    assert [k for k, _ in log] == [
        "async",
        "async",
        "eval",
        "async",
        "eval",
    ]
    assert x.shape == (1, pw.MIN_ROWS, 8)


def test_decode_sized_calls_pass_through(lm, monkeypatch):
    pw.install(lm)
    calls: list = []
    monkeypatch.setattr(pw.mx, "async_eval", lambda *a: calls.append(a))
    x = mx.ones((1, pw.MIN_ROWS - 1, 8))
    for layer in lm.model.layers:
        x = layer(x)[0]
    assert calls == []


def test_first_layer_drops_the_previous_forwards_outputs(lm, monkeypatch):
    pw.install(lm)
    log: list[str] = []
    monkeypatch.setattr(pw.mx, "async_eval", lambda *a: log.append("async"))
    monkeypatch.setattr(pw.mx, "eval", lambda *a: log.append("eval"))
    x = mx.ones((1, pw.MIN_ROWS, 8))
    lm.model.layers[0](x)
    lm.model.layers[0](x)  # a new forward starts at layer 0: nothing to wait for
    assert log == ["async", "async"]


def test_window_push_ignores_non_arrays():
    w = pw.Window()
    w.push(None, 3)  # nothing to submit
    assert w._prev == []


def test_only_the_hidden_state_is_submitted(lm, monkeypatch):
    pw.install(lm)
    seen: list = []
    monkeypatch.setattr(pw.mx, "async_eval", lambda *a: seen.append(a))
    monkeypatch.setattr(pw.mx, "eval", lambda *a: None)
    lm.model.layers[0](mx.ones((1, pw.MIN_ROWS, 8)))
    assert (
        len(seen) == 1 and len(seen[0]) == 1
    )  # the tuple's cache slices are not evaluated


def test_the_swapped_call_keeps_the_layers_signature(lm):
    import inspect

    before = inspect.signature(type(lm.model.layers[0]).__call__)
    pw.install(lm)
    assert inspect.signature(type(lm.model.layers[0]).__call__) == before


def test_window_push_counts_engagement(monkeypatch):
    before = pw._cell[0]
    monkeypatch.setattr(pw.mx, "async_eval", lambda *a: None)
    pw.Window().push(mx.ones(2))
    assert pw._cell[0] == before + 1


def test_generic_hooks_cover_gemma4_layers_before_the_kv_shared_ones():
    from yunshu_engine.arch.generic.hooks import GenericHooks

    def lm(module, first):
        inner = type("M", (), {"first_kv_shared_layer_idx": first})()
        return type("LanguageModel", (), {"__module__": module, "model": inner})()

    hooks = GenericHooks()
    assert hooks.prefill_window_layers(lm("mlx_vlm.models.gemma4.language", 24)) == 24
    assert hooks.prefill_window_layers(lm("mlx_vlm.models.gemma3n.language", 20)) == 20
    assert (
        hooks.prefill_window_layers(lm("mlx_vlm.models.qwen3_vl.language", 24)) is None
    )
