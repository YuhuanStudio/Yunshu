"""The packed Qwen3.5 layer's prompt step runs through the ANE FFN split guard when the model has a runtime
(YUNSHU_ANE_FFN_SPLIT=splash): the guard was written for the old single-request prefill and had no caller after the
round driver replaced it, so the setting installed (and calibrated) the split but never engaged it."""

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from types import SimpleNamespace  # noqa: E402

from yunshu_engine import ane_ffn_runtime  # noqa: E402
from yunshu_engine.arch.qwen35 import adapter, forward  # noqa: E402


def _prefill(captured=None):
    layer = SimpleNamespace(lm=object())
    seg = SimpleNamespace(cache=["cache"])
    return adapter._prefill(layer, None, seg, 0, 8, captured=captured)


def test_prompt_step_goes_through_the_guard_when_a_runtime_exists(monkeypatch):
    calls = []
    monkeypatch.setattr(
        forward, "lane_forward", lambda lm, seg, **kw: calls.append("fwd") or "h"
    )
    runtime = object()
    monkeypatch.setattr(ane_ffn_runtime, "runtime_of", lambda lm: runtime)

    def guarded(rt, cache, step):
        calls.append(("guard", rt is runtime, cache))
        return step()

    monkeypatch.setattr(ane_ffn_runtime, "guarded", guarded)
    assert _prefill() == "h"
    assert calls == [("guard", True, ["cache"]), "fwd"]


def test_prompt_step_without_a_runtime_is_the_plain_forward(monkeypatch):
    monkeypatch.setattr(forward, "lane_forward", lambda lm, seg, **kw: "h")
    monkeypatch.setattr(ane_ffn_runtime, "runtime_of", lambda lm: None)
    monkeypatch.setattr(
        ane_ffn_runtime, "guarded", lambda *a: pytest.fail("no runtime: no guard")
    )
    assert _prefill() == "h"


def test_a_rerun_after_an_ane_failure_restarts_the_hidden_capture(monkeypatch):
    def fwd(lm, seg, captured=None, **kw):
        captured.append("x")
        return "h"

    monkeypatch.setattr(forward, "lane_forward", fwd)
    monkeypatch.setattr(ane_ffn_runtime, "runtime_of", lambda lm: object())
    monkeypatch.setattr(
        ane_ffn_runtime, "guarded", lambda rt, c, step: (step(), step())[1]
    )
    captured = ["earlier"]  # a previous span's rows stay
    _prefill(captured)
    assert captured == ["earlier", "x"]
