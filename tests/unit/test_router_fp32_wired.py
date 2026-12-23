"""CPU: ``kernels.router_fp32`` imports, every load installs it on the model and its drafter, and a failed install is loud."""

import sys
import types

import pytest

from yunshu_engine import blocks, kernels, serving_kernels
from yunshu_engine.kernels import router_fp32


def _load(monkeypatch, installed):
    """``serving_kernels.install`` with everything but the router install replaced."""
    fakes = {
        (kernels, "sdpa_chunk"): {"install": lambda: None},
        (kernels, "moe_prefill"): {"certify_model": lambda model: {}},
        (blocks, "mlp_experts"): {
            "install": lambda model, short=True: {"fused_experts": 0, "refused": 0}
        },
    }
    for (package, name), attrs in fakes.items():
        fake = types.SimpleNamespace(**attrs)
        monkeypatch.setitem(sys.modules, f"{package.__name__}.{name}", fake)
        monkeypatch.setattr(package, name, fake, raising=False)
    monkeypatch.setattr(serving_kernels, "_report_grouped", lambda *a: None)
    plan = serving_kernels.ServingPlan.NONE
    monkeypatch.setattr(serving_kernels, "serving_plan", lambda *a: plan)
    monkeypatch.setitem(serving_kernels.ROUTES, plan, lambda setup: None)
    monkeypatch.setattr(router_fp32, "install", installed)
    model = types.SimpleNamespace(language_model="target")
    serving_kernels.install(
        model,
        {},
        drafter="drafter",
        draft_kind="mtp",
        spec_family=False,
        model_path="",
        tokenizer=None,
        hooks=types.SimpleNamespace(own_forward=False, split_label=None),
    )


def test_a_load_installs_the_fp32_router_on_model_and_drafter(monkeypatch):
    seen = []
    _load(monkeypatch, seen.append)
    assert seen == ["target", "drafter"]


def test_a_failed_install_fails_the_load(monkeypatch):
    def broken(model):
        raise RuntimeError("no router")

    with pytest.raises(RuntimeError, match="no router"):
        _load(monkeypatch, broken)
