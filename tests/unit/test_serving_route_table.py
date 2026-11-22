"""The serving kernel route table: one installer per plan, dispatch through the table, today's plan choice pinned."""

import itertools
from types import SimpleNamespace

import pytest

from yunshu_engine import serving_kernels as sk

P = sk.ServingPlan


@pytest.mark.parametrize(
    ("own", "drafter", "spec", "plan"),
    [
        (o, d, s, P.OWN_FORWARD if o else (P.VERIFY_STACK if d or s else P.NONE))
        for o, d, s in itertools.product([False, True], repeat=3)
    ],
)
def test_plan_choice_is_pinned(own, drafter, spec, plan):
    assert sk.serving_plan(own, drafter, spec) is plan


def test_every_plan_has_exactly_one_route():
    assert set(sk.ROUTES) == set(P)


class _Hooks:
    own_forward = True
    family = "x"

    def __init__(self):
        self.calls = []

    def configure_serving(self, lm, drafter, block):
        self.calls.append("configure")
        return {"k": 1}, 7

    def install_split_prefill(self, lm):
        self.calls.append("split")
        return "lbl"


def _install(monkeypatch, hooks, **kw):
    from yunshu_engine.kernels import sdpa_chunk

    monkeypatch.setattr(sdpa_chunk, "install", lambda: None)
    model = SimpleNamespace(language_model=object())
    args = dict(
        drafter=None, draft_kind="", spec_family=False, model_path=None, tokenizer=None
    )
    args.update(kw)
    return sk.install(model, {}, hooks=hooks, **args)


def test_own_forward_dispatches_through_the_table(monkeypatch):
    h = _Hooks()
    # the variants block after the routes needs a GPU probe: stub it
    from yunshu_engine.kernels import gpu_probe, ragged_attention, variants

    monkeypatch.setattr(
        gpu_probe, "caps", lambda: SimpleNamespace(fingerprint=lambda: "d")
    )
    monkeypatch.setattr(ragged_attention, "tile_ready", lambda: False)
    monkeypatch.setattr(
        variants,
        "select",
        lambda caps, k: SimpleNamespace(describe=lambda: {}, id=lambda: "p"),
    )
    monkeypatch.setattr(variants, "count", lambda plan: None)
    kernels, block = _install(monkeypatch, h)
    assert h.calls == ["configure", "split"] and block == 7
    assert kernels["split_prefill"] == "lbl" and kernels["k"] == 1


def test_mutant_swapped_route_is_caught(monkeypatch):
    h = _Hooks()
    called = []
    monkeypatch.setitem(sk.ROUTES, P.OWN_FORWARD, lambda c: called.append("mut"))
    from yunshu_engine.kernels import gpu_probe

    monkeypatch.setattr(
        gpu_probe, "caps", lambda: (_ for _ in ()).throw(AssertionError("no kernels"))
    )
    kernels, block = _install(monkeypatch, h)
    assert called == ["mut"] and h.calls == [] and kernels is None
