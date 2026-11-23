"""Manifest <-> hooks contracts (``arch/interfaces.py``): every real arch satisfies them, and each rule fires on a breach."""

from __future__ import annotations

import pytest

from yunshu_engine.arch import interfaces as itf
from yunshu_engine.arch import manifest as mf
from yunshu_engine.arch import registry


def _manifest(**on: bool) -> dict[mf.Feature, mf.Support]:
    out = {f: mf.no("off") for f in mf.Feature}
    for name, value in on.items():
        out[mf.Feature(name)] = mf.yes() if value else mf.no("off")
    return out


@pytest.mark.parametrize("name", [e.name for e in registry.ENTRIES])
def test_every_arch_satisfies_every_rule(name: str) -> None:
    mod = registry.load(name)
    hooks = getattr(mod, "LOAD_HOOKS", mf.LoadHooks)
    assert itf.check(name, mod.MANIFEST, hooks) == []


class _Split(mf.LoadHooks):
    def install_split_prefill(self, lm):
        return "x"


class _Own(mf.LoadHooks):
    own_forward = True


class _OwnFull(mf.LoadHooks):
    own_forward = True

    def configure_serving(self, lm, drafter, block):
        return None, block

    def wants_round_driver(self, lm):
        return True


class _Verifier(mf.LoadHooks):
    def exact_speculative_verifier(self):
        return object()


class _Head(mf.LoadHooks):
    def load_draft_head(self, config, model_path):
        return object()


def _fired(manifest, hooks) -> set[str]:
    return {line.split(": ")[1] for line in itf.check("x", manifest, hooks)}


def test_a_split_hook_without_the_feature_and_the_feature_without_the_hook_both_fail() -> (
    None
):
    assert _fired(_manifest(), _Split) == {"split-prefill-hook"}
    assert _fired(_manifest(split_invariant_prefill=True), mf.LoadHooks) == {
        "split-prefill-hook"
    }
    assert _fired(_manifest(split_invariant_prefill=True), _Split) == set()


def test_own_forward_needs_configure_serving_and_the_driver_declaration() -> None:
    assert _fired(_manifest(), _Own) == {"own-forward-serving", "own-forward-driver"}
    assert _fired(_manifest(), _OwnFull) == set()


def test_a_verifier_or_draft_head_needs_the_spec_feature() -> None:
    assert _fired(_manifest(), _Verifier) == {"verifier-needs-spec"}
    assert _fired(_manifest(spec_dflash=True), _Verifier) == set()
    assert _fired(_manifest(spec_dflash=True), _Head) == {"draft-head-needs-mtp"}
    assert _fired(_manifest(spec_mtp=True), _Head) == set()
