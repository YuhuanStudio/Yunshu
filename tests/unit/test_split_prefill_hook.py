"""Split-invariant prefill is declared by the family through LoadHooks.install_split_prefill."""

from __future__ import annotations

from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import LoadHooks


def test_every_packed_spec_family_declares_its_split_prefill():
    seen = 0
    for entry in registry.ENTRIES:
        for model_type in registry.types_of(entry):
            if not registry.is_spec_model_type(model_type):
                continue
            hooks = registry.load_hooks({"model_type": model_type})
            if hooks.own_forward:
                continue  # an own-forward family configures itself in configure_serving
            seen += 1
            assert (
                type(hooks).install_split_prefill is not LoadHooks.install_split_prefill
            ), f"{model_type}: the packed layer would serve with unsplit prefill"
    assert seen


def test_the_default_hook_declares_no_split_prefill():
    assert LoadHooks().install_split_prefill(object()) is None
