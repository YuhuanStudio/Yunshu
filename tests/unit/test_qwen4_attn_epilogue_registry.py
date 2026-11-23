"""The Flash-Next epilogue finds its forward class through the gdn_flavor registry, and the upstream base method by
module + qualified name (a same-named function elsewhere is not taken)."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen4.kernels import qwen4_attn_epilogue as epi  # noqa: E402
from yunshu_engine.kernels import gdn_flavor  # noqa: E402


class Base:
    def _attention(self):
        return "base"


class Forward(Base):
    def _qsa_attention(self):
        return "sparse"


class Other:
    def _attention(self):
        return "other"


def test_forward_class_comes_from_the_registered_verifier_names(monkeypatch):
    language = types.SimpleNamespace(Forward=Forward, Other=Other)
    monkeypatch.setitem(
        gdn_flavor._FLAVORS,
        "qwen4",
        gdn_flavor._Flavor("G", ("Missing", "Forward"), lambda sub="language": ()),
    )
    assert epi._forward_class(language) is Forward
    monkeypatch.setitem(
        gdn_flavor._FLAVORS,
        "qwen4",
        gdn_flavor._Flavor("G", ("Other",), lambda sub="language": ()),
    )
    with pytest.raises(RuntimeError, match="_qsa_attention"):
        epi._forward_class(language)


def test_dense_owner_is_the_base_defining_attention():
    assert epi._dense_owner(Forward) is Base


def test_upstream_unwraps_by_module_and_qualname():
    original = Base.__dict__["_attention"]
    decoy = Other.__dict__["_attention"]

    def make_wrapper(inner_a, inner_b):
        def wrapper(self):
            return inner_a(self), inner_b(self)

        return wrapper

    wrapper = make_wrapper(decoy, original)
    assert epi._upstream(wrapper, Base, "_attention") is original
    assert epi._upstream(original, Base, "_attention") is original
    assert epi._upstream(wrapper, Forward, "_attention") is wrapper
