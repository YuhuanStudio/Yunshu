"""Uninstalling one patching module releases only the modules it owned."""

import types

from yunshu_engine.blocks import owned


class _Base:
    pass


class _Other:
    pass


class _MixA:
    OWNED_BY = "a"


class _MixB:
    OWNED_BY = "b"


def test_release_restores_only_the_mixin_owned_modules():
    owned.release_all()
    a, b = type("A", (_Base,), {})(), type("B", (_Other,), {})()
    ca, cb = type(a), type(b)
    assert owned.own(a, _MixA) and owned.own(b, _MixB)
    assert owned.release("a") == 1
    assert type(a) is ca and owned.is_owned(b)
    assert owned.release("a") == 0
    assert owned.release_all() == 1
    assert type(b) is cb


def test_each_prefill_uninstall_releases_only_its_own_modules():
    from yunshu_engine.arch.qwen35.attn_split import SplitPrefillAttention
    from yunshu_engine.blocks.gdn_split import SplitPrefillGDN
    from yunshu_engine.kernels import attn_prefill, gdn_prefill

    owned.release_all()
    attn, gdn = type("Attn", (_Base,), {})(), type("Gdn", (_Other,), {})()
    owned.own(attn, SplitPrefillAttention)
    owned.own(gdn, SplitPrefillGDN)
    attn_prefill.uninstall()
    assert not owned.is_owned(attn) and owned.is_owned(gdn)
    owned.own(attn, SplitPrefillAttention)
    gdn_prefill.uninstall()
    assert owned.is_owned(attn) and not owned.is_owned(gdn)
    owned.release_all()


def test_binding_the_same_names_again_adds_no_class():
    """Every driver built on a model binds its methods again; a layer of classes each time grows without limit."""
    owned.release_all()
    namespace = {"_HELPER": 1}
    read = types.FunctionType((lambda self: _HELPER).__code__, namespace, "read")  # noqa: F821
    module = type("Child", (type("Attn", (_Base,), {"read": read}),), {})()
    stock = type(module)
    replacement, other = object(), object()
    owned.bind_globals(module, {"_HELPER": replacement})
    bound = type(module)
    assert bound is not stock and module.read() is replacement
    for _ in range(3):
        owned.bind_globals(module, {"_HELPER": replacement})
    assert type(module) is bound
    owned.bind_globals(module, {"_HELPER": other})  # a new value is bound
    assert module.read() is other and type(module) is bound  # in place
    owned.release_all()
    assert type(module) is stock


def test_the_window_helper_copy_is_one_per_upstream_function(monkeypatch):
    from yunshu_engine.kernels import window_rows

    monkeypatch.setitem(window_rows._STATE, "mx", object())
    helper = types.FunctionType((lambda: mx).__code__, {"mx": object()}, "helper")  # noqa: F821
    copy = window_rows._window_helper(helper)
    assert window_rows._window_helper(helper) is copy
    assert window_rows._window_helper(copy) is copy


def test_binding_one_model_again_leaves_the_other_models_binding_alone():
    """Two loaded models of one class each bind their own values: a private class is one module's."""
    owned.release_all()
    namespace = {"_HELPER": 1}
    read = types.FunctionType((lambda self: _HELPER).__code__, namespace, "read")  # noqa: F821
    parent = type("Attn", (_Base,), {"read": read})
    cls = type("Child", (parent,), {})
    a, b = cls(), cls()
    first, second, third = object(), object(), object()
    owned.bind_globals(a, {"_HELPER": first})
    owned.bind_globals(b, {"_HELPER": second})
    assert not (set(type(a).__mro__) & set(type(b).__mro__)) - set(cls.__mro__)
    owned.bind_globals(a, {"_HELPER": third})
    assert a.read() is third and b.read() is second
    assert super(type(a), a).read() is third and super(type(b), b).read() is second
    owned.release_all()
    assert type(a) is cls and type(b) is cls and a.read() == 1
