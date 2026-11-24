"""Uninstalling one patching module releases only the modules it owned."""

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
