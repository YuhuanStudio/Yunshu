"""The APC key of a row separates every cache layout that is not interchangeable (MS-005): rows that keep the MTP head's KV, the n-gram window
arithmetic, the model / processor identity, and the layer's own suffix never share a namespace; a DFlash row keeps the plain one (its ring is
request-local, not target KV)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine.round_driver.driver import RoundDriver


def _salt(*, dflash=None, suffix="", extra=0, drafting=False, ngram=False):
    me = SimpleNamespace(
        dflash=dflash,
        head=None,
        plan=SimpleNamespace(gdn_kernel_id=lambda **_: "gdn"),
        layer=SimpleNamespace(apc_suffix=lambda: suffix),
    )
    return RoundDriver.apc_salt(me, extra, drafting, ngram)


def test_a_drafting_mtp_row_has_its_own_namespace():
    assert _salt(drafting=True) != _salt(drafting=False)


def test_a_dflash_row_keeps_the_plain_namespace():
    assert _salt(dflash=object(), drafting=True) == _salt(
        dflash=object(), drafting=False
    )


def test_ngram_model_identity_and_layer_suffix_each_separate_the_key():
    base = _salt()
    assert len({base, _salt(ngram=True), _salt(extra=7), _salt(suffix=":x")}) == 4


def test_a_dflash_lane_with_a_head_keeps_the_drafting_namespace():
    """dmtp: the head's KV rides in the entries, so a drafting row has its own key (a DFlash-only lane keeps the plain one)."""
    me = SimpleNamespace(
        dflash=object(),
        head=object(),
        plan=SimpleNamespace(gdn_kernel_id=lambda **_: "gdn"),
        layer=SimpleNamespace(apc_suffix=lambda: ""),
    )
    assert RoundDriver.apc_salt(me, 0, True) != RoundDriver.apc_salt(me, 0, False)


def test_only_a_head_whose_fp32_norms_were_narrowed_leaves_its_old_namespace():
    """Its K/V was stored in fp32 before; every other checkpoint keeps the entries it has on disk."""
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.kernels.norm_dtype import keep_input_dtype

    def salt(dtype, mark, drafting=True):
        drafter = nn.Sequential(nn.RMSNorm(8))
        drafter.layers[0].weight = drafter.layers[0].weight.astype(dtype)
        if mark:
            keep_input_dtype(drafter)
        me = SimpleNamespace(
            dflash=None,
            head=SimpleNamespace(drafter=drafter),
            plan=SimpleNamespace(gdn_kernel_id=lambda **_: "gdn"),
            layer=SimpleNamespace(apc_suffix=lambda: ""),
        )
        return RoundDriver.apc_salt(me, 0, drafting)

    assert salt(mx.bfloat16, True) == salt(mx.bfloat16, False) == _salt(drafting=True)
    assert salt(mx.float32, True) != salt(mx.float32, False)
    assert salt(mx.float32, True, drafting=False) == _salt(drafting=False)


def test_a_target_whose_fp32_norms_were_narrowed_leaves_its_old_namespace():
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.kernels.norm_dtype import keep_input_dtype

    def salt(mark):
        lm = nn.Sequential(nn.RMSNorm(8))
        lm.layers[0].weight = lm.layers[0].weight.astype(mx.float32)
        if mark:
            keep_input_dtype(lm)
        me = SimpleNamespace(
            lm=lm,
            dflash=None,
            head=None,
            plan=SimpleNamespace(gdn_kernel_id=lambda **_: "gdn"),
            layer=SimpleNamespace(apc_suffix=lambda: ""),
        )
        return RoundDriver.apc_salt(me, 0, False)

    with mx.stream(mx.cpu):
        assert salt(True) != salt(False)
