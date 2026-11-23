"""P-3: kernels read the plan-derived split bit (blocks.span.split_active), set by the prefill / tail scopes; the global
``split_enabled() and in_prefill*()`` predicates are gone from the kernel sites."""

from yunshu_engine.blocks import span
from yunshu_engine.kernels import gdn_prefill


def _split(monkeypatch, on: bool):
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: on)


def test_the_body_of_a_split_segment_sees_math_and_projection_bits(monkeypatch):
    _split(monkeypatch, True)
    assert not gdn_prefill.split_math() and not gdn_prefill.split_projection()
    with gdn_prefill.prefill_scope():
        assert gdn_prefill.split_math() and gdn_prefill.split_projection()
    assert not gdn_prefill.split_math()


def test_the_tail_keeps_the_math_bit_but_not_the_projection_bit(monkeypatch):
    _split(monkeypatch, True)
    with gdn_prefill.tail_scope():
        assert gdn_prefill.split_math() and not gdn_prefill.split_projection()


def test_without_split_mode_no_scope_sets_the_bit(monkeypatch):
    _split(monkeypatch, False)
    with gdn_prefill.prefill_scope():
        assert not span.split_active()
    with gdn_prefill.tail_scope():
        assert not span.split_active()


def test_no_kernel_site_asks_the_global_switch_together_with_a_scope_bit():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
    bad = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name != "gdn_prefill.py"
        and re.search(
            r"split_enabled\(\)\s+and\s+gdn_prefill\.in_prefill", p.read_text()
        )
    ]
    assert not bad, bad


def test_the_fused_gdn_gates_follow_the_segment_bit_alone(monkeypatch):
    """A segment stamped split-invariant by the plan takes the fused-kernel gates with no global switch and no prefill scope;
    the head-dim-64 norm-scale fallback is counted there and nowhere else."""
    from yunshu_engine import fallbacks

    class _Fake:
        def _normalize_qk(self, q, k):
            return q, k

    class _Q:
        ndim = 4
        dtype = "float16"
        shape = (1, 4, 2, 64)

    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: False)
    patched = {}
    monkeypatch.setattr(
        gdn_prefill._PATCHES,
        "setattr",
        lambda cls, name, fn: patched.setdefault(name, fn),
    )
    gdn_prefill.install_norm_scale(_Fake)
    normalize = patched["_normalize_qk"]
    fallbacks.reset()
    normalize(_Fake(), _Q(), _Q())
    assert "gdn_norm_scale_head_dim" not in fallbacks.counts()
    with span.split_scope(True):
        normalize(_Fake(), _Q(), _Q())
    assert "gdn_norm_scale_head_dim" in fallbacks.counts()


def test_the_generic_split_installs_follow_the_segment_bit_in_the_prefill_body(
    monkeypatch,
):
    """split_attn / split_ops / split_stock gate on split_projection(): the same truth table as the old in_prefill() in
    every state the generic layer enters (switch on; no scope, prefill body, tail), and the plan-stamped body too."""
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: True)
    assert not gdn_prefill.split_projection()
    with gdn_prefill.prefill_scope():
        assert gdn_prefill.in_prefill() and gdn_prefill.split_projection()
    with gdn_prefill.tail_scope():
        assert not gdn_prefill.in_prefill() and not gdn_prefill.split_projection()
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: False)
    with span.split_scope(
        True
    ):  # a segment the plan stamps: no global switch, no prefill scope
        assert gdn_prefill.split_projection() and not gdn_prefill.in_prefill()


def test_no_split_install_reads_the_prefill_scope_flag():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "python/yunshu_engine/kernels"
    for name in ("split_attn.py", "split_ops.py", "split_stock.py"):
        assert "in_prefill" not in (root / name).read_text(), name
