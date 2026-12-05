"""P-3: kernels read the plan-derived split bit (blocks.span.split_active), set by the prefill / tail scopes; the global
``split_enabled() and in_prefill*()`` predicates are gone from the kernel sites."""

from yunshu_engine.blocks import span
from yunshu_engine.kernels import gdn_prefill


def test_the_body_of_a_split_segment_sees_math_and_projection_bits():
    assert not gdn_prefill.split_math() and not gdn_prefill.split_projection()
    with gdn_prefill.prefill_scope(True):
        assert gdn_prefill.split_math() and gdn_prefill.split_projection()
    assert not gdn_prefill.split_math()


def test_the_tail_keeps_the_math_bit_but_not_the_projection_bit():
    with gdn_prefill.tail_scope(True):
        assert gdn_prefill.split_math() and not gdn_prefill.split_projection()


def test_a_segment_that_is_not_split_sets_no_bit():
    with gdn_prefill.prefill_scope(False):
        assert gdn_prefill.in_prefill() and not span.split_active()
    with gdn_prefill.tail_scope(False):
        assert gdn_prefill.in_tail() and not span.split_active()


def test_the_global_split_switch_is_gone():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
    bad = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if re.search(r"\b(split_enabled|configure_split|enable_split)\b", p.read_text())
    ]
    assert not bad, bad


def test_the_owned_gdn_reads_the_segment_bit_once_and_counts_the_head_dim_fallback():
    """The owned GDN body runs only in a segment stamped split-invariant (it reads the bit once at its entry); a call outside one is
    the model's own forward. The head-dim-64 norm-scale fallback is counted in the body and nowhere else."""
    from yunshu_engine import fallbacks
    from yunshu_engine.blocks import gdn_split

    class _Fake:
        def _normalize_qk(self, q, k):
            return q, k

    class _Q:
        ndim = 4
        dtype = "float16"
        shape = (1, 4, 2, 64)

    class _Base:
        def __call__(self, inputs, mask=None, cache=None, **kw):
            return "model-own"

    owned_cls = type("G", (gdn_split.SplitPrefillGDN, _Base), {})
    fallbacks.reset()
    # not split: super().__call__ (inputs never inspected)
    assert owned_cls()(object()) == "model-own"
    assert "gdn_norm_scale_head_dim" not in fallbacks.counts()
    gdn_split.normalize_qk(_Fake(), _Q(), _Q())
    assert "gdn_norm_scale_head_dim" in fallbacks.counts()
