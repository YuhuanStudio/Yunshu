"""bind() refuses an attention block whose native call differs from the module's own forward on a probe input (a skipped stage)."""

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from yunshu_engine.blocks import registry  # noqa: E402


class _Attn(nn.Module):
    """mlx-lm Attention shaped, with an optional output gate the plain block does not compute."""

    def __init__(self, gate=False):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.scale = 2, 2, 0.25
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.k_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16, bias=False)
        self.o_proj = nn.Linear(16, 16, bias=False)
        self.rope = nn.RoPE(8)
        if gate:
            self.g_proj = nn.Linear(16, 16, bias=False)
        self._gate = gate

    def __call__(self, x, mask=None, cache=None):
        from mlx_lm.models.base import scaled_dot_product_attention

        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, n, -1)
        if self._gate:
            out = out * mx.sigmoid(self.g_proj(x))
        return self.o_proj(out)


@pytest.fixture(autouse=True)
def _fresh():
    registry.reset_self_check_cache()


class _NormedAttn(_Attn):
    """A per-head norm applied to the attention output before o_proj: a stage the plain block skips."""

    def __init__(self):
        super().__init__()
        self.out_norm = nn.RMSNorm(8)

    def __call__(self, x, mask=None, cache=None):
        from mlx_lm.models.base import scaled_dot_product_attention

        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, 2, -1).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = self.out_norm(out.transpose(0, 2, 1, 3)).reshape(b, n, -1)
        return self.o_proj(out)


def test_the_rule_is_stated():
    assert registry.ATTENTION_CHECK_RTOL == 1e-3


def test_a_module_the_block_reproduces_binds():
    assert registry.bind("attention", "plain_gqa", _Attn(), {}, 0).kind == "plain_gqa"


def test_a_block_exception_is_refused_when_the_stock_projection_norm_runs():
    pytest.importorskip("mlx_vlm")
    from mlx_vlm.models.olmo2.config import ModelConfig
    from mlx_vlm.models.olmo2.language import Attention

    cfg = ModelConfig(
        model_type="olmo2",
        hidden_size=64,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
    )
    attn = Attention(cfg)
    x = mx.zeros((1, 5, 64))
    assert attn(x).shape == x.shape
    # OLMo norms the whole projection. The staged per-head norm throws, and
    # must not be installed as if the stock module needed unavailable state.
    with pytest.raises(
        registry.BindRefusedError, match="native failed where the module runs"
    ):
        registry.bind("attention", "qk_norm_gqa", attn, {}, 0)


def test_a_module_with_a_gate_the_block_skips_is_refused_and_counted():
    from yunshu_engine import fallbacks

    fallbacks.reset()
    with pytest.raises(registry.BindRefusedError):
        registry.bind("attention", "plain_gqa", _Attn(gate=True), {}, 0)
    assert fallbacks.counts()["plan_bind_refused"]["count"] == 1
    assert "attention:plain_gqa" in fallbacks.counts()["plan_bind_refused"]["first"]


def test_a_module_with_a_norm_the_block_skips_is_refused():
    with pytest.raises(registry.BindRefusedError):
        registry.bind("attention", "plain_gqa", _NormedAttn(), {}, 0)


def test_the_probe_runs_once_per_distinct_structure(monkeypatch):
    calls = []
    layers = [_Attn() for _ in range(6)]
    import yunshu_engine.blocks.attn_plain as plain

    original = plain.PlainGQA.native

    def counting(self, *a, **k):
        calls.append(1)
        return original(self, *a, **k)

    monkeypatch.setattr(plain.PlainGQA, "native", counting)
    for i, layer in enumerate(layers):
        registry.bind("attention", "plain_gqa", layer, {}, i)
    assert len(calls) == 1


def _lora_wrapped(attn):
    from yunshu_engine.round_driver.lora import RowLoRABank, RowLoRALinear

    # no adapter selected: the wrapper runs its base path
    bank = RowLoRABank.__new__(RowLoRABank)
    bank.current = None
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(
            attn, name, RowLoRALinear(getattr(attn, name), bank, f"layers.0.{name}")
        )
    return attn


def test_a_lora_wrapped_layer_still_binds_and_the_check_runs_on_its_base():
    from yunshu_engine import fallbacks

    fallbacks.reset()
    attn = _lora_wrapped(_Attn())
    assert registry.bind("attention", "plain_gqa", attn, {}, 0).kind == "plain_gqa"
    assert registry._CHECKED, "the self-check did not run"
    assert "plan_bind_check_skipped" not in fallbacks.counts()


def test_a_lora_wrapped_layer_with_a_skipped_stage_is_still_refused():
    with pytest.raises(registry.BindRefusedError):
        registry.bind("attention", "plain_gqa", _lora_wrapped(_Attn(gate=True)), {}, 0)


def test_an_opaque_wrapper_is_refused_by_name_and_counted_never_skipped():
    from yunshu_engine import fallbacks

    class Opaque(nn.Module):
        def __call__(self, x):
            return x

    attn = _Attn()
    attn.q_proj = Opaque()
    fallbacks.reset()
    with pytest.raises(registry.BindRefusedError):
        registry.bind("attention", "plain_gqa", attn, {}, 0)
    assert "Opaque" in fallbacks.counts()["plan_bind_refused"]["first"]


def test_a_module_that_cannot_be_called_bare_is_counted_as_a_skipped_check():
    from yunshu_engine import fallbacks

    class NeedsState(_Attn):
        def __call__(self, x, mask=None, cache=None, shared_kv=None):
            raise ValueError("needs shared kv")

    fallbacks.reset()
    registry.bind("attention", "plain_gqa", NeedsState(), {}, 0)
    assert fallbacks.counts()["plan_bind_check_skipped"]["count"] == 1


class _NeedsCacheOffset(_Attn):
    """mlx-vlm's Qwen3-Omni Thinker attention reads ``cache.offset`` unconditionally (a bare call with cache=None raised AttributeError and the
    check was skipped as plan_bind_check_skipped)."""

    def __call__(self, x, mask=None, cache=None):
        self.seen_offset = cache.offset
        return super().__call__(x, mask, cache)


def test_an_attention_that_reads_cache_offset_is_checked_with_an_empty_cache_not_skipped():
    from yunshu_engine import fallbacks

    fallbacks.reset()
    registry.bind("attention", "plain_gqa", _NeedsCacheOffset(), {}, 0)
    assert registry._CHECKED, "the self-check did not run"
    assert "plan_bind_check_skipped" not in fallbacks.counts()


def test_an_attention_that_reads_cache_offset_with_a_skipped_stage_is_refused():
    class Gated(_NeedsCacheOffset):
        def __init__(self):
            super().__init__(gate=True)

    with pytest.raises(registry.BindRefusedError):
        registry.bind("attention", "plain_gqa", Gated(), {}, 0)
