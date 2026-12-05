"""PlainGQA.native / BlockedAttention: bit-equal to the model's own attention forward (CPU float32, real mlx-lm classes)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import llama, qwen2  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402

from yunshu_engine.blocks import native  # noqa: E402
from yunshu_engine.blocks.attn_plain import PlainGQA  # noqa: E402
from yunshu_engine.blocks.bind import BoundBlocks, BoundLayer  # noqa: E402

COMMON = dict(
    hidden_size=64,
    num_hidden_layers=1,
    intermediate_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    rms_norm_eps=1e-5,
    vocab_size=64,
    max_position_embeddings=512,
)
BUILDERS = {
    "llama": lambda: llama.Model(llama.ModelArgs(model_type="llama", **COMMON)),
    "qwen2": lambda: qwen2.Model(qwen2.ModelArgs(model_type="qwen2", **COMMON)),
}


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny(name: str):
    mx.random.seed(1)
    model = BUILDERS[name]()
    mx.eval(model.parameters())
    return model.model.layers[0].self_attn


def rand(n: int, seed: int):
    mx.random.seed(seed)
    return mx.random.normal((1, n, 64))


def both(attn, prefix_n: int, n: int):
    """Run the module and the block on separate caches with the same history."""
    ca, cb = KVCache(), KVCache()
    if prefix_n:
        p = rand(prefix_n, 5)
        attn(p, mask="causal", cache=ca)
        attn(p, mask="causal", cache=cb)
    x = rand(n, 9)
    mask = None if n == 1 else "causal"
    block = PlainGQA.bind(attn, None, 0)
    own = attn(x, mask=mask, cache=ca)
    got = block.native(x, mask, cb)
    mx.eval(own, got, ca.keys, cb.keys)
    return own, got, ca, cb


@pytest.mark.parametrize("name", ["llama", "qwen2"])
@pytest.mark.parametrize("prefix_n,n", [(0, 1), (0, 7), (5, 7), (5, 1)])
def test_native_is_bit_equal_to_the_module(name, prefix_n, n):
    own, got, ca, cb = both(tiny(name), prefix_n, n)
    assert own.shape == got.shape
    assert mx.array_equal(own, got).item()
    assert ca.offset == cb.offset
    m = ca.offset
    assert mx.array_equal(ca.keys[..., :m, :], cb.keys[..., :m, :]).item()
    assert mx.array_equal(ca.values[..., :m, :], cb.values[..., :m, :]).item()


def test_blocked_attention_delegates_and_forwards_attributes():
    attn = tiny("llama")
    bound = BoundBlocks((BoundLayer(0, PlainGQA.bind(attn, None, 0)),))
    wrapper = native.BlockedAttention(attn, bound, 0)
    assert wrapper.n_heads == attn.n_heads and wrapper.scale == attn.scale
    ca, cb = KVCache(), KVCache()
    x = rand(7, 3)
    own = attn(x, mask="causal", cache=ca)
    got = wrapper(x, "causal", cb)
    mx.eval(own, got)
    assert mx.array_equal(own, got).item()
    # same parameter names as the original (no weight copies, no renamed children)
    assert {k for k, _ in tree_flatten(wrapper.parameters())} == {
        k for k, _ in tree_flatten(attn.parameters())
    }


def test_blocked_attention_without_a_block_runs_the_module():
    attn = tiny("qwen2")
    wrapper = native.BlockedAttention(attn, BoundBlocks(), 0)
    x = rand(3, 4)
    own = attn(x, mask="causal", cache=KVCache())
    got = wrapper(x, "causal", KVCache())
    assert mx.array_equal(own, got).item()


def test_install_swaps_bound_layers_and_restore_undoes_it():
    attns = [tiny("llama"), tiny("llama")]
    layers = [SimpleNamespace(self_attn=a) for a in attns]
    bound = BoundBlocks(
        (BoundLayer(0, PlainGQA.bind(attns[0], None, 0)), BoundLayer(1, None))
    )
    handle = native.install(layers, bound)
    assert isinstance(layers[0].self_attn, native.BlockedAttention)
    assert layers[1].self_attn is attns[1]  # unbound layer untouched
    assert handle.count == 1
    handle.restore()
    assert layers[0].self_attn is attns[0]
    handle.restore()  # idempotent
    assert layers[0].self_attn is attns[0]


def test_a_bound_call_is_counted_and_an_unbound_one_is_not():
    from types import SimpleNamespace

    from yunshu_engine import engagement
    from yunshu_engine.blocks.native import BlockedAttention

    class Plain:
        kind = "plain_gqa"

        def native(self, x, mask=None, cache=None):
            return x

    import mlx.nn as nn

    module = nn.Module()
    bound = SimpleNamespace(attention=lambda i: Plain())
    engagement.reset()
    assert BlockedAttention(module, bound, 0)("x") == "x"
    assert engagement.snapshot()["plain_gqa_native"]["count"] == 1
    engagement.reset()

    class Own(nn.Module):
        def __call__(self, x, mask=None, cache=None):
            return "own"

    unbound = SimpleNamespace(attention=lambda i: None)
    assert BlockedAttention(Own(), unbound, 0)("x") == "own"
    assert "plain_gqa_native" not in engagement.snapshot()


# ---- DenseMLP.native / BlockedMLP (MODM M1) ----


def tiny_mlp(name: str):
    mx.random.seed(2)
    model = BUILDERS[name]()
    mx.eval(model.parameters())
    return model.model.layers[0].mlp


@pytest.fixture
def swiglu_provider(monkeypatch):
    """A registered SwiGLU that is NOT the module's arithmetic: native must never call it."""
    from yunshu_engine.blocks import mlp as mlp_blocks

    def other(gate, up):
        return gate * up

    monkeypatch.setitem(mlp_blocks._PROVIDERS, "swiglu", other)


@pytest.mark.parametrize("name", ["llama", "qwen2"])
@pytest.mark.parametrize("n", [1, 7, 64])
def test_mlp_native_is_bit_equal_to_the_module(name, n, swiglu_provider):
    from yunshu_engine.blocks.mlp import DenseMLP

    mlp = tiny_mlp(name)
    x = rand(n, 11)
    own = mlp(x)
    got = DenseMLP.bind(mlp, None, 0).native(x)
    mx.eval(own, got)
    assert own.shape == got.shape
    assert mx.array_equal(own, got).item()


def test_blocked_mlp_delegates_forwards_attributes_and_keeps_names():
    from yunshu_engine.blocks.mlp import DenseMLP

    mlp = tiny_mlp("llama")
    bound = BoundBlocks((BoundLayer(0, None, DenseMLP.bind(mlp, None, 0)),))
    wrapper = native.BlockedMLP(mlp, bound, 0)
    x = rand(7, 3)
    own = mlp(x)
    got = wrapper(x)
    mx.eval(own, got)
    assert mx.array_equal(own, got).item()
    assert wrapper.gate_proj is mlp.gate_proj
    assert {k for k, _ in tree_flatten(wrapper.parameters())} == {
        k for k, _ in tree_flatten(mlp.parameters())
    }


def test_blocked_mlp_without_a_block_runs_the_module():
    mlp = tiny_mlp("qwen2")
    wrapper = native.BlockedMLP(mlp, BoundBlocks(), 0)
    x = rand(3, 4)
    assert mx.array_equal(mlp(x), wrapper(x)).item()


def test_install_mlp_swaps_bound_layers_and_restore_undoes_it():
    from yunshu_engine.blocks.mlp import DenseMLP

    mlps = [tiny_mlp("llama"), tiny_mlp("llama")]
    layers = [SimpleNamespace(mlp=m) for m in mlps]
    bound = BoundBlocks(
        (BoundLayer(0, None, DenseMLP.bind(mlps[0], None, 0)), BoundLayer(1, None))
    )
    handle = native.install_mlp(layers, bound)
    assert isinstance(layers[0].mlp, native.BlockedMLP)
    assert layers[1].mlp is mlps[1]
    assert handle.count == 1
    handle.restore()
    assert layers[0].mlp is mlps[0]
    handle.restore()
    assert layers[0].mlp is mlps[0]


def test_the_wrapper_reads_the_modules_plain_attributes_without_a_getattr_call():
    import mlx.nn as nn

    from yunshu_engine.blocks.native import BlockedAttention

    class Own(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 4
            self.scale = 0.5

    wrapper = BlockedAttention(Own(), None, 0)
    assert wrapper.__dict__["n_heads"] == 4 and wrapper.__dict__["scale"] == 0.5


def test_unwrap_returns_the_original_module():
    import mlx.nn as nn

    from yunshu_engine.blocks.native import BlockedAttention, unwrap

    class Own(nn.Module):
        def __call__(self, x, mask=None, cache=None):
            return x

    own = Own()
    assert unwrap(BlockedAttention(own, None, 0)) is own
    assert unwrap(own) is own


def test_a_layer_bound_twice_wraps_the_model_module_not_the_first_wrapper():
    """batch_runner builds a second ComposedLayer on the same model: the second install must not wrap the first wrapper (the
    decode loop unwraps one level, so a wrapper of a wrapper left every projection read on a Python __getattr__)."""
    from yunshu_engine.blocks.bind import _modules, unwrapped

    attn = tiny("llama")
    layers = [SimpleNamespace(self_attn=attn, mlp=None)]
    bound = BoundBlocks((BoundLayer(0, PlainGQA.bind(attn, None, 0)),))
    native.install(layers, bound)
    second = native.install(layers, bound)
    outer = layers[0].self_attn
    assert isinstance(outer, native.BlockedAttention)
    assert outer.__dict__["_wrapped"] is attn
    assert native.unwrap(outer) is attn and unwrapped(outer) is attn
    assert _modules(layers[0])["attention"] is attn  # a bind reads the model's module
    second.restore()
    # whatever order handles restore in, the model's own module comes back
    assert layers[0].self_attn is attn


def test_a_child_written_after_the_wrap_reaches_the_wrapped_module():
    """Per-request LoRA sets RowLoRALinear on the wrapper (the module model.named_modules() walks): the block reads the wrapped
    module's children, so the write must land on both."""
    attn = tiny("llama")
    layers = [SimpleNamespace(self_attn=attn, mlp=None)]
    native.install(layers, BoundBlocks((BoundLayer(0, PlainGQA.bind(attn, None, 0)),)))
    wrapper = layers[0].self_attn
    marker = type(attn.q_proj)(2, 2)
    wrapper.q_proj = marker
    assert attn.q_proj is marker and wrapper.q_proj is marker
    sentinel = mx.ones((2,))
    wrapper["sinks"] = sentinel  # a direct parameter written by model.update
    assert attn["sinks"] is sentinel


def _gemma4_mlp():
    from mlx_vlm.models.gemma4 import language as lang
    from mlx_vlm.models.gemma4.config import TextConfig

    mx.random.seed(5)
    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        vocab_size=32,
    )
    mlp = lang.MLP(cfg, 0)
    mx.eval(mlp.parameters())
    return mlp


@pytest.mark.parametrize("n", [1, 7, 64])
def test_geglu_native_is_bit_equal_to_the_gemma4_and_gemma3_modules(n):
    from mlx_lm.models import gemma3_text as g3

    from yunshu_engine.blocks.mlp import GegluDense

    mx.random.seed(6)
    args = g3.ModelArgs.from_dict(
        dict(
            model_type="gemma3_text",
            hidden_size=64,
            num_hidden_layers=1,
            intermediate_size=96,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=32,
        )
    )
    mlps = [_gemma4_mlp(), g3.MLP(args.hidden_size, args.intermediate_size)]
    mx.eval(mlps[1].parameters())
    for mlp in mlps:
        x = rand(n, 11)
        own = mlp(x)
        got = GegluDense.bind(mlp, None, 0).native(x)
        mx.eval(own, got)
        assert mx.array_equal(own, got).item()


def test_geglu_block_is_registered_and_the_dense_layer_still_refuses_it():
    from yunshu_engine.blocks import registry
    from yunshu_engine.round_driver import dense

    assert registry.get("mlp", "geglu_dense").kind == "geglu_dense"
    # unproven there: gemma stays on the generic layer
    assert not dense._executable("mlp", "geglu_dense")


def test_a_removed_child_is_removed_from_the_wrapped_module_too():
    attn = tiny("qwen2")
    wrapper = native.BlockedAttention(attn, BoundBlocks(), 0)
    assert "q_proj" in attn
    del wrapper.q_proj
    assert "q_proj" not in wrapper and "q_proj" not in attn


def test_every_attention_block_native_names_its_keywords():
    """BlockedAttention decides from ``block.native``'s signature whether a layer's keywords fit (else the model's own module runs). A ``**kw``
    catch-all on a block that delegates to a stricter call hides that: Qwen3-Omni passes ``position_embeddings``, qk_norm_gqa's catch-all let it
    through to StagedGQA.native, and every request failed with a TypeError (main bdc5084e6)."""
    import inspect

    from yunshu_engine.blocks import attn_plain, attn_qk_norm, attn_stages, attn_window

    for mod in (attn_plain, attn_qk_norm, attn_stages, attn_window):
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ != mod.__name__ or not callable(
                getattr(cls, "native", None)
            ):
                continue
            params = inspect.signature(cls.native).parameters.values()
            assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params), (
                f"{mod.__name__}.{name}.native takes **kwargs"
            )


def test_a_keyword_the_block_does_not_take_runs_the_modules_own_forward():
    from yunshu_engine.blocks.attn_qk_norm import QKNormGQA
    from yunshu_engine.blocks.native import _takes_keywords

    block = QKNormGQA.__new__(QKNormGQA)
    assert not _takes_keywords(block, {"position_embeddings": object()})
    assert _takes_keywords(block, {"position_ids": object()})
