"""MLP blocks (M4): the structure choice, and that each block's methods make the calls the layers made before M4.

CPU only: the MoE per-token call equality on the tiny sparse block runs on Metal (test_mlp_moe_metal.py)."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from yunshu_engine.blocks import mlp as blocks  # noqa: E402


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


class Dense(nn.Module):
    def __init__(self, d=8, h=16):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def __call__(self, x):
        from mlx_vlm.models.qwen3_5.language import swiglu

        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Routed(nn.Module):
    """A MoE-shaped block: what matters is that it is called once per segment."""

    def __init__(self):
        super().__init__()
        self.switch_mlp = nn.Linear(4, 4, bias=False)
        self.calls = []

    def __call__(self, x):
        self.calls.append(tuple(x.shape))
        return self.switch_mlp(x) * 2.0


def test_block_for_picks_by_structure_not_by_name():
    assert isinstance(blocks.block_for(Dense()), blocks.DenseMLP)
    assert isinstance(blocks.block_for(Routed()), blocks.RoutedMoE)
    # a module with a router and experts is routed whatever it is called
    assert isinstance(
        blocks.block_for(SimpleNamespace(gate=1, switch_mlp=2, shared_expert=3)),
        blocks.RoutedMoE,
    )
    assert blocks.routed(SimpleNamespace(switch_mlp=1)) and not blocks.routed(Dense())


@pytest.fixture
def swiglu_provider(monkeypatch):
    """The family's install hook registers the SwiGLU the dense block calls (no silent fallback)."""
    from mlx_vlm.models.qwen3_5.language import swiglu

    monkeypatch.setitem(blocks._PROVIDERS, "swiglu", swiglu)


def test_dense_packed_is_the_swiglu_of_the_projections(swiglu_provider):
    m = Dense()
    x = mx.arange(1 * 9 * 8, dtype=mx.float32).reshape(1, 9, 8) / 40
    spans = [(0, 3), (3, 4), (4, 9)]
    out = blocks.DenseMLP(m).packed(x, spans, [False, True, False])
    # the per-segment projections of the old forward._mlp dense branch, same bits as the module on each segment
    ref = mx.concatenate([m(x[:, s:e]) for s, e in spans], axis=1)
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_routed_packed_runs_each_segment_on_its_own_rows():
    m = Routed()
    x = mx.arange(1 * 9 * 4, dtype=mx.float32).reshape(1, 9, 4) / 10
    spans = [(0, 3), (3, 4), (4, 9)]
    out = blocks.RoutedMoE(m).packed(x, spans, [False, True, False])
    assert m.calls == [(1, 3, 4), (1, 1, 4), (1, 5, 4)]
    assert mx.array_equal(out, mx.concatenate([m(x[:, s:e]) for s, e in spans], axis=1))


def test_routed_single_span_is_the_flat_call():
    m = Routed()
    x = mx.arange(1 * 6 * 4, dtype=mx.float32).reshape(1, 6, 4) / 10
    out = blocks.RoutedMoE(m).packed(x, [(0, 6)], [False])
    assert mx.array_equal(out, m(x))


class Verifier:
    def __init__(self):
        self.calls = []

    def _feed_forward(self, mlp, x):
        self.calls.append((mlp, tuple(x.shape)))
        return x * 3


@pytest.mark.parametrize("mlp", [Dense(), Routed()], ids=["dense", "routed"])
def test_verified_is_the_verifier_feed_forward(monkeypatch, mlp):
    monkeypatch.delitem(blocks._PROVIDERS, "routed_rows", raising=False)
    v = Verifier()
    x = mx.ones((1, 2, 8 if isinstance(mlp, Dense) else 4))
    out = blocks.block_for(mlp).verified(v, x)
    assert v.calls == [(mlp, tuple(x.shape))]
    assert mx.array_equal(out, x * 3)


@pytest.mark.parametrize("mlp", [Dense(), Routed()], ids=["dense", "routed"])
def test_fused_attempt_calls_the_moe_entry_for_every_layer(monkeypatch, mlp):
    # a dense layer has no fused MoE, but its plan check still runs (and records) as it always did
    seen = []
    monkeypatch.setitem(
        blocks._PROVIDERS, "fused_moe", lambda m, x: seen.append(m) or None
    )
    x = mx.ones((2, 8))
    assert blocks.block_for(mlp).fused(x) is None
    assert seen == [mlp]


def test_streamed_experts_take_the_fused_path_too(monkeypatch):
    """A streamed switch calls the same fused entry as a resident one (the kernel reads the arena by slot)."""
    from yunshu_engine.expert_stream import StreamedSwitch

    called = []
    monkeypatch.setattr(
        blocks, "_fused", lambda mlp, x: called.append(1) or ("grouped", ())
    )
    plain = SimpleNamespace(switch_mlp=object())
    assert blocks.block_for(plain).fused(None) == ("grouped", ())
    streamed = SimpleNamespace(switch_mlp=StreamedSwitch(object(), None))
    block = blocks.block_for(streamed)
    assert block.streamed and block.fused(None) == ("grouped", ())
    assert called == [1, 1]


def test_layer_mlps_build_once_and_follow_a_swapped_module():
    from types import SimpleNamespace

    layers = [SimpleNamespace(mlp=Dense()), SimpleNamespace(mlp=Routed())]
    lm = SimpleNamespace(model=SimpleNamespace(layers=layers))
    bound = blocks.layer_mlps(lm)
    assert blocks.layer_mlps(lm) is bound
    first = bound.current(layers)[0]
    assert isinstance(first, blocks.DenseMLP) and bound.current(layers)[0] is first
    assert isinstance(bound.current(layers)[1], blocks.RoutedMoE)
    # a swapped-in module: the block is rebuilt for it, never reused
    layers[0].mlp = Dense()
    again = bound.current(layers)[0]
    assert again is not first and again.mlp is layers[0].mlp


def test_layer_mlps_do_not_keep_the_language_model_alive():
    """HWV-4: a process-level table of MLP blocks held a stopped engine's weights (49 GiB); the blocks live on the model."""
    import gc
    import weakref

    class LM:
        pass

    lm = LM()
    lm.model = SimpleNamespace(layers=[SimpleNamespace(mlp=Dense())])
    blocks.layer_mlps(lm)
    ref = weakref.ref(lm)
    del lm
    gc.collect()
    assert ref() is None


def test_submit_points_match_the_rule():
    from yunshu_engine.arch.qwen35 import tree_verify as tv

    for n in (1, 2, 5, 64):
        want = {i for i in range(n) if (i == 0 or (i + 1) % 4 == 0) and i + 1 < n}
        assert tv.submit_points(n) == want
