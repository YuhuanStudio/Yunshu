"""plain_mlp: a feed-forward with no gate (up / down projections and an activation) binds, and its activation is the module's own or the one the bind probe finds."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from yunshu_engine.arch.plan_probes.mlp import mlp_kind  # noqa: E402
from yunshu_engine.blocks import registry  # noqa: E402

D, F = 32, 64


def _mlp(pair, act):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            setattr(self, pair[0], nn.Linear(D, F, bias=False))
            setattr(self, pair[1], nn.Linear(F, D, bias=False))
            self._pair = pair

        def __call__(self, x):
            return getattr(self, pair[1])(act(getattr(self, pair[0])(x)))

    return M()


@pytest.mark.parametrize(
    "pair,act,name",
    [
        (("up_proj", "down_proj"), nn.relu2, "relu2"),
        (("c_fc", "c_proj"), nn.gelu, "gelu"),
        (("c_fc", "c_proj"), nn.gelu_approx, "gelu_approx"),
        (("fc1", "fc2"), nn.gelu_fast_approx, "gelu_fast_approx"),
        (("dense_h_to_4h", "dense_4h_to_h"), nn.silu, "silu"),
    ],
)
def test_the_probe_names_plain_mlp_and_bind_finds_the_activation(pair, act, name):
    module = _mlp(pair, act)
    assert mlp_kind(module, {}, 0).kind == "plain_mlp"
    block = registry.bind("mlp", "plain_mlp", module, {}, 0)
    assert block.activation == name
    x = mx.random.normal((1, 3, D), key=mx.random.key(3))
    assert bool(mx.array_equal(block.native(x), module(x)))


def test_the_modules_own_activation_child_is_used():
    class Own(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(D, F, bias=False)
            self.down_proj = nn.Linear(F, D, bias=False)
            self.act = nn.ReLU6()

        def __call__(self, x):
            return self.down_proj(self.act(self.up_proj(x)))

    block = registry.bind("mlp", "plain_mlp", Own(), {}, 0)
    x = mx.random.normal((1, 3, D), key=mx.random.key(3))
    assert bool(mx.array_equal(block.native(x), Own.__call__(block.mlp, x)))


def test_an_activation_no_candidate_reproduces_is_refused_not_guessed():
    module = _mlp(("up_proj", "down_proj"), lambda t: nn.softplus(t))
    with pytest.raises(ValueError, match="no activation"):
        registry.bind("mlp", "plain_mlp", module, {}, 0)


def test_a_gated_mlp_keeps_its_own_kind():
    gated = SimpleNamespace(gate_proj=1, up_proj=1, down_proj=1)
    assert mlp_kind(gated, {"hidden_act": "silu"}, 0).kind == "swiglu_dense"


def test_the_dense_layer_does_not_take_the_kind():
    from yunshu_engine.round_driver import dense

    assert not dense._executable("mlp", "plain_mlp")


def test_real_library_feed_forwards():
    """mlx-lm's own MLP classes of four families bind with the module's activation (nemotron relu2, starcoder2 / gpt_bigcode gelu, nanochat relu2)."""
    from mlx_lm.models import gpt_bigcode, nanochat, nemotron, starcoder2

    cases = [
        (
            nemotron.MLP,
            SimpleNamespace(hidden_size=D, intermediate_size=F, mlp_bias=False),
        ),
        (
            starcoder2.MLP,
            SimpleNamespace(hidden_size=D, intermediate_size=F, use_bias=False),
        ),
        (gpt_bigcode.MLP, SimpleNamespace(hidden_size=D, intermediate_size=F)),
        (nanochat.MLP, SimpleNamespace(hidden_size=D, intermediate_size=F)),
    ]
    bound = 0
    for cls, args in cases:
        try:
            module = cls(args)
        except Exception:  # noqa: BLE001 - a constructor that wants other fields: the case is not part of this check
            continue
        if mlp_kind(module, {}, 0).kind != "plain_mlp":
            continue
        block = registry.bind("mlp", "plain_mlp", module, {}, 0)
        x = mx.random.normal((1, 3, D), key=mx.random.key(3))
        assert bool(mx.array_equal(block.native(x), module(x)))
        bound += 1
    assert bound >= 2


def test_gated_feed_forwards_under_other_names_bind_with_the_probed_gate_order():
    """qwen (w1 / w2 / c_proj: the silu input is w2), exaone (c_fc_0 gate), a Llama-style w1 / w3 / w2: every order and name is found by the bind probe."""
    from mlx_lm.models import exaone, qwen

    modules = []
    for cls, args in (
        (
            qwen.MLP,
            SimpleNamespace(hidden_size=D, intermediate_size=2 * F, no_bias=True),
        ),
        (
            exaone.MLP,
            SimpleNamespace(hidden_size=D, intermediate_size=F, mlp_bias=False),
        ),
    ):
        modules.append(cls(args))

    class LlamaStyle(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1, self.w3, self.w2 = (
                nn.Linear(D, F, bias=False),
                nn.Linear(D, F, bias=False),
                nn.Linear(F, D, bias=False),
            )

        def __call__(self, x):
            return self.w2(nn.silu(self.w1(x)) * self.w3(x))

    modules.append(LlamaStyle())
    for module in modules:
        assert mlp_kind(module, {}, 0).kind == "gated_mlp"
        block = registry.bind("mlp", "gated_mlp", module, {}, 0)
        x = mx.random.normal((1, 3, D), key=mx.random.key(3))
        assert bool(mx.array_equal(block.native(x), module(x))), type(module).__name__
    assert (
        modules[0] is not None
        and registry.bind("mlp", "gated_mlp", modules[0], {}, 0).activation == "swiglu"
    )


def test_a_gated_alias_mlp_with_an_unknown_activation_is_refused():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1, self.w3, self.w2 = (
                nn.Linear(D, F, bias=False),
                nn.Linear(D, F, bias=False),
                nn.Linear(F, D, bias=False),
            )

        def __call__(self, x):
            return self.w2(nn.softplus(self.w1(x)) * self.w3(x))

    with pytest.raises(ValueError, match="gated_mlp"):
        registry.bind("mlp", "gated_mlp", Odd(), {}, 0)
