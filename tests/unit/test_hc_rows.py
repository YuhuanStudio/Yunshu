"""hc_rows: a window's hyper-connection sublayer equals the one-token decode path position by position, per model instance.

MS-059: the override is owned by THIS model's HyperConnection modules; the upstream class is never patched, so a second model
in the same process (loaded with or without the round driver, in either order) behaves as if it were alone.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

hc = pytest.importorskip("mlx_vlm.models.deepseek_v4.hyper_connection")

from yunshu_engine.blocks import owned  # noqa: E402
from yunshu_engine.kernels import hc_rows  # noqa: E402

CFG = SimpleNamespace(
    hc_mult=4, hc_sinkhorn_iters=3, hc_eps=1e-6, rms_norm_eps=1e-6, hidden_size=4096
)


class TinyModel(nn.Module):
    """Stands for a language model: a few hyper-connection modules under its layers."""

    def __init__(self, seed: int, layers: int = 2):
        super().__init__()
        mx.random.seed(seed)
        self.layers = [Layer() for _ in range(layers)]
        # serving runs in eval mode (the window path is skipped while training)
        self.eval()


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_hc = hc.HyperConnection(CFG)
        self.attn_hc.fn = mx.random.normal(self.attn_hc.fn.shape) * 0.05
        self.attn_hc.base = mx.random.normal(self.attn_hc.base.shape) * 0.1


# a module with a bf16 weight: upstream's fused window path reads norm.weight
norm = nn.RMSNorm(4096, eps=1e-6)
norm.weight = norm.weight.astype(mx.bfloat16)


def make_branch(seed: int):
    mx.random.seed(seed)
    w = mx.random.normal((4096,)).astype(mx.bfloat16)
    return lambda v: v * w + 1


def window(seed: int = 3):
    mx.random.seed(seed)
    return mx.random.normal((1, 4, 4, 4096)).astype(mx.bfloat16)


def stock_rows(conn, x, branch):
    """The one-token decode path, position by position (the oracle)."""
    stock = hc.HyperConnection.apply_branch
    return mx.concatenate(
        [stock(conn, x[:, i : i + 1], norm, branch) for i in range(x.shape[1])], axis=1
    )


@pytest.fixture(autouse=True)
def _release():
    yield
    hc_rows.uninstall()


def test_window_matches_single_token_rows():
    model = TinyModel(0)
    conn = model.layers[0].attn_hc
    x, branch = window(), make_branch(1)
    rows = stock_rows(conn, x, branch)
    assert hc_rows.install(model) == 2
    got = conn.apply_branch(x, norm, branch)
    mx.eval(rows, got)
    assert mx.array_equal(got, rows)


def test_the_upstream_class_is_never_patched():
    stock = hc.HyperConnection.__dict__["apply_branch"]
    model = TinyModel(0)
    hc_rows.install(model)
    assert hc.HyperConnection.__dict__["apply_branch"] is stock
    assert type(model.layers[0].attn_hc) is not hc.HyperConnection
    assert owned.base_class(type(model.layers[0].attn_hc)) is hc.HyperConnection


def test_install_is_idempotent_and_uninstall_puts_the_model_class_back():
    model = TinyModel(0)
    assert hc_rows.install(model) == 2
    assert hc_rows.install(model) == 0
    assert hc_rows.uninstall() == 2
    assert all(type(l.attn_hc) is hc.HyperConnection for l in model.layers)


@pytest.mark.parametrize("order", ["owned_first", "stock_first"])
def test_two_models_in_one_process_each_behave_as_if_alone(order):
    """Model A is served on the round driver (owned), model B of the same family is not: B keeps upstream's window
    path bit for bit, A runs the decode path's per-position arithmetic, in either load order."""
    a, b = TinyModel(0), TinyModel(0)
    x, branch = window(), make_branch(1)
    # upstream's window path, nothing owned yet
    alone_b = b.layers[0].attn_hc.apply_branch(x, norm, branch)
    mx.eval(alone_b)
    rows_a = stock_rows(a.layers[0].attn_hc, x, branch)
    mx.eval(rows_a)
    if order == "owned_first":
        hc_rows.install(a)
        got_b = b.layers[0].attn_hc.apply_branch(x, norm, branch)
    else:
        got_b = b.layers[0].attn_hc.apply_branch(x, norm, branch)
        hc_rows.install(a)
    got_a = a.layers[0].attn_hc.apply_branch(x, norm, branch)
    mx.eval(got_a, got_b)
    assert mx.array_equal(got_b, alone_b)  # B never saw A's override
    assert mx.array_equal(got_a, rows_a)
    assert type(b.layers[0].attn_hc) is hc.HyperConnection


def test_unloading_one_model_leaves_the_other_owned():
    a, b = TinyModel(0), TinyModel(1)
    hc_rows.install(a)
    hc_rows.install(b)
    del a
    import gc

    gc.collect()
    assert all(owned.is_owned(l.attn_hc) for l in b.layers)
    x, branch = window(), make_branch(1)
    got = b.layers[0].attn_hc.apply_branch(x, norm, branch)
    rows = stock_rows(b.layers[0].attn_hc, x, branch)
    mx.eval(got, rows)
    assert mx.array_equal(got, rows)


def test_install_refuses_a_model_without_named_modules():
    """A fake without named_modules must not silently count as "no hyper-connection modules"."""
    with pytest.raises(AttributeError):
        hc_rows.install(SimpleNamespace())
