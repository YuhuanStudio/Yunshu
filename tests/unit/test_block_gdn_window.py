"""GDNWindowRecurrence (blocks/gdn_window.py): one geometry rule, bit-equal to the module's own forward (CPU, tiny GDN)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.blocks import gdn_window, registry  # noqa: E402
from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence  # noqa: E402
from yunshu_engine.blocks.protocol import conforms  # noqa: E402

HIDDEN = 32


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny_gdn(seed: int = 0):
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    cfg = TextConfig(
        model_type="qwen3_5",
        hidden_size=HIDDEN,
        intermediate_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=16,
        num_key_value_heads=1,
        max_position_embeddings=64,
    )
    mx.random.seed(seed)
    module = Qwen3_5GatedDeltaNet(cfg)
    mx.eval(module.parameters())
    return module


def window_lane(T):
    """A lane whose float GEMMs are invariant to the other rows: each row's T-token window goes through the module
    alone (what the module's own forward does for that row)."""

    def lane(linear, x):
        return mx.concatenate(
            [linear(x[i : i + T]) for i in range(0, x.shape[0], T)], axis=0
        )

    return lane


def prefilled(module, seed, n=6):
    """(own cache after an n-token prompt, the prompt) through the module's own forward."""
    from mlx_vlm.models.cache import ArraysCache

    mx.random.seed(100 + seed)
    prompt = mx.random.normal((1, n, HIDDEN))
    cache = ArraysCache(size=2)
    mx.eval(module(prompt, None, cache))
    mx.eval(cache[0], cache[1])
    return cache


def slots_with(block, caches):
    slots = SimpleNamespace(S=len(caches))
    for s, c in enumerate(caches):
        block.seed(slots, s, c[0], c[1])
    return slots


# ── the geometry rule ────────────────────────────────────────────────────────


def test_geometry_rule_is_one_function():
    ok = GDNWindowRecurrence.geometry_ok
    assert ok(16, 48, 128) and ok(16, 32, 128)
    for bad in ((16, 48, 64), (8, 48, 128), (16, 24, 128), (2, 4, 16)):
        assert not ok(*bad)
    assert GDNWindowRecurrence.GEOMETRIES == ((16, 48, 128), (16, 32, 128))


def test_installer_geometry_gate_agrees_with_the_block(monkeypatch):
    """The Qwen4 installer's gate (arch/qwen4 plan) accepts exactly the head geometry the block names."""
    from yunshu_engine.kernels import gdn_flavor
    from yunshu_engine.kernels.omlx_q4 import gdn_prework as prework

    monkeypatch.setattr(gdn_flavor, "is_flavor_class", lambda flavor, cls: True)

    def fake(nk, nv, dk, dv):
        conv_dim = 2 * nk * dk + nv * dv
        return SimpleNamespace(
            training=False,
            hidden_size=2048,
            num_k_heads=nk,
            num_v_heads=nv,
            head_k_dim=dk,
            head_v_dim=dv,
            conv_kernel_size=4,
            conv1d=SimpleNamespace(
                bias=None, weight=mx.zeros((conv_dim, 4, 1), dtype=mx.bfloat16)
            ),
            norm=SimpleNamespace(
                activation="sigmoid", weight=mx.zeros((dv,), dtype=mx.bfloat16)
            ),
            A_log=mx.zeros((nv,), dtype=mx.bfloat16),
            dt_bias=mx.zeros((nv,), dtype=mx.bfloat16),
        )

    for nk, nv, dk in [
        (16, 48, 128),
        (16, 48, 64),
        (8, 48, 128),
        (16, 32, 128),
        (16, 24, 128),
    ]:
        installer = prework._qwen4_gdn_geometry_ok(fake(nk, nv, dk, dk))
        assert installer == GDNWindowRecurrence.geometry_ok(nk, nv, dk), (nk, nv, dk)


# ── registration and protocol ────────────────────────────────────────────────


def test_registered_and_conformant():
    assert conforms(GDNWindowRecurrence) == []
    assert registry.registered()[("attention", "gated_delta")] is GDNWindowRecurrence
    assert gdn_window.GDNWindowRecurrence.invariance.split_invariant
    block = GDNWindowRecurrence.bind(tiny_gdn(), None, 3)
    assert block.kv_spec().recurrent and block.index == 3
    assert not block.fused  # the tiny geometry is not the fused plans' one


# ── equivalence with the module's own forward ───────────────────────────────


def own_decode(module, cache, x):
    out = module(x, None, cache)
    mx.eval(out, cache[0], cache[1])
    return out


@pytest.mark.parametrize("T", [1, 3])
def test_one_row_is_the_modules_own_forward(T):
    module = tiny_gdn()
    block = GDNWindowRecurrence.bind(module, None, 0)
    mx.random.seed(7)
    x = mx.random.normal((1, T, HIDDEN))
    own_cache = prefilled(module, 0)
    seed_cache = prefilled(module, 0)
    slots = slots_with(block, [seed_cache])
    want = own_decode(module, own_cache, x)
    got = block(
        x.reshape(T, HIDDEN), SimpleNamespace(slots=[0], T=T), window_lane(T), slots
    )
    mx.eval(got)
    assert mx.array_equal(got, want.reshape(T, HIDDEN))
    conv, state = block.state_of(
        slots, 0
    )  # the state written equals the module's own cache
    assert mx.array_equal(conv, own_cache[0])
    assert mx.array_equal(state, own_cache[1])


def test_three_rows_are_row_invariant_and_each_equals_its_own_forward():
    module = tiny_gdn()
    block = GDNWindowRecurrence.bind(module, None, 0)
    T = 2
    mx.random.seed(9)
    xs = [mx.random.normal((1, T, HIDDEN)) for _ in range(3)]
    lengths = [4, 7, 5]  # rows at different depths
    seeds = [prefilled(module, i, n) for i, n in enumerate(lengths)]
    own = [prefilled(module, i, n) for i, n in enumerate(lengths)]
    slots = slots_with(block, seeds)
    batch = mx.concatenate([x.reshape(T, HIDDEN) for x in xs], axis=0)
    got = block(batch, SimpleNamespace(slots=[0, 1, 2], T=T), window_lane(T), slots)
    mx.eval(got)
    for r in range(3):
        want = own_decode(module, own[r], xs[r])
        assert mx.array_equal(got[r * T : (r + 1) * T], want.reshape(T, HIDDEN)), r
        conv, state = block.state_of(slots, r)
        assert mx.array_equal(conv, own[r][0]) and mx.array_equal(state, own[r][1])
    # alone, in another slot of a fresh pool: the same bits whatever the other rows were
    solo = slots_with(block, [seeds[1]])
    again = block(
        xs[1].reshape(T, HIDDEN), SimpleNamespace(slots=[0], T=T), window_lane(T), solo
    )
    mx.eval(again)
    assert mx.array_equal(again, got[T : 2 * T])


# ── the one install entry point (PU-3) ───────────────────────────────────────


def test_install_is_the_one_entry_point_and_idempotent(monkeypatch):
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    from yunshu_engine.kernels import gdn_prefill

    monkeypatch.setitem(gdn_prefill._STATE, "installed", False)
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", False)
    original = gd.gated_delta_kernel
    try:
        assert GDNWindowRecurrence.install(chunked=False, family=None)
        patched = gdn_prefill._STATE["kernel"]
        assert patched is not original
        assert GDNWindowRecurrence.install(chunked=False, family=None)
        assert gd.gated_delta_kernel is original
        assert gdn_prefill._STATE["kernel"] is patched  # idempotent
    finally:
        gdn_prefill.uninstall()


def test_the_three_installer_names_are_gone():
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn, tf_hc_forward
    from yunshu_engine.kernels import gdn_prefill

    assert not hasattr(gdn_prefill, "install")
    assert not hasattr(qwen4_gdn, "install_cache_patch")
    assert not hasattr(tf_hc_forward, "install_qwen4_gdn")


def test_no_source_names_the_old_installers():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "python"
    pattern = re.compile(
        r"install_cache_patch|install_qwen4_gdn|gdn_prefill\.install\("
    )
    hits = []
    for path in root.rglob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if pattern.search(line) and not line.lstrip().startswith("#"):
                hits.append(f"{path.relative_to(root)}:{n}")
    assert not hits, hits


def test_geometry_rule_has_one_definition():
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn

    src = Path(qwen4_gdn.__file__).read_text()
    assert "16 * 128" not in src and "48 * 128" not in src
