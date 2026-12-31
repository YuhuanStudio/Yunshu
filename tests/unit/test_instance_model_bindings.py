"""SPEC-170: real tiny models coexist across dtype, quantization, reload and APC restore."""

import gc
import sys
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine.blocks import owned
from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
from yunshu_engine.kernels import (
    gdn_prefill,
    gdn_qk_eps,
    install_registry,
    scope,
    window_rows,
)
from yunshu_engine.kernels.omlx import verify_linear


@pytest.fixture(autouse=True)
def clean():
    install_registry.restore_all()
    scope.reset()
    yield
    install_registry.restore_all()
    scope.reset()


def load(family, dtype, bits, chunked):
    mx.random.seed(170)
    if family == "qwen4":
        from mlx_vlm.models.qwen4_exp.config import ModelConfig
        from mlx_vlm.models.qwen4_exp.language import LanguageModel
        from scripts.research.qwen4_mtp_probe import tiny_config

        from yunshu_engine.arch.qwen4.bindings import prepare

        cfg = ModelConfig.from_dict(
            {
                "model_type": "qwen4_exp",
                "text_config": tiny_config(),
                "vision_config": {
                    "depth": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_heads": 2,
                    "out_hidden_size": 32,
                    "deepstack_visual_indexes": [],
                },
            }
        )
        lm = LanguageModel(cfg.text_config, cfg)
    else:
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel

        from yunshu_engine.kernels.model_bindings import prepare

        lm = LanguageModel(
            TextConfig(
                model_type="qwen3_5",
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_value_heads=2,
                linear_num_key_heads=1,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                vocab_size=64,
                full_attention_interval=2,
                rms_norm_eps=1e-6,
                max_position_embeddings=4096,
            )
        )
    lm.set_dtype(dtype)
    nn.quantize(
        lm,
        group_size=32,
        bits=bits,
        class_predicate=lambda p, m: (
            hasattr(m, "to_quantized") and m.weight.shape[-1] % 32 == 0
        ),
    )
    lm.eval()
    owner = scope.ModelScope(family)
    with scope.model_scope(owner):
        verifiers = prepare(lm)
        parent = verifiers[1] if isinstance(verifiers, tuple) else verifiers
        verify_linear.apply(parent)
        GDNWindowRecurrence.install(chunked=chunked, family=family, model=lm)
        from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

        gdn_prefill.install_split_hooks(lm, Qwen3_5GatedDeltaNet)
    mx.eval(lm.parameters())
    return lm, owner


def logits(lm, owner, cache, tokens):
    with scope.model_scope(owner):
        offset = cache[lm.model.fa_idx].offset
        positions = mx.arange(offset, offset + len(tokens))[None]
        out = lm(mx.array([tokens]), cache=cache, position_ids=positions).logits
        mx.eval(out)
        return np.array(out.view(mx.uint8)).tobytes()


def restored(cache):
    from mlx_vlm.apc_adapters import clone_cache_entry

    targets = []
    result = [
        clone_cache_entry(c, min_capacity_tokens=None, eval_targets=targets)
        for c in cache
    ]
    mx.eval(targets)
    return result


def alone(config):
    lm, owner = load(*config)
    cache = lm.make_cache()
    first = logits(lm, owner, cache, [1, 2, 3, 4])
    saved = restored(cache)
    second = logits(lm, owner, cache, [5])
    assert logits(lm, owner, saved, [5]) == second
    scope.release(owner)
    return first, second


@pytest.mark.parametrize(
    "families", [("qwen35", "qwen35"), ("qwen4", "qwen4"), ("qwen35", "qwen4")]
)
def test_models_interleave_reload_and_restore_without_changing_each_other(families):
    configs = [(families[0], mx.float32, 4, False), (families[1], mx.float16, 8, True)]
    expected = [alone(c) for c in configs]
    install_registry.restore_all()
    scope.reset()
    a, sa = load(*configs[0])
    ca = a.make_cache()
    assert logits(a, sa, ca, [1, 2, 3, 4]) == expected[0][0]
    saved_a = restored(ca)
    b, sb = load(*configs[1])
    cb = b.make_cache()
    assert logits(b, sb, cb, [1, 2, 3, 4]) == expected[1][0]
    saved_b = restored(cb)
    assert logits(a, sa, ca, [5]) == expected[0][1]
    assert logits(b, sb, cb, [5]) == expected[1][1]
    ref = weakref.ref(b)
    helpers_ref = weakref.ref(b._yunshu_verify_helpers)
    verifier_ref = weakref.ref(b._yunshu_verifier)
    scope.release(sb)
    del b, cb
    gc.collect()
    assert ref() is None, "undo records retained unloaded weights"
    assert helpers_ref() is None, "undo records retained the unloaded helper namespace"
    assert verifier_ref() is None, "undo records retained the unloaded verifier"
    b, sb = load(*configs[1])
    assert logits(b, sb, restored(saved_b), [5]) == expected[1][1]
    assert logits(a, sa, restored(saved_a), [5]) == expected[0][1]
    scope.release(sa)
    scope.release(sb)


_HELPER = lambda x: x + 1


class Parent:
    def __call__(self, value):
        return _HELPER(value)


class Child(Parent):
    def __call__(self, value):
        return super().__call__(value)


def calls(fn):
    count = 0

    def profile(frame, event, arg):
        nonlocal count
        count += event == "call"

    sys.setprofile(profile)
    try:
        result = fn()
    finally:
        sys.setprofile(None)
    return result, count


def test_private_namespaces_preserve_super_and_add_no_python_call():
    a, b = Child(), Child()
    before = calls(lambda module=a: module(1))
    owned.bind_globals(a, {"_HELPER": lambda x: x + 2})
    assert calls(lambda module=a: module(1)) == (3, before[1])
    assert b(1) == 2 and Child()(1) == 2
    assert owned.base_class(type(a)) is Child
    ref = weakref.ref(a)
    del a
    gc.collect()
    assert ref() is None


def test_same_family_executor_switches_are_independent_and_released():
    import concurrent.futures

    a, b = scope.ModelScope("qwen35"), scope.ModelScope("qwen35")
    with scope.model_scope(a):
        scope.set_state("qwen35", chunked=False)
    with scope.model_scope(b):
        scope.set_state("qwen35", chunked=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as inner:
        ea, eb = scope.ScopedExecutor(inner, a), scope.ScopedExecutor(inner, b)
        observe = lambda: gdn_prefill._STATE["chunked"]
        assert [
            ea.submit(observe).result(),
            eb.submit(observe).result(),
            ea.submit(observe).result(),
        ] == [False, True, False]
        inner.submit(scope.release, a).result()
        assert eb.submit(observe).result() is True
    assert a not in scope._STATE


def test_private_verifier_adds_no_python_calls_per_tiny_qwen4_decode():
    from scripts.research.phaseb_verify import native_tiny

    from yunshu_engine.arch.qwen4.bindings import prepare

    lm = native_tiny()
    owner = scope.ModelScope("qwen4")
    cache = lm.make_cache()
    logits(lm, owner, cache, [1, 2, 3, 4])
    a, b = restored(cache), restored(cache)
    before = calls(lambda: logits(lm, owner, a, [5]))
    prepare(lm)
    after = calls(lambda: logits(lm, owner, b, [5]))
    assert before[0] == after[0]
    assert after[1] <= before[1]
    print(f"Qwen4 tiny CPU Python calls per decode: {before[1]} -> {after[1]}")


def test_window_namespace_and_cache_binding_leave_upstream_untouched():
    from mlx_vlm.models.cache import RotatingKVCache

    stock_sdpa, stock_ring = (
        mx.fast.scaled_dot_product_attention,
        RotatingKVCache.update_and_fetch,
    )
    window_rows.install()
    a, b = RotatingKVCache(max_size=16), RotatingKVCache(max_size=16)
    window_rows.bind_cache(a)
    assert type(a).update_and_fetch is not stock_ring
    assert type(b).update_and_fetch is stock_ring
    assert mx.fast.scaled_dot_product_attention is stock_sdpa
    assert RotatingKVCache.update_and_fetch is stock_ring


def test_lossless_epsilon_binding_preserves_another_familys_override():
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet

    stock = Qwen3_5GatedDeltaNet._normalize_qk
    other = Qwen4ExpGatedDeltaNet._normalize_qk
    a = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    b = Qwen4ExpGatedDeltaNet.__new__(Qwen4ExpGatedDeltaNet)
    root = nn.Module()
    root.layers = [a, b]
    gdn_qk_eps.install_lossless_default(root)
    assert type(a)._normalize_qk is gdn_qk_eps.normalize
    assert type(b)._normalize_qk is other
    assert Qwen3_5GatedDeltaNet._normalize_qk is stock
