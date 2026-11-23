"""T-87: installs routed through PatchSet put the upstream attribute back on uninstall()."""

import importlib
import sys

import pytest

from yunshu_engine.kernels.patching import _MISSING, PatchSet

_FLAGS = ("_PATCHED", "_QL_PATCHED", "_original")
_DICTS = ("_STATE", "ORIGINAL")


@pytest.fixture(autouse=True)
def _keep_process_patches():
    """These tests uninstall load-time patches; put every module's patches and flags back for the next test."""
    mods = [
        m
        for m in list(sys.modules.values())
        if isinstance(getattr(m, "_PATCHES", None), PatchSet)
    ]
    snap = []
    for m in mods:
        ps = m._PATCHES
        recs = [(o, n, old, getattr(o, n, _MISSING)) for o, n, old in ps._saved]
        flags = {k: m.__dict__[k] for k in _FLAGS if k in m.__dict__}
        dicts = {
            k: dict(m.__dict__[k])
            for k in _DICTS
            if isinstance(m.__dict__.get(k), dict)
        }
        snap.append((m, ps, recs, flags, dicts))
    yield
    for m, ps, recs, flags, dicts in snap:
        ps.restore()
        for o, n, old, cur in recs:
            if cur is not _MISSING:
                setattr(o, n, cur)  # noqa: B010
            ps._saved.append((o, n, old))
        m.__dict__.update(flags)
        for k, v in dicts.items():
            m.__dict__[k].clear()
            m.__dict__[k].update(v)


@pytest.mark.parametrize(
    ("mod_name", "target_path", "attr"),
    [
        ("preempt", "mlx_vlm.models.qwen3_5.language:Qwen3_5DecoderLayer", "__call__"),
        (
            "hc_rows",
            "mlx_vlm.models.deepseek_v4.hyper_connection:HyperConnection",
            "apply_branch",
        ),
        ("cache_restore", "mlx_vlm.apc_adapters", "clone_cache_entry"),
    ],
)
def test_uninstall_restores_the_upstream_attribute(mod_name, target_path, attr):
    mod_path, _, cls = target_path.partition(":")
    try:
        target = importlib.import_module(mod_path)
    except ImportError:
        pytest.skip(f"{mod_path} not installed")
    if cls:
        target = getattr(target, cls)
    kernel = importlib.import_module(f"yunshu_engine.kernels.{mod_name}")
    kernel.uninstall()  # a previous test or load may have installed it
    stock = (
        target.__dict__[attr] if hasattr(target, "__dict__") else getattr(target, attr)
    )
    assert kernel.install() in (True, None)
    assert getattr(target, attr) is not stock
    kernel.uninstall()
    assert getattr(target, attr) is stock


def test_spec_metrics_uninstall_restores_every_binding():
    common = pytest.importorskip("mlx_vlm.speculative.common")
    from yunshu_engine import spec_metrics

    spec_metrics.uninstall()
    stock = common._record_speculative_round
    spec_metrics.install()
    assert common._record_speculative_round is spec_metrics.record
    spec_metrics.uninstall()
    assert common._record_speculative_round is stock


def test_penalty_context_uninstall_restores_init():
    ar = pytest.importorskip("mlx_vlm.generate.ar")
    from yunshu_engine import penalty_context

    penalty_context.uninstall()
    stock = ar.PromptProcessingBatch.__dict__["__init__"]
    assert penalty_context.install()
    assert ar.PromptProcessingBatch.__dict__["__init__"] is not stock
    penalty_context.uninstall()
    assert ar.PromptProcessingBatch.__dict__["__init__"] is stock


def test_image_processor_fixes_uninstall_restores_helpers():
    from yunshu_engine import image_processor_fixes as fixes

    fixes.uninstall()
    names = fixes.install()
    if not names:
        pytest.skip("no gemma image processor in this mlx-vlm")
    module = importlib.import_module(names[0])
    assert module._yunshu_pil_channels_last is True
    fixes.uninstall()
    assert not getattr(module, "_yunshu_pil_channels_last", False)
    assert fixes.install() == names
    fixes.uninstall()


def test_audio_patches_uninstall_is_idempotent_and_restores():
    pytest.importorskip("mlx_audio")
    from yunshu_engine import audio_patches

    audio_patches.uninstall()
    audio_patches.install_stt()
    audio_patches.install_tts()
    audio_patches.uninstall()
    audio_patches.uninstall()


def _fresh_state(mod):
    state = getattr(mod, "_STATE", None)
    if isinstance(state, dict) and "installed" in state:
        state["installed"] = False


@pytest.mark.parametrize(
    ("mod_name", "install_name", "uninstall_name", "target_path", "attr"),
    [
        (
            "attn_prefill",
            "_install",
            "uninstall",
            "mlx_vlm.models.qwen3_5.language",
            "scaled_dot_product_attention",
        ),
        (
            "gdn_qk_eps",
            "install_lossless_default",
            "uninstall_lossless_default",
            "mlx_vlm.models.qwen3_5.language:Qwen3_5GatedDeltaNet",
            "_normalize_qk",
        ),
        (
            "split_ops",
            "install_tiles",
            "uninstall_tiles",
            "mlx_vlm.models.linear",
            "tiled_linear",
        ),
        (
            "split_attn",
            "install",
            "uninstall",
            "mlx_vlm.models.base",
            "scaled_dot_product_attention",
        ),
        (
            "lane_layers",
            "install",
            "uninstall",
            "mlx_vlm.models.qwen3_5.speculative_verifier:Qwen3_5BatchInvariantForward",
            "_layer",
        ),
        (
            "gdn_prefill",
            "_patch_kernel",
            "uninstall",
            "mlx_vlm.models.qwen3_5.gated_delta",
            "gated_delta_kernel",
        ),
    ],
)
def test_kernel_uninstall_restores_the_attribute(
    mod_name, install_name, uninstall_name, target_path, attr
):
    mod_path, _, cls = target_path.partition(":")
    try:
        target = importlib.import_module(mod_path)
    except ImportError:
        pytest.skip(f"{mod_path} not installed")
    if cls:
        target = getattr(target, cls)
    kernel = importlib.import_module(f"yunshu_engine.kernels.{mod_name}")
    getattr(kernel, uninstall_name)()
    _fresh_state(kernel)
    stock = (
        target.__dict__[attr] if hasattr(target, "__dict__") else getattr(target, attr)
    )
    install = getattr(kernel, install_name)
    args = (object(),) if mod_name == "lane_layers" else ()
    install(*args)
    if getattr(target, attr) is stock:
        getattr(kernel, uninstall_name)()
        pytest.skip(f"{mod_name} declined to install in this environment")
    getattr(kernel, uninstall_name)()
    assert getattr(target, attr) is stock


def test_batch_invariant_uninstall_empties_its_patch_set():
    from yunshu_engine.kernels import batch_invariant as bi

    class Target:
        def call(self):
            return "stock"

    stock = Target.call
    bi._PATCHES.setattr(Target, "call", lambda self: "patched")
    bi._STATE["installed"] = True
    bi.uninstall()
    assert len(bi._PATCHES) == 0
    assert bi._STATE["installed"] is False
    assert Target.call is stock


def test_blocks_kv_uninstall_restores_attention_call():
    lang = pytest.importorskip("mlx_vlm.models.qwen3_5.language")
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen35.hooks import _is_qwen35_attention
    from yunshu_engine.blocks import kv

    kv.register_attention_patcher(
        _is_qwen35_attention, kv.patch_qwen35_attention, kv.patch_qwen35_verify
    )
    lm = SimpleNamespace(
        layers=[
            SimpleNamespace(
                self_attn=lang.Qwen3_5Attention.__new__(lang.Qwen3_5Attention)
            )
        ]
    )
    kv.uninstall()
    stock = lang.Qwen3_5Attention.__dict__["__call__"]
    kv.install(lm)
    assert lang.Qwen3_5Attention.__dict__["__call__"] is not stock
    kv.uninstall()
    assert lang.Qwen3_5Attention.__dict__["__call__"] is stock


_OMLX = "yunshu_engine.kernels.omlx"
_VERIFIER = "mlx_vlm.models.qwen3_5.speculative_verifier:Qwen3_5BatchInvariantForward"


@pytest.mark.parametrize(
    ("module", "install", "uninstall", "target_path", "attrs"),
    [
        (
            f"{_OMLX}.verify_qmm",
            "apply_verify_qmm_patch",
            "uninstall_verify_qmm_patch",
            _VERIFIER,
            ("_linears", "_feed_forward", "_layer", "_model"),
        ),
        (
            f"{_OMLX}.gdn_prework",
            "apply_qwen35_gdn_prework_patch",
            "uninstall_qwen35_gdn_prework_patch",
            _VERIFIER,
            ("_gated_delta",),
        ),
        (
            f"{_OMLX}.verify_linear",
            "apply",
            "uninstall",
            "mlx_vlm.speculative.ops.linear",
            ("_target_verify_linears", "_use_target_verify_dense"),
        ),
        (
            f"{_OMLX}.verify_sdpa_split",
            "apply_qwen35_verify_sdpa_split_patch",
            "uninstall_qwen35_verify_sdpa_split_patch",
            "mlx_vlm.models.qwen3_5.language",
            ("_qwen3_5_left_padded_attention",),
        ),
        (
            f"{_OMLX}.gdn_verify_fused",
            "apply_arrays_cache_replay_patch",
            "uninstall_arrays_cache_replay_patch",
            "mlx_vlm.models.cache:ArraysCache",
            ("commit_speculation",),
        ),
    ],
)
def test_omlx_patches_uninstall_restores_every_attribute(
    module, install, uninstall, target_path, attrs
):
    mod_path, _, cls = target_path.partition(":")
    try:
        target = importlib.import_module(mod_path)
        kernel = importlib.import_module(module)
    except ImportError:
        pytest.skip(f"{mod_path} not installed")
    if cls:
        target = getattr(target, cls)
    getattr(kernel, uninstall)()
    stock = {a: getattr(target, a) for a in attrs}
    getattr(kernel, install)()
    changed = [a for a in attrs if getattr(target, a) is not stock[a]]
    if not changed:
        getattr(kernel, uninstall)()
        pytest.skip(f"{module} declined to install in this environment")
    getattr(kernel, uninstall)()
    assert {a: getattr(target, a) for a in attrs} == stock


@pytest.mark.parametrize(
    ("module", "cls_name", "attrs"),
    [
        (
            "yunshu_engine.arch.qwen4.kernels.qsa_fused_select",
            "Qwen4ExpQSAIndexer",
            ("select_from_projected",),
        ),
        (
            "yunshu_engine.arch.qwen4.kernels.qwen4_attn_epilogue",
            "Qwen4ExpBatchInvariantForward",
            ("_attention", "_qsa_attention"),
        ),
        (
            "yunshu_engine.arch.qwen4.kernels.qwen4_attn_prologue",
            "Qwen4ExpAttention",
            ("_prepare_projected_qkv",),
        ),
    ],
)
def test_qwen4_kernel_uninstall_restores_the_class(module, cls_name, attrs):
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        pytest.skip("this mlx-vlm has no Qwen4 module")
    kernel = importlib.import_module(module)
    cls = getattr(language, cls_name)
    kernel.uninstall()
    stock = {a: getattr(cls, a) for a in attrs}
    kernel.install()
    assert any(getattr(cls, a) is not stock[a] for a in attrs)
    kernel.uninstall()
    assert {a: getattr(cls, a) for a in attrs} == stock


def test_dflash_context_uninstall_restores_the_drafter():
    dflash = pytest.importorskip("mlx_vlm.speculative.drafters.qwen3_dflash.dflash")
    from yunshu_engine.arch.qwen35 import dflash_context

    dflash_context.uninstall()
    stock = dflash.DFlashDraftModel.__dict__["_hidden"]
    assert dflash_context.install() is True
    assert dflash.DFlashDraftModel.__dict__["_hidden"] is not stock
    dflash_context.uninstall()
    assert dflash.DFlashDraftModel.__dict__["_hidden"] is stock
