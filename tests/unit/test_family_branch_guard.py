"""No new family / model_type branch outside the arch declarations (modularization v2).

Family behaviour lives in ``yunshu_engine/arch`` (manifest features, registry entries, ``TRAITS``), in the family
modules that own a family's kernels / forward (``FAMILY_OWNED``), and in ``round_driver/layer.py`` (the adapter
registry). Every other engine / gateway module stays family-free: it asks the registry. This test scans the
whole of ``yunshu_engine`` and ``yunshu_gateway`` for code-level family references (identifiers, imports,
non-docstring string constants) and compares them with ``ALLOW``. Family names are not a fixed list: they are the
registry's known ``model_type`` values, the installed ``mlx_vlm`` / ``mlx_lm`` model directories, and a few
family-name stems. The allowlist may only shrink: a new reference fails, a removed one fails too until the entry
is deleted (so the list always matches the code).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.support.family_branch_guard_support import (  # noqa: F401,F811
    STEMS,
    _known_stems,
    _scan,
    _stem_hit,
)

PY = Path(__file__).resolve().parents[2] / "python"
SCAN_DIRS = ("yunshu_engine", "yunshu_gateway")

# Modules (path prefixes under python/) whose job is one family: kernels, forwards, drafters, vendored code.
FAMILY_OWNED: dict[str, str] = {
    "yunshu_engine/arch/": "the declarations themselves",
    "yunshu_engine/_vendor/": "vendored upstream model code",
    # yunshu_engine/kernels/ and blocks/ are NOT exempt wholesale any more: KERNEL_ALLOW below lists every file's family
    # references with a reason (shrink-only), and KERNEL_BRANCH_ALLOW every family-name branch.
    "yunshu_engine/round_driver/": "adapter registry and the family forwards it composes (own guard below)",
    "yunshu_engine/image_pipeline.py": "image-generation pipeline for Z-Image / Qwen-Image: a modality engine, not an LLM/VLM arch",
    "yunshu_engine/image_processor_fixes.py": "mlx-vlm image-processor monkeypatch targets (vendor.json): upstream class names, not an arch branch",
    "yunshu_gateway/routers/images.py": "image-generation model names: the images modality",
    "yunshu_engine/ocr_engine.py": "GLM-OCR processor import: the OCR modality engine",
    "yunshu_engine/cohere_steps.py": "Cohere Transcribe 2's stepped generator: the speech-to-text modality's module for one family",
    "yunshu_engine/stt_steps.py": "the stepped speech-to-text registry: the one place that names its family modules",
    "yunshu_engine/workspace_estimates.py": "measured working sets keyed by the mlx-audio module of a modality family",
    "yunshu_engine/turn_detect/": "Fish ATD turn detector owns its Qwen3.5 backbone and audio model implementation",
    "yunshu_engine/omni_engine.py": "Qwen3-Omni utils import: the omni speech modality engine",
    "yunshu_engine/scoring_engine.py": "xlm-roberta reranker class names: scoring is a modality, not an arch",
    "yunshu_engine/gemma4_assistant.py": "Gemma-4 assistant drafter",
    "yunshu_engine/gemma_embedding_engine.py": "Gemma embedding engine",
    "yunshu_engine/embedding_gemma2": "Gemma-2 embedding model",
    "yunshu_engine/arch/qwen35/mlxvlm_mtp.py": "mlx-vlm Qwen3.5 MTP head loader",
    "yunshu_engine/arch/qwen35/tree_verify.py": "Qwen3.5 tree verify",
    "yunshu_engine/decision_engine.py": "family names are registry data / spec names; the branches moved to arch Traits (S2)",
    "yunshu_engine/tool_format.py": "family names are registry data / spec names; the branches moved to arch Traits (S2)",
    "yunshu_engine/tool_partial.py": "keys are wire-format names (tool_format's), the tables of how each writes arguments",
    "yunshu_gateway/server_tools/research/rank.py": "family names are registry data / spec names; the branches moved to arch Traits (S2)",
    "yunshu_engine/engine_load.py": "the quantization_config method name 'bitnet' in the unsupported-quantization check: a quant method, not a model branch",
    "yunshu_engine/settings.py": "setting names YUNSHU_GEMMA4_ASSISTANT / YUNSHU_QWEN4_*: the settings registry names its flags",
}

# file under python/ -> (total references, reason). Totals may only go down: lower or delete the entry when code
# moves behind the registry. A new reference in a file raises its total and fails the test.
ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/model_offer.py": (
        2,
        "the name of the one former packing and the folder that replaces it, for saved settings",
    ),
    "yunshu_engine/image_engine.py": (
        5,
        "the Z-Image engine: one diffusion model family over mflux's classes",
    ),
    "yunshu_engine/mflux_layer.py": (
        11,
        "the per-model functions over mflux's classes (Z-Image, Qwen-Image)",
    ),
    "yunshu_gateway/starters.py": (
        4,
        "the list of starter models: repository names a first-time user can download, no code path depends on them",
    ),
    "yunshu_engine/speech_traits.py": (
        1,
        "the traits table of the speech modality, keyed by mlx-audio's module names: Orpheus lives in its `llama` module",
    ),
    "yunshu_engine/rope_scaling.py": (
        4,
        "SPEC-71: the table of the five mlx-vlm text classes that build a plain nn.RoPE (stablelm, phi, starcoder2, gemma, cohere); it goes away when mlx-vlm applies rope_scaling itself",
    ),
    "yunshu_engine/h3/bundle.py": (
        4,
        "SPEC-41: the H3 bundle loader names the MiniMax-H3 checkpoint layout and its model_index class names; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/h3/engine.py": (
        1,
        "SPEC-41: the H3 video engine names its own model type; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/h3/lora.py": (
        2,
        "SPEC-41: the Turbo LoRA loader names the H3 checkpoint key layout; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/h3/pipeline.py": (
        2,
        "SPEC-41: the H3 pipeline names its own scheduler and checkpoint family; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/h3/vae_weights.py": (
        2,
        "SPEC-41: the H3 VAE weight converter names the H3 checkpoint families; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/h3/weights.py": (
        3,
        "SPEC-41: the H3 weight loader names the H3 checkpoint layout; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_gateway/routers/videos.py": (
        1,
        "SPEC-41: the /v1/videos route selects the H3 video engine by its class; a video-engine choice, not an LLM arch branch",
    ),
    "yunshu_gateway/server_tools/anthropic_web_search.py": (
        1,
        "SPEC-47 L125: the Anthropic web_search_tool_result_error wire enum 'rate_limited' — a protocol string that happens to contain the mlx_vlm 'limite' model-directory stem; not a family reference",
    ),
    "yunshu_engine/qwen21_image_engine.py": (
        7,
        "SPEC-37: the Qwen-Image-2.1 engine names its own pipeline class and mflux's backend modules (base, Turbo, ControlNet, LoRA); an image-engine choice, not an LLM arch branch",
    ),
    "yunshu_engine/diffusion_adapters.py": (
        2,
        "file lookup for adapters and ControlNet weights names the image families whose files it tells apart",
    ),
    "yunshu_engine/ane/native_embed.py": (
        1,
        "SPEC-31: the native ANE encoder program covers the BERT / XLM-R encoder layout only; the model_type check picks it (no MLX layer behind it)",
    ),
    "yunshu_engine/ane/small_models.py": (
        2,
        "SPEC-31: the ANE small-model loader maps encoder model_types (BERT / XLM-R) to the encoder program; not an MLX arch branch",
    ),
    "yunshu_engine/batch_runner.py": (
        2,
        "SPEC-34: vision_feature_steps calls the GLM-OCR vision slicer (vision_steps.supported gates it); follow-up: a family vision-steps hook",
    ),
    "yunshu_engine/vision_steps.py": (
        1,
        "SPEC-34: supported() recognises mlx-vlm's GLM-OCR VisionModel by module, the one tower this slicer reproduces",
    ),
    "yunshu_engine/upstream_fixes.py": (
        29,
        "PATCH: five mlx-vlm text classes (gemma3, qwen3_next, kimi_linear, lfm2_moe, minicpm3) patched to the text-library arithmetic, "
        "plus the gemma4 processor's dropped video placeholder (12-06); the file exists to name them",
    ),
}


def _owned(rel: str) -> bool:
    # kernels/ and blocks/ are scanned by their own per-file tables (KERNEL_ALLOW below), not skipped
    return any(rel.startswith(p) for p in (*FAMILY_OWNED, *KERNEL_DIRS))


def _is_family_name(text: str, stems: set[str]) -> bool:
    if text in QUANT_METHOD_NAMES:
        return False
    low = text.lower().replace("-", "_").replace(".", "_")
    return bool(STEMS.search(text)) or _stem_hit(low, stems)


def _family_branches(source: str, stems: set[str]) -> list[int]:
    """Line numbers where a family name is compared or matched: ``==`` / ``!=`` / ``in`` / ``is`` against a family-name
    string, ``startswith`` / ``endswith`` / ``find`` with one, or a ``match`` case on one. Names used as data (a dict key,
    a registry row, a setting name) are not branches."""
    hits: list[int] = []

    def strings(node: ast.AST):
        for n in ast.walk(node):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                yield n.value

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            if any(_is_family_name(t, stems) for t in strings(node)):
                hits.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("startswith", "endswith", "find", "index", "count")
        ):
            if any(_is_family_name(t, stems) for a in node.args for t in strings(a)):
                hits.append(node.lineno)
        elif isinstance(node, ast.MatchValue):
            if any(_is_family_name(t, stems) for t in strings(node.value)):
                hits.append(node.lineno)
    return sorted(set(hits))


def _actual() -> dict[str, int]:
    stems = _known_stems()
    actual: dict[str, int] = {}
    for d in SCAN_DIRS:
        for p in sorted((PY / d).rglob("*.py")):
            rel = p.relative_to(PY).as_posix()
            if _owned(rel):
                continue
            n = sum(_scan(p, stems).values())
            if n:
                actual[rel] = n
    return actual


def test_family_references_outside_the_registry_only_shrink() -> None:
    pytest.importorskip("mlx_vlm")
    actual = _actual()
    allowed = {k: v[0] for k, v in ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, (
        "new family reference outside the arch declarations (declare it in yunshu_engine/arch and ask the registry, "
        f"or allowlist with a reason): {new}"
    )
    assert not stale, (
        f"allowlist entries no longer in the code (delete or lower them): {stale}"
    )


def test_every_allow_entry_has_a_reason() -> None:
    assert all(r.strip() for _, r in ALLOW.values())


# FAMILY_OWNED entries that came out of ALLOW: their references must be names or data, never branches.
MOVED_FROM_ALLOW = (
    "yunshu_engine/decision_engine.py",
    "yunshu_engine/tool_format.py",
    "yunshu_gateway/server_tools/research/rank.py",
    "yunshu_engine/settings.py",
    "yunshu_engine/engine_load.py",
)
QUANT_METHOD_NAMES = {"bitnet"}  # a quantization_config method, not a model family


def test_moved_family_owned_files_hold_names_and_data_not_branches() -> None:
    pytest.importorskip("mlx_vlm")
    stems = _known_stems()
    bad = {
        f: lines
        for f in MOVED_FROM_ALLOW
        if (lines := _family_branches((PY / f).read_text(), stems))
    }
    assert not bad, (
        f"family-name branch in a FAMILY_OWNED file (move it behind the registry/Traits): {bad}"
    )


def test_branch_check_mutants_are_caught() -> None:
    stems = {"gemma4"}
    for code in (
        'if model_type == "gemma4":\n    pass\n',
        'x = name.startswith("deepseek")\n',
        'ok = "llama" in name\n',
        'match t:\n    case "glm5":\n        pass\n',
    ):
        assert _family_branches(code, stems), code
    assert not _family_branches(
        'TABLE = {"gemma4": 1}\nNAME = "YUNSHU_GEMMA4_ASSISTANT"\n', stems
    )


# ---------------------------------------------------------------------------------------------------------------------
# kernels/ and blocks/ (VERIFY2 F13, 11-24 audit): not exempt wholesale. Per file: code-level family references (the guard's
# own scan: identifiers, imports, string constants) may only shrink, and each file states why it names a family.
# Kinds of reason: PATCH = the kernel patches that upstream module/class (an import of mlx_vlm's family module is the
# patch target, not a branch); OWN = a class or helper of ours that carries the family in its name; DATA = registry names.
KERNEL_ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/kernels/attn_prefill.py": (
        1,
        "PATCH: imports mlx_vlm.models.qwen3_5 whose attention it replaces",
    ),
    "yunshu_engine/kernels/gdn_prefill.py": (
        1,
        "PATCH: the Qwen3.5 GDN prefill helper import from mlx_vlm (the forward moved to blocks/gdn_split.py in own6)",
    ),
    "yunshu_engine/kernels/gdn_qk_eps.py": (
        6,
        "PATCH: Qwen3_5GatedDeltaNet is the class whose q/k epsilon it patches",
    ),
    "yunshu_engine/kernels/hc_rows.py": (
        1,
        "PATCH: mlx_vlm.models.deepseek_v4 hyper-connection module",
    ),
    "yunshu_engine/kernels/lane_virtual.py": (
        7,
        "OWN: the Qwen4 exp batch-invariant forward class and its first-module lookup; its install_registry.register row names uninstall_qwen4",
    ),
    "yunshu_engine/kernels/omlx/__init__.py": (
        2,
        "OWN: the two apply_qwen35_* patch entry points (the kernel package's public names)",
    ),
    "yunshu_engine/kernels/omlx/gdn_prework.py": (
        18,
        "PATCH+OWN: Qwen3.5 GDN prework (its Qwen4 half is deleted; the q4 tree is the Flash-Next one, see test_path_census F14); +1 its install_registry.register row names the qwen35 uninstall",
    ),
    "yunshu_engine/kernels/omlx/gdn_verify_fused.py": (
        4,
        "PATCH: Qwen3_5RMSNormGated and its language module",
    ),
    "yunshu_engine/kernels/omlx/packed_linear.py": (
        4,
        "OWN: kernel names omlx_qwen35_packed_*",
    ),
    "yunshu_engine/kernels/omlx/verify_linear.py": (
        2,
        "PATCH+OWN: speculative verifier import and the batch-invariant forward class",
    ),
    "yunshu_engine/kernels/omlx/verify_qmm.py": (
        14,
        "PATCH+OWN: Qwen3_5BatchInvariantForward is the class the verify matmul binds into",
    ),
    "yunshu_engine/kernels/omlx/verify_sdpa_split.py": (
        4,
        "PATCH: Qwen3.5 left-padded attention it splits; +1 its install_registry.register row names the qwen35 uninstall",
    ),
    "yunshu_engine/kernels/omlx_q4/hc_prefill_nax.py": (
        4,
        "OWN: the Metal kernel names of the Qwen4 hyper-connection prefill (omlx_qwen4_hc_prefill_*), copied from oMLX",
    ),
    "yunshu_engine/kernels/omlx_q4/gdn_prework.py": (
        199,
        "PATCH+OWN: the Flash-Next tree of the fused GDN prework (its Metal source shares kernels/gdn_msl with the Qwen3.5 tree); +1 its install_registry.register row names the qwen35 uninstall; "
        "+11 the batched verify launch (SPEC-27 lever d): its kernel/launch/source builder names, its kernel-name string, its kernel-cache dict, and the four shared names its source builder references (verify step source, states write, decode header, deferred-states flag)",
    ),
    "yunshu_engine/kernels/preempt.py": (
        7,
        "PATCH: Qwen3_5DecoderLayer is the layer whose forward it wraps for preemption; a family class import in a shared module: owner MODV2 moves it behind the adapter registry",
    ),
    "yunshu_engine/kernels/variants.py": (
        1,
        "DATA: a pin string naming arch/qwen4/kernels/qsa_sparse_prefill.py::ready",
    ),
    "yunshu_engine/blocks/catalog.py": (
        14,
        "DATA: the block catalog lists which families bind each block",
    ),
    "yunshu_engine/blocks/gdn_window.py": (1, "PATCH: imports mlx_vlm.models.qwen3_5"),
    "yunshu_engine/blocks/gdn_split.py": (
        3,
        "OWN: the owned split-prefill GDN body imports mlx_vlm.models.qwen3_5 language helpers (Qwen3.5 / Flash-Next share the GatedDeltaNet class)",
    ),
    "yunshu_engine/blocks/kv.py": (
        2,
        "PATCH+OWN: mlx_vlm.models.qwen3_5 import and the batch-invariant forward class",
    ),
}
# Family-name BRANCHES (comparison / startswith / match against a family string) in kernels/ and blocks/: file -> (lines, reason).
KERNEL_BRANCH_ALLOW: dict[str, tuple[int, str]] = {}
KERNEL_DIRS = ("yunshu_engine/kernels/", "yunshu_engine/blocks/")


def _kernel_files() -> list[Path]:
    return sorted(p for d in KERNEL_DIRS for p in (PY / d).rglob("*.py"))


def test_kernel_and_block_family_references_only_shrink() -> None:
    pytest.importorskip("mlx_vlm")
    stems = _known_stems()
    actual = {}
    for p in _kernel_files():
        n = sum(_scan(p, stems).values())
        if n:
            actual[p.relative_to(PY).as_posix()] = n
    allowed = {k: v[0] for k, v in KERNEL_ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, (
        f"new family reference in kernels/ or blocks/ (ask the registry, or add a reasoned KERNEL_ALLOW entry): {new}"
    )
    assert not stale, (
        f"KERNEL_ALLOW entries no longer in the code (delete or lower them): {stale}"
    )


def test_kernel_and_block_family_branches_only_shrink() -> None:
    pytest.importorskip("mlx_vlm")
    stems = _known_stems()
    actual = {}
    for p in _kernel_files():
        n = len(_family_branches(p.read_text(), stems))
        if n:
            actual[p.relative_to(PY).as_posix()] = n
    allowed = {k: v[0] for k, v in KERNEL_BRANCH_ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, f"new family-name branch in kernels/ or blocks/: {new}"
    assert not stale, f"KERNEL_BRANCH_ALLOW entries no longer in the code: {stale}"


def test_every_kernel_allow_entry_has_a_reason_of_a_known_kind() -> None:
    for table in (KERNEL_ALLOW, KERNEL_BRANCH_ALLOW):
        for k, (_, reason) in table.items():
            assert reason.strip(), k
    assert all(
        r.split(":")[0].split("+")[0] in {"PATCH", "OWN", "DATA"}
        for _, r in KERNEL_ALLOW.values()
    )


def test_a_new_family_class_in_a_kernel_would_be_caught(tmp_path) -> None:
    f = tmp_path / "k.py"
    f.write_text(
        "from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer\nx = Qwen3_5DecoderLayer\n"
    )
    assert sum(_scan(f, {"qwen3_5"}).values()) >= 2
