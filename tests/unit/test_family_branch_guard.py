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
import importlib.util
import re
from collections import Counter
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2] / "python"
SCAN_DIRS = ("yunshu_engine", "yunshu_gateway")

# Modules (path prefixes under python/) whose job is one family: kernels, forwards, drafters, vendored code.
FAMILY_OWNED: dict[str, str] = {
    "yunshu_engine/arch/": "the declarations themselves",
    "yunshu_engine/_vendor/": "vendored upstream model code",
    "yunshu_engine/kernels/": "family kernels (qwen3_5 GDN, qwen4 QSA/HC, omlx verify) selected by the layer",
    "yunshu_engine/blocks/": "shared blocks that patch the Qwen3.5 upstream classes they replace",
    "yunshu_engine/round_driver/": "adapter registry and the family forwards it composes (own guard below)",
    "yunshu_engine/qwen4_": "Flash-Next family modules",
    "yunshu_engine/gemma4_assistant.py": "Gemma-4 assistant drafter",
    "yunshu_engine/gemma_embedding_engine.py": "Gemma embedding engine",
    "yunshu_engine/embedding_gemma2": "Gemma-2 embedding model",
    "yunshu_engine/deepseek_v4_chat.py": "DeepSeek V4 chat encoder (declared via Traits)",
    "yunshu_engine/mlxvlm_mtp.py": "mlx-vlm Qwen3.5 MTP head loader",
    "yunshu_engine/tree_verify.py": "Qwen3.5 tree verify",
    "yunshu_engine/dflash_": "DFlash drafter modules",
}
STEMS = re.compile(
    r"(?<![a-z0-9])(is_flash_next|is_qwen4|qwen4|qwen3_5|flashnext|flash_next|gemma|deepseek|llama|mistral|glm)",
    re.IGNORECASE,
)

# file under python/ -> (total references, reason). Totals may only go down: lower or delete the entry when code
# moves behind the registry. A new reference in a file raises its total and fails the test.
ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/ane_ffn_runtime.py": (
        4,
        "ANE FFN offload patches the Qwen3.5 MLP class",
    ),
    "yunshu_engine/decision_engine.py": (1, "Qwen3.5 decision-engine example name"),
    "yunshu_engine/image_pipeline.py": (
        25,
        "image-generation families (Z-Image, Qwen-Image), not LLM/VLM archs",
    ),
    "yunshu_engine/image_processor_fixes.py": (
        2,
        "mlx-vlm image-processor monkeypatch targets (vendor.json)",
    ),
    "yunshu_engine/message_adapter.py": (
        34,
        "per-family message-shape adapter table keyed by family name",
    ),
    "yunshu_engine/model_card.py": (
        6,
        "model-card capability derivation for Qwen3.5 / Qwen4 (reads the registry types; derive from manifests next)",
    ),
    "yunshu_engine/model_discovery.py": (1, "Z-Image discovery name"),
    "yunshu_engine/model_manager.py": (
        26,
        "engine-type detection from config names (mlx-lm vs mlx-vlm model_type lists, embedding families); becomes arch-declared engine kind",
    ),
    "yunshu_engine/model_optimizations.py": (
        15,
        "llama3 rope-scaling parameter names and warmup prompt families",
    ),
    "yunshu_engine/model_patches.py": (
        20,
        "name-keyed family patches (deepseek, gemma); becomes arch install hooks",
    ),
    "yunshu_engine/model_preprocessor.py": (
        21,
        "per-family media preprocessor table keyed by model_type",
    ),
    "yunshu_engine/ocr_engine.py": (3, "GLM-OCR processor import (OCR modality)"),
    "yunshu_engine/omni_engine.py": (1, "Qwen3-Omni utils import (omni modality)"),
    "yunshu_engine/ple_parallel.py": (
        3,
        "Qwen4 PLE parallel gather; belongs to the qwen4 arch package",
    ),
    "yunshu_engine/ple_ssd.py": (
        7,
        "Qwen4 per-layer-embedding SSD store; belongs to the qwen4 arch package",
    ),
    "yunshu_engine/reasoning_parser.py": (
        38,
        "per-family reasoning-format parser table keyed by family name (data table; new families add a row)",
    ),
    "yunshu_engine/roofline.py": (4, "roofline example model names in a report table"),
    "yunshu_engine/scoring_engine.py": (
        5,
        "xlm-roberta reranker class names (scoring, not an arch)",
    ),
    "yunshu_engine/serving_kernels.py": (
        7,
        "Qwen4 kernel installs gated on is_qwen4_family; moves to the qwen4 install hook",
    ),
    "yunshu_engine/settings.py": (
        6,
        "setting names YUNSHU_GEMMA4_ASSISTANT / YUNSHU_QWEN4_*",
    ),
    "yunshu_engine/spec_prefill.py": (
        1,
        "_llama_extract_queries: SpecPrefill's llama-style query extraction helper name",
    ),
    "yunshu_engine/staged_pipeline.py": (
        10,
        "per-family preprocessor registrations (names), same table as model_preprocessor",
    ),
    "yunshu_engine/tokenizer_prefix.py": (3, "Qwen3.5 tokenizer class import"),
    "yunshu_engine/tool_call_grammar.py": (1, "tool grammar format name (glm47)"),
    "yunshu_engine/tool_call_streamer.py": (1, "tool format name (llama3_pythonic)"),
    "yunshu_engine/tool_family_grammar.py": (18, "per-family tool-call grammar table"),
    "yunshu_engine/tool_format.py": (
        31,
        "per-family tool-call format table keyed by family name",
    ),
    "yunshu_engine/vlm_batch_runner.py": (
        4,
        "Flash-Next head-KV APC pair (decode_caches) and the gemma4-assistant spec_mode name; become layer hooks",
    ),
    "yunshu_engine/vlm_engine.py": (
        4,
        "Gemma-4 assistant setting name, a Qwen3.5 text model_type literal, and two upstream family names in generic checks; the Flash-Next install points live in arch/qwen4/hooks.py",
    ),
    "yunshu_engine/weight_residency.py": (
        3,
        "Qwen4 weight residency roles; belongs to the qwen4 arch package",
    ),
    "yunshu_gateway/routers/images.py": (3, "image-generation model names"),
    "yunshu_gateway/server_tools/research/rank.py": (
        1,
        "Qwen3-embedding reranker default model name",
    ),
    "yunshu_gateway/streaming.py": (
        6,
        "Gemma think-channel stream pattern; moves to a Traits reasoning marker",
    ),
}


def _known_stems() -> set[str]:
    from yunshu_engine.arch import registry

    stems = {t.lower() for e in registry.ENTRIES for t in registry.types_of(e)}
    for mod in ("mlx_vlm.models", "mlx_lm.models"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        for d in spec.submodule_search_locations if spec else ():
            stems |= {
                p.name.lower()
                for p in Path(d).iterdir()
                if p.is_dir() and not p.name.startswith("_") and len(p.name) >= 6
            }
    return stems


def _owned(rel: str) -> bool:
    return any(rel.startswith(p) for p in FAMILY_OWNED)


def _scan(path: Path, stems: set[str]) -> Counter[str]:
    tree = ast.parse(path.read_text())
    docs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
                docs.add(id(body[0].value))
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docs
            and " " not in node.value  # log text is not a branch
        ):
            names.append(node.value)
        for n in names:
            low = n.lower().replace("-", "_").replace(".", "_")
            if STEMS.search(n) or any(
                re.search(rf"(?<![a-z0-9]){re.escape(s)}", low) for s in stems
            ):
                found[n] += 1
    return found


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
