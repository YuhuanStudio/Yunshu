"""Generate the family / modality status tables in the model docs from python/yunshu_engine/path_matrix.json.

uv run python scripts/gen_model_docs.py          # rewrite the blocks
uv run python scripts/gen_model_docs.py --check  # exit 1 if any block is out of date

Each block sits between ``<!-- BEGIN model-table:<id> -->`` and ``<!-- END model-table:<id> -->`` in its doc. Nothing
here is hand-written data: a cell is the matrix's own status word. The columns of a serving table are the two serving
paths of the matrix (``batch``: the packed Qwen3.5 layer, ``generic``) and the ``flashnext`` architecture column, which
overrides the packed path for Flash-Next (Qwen4); a modality table reads ``modality_columns``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "python" / "yunshu_engine" / "path_matrix.json"

SERVING_COLUMNS = (
    ("Qwen3.5 family (packed layer)", "batch"),
    ("Flash-Next (Qwen4)", "flashnext"),
    ("Other families (generic layer)", "generic"),
)
MODALITY_COLUMNS = (
    ("image", "image"),
    ("video", "video"),
    ("audio in", "audio_in"),
    ("omni speech", "omni_speech"),
    ("OCR", "ocr"),
)

# block id -> (doc, kind, feature ids)
BLOCKS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "serving": (
        "frontend/docs/guides/model-support.mdx",
        "serving",
        (
            "apc_prefix_cache",
            "prefill_stride_rule",
            "split_invariant_prefill",
            "kv_precision",
            "draft_family_coverage",
            "spec_under_concurrency",
            "ngram_spec",
            "jump_forward",
            "lora_adapters",
            "media_input",
            "expert_stream",
            "ple_ssd_rows",
        ),
    ),
    "kv": (
        "frontend/docs/internals/prefix-cache.mdx",
        "serving",
        (
            "apc_prefix_cache",
            "prefill_stride_rule",
            "split_invariant_prefill",
            "kv_precision",
            "ragged_kv",
            "cache_store_opt_out",
        ),
    ),
    "modality": (
        "frontend/docs/guides/multimodal.mdx",
        "modality",
        (
            "media_input",
            "apc_prefix_cache",
            "kv_precision",
            "expert_stream",
            "lora_adapters",
        ),
    ),
}

BLOCKS["settings-models"] = (
    "frontend/docs/guides/model-support.mdx",
    "settings",
    (
        "YUNSHU_DRAFT",
        "YUNSHU_MTP",
        "YUNSHU_MTP_BLOCK_SIZE",
        "YUNSHU_DRAFT_BITS",
        "YUNSHU_GENERIC_HEAD",
        "YUNSHU_NGRAM_DEFAULT",
        "YUNSHU_PLE_STORAGE",
        "YUNSHU_YARN_FACTOR",
    ),
)
BLOCKS["settings-kv"] = (
    "frontend/docs/internals/prefix-cache.mdx",
    "settings",
    (
        "YUNSHU_KV_PRECISION",
        "YUNSHU_APC_DISK",
        "YUNSHU_APC_WARM",
        "YUNSHU_APC_MEMORY_GB",
    ),
)
BLOCKS["settings-estream"] = (
    "docs/guides/EXPERT_STREAMING.md",
    "settings",
    (
        "YUNSHU_ESTREAM_RESIDENT",
        "YUNSHU_ESTREAM_CONTEXT_TOKENS",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE",
        "YUNSHU_ESTREAM_PRUNE_MODE",
        "YUNSHU_ESTREAM_PRUNE_CRITERION",
    ),
)

LABELS = {
    "apc_prefix_cache": "prefix cache (APC)",
    "prefill_stride_rule": "cache hit equals cold prefill (stride rule)",
    "split_invariant_prefill": "split-invariant prefill",
    "kv_precision": "KV precision option (int8 / quantized)",
    "draft_family_coverage": "drafter families beyond MTP / DFlash",
    "spec_under_concurrency": "speculative decode with concurrent rows",
    "ngram_spec": "n-gram speculation",
    "jump_forward": "jump-forward (constrained decoding)",
    "lora_adapters": "per-request LoRA",
    "media_input": "image / audio / video input",
    "expert_stream": "MoE expert streaming",
    "ple_ssd_rows": "PLE rows from SSD",
    "ragged_kv": "ragged KV decode attention",
    "cache_store_opt_out": "per-request cache-store opt-out",
}


def serving_status(matrix: dict, feature: str, column: str) -> str:
    """Status of a feature on a serving column: the architecture column when it has the feature, else the path cell."""
    arch = matrix.get("architecture_columns", {}).get(column)
    if arch is not None and feature in arch:
        return arch[feature]["s"]
    cells = matrix["features"][feature]["cells"]
    if column in cells:
        return cells[column]["s"]
    raise KeyError(f"{feature}: no cell for {column}")


def modality_status(matrix: dict, feature: str, column: str) -> str:
    return matrix["modality_columns"][column][feature]["s"]


def render_settings(names: tuple[str, ...]) -> str:
    """Name, default, choices and stability of each setting, read from the registry."""
    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_engine import settings

    lines = ["| setting | default | choices | stability |", "|---|---|---|---|"]
    for name in names:
        s = settings.REGISTRY[name]
        default = "unset" if s.default is None else f"`{s.default}`"
        choices = ", ".join(f"`{c}`" for c in s.choices) if s.choices else ""
        lines.append(f"| `{name}` | {default} | {choices} | {s.stability} |")
    return "\n".join(lines)


def render_block(matrix: dict, block: str) -> str:
    _, kind, features = BLOCKS[block]
    if kind == "settings":
        return render_settings(features)
    columns = SERVING_COLUMNS if kind == "serving" else MODALITY_COLUMNS
    pick = serving_status if kind == "serving" else modality_status
    head = "| feature | " + " | ".join(label for label, _ in columns) + " |"
    lines = [head, "|---|" + "---|" * len(columns)]
    for feature in features:
        what = LABELS[feature]
        cells = " | ".join(pick(matrix, feature, col) for _, col in columns)
        lines.append(f"| {what} (`{feature}`) | {cells} |")
    return "\n".join(lines)


def marker(block: str, end: bool, *, mdx: bool = False) -> str:
    label = f"{'END' if end else 'BEGIN'} model-table:{block}"
    return f"{{/* {label} */}}" if mdx else f"<!-- {label} -->"


def splice(text: str, block: str, body: str) -> str:
    mdx = marker(block, False, mdx=True) in text
    start, stop = marker(block, False, mdx=mdx), marker(block, True, mdx=mdx)
    if start not in text or stop not in text:
        raise ValueError(f"missing {start} / {stop}")
    head, rest = text.split(start, 1)
    _, tail = rest.split(stop, 1)
    return f"{head}{start}\n{body}\n{stop}{tail}"


def current(text: str, block: str) -> str:
    mdx = marker(block, False, mdx=True) in text
    start, stop = marker(block, False, mdx=mdx), marker(block, True, mdx=mdx)
    return text.split(start, 1)[1].split(stop, 1)[0].strip("\n")


def main(argv: list[str]) -> int:
    matrix = json.loads(MATRIX.read_text())
    stale = []
    for block, (doc, _, _) in BLOCKS.items():
        path = ROOT / doc
        paths = [path]
        if path.suffix == ".mdx":
            paths += [
                path.with_name(path.stem + locale + ".mdx")
                for locale in (".zh-TW", ".zh-CN")
            ]
        for path in paths:
            text = path.read_text()
            new = splice(text, block, render_block(matrix, block))
            if new != text:
                stale.append(str(path.relative_to(ROOT)))
                if "--check" not in argv:
                    path.write_text(new)
    if stale and "--check" in argv:
        print("out of date: " + ", ".join(stale) + " (run scripts/gen_model_docs.py)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
