"""Path-parity guard: no optimization is wired into only some serving paths by accident.

python/yunshu_engine/path_matrix.json lists every optimization / capability and, for
each serving path, whether it is engaged (with a code needle that must be present),
not applicable (with a reason) or missing / partial (with an owner, an impact and,
where useful, a needle that must stay absent). Adding an optimization module or a
performance setting without a row here fails this test; wiring a documented gap makes
the "absent" needle appear and fails it too, so the matrix is updated in the same
commit as the wiring (flip the cell to engaged and add its evidence).

Static inspection only: no MLX import, no GPU.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "python"
MATRIX = json.loads((PKG / "yunshu_engine" / "path_matrix.json").read_text())
STATUSES = {"engaged", "na", "missing", "partial"}
IMPACTS = {"high", "medium", "low"}
OWNERS = {
    "gspec",
    "decode16",
    "flashnext80",
    "apcomni",
    "memidle",
    "unassigned",
    "modv2",
    "modal",
    "refactor",
    "fnfuse",
}
# Module-name shapes that carry an optimization (a new one needs a decision).
OPT_PATTERNS = re.compile(
    r"^(draft_vocab|copy_.*|dflash_.*|spec_.*|adaptive_spec|apc_.*|mtp_.*|tree_.*|"
    r".*ngram.*|suffix_.*|cache_(?:decode|prefill|restore)|keyed_sampling|"
    r"constrained_spec|grammar_.*|kv_(?:quantization|optimizations)|"
    r"mlxvlm_mtp|tool_.*grammar|tool_call_grammar)$"
)


def _read(rel: str) -> str:
    path = ROOT / rel
    assert path.is_file(), f"{rel} does not exist"
    return path.read_text()


def _is_kernel(parts: list[str]) -> bool:
    return len(parts) > 1 and (
        parts[1] == "kernels" or (parts[1] == "arch" and "kernels" in parts[2:])
    )


def _is_driver(parts: list[str]) -> bool:
    """round_driver modules, and the family layers an arch package holds for the driver."""
    return len(parts) > 1 and (
        parts[1] == "round_driver"
        or (parts[1] == "arch" and parts[-1].startswith("flashnext"))
    )


def _modules() -> dict[str, Path]:
    mods = {}
    for p in PKG.rglob("*.py"):
        if "_vendor" in p.parts or "__pycache__" in p.parts:
            continue
        mods[
            ".".join(p.relative_to(PKG).with_suffix("").parts).removesuffix(".__init__")
        ] = p
    return mods


def _importers() -> dict[str, set[str]]:
    mods = _modules()
    users: dict[str, set[str]] = {m: set() for m in mods}
    for name, p in mods.items():
        pkg = name.rsplit(".", 1)[0] if p.name != "__init__.py" else name
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".")
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([base] if base else []))
                targets.append(base)
                targets += [f"{base}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                targets += [a.name for a in node.names]
            for t in targets:
                if t in users and t != name:
                    users[t].add(name)
    return users


def _cells():
    for fid, feat in MATRIX["features"].items():
        for path, cell in feat["cells"].items():
            yield fid, path, cell


def test_every_feature_has_every_path():
    paths = set(MATRIX["paths"])
    for fid, feat in MATRIX["features"].items():
        assert set(feat["cells"]) == paths, (
            f"{fid}: cells must cover exactly {sorted(paths)}"
        )
        assert (ROOT / feat["module"]).exists(), (
            f"{fid}: module {feat['module']} missing"
        )


def test_cells_are_decided():
    for fid, path, cell in _cells():
        where = f"{fid}/{path}"
        assert cell["s"] in STATUSES, where
        if cell["s"] == "engaged":
            assert cell.get("ev"), f"{where}: engaged needs evidence"
        else:
            assert cell.get("why"), f"{where}: {cell['s']} needs a reason"
        if cell["s"] in ("missing", "partial"):
            assert cell.get("owner") in OWNERS, (
                f"{where}: owner must be one of {sorted(OWNERS)}"
            )
            assert cell.get("impact") in IMPACTS, where


def test_engaged_evidence_is_in_the_code():
    for fid, path, cell in _cells():
        for rel, needle in cell.get("ev", []):
            assert needle in _read(rel), (
                f"{fid}/{path}: '{needle}' no longer in {rel}; the wiring moved or was "
                "removed, update path_matrix.json"
            )


def test_documented_gaps_are_still_gaps():
    """Wiring a gap must flip its cell to engaged in the same commit."""
    for fid, path, cell in _cells():
        for rel, needle in cell.get("absent", []):
            assert needle not in _read(rel), (
                f"{fid}/{path}: '{needle}' now appears in {rel}: the gap looks wired. "
                "Flip this cell to engaged in path_matrix.json (and add evidence)."
            )


def test_exclusions_and_duplicates_are_grounded():
    for ex in MATRIX["exclusions"]:
        assert ex["kind"] in ("fundamental", "unimplemented"), ex["id"]
        assert ex["why"], ex["id"]
        for rel, needle in ex["ev"]:
            assert needle in _read(rel), (
                f"exclusion {ex['id']}: '{needle}' gone from {rel}"
            )
    for dup in MATRIX["duplicates"]:
        assert len(dup["impls"]) >= 2 and dup["unify"], dup["id"]
        for rel in dup["impls"]:
            assert (ROOT / rel).exists(), f"duplicate {dup['id']}: {rel} missing"


def test_new_optimization_modules_need_a_decision():
    known = {f["module"] for f in MATRIX["features"].values()}
    known |= set(MATRIX["modules_other"]) | set(MATRIX["orphans"])
    undecided = []
    for name, p in _modules().items():
        rel = str(p.relative_to(ROOT))
        parts = name.split(".")
        if parts[0] != "yunshu_engine" or p.name == "__init__.py":
            continue
        in_kernels = _is_kernel(parts)
        in_driver = _is_driver(parts)
        if not (in_kernels or in_driver or OPT_PATTERNS.match(parts[-1])):
            continue
        if rel in known or any(rel.startswith(k.rstrip("/") + "/") for k in known):
            continue
        undecided.append(rel)
    assert not undecided, (
        "optimization modules with no row in path_matrix.json (add a feature, or an entry "
        f"in modules_other with a reason): {undecided}"
    )


def test_orphan_modules_are_exactly_the_declared_ones():
    users = _importers()
    pattern_modules = {
        str(p.relative_to(ROOT)): name
        for name, p in _modules().items()
        if name.startswith("yunshu_engine.")
        and p.name != "__init__.py"
        and (
            _is_kernel(name.split("."))
            or _is_driver(name.split("."))
            or OPT_PATTERNS.match(name.split(".")[-1])
        )
    }
    orphans = {rel for rel, name in pattern_modules.items() if not users[name]}
    declared = set(MATRIX["orphans"])
    assert orphans == declared, (
        f"optimization modules nobody imports: undeclared {sorted(orphans - declared)}, "
        f"declared but now imported (remove from orphans) {sorted(declared - orphans)}"
    )
    for rel, why in MATRIX["orphans"].items():
        assert why, rel


def test_performance_settings_have_a_decision():
    from yunshu_engine import settings

    cats = set(MATRIX["settings_categories"])
    mapped = MATRIX["settings"]
    features = set(MATRIX["features"])
    perf = {n for n, s in settings.REGISTRY.items() if s.category in cats}
    assert perf - set(mapped) == set(), (
        f"settings with no path decision (add to path_matrix.json settings): {sorted(perf - set(mapped))}"
    )
    assert set(mapped) - set(settings.REGISTRY) == set(), (
        "settings map lists unknown names"
    )
    from yunshu_engine.arch import registry

    families = {e.name for e in registry.ENTRIES}
    for name, target in mapped.items():
        if target.startswith("family-only:"):
            # a setting that belongs to one family's own path: "family-only: <family>: <reason>", the family a registered arch entry
            _, family, reason = (part.strip() for part in target.split(":", 2))
            assert family in families and reason, f"{name}: {target}"
            continue
        assert target in features or target.startswith("text-only"), f"{name}: {target}"


def test_gap_budget_only_shrinks():
    """missing + partial cells may not grow without an explicit budget bump here."""
    gaps = sum(1 for _, _, c in _cells() if c["s"] in ("missing", "partial"))
    assert gaps == MATRIX["gap_budget"], (
        f"{gaps} gap cells but gap_budget is {MATRIX['gap_budget']}: when a gap is closed lower "
        "gap_budget; a new gap needs a reviewer's decision, not a silent bump"
    )


def _section_gaps(section: dict) -> int:
    return sum(
        1
        for name, cells in section.items()
        if name != "_doc"
        for cell_id, cell in cells.items()
        if cell_id != "_doc" and cell["s"] in ("missing", "partial")
    )


def test_all_gap_cells_only_shrink():
    """Every gap cell (features x paths, architecture columns, modality columns) may not grow."""
    gaps = (
        sum(1 for _, _, c in _cells() if c["s"] in ("missing", "partial"))
        + _section_gaps(MATRIX["architecture_columns"])
        + _section_gaps(MATRIX["modality_columns"])
    )
    assert gaps == MATRIX["gap_budget_all"], (
        f"{gaps} gap cells but gap_budget_all is {MATRIX['gap_budget_all']}: when a gap is closed lower "
        "gap_budget_all; a new gap needs a reviewer's decision, not a silent bump"
    )


@pytest.mark.parametrize("fid", sorted(MATRIX["features"]))
def test_feature_ids_are_slugs(fid):
    assert re.fullmatch(r"[a-z0-9_]+", fid)


# User 2026-09-28 / 2026-10-24: no more paths, and no new feature that only works on a benchmark-shaped path. The
# guard above only recorded divergence (55 gap cells, never driven down); these two make it block. The path set
# may only shrink as paths merge into the one runner.
PATHS_2026_10_24 = {"mtp", "dflash", "batch", "generic", "text"}
FEATURES_2026_10_24 = {
    "apc_prefix_cache",
    "batch_invariant_kernels",
    "cancel",
    "constrained_bitmask_engine",
    "copy_rounds",
    "cost_aware_depth",
    "draft_family_coverage",
    "draft_topk_tree",
    "draft_vocab",
    "gc_policy",
    "guided_spec",
    "idle_memory_return",
    "jump_forward",
    "kv_precision",
    "lane_linear",
    "lane_promotion",
    "logprobs",
    "lora_adapters",
    "media_input",
    "next_turn_rehearsal",
    # NAX coverage census (2026-11-19): a recorded-gaps feature, not a new optimization (docs/research/modv2/NAX_COVERAGE.md)
    "nax_linear",
    "penalties_in_spec",
    "ple_device_lookup",
    "ple_ssd_rows",
    "prefill_kernels",
    "prefill_stride_rule",
    "qwen4_fused_hc",
    "ragged_kv",
    "sampled_spec",
    "spec_under_concurrency",
    "thinking_budget",
    "tree_drafts",
    "weight_quant_on_load",
}
# The paths real traffic takes (27B agents: one request on the lane, concurrent requests in the shared batch).
REAL_TRAFFIC_PATHS = ("dflash", "batch")


def test_no_new_serving_path():
    extra = set(MATRIX["paths"]) - PATHS_2026_10_24
    assert not extra, (
        f"new serving path(s) {sorted(extra)}: paths may only merge into the one runner "
        "(DECISIONS 2026-10-24), never be added"
    )


def test_new_features_work_on_the_real_traffic_paths():
    for fid, feature in MATRIX["features"].items():
        if fid in FEATURES_2026_10_24:
            continue
        for path in REAL_TRAFFIC_PATHS:
            if path not in MATRIX["paths"]:
                continue
            status = feature["cells"].get(path, {}).get("s")
            assert status in ("engaged", "na"), (
                f"new feature {fid!r} is {status!r} on {path!r}: a new optimization or capability must be engaged "
                "on the paths real traffic takes (sampled and concurrent included), not only on a benchmark path"
            )


# Real-run evidence (VERIFY2 F24, 11-24 audit): `ev` proves the wiring is in the code, `run` proves a real run engaged it: the newest PASS of
# a verification cell covering feature:<f>@<column> (results store run id) or a gpuq job cited in the cell's why
# (scripts/dev/path_matrix_evidence.py rebuilds the field). An engaged cell without `run` must be listed here with the reason it has none;
# the list may only shrink, and a NEW engaged cell without evidence fails.
UNPROVEN_ENGAGED = frozenset(
    [
        "ple_ssd_rows@generic",
        "qwen4_fused_hc@generic",
        "sdpa_chunk_pre_nax@generic",
        "pil_channels_last@generic",
        "qwen4_gdn_fused@generic",
        "wired_limit_generation@batch",
        "generation_suppress_default@batch",
        "generation_suppress_default@generic",
        "grammar_dead_end_isolation@batch",
        "grammar_dead_end_isolation@generic",
    ]
)
# pil_channels_last@generic (modm13): the installed mlx-vlm (>= 0.7.9) fixes PIL layout itself, so the wrapped helper is never reached
# with a PIL image and no real run can raise the counter (job 1125-091217: +0 on gemma-4-e4b); the unit test covers the old-pin patch.
# MODV2 (the last five): no real run can engage them on this machine. wired_limit_generation@batch: no packed checkpoint is above half the
# working set (Flash-Next, 77 GB on disk, is 46 GiB resident against 53.7 GiB; the same BatchRunner._hold_wired_limit is proved on the generic
# layer by GLM-5.3). generation_suppress_default: no chat checkpoint on disk declares suppress_tokens in generation_config.json (whisper only).
# grammar_dead_end_isolation: no real grammar dead-ends (byte-fallback vocabularies can spell any text); the isolation is proved by
# test_vlm_runner_row_isolation.py / test_round_driver_generic.py with a stand-in grammar.


def test_engaged_cells_carry_a_real_run_or_are_listed_as_unproven():
    bare = set()
    for fid, path, cell in _cells():
        if cell["s"] != "engaged":
            continue
        run = cell.get("run")
        if run:
            assert all(("run" in r and "cell" in r) or "job" in r for r in run), (
                f"{fid}/{path}: run entries are {{run, cell, model, status}} or {{job}}"
            )
        else:
            bare.add(f"{fid}@{path}")
    new = sorted(bare - UNPROVEN_ENGAGED)
    gone = sorted(UNPROVEN_ENGAGED - bare)
    assert not new, (
        f"engaged without real-run evidence (run the covering cell and rerun scripts/dev/path_matrix_evidence.py --write, or declare the cell partial): {new}"
    )
    assert not gone, (
        f"UNPROVEN_ENGAGED entries that now have evidence or are no longer engaged (delete them): {gone}"
    )


def test_ocr_column_has_no_missing_cell_and_no_reason_the_code_contradicts():
    """OCREngine generates through Engine.generate (a round-driver row): no OCR cell may be missing (a partial one
    names its pending run), and none
    may say it loads through mlx_vlm.load, bypasses prepare_media, or has no prefix cache / adapt_messages."""
    # source-scan: the OCR route cannot run without the real checkpoint; the column is checked against the engine source text
    src = (ROOT / "python/yunshu_engine/ocr_engine.py").read_text()
    assert "self._vlm.generate(" in src and "Engine(self._model_path)" in src
    stale = (
        "mlx_vlm.load",
        "not prepare_media",
        "no prefix cache",
        "no adapt_messages",
        "not a driver row",
    )
    for cell_id, cell in MATRIX["modality_columns"]["ocr"].items():
        assert cell["s"] in ("engaged", "na", "partial"), (
            f"ocr/{cell_id} is missing: engage it or declare the exclusion"
        )
        assert not any(s in cell.get("why", "") for s in stale), (
            f"ocr/{cell_id}: reason contradicts ocr_engine.py"
        )
