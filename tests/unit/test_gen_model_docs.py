"""scripts/gen_model_docs.py: the family / modality / settings tables in the model docs equal path_matrix.json and the settings registry (no MLX)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gen_model_docs", ROOT / "scripts" / "gen_model_docs.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

MATRIX = json.loads(gen.MATRIX.read_text())

SYNTHETIC = {
    "architecture_columns": {"flashnext": {"f1": {"s": "missing"}}},
    "modality_columns": {"image": {"f1": {"s": "engaged"}}},
    "features": {
        "f1": {
            "what": "x",
            "cells": {"batch": {"s": "engaged"}, "generic": {"s": "na"}},
        },
        "f2": {
            "what": "y",
            "cells": {"batch": {"s": "na"}, "generic": {"s": "partial"}},
        },
    },
}


def test_serving_status_prefers_the_architecture_column_and_falls_back_to_the_path_cell():
    assert gen.serving_status(SYNTHETIC, "f1", "flashnext") == "missing"
    assert gen.serving_status(SYNTHETIC, "f2", "batch") == "na"
    assert gen.serving_status(SYNTHETIC, "f1", "generic") == "na"
    with pytest.raises(KeyError):
        gen.serving_status(SYNTHETIC, "f2", "flashnext")


def test_modality_status_reads_the_modality_column():
    assert gen.modality_status(SYNTHETIC, "f1", "image") == "engaged"


def test_splice_replaces_only_the_block_and_is_idempotent():
    text = f"a\n{gen.marker('x', False)}\nold\n{gen.marker('x', True)}\nb\n"
    once = gen.splice(text, "x", "new")
    assert once == f"a\n{gen.marker('x', False)}\nnew\n{gen.marker('x', True)}\nb\n"
    assert gen.splice(once, "x", "new") == once
    assert gen.current(once, "x") == "new"


def test_splice_refuses_a_doc_without_the_markers():
    with pytest.raises(ValueError):
        gen.splice("no markers", "x", "new")


def test_mdx_tables_keep_jsx_comments_and_round_trip():
    text = f"before\n{gen.marker('x', False, mdx=True)}\nold\n{gen.marker('x', True, mdx=True)}\nafter\n"
    new = gen.splice(text, "x", "new")
    assert "<!--" not in new
    assert gen.current(new, "x") == "new"
    assert gen.splice(new, "x", "new") == new


@pytest.mark.parametrize("block", sorted(gen.BLOCKS))
def test_the_checked_in_table_equals_the_matrix(block):
    doc, kind, _ = gen.BLOCKS[block]
    text = (ROOT / doc).read_text()
    assert gen.current(text, block) == gen.render_block(MATRIX, block), (
        f"{doc}: block {block} is out of date; run scripts/gen_model_docs.py"
    )


def test_every_row_has_a_label_and_a_cell_in_every_column():
    for block, (_, kind, rows) in gen.BLOCKS.items():
        if kind == "settings":
            continue
        for feature in rows:
            assert feature in gen.LABELS, f"{block}: {feature} has no label"
            for _, col in (
                gen.SERVING_COLUMNS if kind == "serving" else gen.MODALITY_COLUMNS
            ):
                pick = gen.serving_status if kind == "serving" else gen.modality_status
                assert pick(MATRIX, feature, col) in (
                    "engaged",
                    "na",
                    "partial",
                    "missing",
                )


def test_every_setting_named_by_a_block_exists():
    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_engine import settings

    for block, (_, kind, names) in gen.BLOCKS.items():
        if kind == "settings":
            for name in names:
                assert name in settings.REGISTRY, f"{block}: {name}"


def test_the_expert_streaming_page_states_the_real_default():
    """EXPERT_STREAMING.md said the setting defaulted to 0 (off) after the default became automatic (-1)."""
    # source-scan: a documentation page must state the registry's real default (the page, not code, is under test)
    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_engine import settings

    assert settings.REGISTRY["YUNSHU_ESTREAM_RESIDENT"].default == -1.0
    text = (ROOT / "docs" / "guides" / "EXPERT_STREAMING.md").read_text()
    assert "| `-1` (default) | Automatic." in text
    assert "It is off by default" not in text
    assert "(default) | Off." not in text
