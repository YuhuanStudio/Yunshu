"""The ALL_CAPS audit lists only module-level scalar constants, with their line numbers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import allcaps_audit as aa  # noqa: E402
from allcaps_audit import audit  # noqa: E402

SRC_INT = """\
import os

MAX_ROWS = 64
"""

SRC_STR_AND_OTHERS = """\
MODEL_TAG = "qwen"
lower_name = 3
PAIR_VALUE = (1, 2)
NEG_LIMIT = -1.5
EXTRA_FLAG = 1


class Box:
    INNER_CONST = 7
"""


def _write_tree(tmp_path: Path) -> Path:
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "a.py").write_text(SRC_INT, encoding="utf-8")
    (root / "sub" / "b.py").write_text(SRC_STR_AND_OTHERS, encoding="utf-8")
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "c.py").write_text("SHOULD_SKIP = 1\n", encoding="utf-8")
    return root


def test_lists_only_module_level_scalar_all_caps(tmp_path: Path) -> None:
    rows = audit(_write_tree(tmp_path))
    got = [(r["file"], r["line"], r["name"], r["value"]) for r in rows]
    assert got == [
        ("a.py", 3, "MAX_ROWS", 64),
        ("sub/b.py", 1, "MODEL_TAG", "qwen"),
        ("sub/b.py", 4, "NEG_LIMIT", -1.5),
        ("sub/b.py", 5, "EXTRA_FLAG", 1),
    ]


def test_skips_pycache_and_tuples_and_lowercase(tmp_path: Path) -> None:
    rows = audit(_write_tree(tmp_path))
    names = {r["name"] for r in rows}
    assert "SHOULD_SKIP" not in names
    assert "PAIR_VALUE" not in names
    assert "lower_name" not in names
    assert "INNER_CONST" not in names


def test_unowned_drops_registered_and_allowlisted_constants():
    rows = [
        {
            "file": "yunshu_engine/settings.py",
            "line": 1,
            "name": "MAX_EXPERIMENTAL",
            "value": 8,
        },
        {"file": "a.py", "line": 1, "name": "SETTING_NAME", "value": "YUNSHU_X"},
        {"file": "a.py", "line": 2, "name": "TUNE_A", "value": 4},
        {"file": "a.py", "line": 3, "name": "TUNE_B", "value": 5},
    ]
    left = aa.unowned(rows, {"a.py:TUNE_A": "measured 2026-11-20"})
    assert [r["name"] for r in left] == ["TUNE_B"]


def test_allowlist_is_shrink_only_and_every_entry_still_exists():
    root = Path(__file__).resolve().parents[2] / "python"
    rows = aa.audit(root)
    allow = aa.load_allowlist()
    live = {f"{r['file']}:{r['name']}" for r in rows}
    assert not [k for k in allow if k not in live], (
        "an allowlist entry names a constant that is gone: delete it"
    )
    new = aa.unowned(rows, allow)
    assert not new, (
        f"new unowned ALL_CAPS tuning constants (register in settings.py or add to the allowlist with a reason): {[(r['file'], r['name']) for r in new][:10]}"
    )
    assert all(v.strip() for v in allow.values())
