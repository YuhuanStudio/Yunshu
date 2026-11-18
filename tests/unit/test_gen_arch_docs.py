"""scripts/gen_arch_docs.py: the renderer on synthetic declarations (no MLX), and docs/ARCHITECTURES.md equals the real manifests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gen_arch_docs", ROOT / "scripts" / "gen_arch_docs.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _arch(name, ok, broken=(), fallback=False, types=("t1",)):
    return {
        "name": name,
        "model_types": list(types),
        "fallback": fallback,
        "features": {"spec_mtp": (ok, "head" if ok else "", "" if ok else "no head")},
        "blocks": {
            "lane_matmul": (
                not ok,
                "lane" if not ok else "",
                "upstream forward" if ok else "",
            )
        },
        "rules_broken": list(broken),
    }


DATA = {
    "archs": [
        _arch("alpha", True, types=("a1", "a2")),
        _arch("beta", False, ("r1",), True, ()),
    ],
    "rules": [("r1", "why one"), ("r2", "why two")],
}


def test_the_matrix_has_one_column_per_arch_and_yes_no_cells():
    text = gen.render(DATA)
    assert "| feature | alpha | beta |" in text
    assert "| `spec_mtp` | yes | no |" in text
    assert "| `lane_matmul` | no | yes |" in text


def test_model_types_and_the_fallback_label():
    text = gen.render(DATA)
    assert "| alpha | `a1`, `a2` |" in text
    assert "| beta (fallback) | chosen by structure |" in text


def test_every_note_carries_its_detail_or_its_reason():
    text = gen.render(DATA)
    assert "- `spec_mtp`: yes, head" in text
    assert "- `spec_mtp`: no, no head" in text
    assert "- `lane_matmul`: no, upstream forward" in text


def test_a_broken_rule_is_marked_for_its_arch_only():
    text = gen.render(DATA)
    assert "| `r1` | why one | ok | broken |" in text
    assert "| `r2` | why two | ok | ok |" in text


def test_the_page_is_deterministic():
    assert gen.render(DATA) == gen.render(DATA)


def test_the_checked_in_page_matches_the_manifests():
    pytest.importorskip("mlx.core")
    assert (ROOT / "docs" / "ARCHITECTURES.md").read_text() == gen.render(gen.collect())


def test_check_mode_flags_a_stale_or_missing_page(tmp_path, monkeypatch):
    out = tmp_path / "ARCHITECTURES.md"
    monkeypatch.setattr(gen, "OUT", out)
    monkeypatch.setattr(gen, "collect", lambda: DATA)
    assert gen.main(["--check"]) == 1  # missing
    assert gen.main([]) == 0 and out.read_text() == gen.render(DATA)
    assert gen.main(["--check"]) == 0
    out.write_text(out.read_text() + "x")
    assert gen.main(["--check"]) == 1  # stale
