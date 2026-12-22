from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "icon_tiles", Path(__file__).resolve().parents[2] / "scripts/research/icon_tiles.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_blank_means_no_loaded_image():
    facts = {
        "slots": [
            {"img": True, "loaded": True},
            {"img": False, "loaded": False},
            {"img": True, "loaded": False},
        ],
        "providers": [{"id": "search-provider-brave", "loaded": False}],
    }
    assert mod.summarize(facts) == {
        "model_tiles": 3,
        "model_blank": 2,
        "provider_tiles": 1,
        "provider_blank": 1,
    }


def test_empty_page_counts_zero():
    assert mod.summarize({}) == {
        "model_tiles": 0,
        "model_blank": 0,
        "provider_tiles": 0,
        "provider_blank": 0,
    }
