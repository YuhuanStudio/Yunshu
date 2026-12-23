"""The count_tokens measurement builds one picture request and sums every input token."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_the_request_and_the_token_sum():
    path = Path(__file__).resolve().parents[2] / "scripts/research/image_count.py"
    spec = importlib.util.spec_from_file_location("image_count", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    content = mod.body("m", (32, 32))["messages"][0]["content"]
    assert [b["type"] for b in content] == ["image", "text"]
    usage = {"input_tokens": 3, "cache_read_input_tokens": 4}
    assert mod.total(usage) == 7
