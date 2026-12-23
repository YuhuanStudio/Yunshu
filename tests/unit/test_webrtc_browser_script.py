"""The browser proof refuses ports outside its range (the run itself needs Chromium)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "webrtc_browser.py"
)


def test_only_the_test_ports_are_served():
    spec = importlib.util.spec_from_file_location("webrtc_browser", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["127.0.0.1", "8000"]) == 2
