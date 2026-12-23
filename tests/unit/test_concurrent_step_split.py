"""CPU preflight for the concurrent step capture harness."""

import importlib.util
from types import SimpleNamespace

import pytest

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "concurrent_step_split", harness_path("concurrent_step_split.py")
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_multirow_capture_refuses_missing_rows_path():
    probe.require_rows_gdn(SimpleNamespace(), 1)
    with pytest.raises(ValueError, match="_gated_delta_rows"):
        probe.require_rows_gdn(SimpleNamespace(), 2)
    probe.require_rows_gdn(SimpleNamespace(_gated_delta_rows=lambda: None), 2)


def test_row_parity_uses_text_instead_of_request_metadata():
    a = SimpleNamespace(new_text="same", request_id="first", ttft=1)
    b = SimpleNamespace(new_text="same", request_id="second", ttft=9)
    assert str(a) != str(b)
    assert probe.piece_text(a) == probe.piece_text(b) == "same"
    assert probe.piece_text("plain") == "plain"
