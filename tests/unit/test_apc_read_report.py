"""A failed lazy read of an SSD checkpoint names the short file: MLX's "[read] Unable to read from file" carries no path."""

from __future__ import annotations

import json

import numpy as np

from yunshu_engine import apc_chunks


def _write(path, rows):
    data = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
    return apc_chunks.write_safetensors(path, {"k": ("F32", [rows, 4], data)}, {})


def test_report_flags_a_truncated_chunk_and_not_a_whole_one(tmp_path):
    whole = apc_chunks.chunk_path(tmp_path, "a" * 8)
    short = apc_chunks.chunk_path(tmp_path, "b" * 8)
    _write(whole, 16)
    size = _write(short, 16)
    with open(short, "r+b") as f:
        f.truncate(size - 5)
    main = tmp_path / "exact_1.safetensors"
    info = {"ids": ["a" * 8, "b" * 8, "c" * 8], "axes": {"k": 0}, "n": 48}
    apc_chunks.write_safetensors(
        main,
        {"k": ("F32", [2, 4], np.zeros((2, 4), np.float32))},
        {apc_chunks.META_KEY: json.dumps(info)},
    )
    report = apc_chunks.read_failure_report(tmp_path, main)
    assert "3 chunk(s) referenced, 2 not whole" in report
    assert "b" * 8 in report and f"size={size - 5} header_wants={size}" in report
    assert "c" * 8 in report and "FileNotFoundError" in report
    assert "open files" in report


def test_report_on_a_missing_checkpoint_does_not_raise(tmp_path):
    report = apc_chunks.read_failure_report(tmp_path, tmp_path / "gone.safetensors")
    assert "FileNotFoundError" in report
