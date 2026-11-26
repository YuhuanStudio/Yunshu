"""Shared helpers of test_structural_tag.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations


class ByteTokenizer:
    tokens = [bytes([i]) for i in range(256)] + [b"<eos>"]
    eos_token_id = 256
    bos_token_id = None

    def __call__(self, text):
        return list(text if isinstance(text, bytes) else text.encode())
