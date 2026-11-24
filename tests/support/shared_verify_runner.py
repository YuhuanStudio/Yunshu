"""Shared helpers of test_verify_runner.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


class Resp:
    def __init__(self, status=200, body=None, text=None, headers=None):
        self.status_code, self.headers = status, headers or {}
        self.text = text if text is not None else json.dumps(body)
        self._body = body

    def json(self):
        if self._body is None and not self.text.startswith(("{", "[")):
            raise ValueError("not json")
        return self._body if self._body is not None else json.loads(self.text)

    @property
    def content(self):
        return self.text.encode()

    def iter_text(self):
        yield self.text

    def iter_bytes(self):
        yield self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
