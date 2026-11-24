"""Shared helpers of test_agent_client_compat.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations


def fake_body(output):
    return {
        "id": "resp_test",
        "object": "response",
        "model": "local",
        "created_at": 1,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "completed_at": 2,
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
