"""The SDK-evidence script's classifiers (CPU only): an SDK API error passes, a parse failure and a leaked secret do not."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anthropic
import httpx
import openai

SPEC = importlib.util.spec_from_file_location(
    "stream_error_sdk",
    Path(__file__).resolve().parents[2] / "scripts/research/stream_error_sdk.py",
)
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)

REQ = httpx.Request("POST", "http://x/v1")


def test_sdk_api_error_passes_and_a_parse_failure_does_not():
    ok, _ = script.classify_openai_failure(
        openai.APIError("Internal server error", REQ, body=None)
    )
    assert ok
    ok, _ = script.classify_openai_failure(ValueError("Expecting value: line 1"))
    assert not ok
    ok, _ = script.classify_anthropic_failure(
        anthropic.APIError("Internal server error", REQ, body=None)
    )
    assert ok


def test_a_leaked_secret_fails_the_case():
    ok, _ = script.classify_openai_failure(
        openai.APIError(script.SECRET, REQ, body=None)
    )
    assert not ok


def test_an_authentication_failure_is_not_a_pass():
    resp = httpx.Response(401, request=REQ)
    exc = openai.AuthenticationError(
        "Invalid or missing API key", response=resp, body=None
    )
    assert not script.classify_openai_failure(exc)[0]
    exc = anthropic.AuthenticationError(
        "Internal server error", response=resp, body=None
    )
    assert not script.classify_anthropic_failure(exc)[0]
