"""revmerge2 #5: completions streaming re-runs update_usage after the stop-count correction, so the
continuous usage on the last chunk equals the closing usage chunk (chat already did)."""

from __future__ import annotations

import json

from tests.support.wire_harness import Script, install


def test_continuous_usage_matches_the_closing_usage_after_a_stop(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["one ", "two ", "STOP", " three"]))
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": "hi",
            "stream": True,
            "stop": ["STOP"],
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        },
    )
    objs = [json.loads(b[6:]) for b in r.text.split("\n\n") if b.startswith("data: {")]
    closing = [o for o in objs if o.get("usage") and not o.get("choices")][-1]["usage"]
    last_chunk = [o for o in objs if o.get("choices")][-1]["usage"]
    assert last_chunk["completion_tokens"] == closing["completion_tokens"]
