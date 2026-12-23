"""multi-prompt prompt_tokens failure-robustness.

completions multi-prompt prompt_tokens summed by arithmetic stride
  (results[i*_per_prompt]) which mis-samples when a partial generation failure removes a
  result. Now deduped by the real prompt index captured before the tag is dropped.

(The tenant TPM settle tests have been removed along with the multi-tenant
TenantManager stack — out of scope for the single-consumer refocus.)
"""

from __future__ import annotations


def test_completions_bills_each_prompt_once_and_every_choice(monkeypatch):
    from tests.support.wire_harness import Script, install

    client, _eng = install(monkeypatch, Script())
    r = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": ["a b", "c d e"], "n": 2, "max_tokens": 8},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["choices"]) == 4
    # the scripted engine reports 7 prompt tokens per prompt: two prompts, not four choices
    assert body["usage"]["prompt_tokens"] == 14
    assert body["usage"]["completion_tokens"] == 12

    # the old stride (i*_per_prompt with _per_prompt=2) would read results[0],results[2],results[4]
    # → 10 + 30 + (out of range) and could double-count p2 / skip p1 entirely — wrong.
