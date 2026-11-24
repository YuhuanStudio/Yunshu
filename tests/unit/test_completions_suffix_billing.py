"""(MED): completions stop-correction stripped req.suffix from the
ACTUAL completion → completion_tokens (ct) undercount (billing bug).

Since the OpenAI `suffix` (FIM context) is NEVER appended to `text` (this
engine has no FIM template). The stop-sequence overcount-correction block, however,
still chopped `len(req.suffix)` chars off `_raw` BEFORE searching for the stop
string — truncating real generated content, so the recomputed `ct` was wrong.
Output text was unaffected (the return uses `text`, not `_raw`). Fix: remove the
suffix-truncation lines so the correction operates on the true completion.

Source-level guard test (the bug lived in a deep per-request closure that's hard
to exercise without a live engine).
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def _complete(monkeypatch, **extra):
    """An engine that returns the text past the stop string (a token can straddle it), 6 tokens billed."""
    from tests.support.engine_stub import loaded_engine, result
    from tests.support.gateway_registry import set_engine
    from tests.support.wire_harness import _Tok
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("m", tokenizer=_Tok())

    async def generate(prompt=None, **kw):
        return result("one two STOP three four", prompt_tokens=1, completion_tokens=6)

    monkeypatch.setattr(engine, "generate", generate)
    set_engine(engine)
    try:
        r = TestClient(create_app()).post(
            "/v1/completions",
            json={"model": "m", "prompt": "hi", "stop": ["STOP"], **extra},
        )
    finally:
        set_engine(None)
    assert r.status_code == 200, r.text
    return r.json()


def test_suffix_changes_neither_the_text_nor_the_billed_tokens(monkeypatch):
    """`suffix` is fill-in-the-middle context this engine does not use: the stop-sequence token correction bills
    the same with and without it (it once chopped len(suffix) characters off the completion before searching
    for the stop, so the stop was missed and the overcount stayed)."""
    plain = _complete(monkeypatch)
    with_suffix = _complete(monkeypatch, suffix="0123456789 and then some")
    assert (
        plain["usage"]["completion_tokens"] == 2
    )  # "one two" re-counted, not the engine's 6
    assert with_suffix["usage"] == plain["usage"]
    assert with_suffix["choices"][0]["text"] == plain["choices"][0]["text"]
    assert "0123456789" not in with_suffix["choices"][0]["text"]
