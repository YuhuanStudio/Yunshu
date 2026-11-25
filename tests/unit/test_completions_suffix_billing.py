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

from tests.support.wire_harness import Script, install


def _complete(monkeypatch, **extra):
    """An engine that streams past the stop string (a token can straddle it)."""
    client, _ = install(
        monkeypatch, Script(pieces=["one", " two", " STOP", " three", " four"])
    )
    r = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": "hi", "stop": ["STOP"], **extra},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_suffix_changes_neither_the_text_nor_the_billed_tokens(monkeypatch):
    """`suffix` is fill-in-the-middle context this engine does not use: the stop-sequence handling bills
    the same with and without it (it once chopped len(suffix) characters off the completion before searching
    for the stop, so the stop was missed and the overcount stayed)."""
    plain = _complete(monkeypatch)
    with_suffix = _complete(monkeypatch, suffix="0123456789 and then some")
    assert plain["choices"][0]["text"].strip() == "one two"
    assert with_suffix["usage"] == plain["usage"]
    assert with_suffix["choices"][0]["text"] == plain["choices"][0]["text"]
    assert "0123456789" not in with_suffix["choices"][0]["text"]


def test_a_streamed_completion_never_carries_the_suffix(monkeypatch):
    import json

    client, _ = install(monkeypatch, Script(pieces=["one", " two", " three"]))
    r = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": "hi", "stream": True, "suffix": "SUFFIX-CONTEXT"},
    )
    assert r.status_code == 200, r.text
    frames = [
        json.loads(line[6:])
        for line in r.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(c["text"] for f in frames for c in f.get("choices", []))
    assert text == "one two three"
    assert "SUFFIX" not in r.text
