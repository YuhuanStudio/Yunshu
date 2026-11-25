from tests.support.wire_harness import Script, install


def _chat(monkeypatch, pieces, **extra):
    client, _ = install(monkeypatch, Script(pieces=pieces))
    r = client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra},
    )
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]


def test_reasoning_is_split_from_the_answer_even_with_thinking_disabled(monkeypatch):
    msg = _chat(
        monkeypatch, [("plan it", "reasoning"), "the answer"], enable_thinking=False
    )
    assert msg["content"] == "the answer"
    assert "<think>" not in (msg["content"] or "")
    assert msg.get("reasoning_content") == "plan it"
