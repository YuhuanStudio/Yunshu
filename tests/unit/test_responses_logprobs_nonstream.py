"""Non-stream /v1/responses returns the engine's logprobs on the output_text part."""

from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine, result
from tests.support.gateway_registry import set_engine


def test_nonstream_logprobs_reach_the_output_text_part(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("responses-lp-test")
    lps = [
        {
            "token": "Hi",
            "logprob": -0.25,
            "top_logprobs": [{"token": "Hi", "logprob": -0.25}],
        }
    ]

    async def generate(messages=None, prompt=None, **kwargs):
        assert kwargs.get("logprobs")
        return result(text="Hi", prompt_tokens=3, completion_tokens=1, logprobs=lps)

    monkeypatch.setattr(engine, "generate", generate)
    from yunshu_gateway.main import create_app

    set_engine(engine)
    try:
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            r = client.post(
                "/v1/responses",
                json={
                    "model": engine.model_name,
                    "input": "hi",
                    "logprobs": True,
                    "top_logprobs": 1,
                },
            )
        assert r.status_code == 200, r.text
        part = next(i for i in r.json()["output"] if i["type"] == "message")["content"][
            0
        ]
        assert part["logprobs"] and part["logprobs"][0]["token"] == "Hi"
    finally:
        set_engine(None)
