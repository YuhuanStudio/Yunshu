"""to_engine_kwargs: None extras are omitted, unset plain fields ride as None (the engine's own default)."""

from yunshu_gateway.wire.request import CanonicalRequest, cache_kwargs, to_engine_kwargs


def test_none_extras_are_omitted_and_plain_fields_pass_as_none():
    kw = to_engine_kwargs(
        CanonicalRequest(
            max_tokens=4, extra={"prompt_cache_key": None, "lora_adapter": "a"}
        )
    )
    assert "prompt_cache_key" not in kw and kw["lora_adapter"] == "a"
    assert (
        kw["priority"] is None
        and kw["spec_decode"] is None
        and kw["ignore_eos"] is None
    )
    assert kw["timeout_seconds"] is None and "json_schema" not in kw


def test_cache_kwargs_only_for_the_renderer_contract():
    class Plain:
        pass

    class Renderer:
        def _runner_input(self):
            return None

    assert cache_kwargs(Plain(), prompt_cache_key="k") == {}
    assert cache_kwargs(Renderer(), prompt_cache_key="k") == {"prompt_cache_key": "k"}
