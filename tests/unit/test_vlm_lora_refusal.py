"""A VLM load has no adapter manager, so lora_adapter is refused with a stable message (engine._check_request_supported)."""

from yunshu_engine.engine import Engine


class _VlmStub:
    model_name = "vlm-stub"
    _batch_runner = None

    def get_lora_manager(self):
        return None


class _TextStub(_VlmStub):
    def get_lora_manager(self):
        return object()


def test_vlm_load_refuses_lora_adapter_with_stable_message():
    try:
        Engine._check_request_supported(_VlmStub(), [], [], {"lora_adapter": "a1"})
    except ValueError as exc:
        assert str(exc) == (
            "lora_adapter is not supported for model 'vlm-stub' (no adapters registered)"
        )
    else:
        raise AssertionError("a VLM load must refuse lora_adapter")


def test_text_load_with_a_bank_does_not_refuse_lora_adapter():
    # the bank exists, so the LoRA check passes; the next check (batch runner) raises RuntimeError on this stub
    try:
        Engine._check_request_supported(_TextStub(), [], [], {"lora_adapter": "a1"})
    except RuntimeError:
        pass
    except ValueError as exc:
        raise AssertionError(f"unexpected refusal: {exc}") from exc
