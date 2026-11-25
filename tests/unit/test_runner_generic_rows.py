"""Regression (M1 C8): the runner builds generic-layer rows with the model's prompt inputs.

The generic adapter's admit stage requires ``prompt_kwargs``; the runner must pick the generic request from the layer
(``caps.identity_logits`` of ``getattr(driver, "layer", None)``; test fakes may lack a layer), not from a driver attribute that M1 removed."""

import inspect


def test_runner_reads_the_layer_not_a_driver_flag():
    # source-scan: structure guard, the runner asks the layer's caps and never a driver-level family flag
    from yunshu_engine import batch_runner

    src = inspect.getsource(batch_runner)
    assert 'getattr(driver, "generic"' not in src
    assert 'getattr(getattr(layer, "caps", None), "identity_logits", False)' in src


def test_generic_layer_rows_get_prompt_inputs_on_admit():
    from types import SimpleNamespace

    import pytest

    from tests.support.driver_layers import layer as make_layer

    layer = make_layer("generic", SimpleNamespace())
    row = type("Row", (), {})()
    req = type("Req", (), {"prompt_kwargs": None, "ids": [1, 2]})()
    with pytest.raises(ValueError, match="prompt_kwargs are required"):
        layer.admit(row, req)
