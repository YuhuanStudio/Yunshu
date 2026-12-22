"""A row keeps its LoRA adapter loaded for its whole life; a row never continues as the base model (driver audit 1, 2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from yunshu_engine.round_driver.lora import RowLoRABank  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_an_unloaded_adapter_under_a_row_is_an_error_not_the_base_model():
    from yunshu_engine.round_driver.lora import RowLoRALinear

    bank = RowLoRABank(object(), max_loras=2)
    base = lambda x: x  # noqa: E731
    wrapper = RowLoRALinear(base, bank, "model.layers.0.self_attn.q_proj")
    x = mx.ones((1, 4))
    with bank.use("gone"):
        with pytest.raises(RuntimeError, match="not loaded"):
            wrapper(x)
    with bank.use(None):
        assert mx.array_equal(wrapper(x), x).item()
    # an adapter that does not target this projection: the base result, by design
    bank.weights["other"] = {}
    with bank.use("other"):
        assert mx.array_equal(wrapper(x), x).item()


def test_the_prompt_tail_replay_key_carries_the_requests_namespace_when_apc_is_off():
    from yunshu_engine.round_driver import driver as drv

    def key(extra_hash: int):
        fake = SimpleNamespace(
            layer=SimpleNamespace(caps=SimpleNamespace(replay=True)),
            lm=SimpleNamespace(),
            dflash=None,
            apc_salt=lambda extra, drafting, ngram=False: (
                hash(("salt", extra, drafting, ngram)) & 0xFFFF
            ),
        )
        row = SimpleNamespace(
            req=SimpleNamespace(
                ids=list(range(40)), prompt_logprobs=None, extra_hash=extra_hash
            ),
            finished=False,
            apc=None,
            salt=0,
            mtp_cache=None,
            ngram=None,
        )
        return drv.RoundDriver._replay_key(
            fake, SimpleNamespace(row=row, start=0, end=40)
        )

    a, b = key(11), key(22)  # the same token ids over two different images
    assert a is not None and b is not None and a != b
