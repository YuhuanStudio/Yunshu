"""A request whose LoRA adapter cannot be acquired leaves no row behind: the next request runs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    request,
    run,
    tokens,
)

pytest.importorskip("mlx_vlm")


def test_a_failed_adapter_acquire_leaves_no_row():
    lm = TinyLM()
    d = make(lm)

    def refuse(adapter):
        raise RuntimeError("max_loras reached and every loaded LoRA adapter is in use")

    lm.row_adapters = SimpleNamespace(
        acquire_adapter=refuse, release_adapter=lambda a: None
    )
    bad = request(lm, prompt(12), n=2)
    bad.adapter = "a"
    with pytest.raises(RuntimeError, match="max_loras"):
        d.add(bad)
    assert not d.rows and not d.busy()
    lm.row_adapters = None
    good = request(lm, prompt(10, salt=3), n=2)
    out = run(d, [good])
    assert len(tokens(out, good.handle)) == 2


def test_an_adapter_that_is_gone_refuses_the_row():
    lm = TinyLM()
    d = make(lm)
    lm.row_adapters = SimpleNamespace(
        acquire_adapter=lambda a: False, release_adapter=lambda a: None
    )
    bad = request(lm, prompt(12), n=2)
    bad.adapter = "gone"
    with pytest.raises(ValueError, match="not loaded"):
        d.add(bad)
    assert not d.rows
