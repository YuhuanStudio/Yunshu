"""Tiny-checkpoint seed/cache/draft/concurrency matrix (B-385).

Tokens are compared exactly. A logprob difference caused by target forward
arithmetic is bounded and reported independently of the position-keyed RNG.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer, layer_for
from tests.support.round_driver_flashnext_support import make_tiny
from tests.support.round_driver_generic_support import (
    TinyLM,
    _params,
    prompt,
    prompt_kwargs,
)
from yunshu_engine.apc_manager import YunshuAPCManager
from yunshu_engine.round_driver.driver import Request, RoundDriver


@pytest.mark.parametrize("kind", ["generic", "flash_mtp"])
def test_seeded_target_keeps_its_draws_across_cache_draft_and_four_rows(kind):
    if kind == "generic":
        model, head = TinyLM(), None
        target = layer("generic", model)
        host = model
        ids = prompt(8) * 4
        extra = lambda p: {"prompt_kwargs": prompt_kwargs(model, p)}  # noqa: E731
    else:
        model, head = make_tiny()
        host = SimpleNamespace(language_model=model)
        target = layer_for(host)
        ids = prompt(32)
        extra = lambda p: {}  # noqa: E731
    all_runs = {}
    max_delta = 0.0
    for draft in (False, True):
        for hit in (False, True):
            for count in (1, 4):
                manager = YunshuAPCManager(
                    num_blocks=64, block_size=4, overrides={"memory_max_gb": 1}
                )
                manager._memory_headroom = lambda: 64 << 30
                driver = RoundDriver(
                    host,
                    layer=target,
                    drafter=head if draft else None,
                    plain_verify=kind == "flash_mtp" and not draft,
                    stop_tokens=set(),
                    chunk=8,
                    max_draft=1,
                    apc=manager,
                )
                plan = {"points": [(16, 300)], "lookup_points": [16]}

                def req(handle, *, n=12):
                    return Request(
                        ids,
                        n,
                        handle=handle,
                        sampling=_params(seed=191),
                        logprobs=True,
                        top_logprobs=3,
                        draft=draft,
                        ngram=kind == "generic" and draft,
                        cache_plan=plan,
                        **extra(ids),
                    )

                try:
                    if hit:
                        driver.add(req("warm", n=1))
                        while driver.busy():
                            driver.step()
                        driver.flush_checkpoints()
                    restored = driver.add(req(0))
                    assert (restored > 0) == hit, (kind, draft, hit, restored)
                    for row in range(1, count):
                        driver.add(req(row))
                    events = []
                    while driver.busy():
                        events.extend(
                            event for event in driver.step() if event.handle == 0
                        )
                    assert len(events) == 12 and all(
                        event.fault is None for event in events
                    )
                    all_runs[draft, hit, count] = [
                        (event.token, event.logprob) for event in events
                    ]
                finally:
                    manager.close()
    baseline = all_runs[False, False, 1]
    for mode, events in all_runs.items():
        assert [token for token, _ in events] == [token for token, _ in baseline], (
            kind,
            mode,
        )
        for (_, got), (_, want) in zip(events, baseline, strict=True):
            max_delta = max(max_delta, abs(got["logprob"] - want["logprob"]))
    # Tiny upstream forwards use normal CPU matrix arithmetic; cache span/batch
    # shapes may round logits differently. RNG equality for equal logits is
    # tested separately by test_seeded_draw_distribution.
    assert max_delta < 1e-4, (kind, max_delta)
    print(
        f"{kind}: eight cache/draft/c1-c4 cells, identical tokens, max_logprob_delta={max_delta:.9g}"
    )
