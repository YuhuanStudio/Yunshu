"""Spoken tokens carry their own hidden row through plain, pipelined and drafted decode."""

from __future__ import annotations

import mlx.core as mx
import pytest

from tests.support.round_driver_generic_support import (
    TinyLM,
    cpu_and_clear_log,  # noqa: F401
    make,
    prompt,
    run,
    tokens,
)
from tests.support.round_driver_ngram_support import handle, req, tick_clock  # noqa: F401
from yunshu_engine.round_driver.generic import new_cache
from yunshu_engine.round_driver.ngram import NgramDrafter
from yunshu_engine.round_driver.speech_tap import CommittedSpeechTap


def test_rejected_drafts_and_queued_positions_are_not_spoken():
    said = []
    tap = CommittedSpeechTap(lambda t, h: said.append((t, h.tolist())))
    assert not tap.needs_full_prefill
    tap.stage(0, [10, 99, 98], mx.array([[1], [2], [3]]))
    tap.accept(1)
    tap.stage(1, [11], mx.array([[4]]))
    tap.stage(2, [12], mx.array([[5]]))  # queued before the current token is emitted
    tap.accept(2)
    tap.accept(3)
    assert said == [(10, [1]), (11, [4]), (12, [5])]


@pytest.mark.parametrize("draft", [False, True])
def test_driver_feeds_only_committed_input_tokens_with_their_hidden(draft):
    lm = TinyLM()
    ids = prompt(12)
    spoken = []
    tap = CommittedSpeechTap(lambda t, h: spoken.append((t, h)))
    h, beside = handle(), handle()
    d = make(lm)
    out = run(
        d,
        [
            req(lm, ids, 49, h, ngram=draft, speech_tap=tap),
            req(lm, prompt(9), 49, beside),
        ],
    )
    written = tokens(out, h)
    assert [t for t, _ in spoken] == written[:-1]
    cache = new_cache(lm)
    lm(mx.array([ids]), cache=cache)
    for token, hidden in spoken:
        expected = lm(
            mx.array([[token]]), cache=cache, return_hidden=True
        ).hidden_states[-1][0, -1]
        assert mx.allclose(hidden, expected, atol=1e-5).item()
    if draft:
        assert h.stats.spec_accepted > 0
    assert (
        len(spoken) == 48
    )  # caller's one extra internal step captures the final visible token


class HiddenOracle(NgramDrafter):
    """A target-hidden reader that deliberately rejects a draft in some windows."""

    needs_hidden = True

    def __init__(self, expected, prompt_len):
        super().__init__("oracle", proposer=object())
        self.expected, self.prompt_len = expected, prompt_len
        self.carried = []
        self.calls = 0

    def _propose(self, context, room):
        at = len(context) - self.prompt_len
        result = list(self.expected[at : at + room])
        self.calls += 1
        if self.calls % 3 == 0 and len(result) > 1:
            result[1] = (result[1] + 1) % 64
        return result

    def carry(self, hidden):
        self.carried.append(hidden)

    def observe_step(self, length, seconds):
        self.steps += 1
        self.cost.observe(length, 10 + 0.5 * length)


def test_mtp_hidden_reader_and_speech_share_the_committed_window():
    from types import SimpleNamespace

    from tests.support.round_driver_generic_support import reference

    lm, ids, spoken = TinyLM(), prompt(14), []
    ref = reference(lm, ids, 45)
    oracle = HiddenOracle(ref, len(ids))
    d = make(lm)
    d.row_drafters = SimpleNamespace(make=lambda: oracle)
    tap = CommittedSpeechTap(lambda t, h: spoken.append((t, h)))
    h = handle()
    out = run(d, [req(lm, ids, 40, h, speech_tap=tap)])
    assert tokens(out, h) == ref[:40]
    assert [token for token, _ in spoken] == ref[:39]
    assert any(x is not None for x in oracle.carried)
    assert h.stats.spec_accepted > 0 and h.stats.spec_drafted > h.stats.spec_accepted
    cache = new_cache(lm)
    lm(mx.array([ids]), cache=cache)
    for token, hidden in spoken:
        expected = lm(
            mx.array([[token]]), cache=cache, return_hidden=True
        ).hidden_states[-1][0, -1]
        assert mx.allclose(hidden, expected, atol=1e-5).item()


def test_committed_speech_keeps_real_prefix_cache_reuse():
    from yunshu_engine.apc_manager import YunshuAPCManager

    lm, ids = TinyLM(), prompt(33)
    manager = YunshuAPCManager(
        num_blocks=64,
        block_size=4,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 8,
            "checkpoint_interval_tokens": 8,
        },
    )
    manager._memory_headroom = lambda: 64 << 30
    d = make(lm, chunk=8, apc=manager)
    results, said, hits = [], [], []
    for h in ("cold", "warm"):
        spoken = []
        tap = CommittedSpeechTap(lambda t, hidden: spoken.append((t, hidden)))
        r = req(lm, ids, 12, h, ngram=False, speech_tap=tap)
        hits.append(d.add(r))
        events = []
        while d.busy():
            events.extend(d.step())
        d.flush_checkpoints()
        results.append([e.token for e in events])
        said.append(spoken)
    assert hits[0] == 0 and hits[1] >= 24
    assert results[0] == results[1]
    assert [t for t, _ in said[0]] == [t for t, _ in said[1]] == results[0][:-1]
    assert all(
        mx.allclose(a[1], b[1], atol=1e-5).item() for a, b in zip(*said, strict=True)
    )


def test_layer_tap_drafter_does_not_replace_speech_final_hidden():
    from types import SimpleNamespace

    from tests.support.round_driver_generic_support import reference

    class LayerTapLM(TinyLM):
        def __call__(self, *args, **kwargs):
            layers = kwargs.pop("capture_layer_ids", None)
            last = kwargs.pop("return_hidden", False)
            out = super().__call__(*args, return_hidden=True, **kwargs)
            hidden = out.hidden_states[-1]
            out.hidden_states = [hidden + i + 1 for i in layers or ()]
            if last:
                out.hidden_states.append(hidden)
            return out

    class LayerOracle(HiddenOracle):
        needs_hidden = False
        taps = (0, 1)
        window = 6

        def absorb(self, hidden):
            self.carried.append(hidden)

    lm, ids, spoken = LayerTapLM(), prompt(14), []
    expected = reference(lm, ids, 45)
    oracle = LayerOracle(expected, len(ids))
    d = make(lm)
    d.row_drafters = SimpleNamespace(make=lambda: oracle)
    tap = CommittedSpeechTap(lambda token, hidden: spoken.append((token, hidden)))
    h = handle()
    result = run(d, [req(lm, ids, 40, h, speech_tap=tap)])
    assert tokens(result, h) == expected[:40]
    assert [t for t, _ in spoken] == expected[:39]
    assert h.stats.spec_accepted > 0
    assert all(x.shape[1] == 64 for x in oracle.carried)
    cache = new_cache(lm)
    lm(mx.array([ids]), cache=cache)
    for token, hidden in spoken:
        want = lm(mx.array([[token]]), cache=cache, return_hidden=True).hidden_states[
            -1
        ][0, -1]
        assert hidden.shape == (32,) and mx.allclose(hidden, want, atol=1e-5).item()
    assert d.batch.speech_hiddens == []
