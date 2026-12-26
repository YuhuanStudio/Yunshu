"""A follow-up that takes over the finished row's own K/V answers as it did before, and as a cold run does."""

import pytest

from tests.unit.test_background_pause_real_model import (
    QWEN4,
    QWEN35,
    _checkpoint,
    _drive,
    _forget_everything,
    _job,
    _prompts,
    _tokens,
    _with_engine,
)
from yunshu_engine import batch_runner as br


@pytest.mark.parametrize("name", [QWEN35, QWEN4], ids=["qwen35", "qwen4"])
@pytest.mark.parametrize("draft", ["mtp", "off"])
def test_the_follow_up_on_the_rows_own_cache_says_the_same(name, draft, monkeypatch):
    model = _checkpoint(name)
    if model is None:
        pytest.skip(f"{name} is not installed")
    monkeypatch.setenv("YUNSHU_DRAFT", draft)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    own = br._own_row
    taken: list[bool] = []

    def work(runner, tokenizer):
        ids, more = _prompts(tokenizer, 2 * runner.driver.idle_budget + 77)

        def two_turns(handover) -> list[list[int]]:
            monkeypatch.setattr(br, "_own_row", handover)
            _forget_everything(runner)
            first = _job(runner, ids, 0)
            _drive(runner, first)
            reply = _tokens(first)
            second = _job(runner, ids + reply + more, 0)
            _drive(runner, second)
            assert second.stats.cached_tokens > len(ids), "the reply was not resumed"
            out = [reply, _tokens(second)]
            # and the turn after: the cache that was handed over is handed on
            third = _job(runner, ids + reply + more + out[1] + more, 0)
            _drive(runner, third)
            return [*out, _tokens(third)]

        def spy(caches):
            rows = own(caches)
            taken.append(rows is not None)
            return rows

        handed = two_turns(spy)
        assert taken and all(taken), "the hand-over was not taken"
        as_before = two_turns(lambda caches: None)
        assert handed == as_before
        if name == QWEN4:
            return  # its split prefill is not bit-invariant: a resumed turn differs from a cold one with or without this
        # cold: nothing held, the same prompts read from the start
        prompt = ids
        for i, got in enumerate(handed):
            _forget_everything(runner)
            job = _job(runner, prompt, 0)
            _drive(runner, job)
            assert _tokens(job) == got, f"turn {i + 1} differs from a cold run"
            prompt = prompt + got + more

    _with_engine(model, work)
