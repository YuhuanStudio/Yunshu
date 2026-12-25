"""The greedy loop submits the next step before it reads a token, and gives the same tokens as one at a time."""

from __future__ import annotations

import mlx.core as mx

from yunshu_engine.cohere_steps import _greedy

VOCAB = 16


class _Model:
    """The next token is the last one plus the number of tokens seen, so a wrong order or a lost step shows."""

    def __init__(self):
        self.calls = 0

    def decode(self, ids, memory, valid, cache):
        self.calls += 1
        cache.append(ids.shape[1])
        following = (ids[:, -1] + sum(cache)) % VOCAB
        return (mx.arange(VOCAB)[None, :] == following[:, None]).astype(mx.float32)[
            :, None
        ]


def _one_at_a_time(budget):
    model, cache, ids, out = _Model(), [], mx.array([[1, 2]]), []
    for _ in range(budget):
        token = int(mx.argmax(model.decode(ids, None, None, cache)[:, -1]).item())
        out.append(token)
        ids = mx.array([[token]])
    return out


def test_the_tokens_are_those_of_one_step_at_a_time():
    for budget in (1, 2, 7):
        model = _Model()
        got = list(_greedy(model, mx.array([[1, 2]]), None, None, [], budget))
        assert got == [[t] for t in _one_at_a_time(budget)]
        assert model.calls == budget  # nothing beyond the budget


def test_the_next_step_is_already_submitted_when_a_token_is_given_out():
    model = _Model()
    tokens = _greedy(model, mx.array([[1]]), None, None, [], 5)
    next(tokens)
    assert model.calls == 2
