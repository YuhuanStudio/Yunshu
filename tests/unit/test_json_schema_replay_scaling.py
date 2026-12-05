"""The in-house JSON engine replays every candidate token char by char (``_token_accepted``). A char must cost its
own length, not a copy of the whole decoded buffer: the transient memory of a replay is flat in the buffer length
(n / 4n / 16n), and the verdict and the state afterwards equal a straight replay on a deep copy."""

import copy
import tracemalloc

import numpy as np
import pytest

from yunshu_engine.json_schema import JsonSchemaConstraint

SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "kind": {"enum": ["alpha", "beta"]},
        "n": {"type": "integer"},
        "items": {"type": "array", "items": {"type": "number"}},
    },
    "additionalProperties": False,
}


def _reference_accepts(constraint: JsonSchemaConstraint, text: str) -> bool:
    """The straight replay (every char appended to the real str buffer) on a copy."""
    c = copy.deepcopy(constraint)
    for ch in text:
        ec = c._get_expected_chars()
        if ec is not None and ch not in ec:
            return False
        c.advance(ch)
    return True


def _state(c: JsonSchemaConstraint):
    return (
        c._state,
        c._text_buffer,
        list(c._schema_stack),
        [list(k) for k in c._object_keys_remaining],
        [set(s) for s in c._seen_object_keys],
        c._current_key,
        c._in_string,
        c._string_start,
        c._number_start,
        c._is_first_value,
        c._literal_remaining,
        c._unicode_remaining,
        c._number_seen_digit,
        c._number_has_dot,
        c._number_exponent_digit,
        c._is_integer,
    )


def _long_string_constraint(n: int) -> JsonSchemaConstraint:
    c = JsonSchemaConstraint(SCHEMA)
    c.advance('{"text": "')
    chunk = "lorem ipsum dolor sit amet, "
    for _ in range(n // len(chunk)):
        c.advance(chunk)
    return c


def _replay_peak_bytes(n: int) -> tuple[int, int]:
    c = _long_string_constraint(n)
    assert len(c._text_buffer) >= n - 30
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        ok = [c._token_accepted(t) for t in ('ab"', "x\\n y", ' "', 'foo", "kind')]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert ok[0] and ok[1]
    return peak - base, len(c._text_buffer)


def test_replay_memory_is_flat_in_the_buffer_length():
    peaks = [_replay_peak_bytes(n)[0] for n in (4000, 16000, 64000)]
    assert peaks[2] <= peaks[0] + 4096, peaks


@pytest.mark.parametrize("seed", range(25))
def test_replay_equals_a_straight_replay_and_leaves_the_state_alone(seed):
    rng = np.random.default_rng(seed)
    c = JsonSchemaConstraint(SCHEMA)
    doc = '{"text": "a\\"b", "kind": "beta", "n": -12, "items": [1.5, 2e3, 7]}'
    cut = int(rng.integers(0, len(doc)))
    c.advance(doc[:cut])
    alphabet = list('{}[]:," \\ntrue0123.-eEabx\n')
    for _ in range(40):
        t = "".join(rng.choice(alphabet, size=int(rng.integers(1, 7))))
        before = _state(c)
        want = _reference_accepts(c, t)
        assert c._token_accepted(t) is want
        assert _state(c) == before
        assert type(c._text_buffer) is str


def test_replay_across_the_buffer_cap_trim_equals_a_straight_replay():
    """The replay pushes the buffer over _TEXT_BUFFER_CAP with a number start far enough in for the trim to cut:
    the overlay becomes a str mid-replay, and the verdict, the trimmed offsets and the restored state still match."""
    from yunshu_engine import json_schema as js

    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "n": {"type": "integer"},
            "b": {"type": "string"},
        },
    }
    c = JsonSchemaConstraint(schema)
    c.advance('{"a": "' + "x" * 600 + '", "n": 7, "b": "')
    while len(c._text_buffer) < js._TEXT_BUFFER_CAP - 12:
        c.advance("y" * min(500, js._TEXT_BUFFER_CAP - 12 - len(c._text_buffer)))
    assert (
        len(c._text_buffer) == js._TEXT_BUFFER_CAP - 12
        and c._number_start > js._TEXT_BUFFER_MARGIN
    )
    for token in (
        'abcdefghijklmnopqrstuvwxyz"',
        'zzzzzzzzzzzzzzzz", ',
        'qq\\"qqqqqqqqqqqqqqqqqqqq',
    ):
        before = _state(c)
        assert c._token_accepted(token) is _reference_accepts(c, token)
        assert _state(c) == before
        assert type(c._text_buffer) is str
    ref = copy.deepcopy(c)
    # the straight advance trims (offsets shift), as the replay did on its copy
    ref.advance("w" * 40)
    assert len(ref._text_buffer) < js._TEXT_BUFFER_CAP
