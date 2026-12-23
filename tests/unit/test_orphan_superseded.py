"""A parked generation ends when its conversation's next request shows it will not be asked for again."""

import asyncio
import threading
from types import SimpleNamespace

from yunshu_engine import orphan_adoption as oa

SYSTEM = {"role": "system", "content": "s"}
U1 = {"role": "user", "content": "one"}
A1 = {"role": "assistant", "content": "reply"}


def _h(*messages):
    return oa.history_of("m", list(messages))


def _user(text):
    return {"role": "user", "content": text}


def test_what_counts_as_moving_on():
    old = _h(SYSTEM, U1)
    assert oa.superseded(old, _h(SYSTEM, U1, A1, _user("two")))
    assert not oa.superseded(old, old)  # the retry, whatever its parameters
    assert not oa.superseded(old, _h(SYSTEM, _user("another")))  # a sibling subagent
    assert not oa.superseded(old, _h(SYSTEM))
    assert not oa.superseded(old, oa.history_of("other", [SYSTEM, U1, A1]))
    for owner in (("key:2", None, None), (None, "adapter", None), (None, None, "salt")):
        assert not oa.superseded(
            oa.history_of("m", [SYSTEM, U1], None, None, None),
            oa.history_of("m", [SYSTEM, U1, A1], *owner),
        ), "another owner's equal history ended the reply"
    later = _h(SYSTEM, U1, A1, _user("two"))
    assert oa.superseded(later, _h(SYSTEM, U1, A1, _user("two, rephrased")))
    assert not oa.superseded(later, _h(SYSTEM, _user("fresh"), A1, _user("two")))


async def _park(registry, messages):
    """Start a generation, take one output and leave as a disconnect does; returns its cancel event."""
    seen = {}

    def start(real_cancel):
        seen["cancel"] = real_cancel

        async def outputs():
            while not real_cancel.is_set():
                yield SimpleNamespace(
                    completion_tokens=1, new_text="x", finish_reason=None, error=None
                )
                await asyncio.sleep(0.01)

        return outputs()

    caller = threading.Event()
    stream = oa.run(
        oa.request_key("m", messages, {}),
        start,
        caller,
        60.0,
        4,
        registry,
        history=lambda: oa.history_of("m", messages),
    )
    await stream.__anext__()
    caller.set()
    await stream.aclose()
    return seen["cancel"]


def test_the_next_turn_ends_the_orphan_and_a_retry_adopts_it():
    async def go():
        registry = oa.OrphanRegistry()
        parked = await _park(registry, [SYSTEM, U1])
        assert registry.snapshot() and not parked.is_set()
        # the retry: the same content adopts
        assert registry.take(oa.request_key("m", [SYSTEM, U1], {})) is not None
        registry = oa.OrphanRegistry()
        parked = await _park(registry, [SYSTEM, U1])
        await _park(registry, [SYSTEM, _user("another")])
        assert not parked.is_set() and len(registry.snapshot()) == 2
        await _park(registry, [SYSTEM, U1, A1, _user("two")])
        assert parked.is_set() and len(registry.snapshot()) == 2
        registry.cancel_all()

    asyncio.run(go())
