"""A reply cache (prompt + reply, stored off the grid) does not supersede the prompt-end checkpoint of the request it answers:
it restores only a prompt that continues its reply, so an identical re-ask needs that checkpoint (W-FIX-PATH7 trace, Gemma-4,
12507-token prompts: the 12510-token entry evicted the 12288 checkpoint and the re-ask fell back to 10240)."""

from types import SimpleNamespace

from yunshu_engine import apc_manager as am
from yunshu_engine import engagement


def _manager():
    return am.YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": 1},
        head_marker=(900, 901),
    )


def _put(m, ids, gen=0):
    key = am._sequence_hash(tuple(ids), 0, m.block_size)
    m._exact_cache[key] = SimpleNamespace(token_ids=tuple(ids), extra_hash=0)
    m._born[key] = gen
    return key


PROMPT = [(7 * i + 3) % 5000 + 1 for i in range(12507)]
REPLY = [11, 12, 13]


def _setup():
    m = _manager()
    keys = {n: _put(m, PROMPT[:n]) for n in (10240, 12288)}
    return m, keys


def test_a_prompt_chain_alone_thins_the_prompt_end_checkpoint_as_before():
    """The thinning rule itself is unchanged for an ordinary checkpoint (the longer one covers the shorter for a linear follow-up)."""
    m, keys = _setup()
    m._supersede(PROMPT + REPLY, 0, 1)
    assert keys[12288] not in m._exact_cache and keys[10240] in m._exact_cache


def test_a_decode_tail_keeps_the_prompt_end_checkpoint_for_an_identical_reask():
    engagement.reset()
    m, keys = _setup()
    m._supersede(PROMPT + REPLY, 0, 1, decode_tail=True)
    assert keys[12288] in m._exact_cache, (
        "the reply cache evicted the checkpoint the same prompt needs"
    )
    assert engagement.snapshot()["apc_decode_tail_kept_prompt_checkpoint"]["count"] == 1


def test_the_eviction_of_a_superseded_checkpoint_is_counted():
    engagement.reset()
    m, keys = _setup()
    m._supersede(PROMPT + REPLY, 0, 1)
    assert engagement.snapshot()["apc_evicted_superseded"]["count"] == 1


def test_a_late_reply_store_keeps_its_prompts_own_point_off_the_grid():
    """A reply stored after another request began (beside rows, H91 N1) sees its prompt's checkpoint, one token short
    of the prompt and off the grid, as an earlier request's: hybrid-state families dropped it with the other
    off-grid ones, and the same prompt again restored nothing."""
    m, keys = _setup()
    m.prefill_stride = 2048
    tail = len(PROMPT) - 1
    m.register_tail_cut(PROMPT, tail)
    own = _put(m, PROMPT[:tail])
    stray = _put(m, PROMPT[: tail - 5])  # off the grid and no tail cut: goes as before
    m._supersede(PROMPT + REPLY, 0, 1, decode_tail=True)
    assert own in m._exact_cache, "the prompt's own point went with the reply's store"
    assert stray not in m._exact_cache
