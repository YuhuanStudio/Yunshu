"""Which APC checkpoint positions a longer prompt keeps (design input for MODV2-SPLIT option B).

Question: when ``ids2`` extends ``ids1`` (the next turn of a conversation), is ``checkpoint_lengths(ids2)`` a superset of
``checkpoint_lengths(ids1)`` at the same token indices? Answer pinned here, on the real policy code:

* every checkpoint that is derived from the prompt itself (the head boundary, the prefill-grid multiples, the template's
  turn boundaries and think tags) is kept: the prefix-stable part of ``ids1``'s list is a subset of ``ids2``'s list;
* the one position that is not kept is ``ids1``'s own final checkpoint (its prompt end): it depends on where the prompt
  ends, so a longer prompt has a different one (the "cuts depend only on the prompt" rule must therefore not cut there).

The synthetic tests need no model. The real-template tests read the tokenizer of a checkpoint under a model root (tests/support/model_paths)
and skip when it is absent (they cover ChatML with and without a thinking header).
"""

from __future__ import annotations

import random

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _coordinator  # noqa: E402
from tests.support.model_paths import model_dir  # noqa: E402
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402

IM_START, ASSISTANT, USER, IM_END, THINK, END_THINK = 900, 901, 902, 903, 904, 905


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _coordinator_for(*, stride: int, user: int, header, end, boundary_tokens=()):
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 0},
        head_marker=(header[0], user),
        prefill_stride=stride,
        prefill_boundary_tokens=tuple(boundary_tokens),
        prefill_assistant_header=header,
        prefill_message_end=end,
        prefill_turn_boundary=True,
    )
    return _coordinator(mgr)


def _stable_part(l1: list[int], common: int) -> list[int]:
    """``ids1``'s checkpoints that lie inside the shared prefix, without its final (prompt-end) one."""
    final = max(l1)
    return [x for x in l1 if x <= common and x != final]


def _chatml(rnd: random.Random, turns: int, with_think: bool) -> list[list[int]]:
    """The prompt of every turn: system, then (user, assistant) pairs, ending on a user message and the assistant header."""

    def words(n):
        return [rnd.randrange(1, 800) for _ in range(n)]

    out: list[int] = [IM_START, 1, *words(rnd.randrange(20, 140)), IM_END]
    prompts = []
    for _ in range(turns):
        out += [IM_START, USER, *words(rnd.randrange(30, 400)), IM_END]
        prompts.append([*out, IM_START, ASSISTANT] + ([THINK] if with_think else []))
        reply = words(rnd.randrange(20, 300))
        if with_think:
            reply = [THINK, *words(5), END_THINK, *reply]
        out += [IM_START, ASSISTANT, *reply, IM_END]
    return prompts


@pytest.mark.parametrize("stride", [0, 64])
@pytest.mark.parametrize("with_think", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_the_prompt_derived_checkpoints_of_a_prompt_survive_in_every_longer_prompt(
    seed, with_think, stride
):
    rnd = random.Random(seed)
    c = _coordinator_for(
        stride=stride,
        user=USER,
        header=(IM_START, ASSISTANT),
        end=IM_END,
        boundary_tokens=(THINK, END_THINK),
    )
    prompts = _chatml(rnd, 5, with_think)
    lists = [c.checkpoint_lengths(p, set()) for p in prompts]
    pairs = list(zip(prompts, lists, strict=True))
    for (p1, l1), (p2, l2) in zip(pairs, pairs[1:], strict=False):
        common = 0
        while common < min(len(p1), len(p2)) and p1[common] == p2[common]:
            common += 1
        assert set(_stable_part(l1, common)) <= set(l2), (l1, l2, common)


def test_the_previous_prompt_end_is_not_a_checkpoint_of_the_next_prompt():
    rnd = random.Random(3)
    c = _coordinator_for(stride=64, user=USER, header=(IM_START, ASSISTANT), end=IM_END)
    p1, p2 = _chatml(rnd, 2, False)
    l1, l2 = c.checkpoint_lengths(p1, set()), c.checkpoint_lengths(p2, set())
    assert p2[: len(p1)] == p1  # the plain ChatML template extends the previous prompt
    assert (
        max(l1) not in l2
    )  # so a cut at the previous prompt end would be a cut only a cached run makes


def _real_tokenizer(name: str):
    path = model_dir(name)
    if not (path / "tokenizer_config.json").exists():
        pytest.skip(f"{name} is not on this machine")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(str(path))


@pytest.mark.parametrize("name", ["Qwen2.5-3B-Instruct-4bit", "Qwen3.5-0.8B-MLX-bf16"])
@pytest.mark.parametrize("stride", [0, 256])
def test_real_chat_templates_keep_the_prompt_derived_checkpoints(name, stride):
    tok = _real_tokenizer(name)

    def one(s):
        ids = tok.encode(s, add_special_tokens=False)
        return int(ids[0]) if len(ids) == 1 else None

    header = (one("<|im_start|>"), one("assistant"))
    boundary = tuple(x for x in (one("<think>"), one("</think>")) if x is not None)
    c = _coordinator_for(
        stride=stride,
        user=one("user"),
        header=header,
        end=one("<|im_end|>"),
        boundary_tokens=boundary,
    )

    def render(messages):
        ids = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    messages = [{"role": "system", "content": "You are helpful. " + "sys " * 120}]
    previous = None
    for turn in range(4):
        messages = messages + [{"role": "user", "content": f"question {turn} " * 300}]
        ids = render(messages)
        lengths = c.checkpoint_lengths(ids, set())
        if previous is not None:
            p_ids, p_lengths = previous
            common = 0
            while common < min(len(ids), len(p_ids)) and ids[common] == p_ids[common]:
                common += 1
            assert set(_stable_part(p_lengths, common)) <= set(lengths), (
                name,
                turn,
                p_lengths,
                lengths,
                common,
            )
        previous = (ids, lengths)
        messages = messages + [
            {"role": "assistant", "content": f"answer {turn} " * 100}
        ]
