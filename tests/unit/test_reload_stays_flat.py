"""Loading a model again and again in one process leaves nothing behind: classes, live array memory and load time stay
flat. A server that unloads and loads while another model stays resident does exactly this (a kernel binding once added
a layer of classes per load to an activation module every model shares, and the tenth load took minutes)."""

from __future__ import annotations

import asyncio
import gc
import statistics
import time

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx import nn  # noqa: E402

from tests.support.text_family_sweep_support import write_tiny  # noqa: E402

LOADS = 10
ALLOWANCE = 4 << 20  # allocator bookkeeping and the last reply's buffers


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _tokenizer(dst) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<unk>", "<eos>", *(f"w{i}" for i in range(30))]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>"
    ).save_pretrained(str(dst))


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """A sparse-MoE model (its switch MLP shares one activation object across every model) and a dense one."""
    out = []
    for model_type in ("qwen3_moe", "qwen3"):
        dst = tmp_path_factory.mktemp(model_type)
        assert write_tiny(model_type, dst) is None
        weights = str(dst / "model.safetensors")
        # the CPU takes float32 only in the routed expert gather
        mx.save_safetensors(
            weights, {k: v.astype(mx.float32) for k, v in mx.load(weights).items()}
        )
        _tokenizer(dst)
        out.append(dst)
    return out


async def _load_reply_stop(path) -> None:
    from yunshu_engine.batch_runner import RunStats
    from yunshu_engine.engine import Engine

    engine = Engine(str(path))
    await engine.start()
    try:
        got = list(
            engine._batch_runner.iter_tokens(
                [2, 3, 4, 5], max_tokens=3, stats=RunStats(), allow_draft=False
            )
        )
        assert got
    finally:
        await engine.stop()
    del engine, got
    await asyncio.sleep(0.05)  # callbacks the loop still holds from the last request


def _module_classes() -> int:
    seen: set[type] = set()
    todo: list[type] = [nn.Module]
    while todo:
        for cls in todo.pop().__subclasses__():
            if cls not in seen:
                seen.add(cls)
                todo.append(cls)
    return len(seen)


def _settled() -> tuple[int, int]:
    mx.synchronize()
    mx.clear_cache()
    for _ in range(3):  # a class dies a collection after the last instance of it
        gc.collect()
    return _module_classes(), int(mx.get_active_memory())


@pytest.mark.parametrize("turns", ["one_model", "two_in_turns"])
def test_loading_again_keeps_classes_memory_and_time_flat(checkpoints, turns):
    moe, dense = checkpoints
    order = [moe] * LOADS if turns == "one_model" else [moe, dense] * (LOADS // 2)

    async def go():
        from yunshu_engine.engine import Engine

        resident = Engine(str(moe))  # stays loaded, so no unload restores anything
        await resident.start()
        seen, took = [], []
        try:
            for path in order:
                began = time.perf_counter()
                await _load_reply_stop(path)
                took.append(time.perf_counter() - began)
                seen.append(_settled())
                # a growth that compounds is seen long before it hangs the run
                assert seen[-1][0] <= seen[min(1, len(seen) - 1)][0] + 8, [
                    s[0] for s in seen
                ]
        finally:
            await resident.stop()
        return seen, took

    seen, took = asyncio.run(go())
    classes, memory = zip(*seen, strict=True)
    assert max(classes[2:]) <= max(classes[:2]), classes
    assert memory[-1] <= memory[1] + ALLOWANCE, memory
    early, late = statistics.median(took[1:4]), statistics.median(took[-3:])
    assert late <= 3 * early + 0.5, took
