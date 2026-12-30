"""The P3 probe fails closed and always unloads its one checkpoint, without GPU work."""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts/research/p3_memory_lifecycle.py"
spec = importlib.util.spec_from_file_location("p3_memory_lifecycle", PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_delivery_distinguishes_first_token_from_inter_token_gaps():
    assert probe.delivery([1, 2, 4, 5], 0) == {
        "ttft_s": 1,
        "max_gap_s": 2,
        "p95_gap_s": 2,
        "median_gap_s": 1,
        "delivery_chunks": 4,
    }
    assert probe.delivery([], 0)["ttft_s"] is None


@pytest.mark.parametrize("mode", ["normal", "error", "incomplete", "hidden"])
def test_request_records_real_delivery_and_never_turns_a_failure_into_a_pass(mode):
    class Engine:
        async def generate_stream(self, **kw):
            assert kw["ignore_eos"] is True
            yield SimpleNamespace(
                error="memory refusal" if mode == "error" else None,
                new_token_ids=[10] if mode != "hidden" else [],
                completion_tokens=12,
                prompt_tokens=128,
                cached_tokens=0,
                finish_reason=None if mode == "incomplete" else "length",
            )

    row = asyncio.run(probe.request(Engine(), "hello", mode))
    assert row["complete"] is (mode == "normal")
    if mode == "error":
        assert "memory refusal" in row["error"]
    elif mode == "normal":
        assert row["completion_tokens"] == 12 and row["delivery_chunks"] == 1


@pytest.mark.parametrize("fail_load", [False, True])
def test_lifecycle_loads_once_and_unloads_even_when_start_fails(
    tmp_path, monkeypatch, fail_load
):
    from yunshu_engine import model_manager

    class Engine:
        loads = stops = 0
        _load_stage_seconds = {"weight_read": 0.1}
        _tokenizer = _toy_tokenizer()

        def __init__(self, path):
            pass

        async def start(self):
            Engine.loads += 1
            if fail_load:
                raise RuntimeError("load refused")

        async def stop(self):
            Engine.stops += 1

        async def generate_stream(self, **kw):
            for i in range(2):
                await asyncio.sleep(0)
                yield SimpleNamespace(
                    error=None,
                    new_token_ids=[i],
                    completion_tokens=2,
                    prompt_tokens=4,
                    cached_tokens=0,
                    finish_reason="length",
                )

    async def sample(eng, **kw):
        return {"mlx": {"active_bytes": 1000}, "peak_bytes": 1000}

    class Manager:
        def register_model(self, *a, **kw):
            pass

        async def get_engine(self, name):
            self.engine = Engine("fake")
            await self.engine.start()
            return self.engine

        async def unload_model(self, name, **kw):
            await self.engine.stop()

    monkeypatch.setattr(model_manager, "ModelManager", Manager)
    monkeypatch.setattr(probe, "sample", sample)
    args = SimpleNamespace(
        model="fake",
        out=tmp_path / "receipt.json",
        sizes=[4],
        images=1,
        idle_seconds=[0],
        stagger_s=0,
        settle_s=0,
    )
    assert asyncio.run(probe.run(args)) == int(fail_load)
    with args.out.open() as receipt:
        report = json.load(receipt)
    assert Engine.loads == Engine.stops == 1
    assert report["complete"] is (not fail_load)
    assert "unloaded" in report["stages"]
    if not fail_load:
        assert any(r["name"] == "images-4" for r in report["requests"])
        assert any(r["name"] == "recovery-4" for r in report["requests"])


def test_hol_prompt_has_a_different_prefix_from_the_warmed_lifecycle_prompt():
    tok = _toy_tokenizer()
    assert (
        probe.prompt(tok, 128, "32768")[:64] != probe.prompt(tok, 128, "hol-32768")[:64]
    )


def _toy_tokenizer():
    return SimpleNamespace(
        encode=lambda text, **kw: list(text),
        decode="".join,
        chat_template="test",
        apply_chat_template=lambda msgs, **kw: list(
            "".join(m["content"] for m in msgs)
        ),
    )


def test_request_rejects_a_mislabeled_served_length():
    class Engine:
        async def generate_stream(self, **kw):
            yield SimpleNamespace(
                error=None,
                new_token_ids=[1],
                prompt_tokens=32,
                completion_tokens=1,
                cached_tokens=0,
                finish_reason="length",
            )

    row = asyncio.run(probe.request(Engine(), "hi", "bad-label", target_tokens=32768))
    assert row["complete"] is False
    assert "PromptLengthMismatchError" in row["error"]
