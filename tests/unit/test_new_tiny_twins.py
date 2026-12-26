"""The twins of the checkpoints B-577 removes walk the paths the full ones walk (Metal; tiny/qwen35_moe, gemma3, idefics3).

Per twin: the served layer it names, a reply, a second turn that reuses the first one's prefix, two rows side by side, and
on the vision twins a picture.
"""

import asyncio
import base64
import os
import struct
import zlib
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths  # noqa: E402

# twin: (the driver layer it must be served by, whether it takes a picture)
TWINS = {
    "qwen35_moe": ("qwen3_5", True),
    "gemma3": ("generic", False),
    "idefics3": ("dense", True),
}


def _picture() -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\x00" + b"\xff\x00\x00" * 64) * 64))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


@pytest.mark.parametrize("name", sorted(TWINS))
def test_a_twin_is_served_like_its_full_checkpoint(name, monkeypatch):
    model = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / "tiny" / name
    if not mx.metal.is_available() or not (model / "config.json").is_file():
        pytest.skip(f"needs Metal and tiny/{name}")
    from yunshu_engine.engine import Engine

    layer, sees = TWINS[name]
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")

    async def go() -> None:
        engine = Engine(str(model))
        await engine.start()
        try:

            async def ask(content) -> dict:
                return await engine.generate(
                    messages=[{"role": "user", "content": content}],
                    max_tokens=8,
                    temperature=0.0,
                    ignore_eos=True,
                )

            assert engine._batch_runner.driver.layer.name == layer
            long = "alpha beta gamma delta. " * 200
            first = await ask(long)
            again = await ask(long)
            assert first["completion_tokens"] == 8
            assert again["cached_tokens"] > 0
            pair = await asyncio.gather(ask("one two three"), ask(long))
            assert [r["completion_tokens"] for r in pair] == [8, 8]
            if sees:
                got = await ask(
                    [
                        {"type": "text", "text": "what colour"},
                        {"type": "image_url", "image_url": {"url": _picture()}},
                    ]
                )
                assert got["completion_tokens"] == 8
        finally:
            await engine.stop()

    # SPEC-116: the runner's gate reads the host; the test is about the twins, not the machine
    with fixed_host(monkeypatch):
        asyncio.run(go())


@pytest.mark.parametrize(
    ("name", "full"),
    [("gemma3", "gemma-3-1b-it-4bit"), ("idefics3", "SmolVLM-256M-Instruct-bf16")],
)
def test_the_full_checkpoint_names_the_same_layer(name, full, monkeypatch):
    """Where the full weights are still on the machine: the twin's layer is theirs."""
    model = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / full
    if not mx.metal.is_available() or not (model / "config.json").is_file():
        pytest.skip(f"{full} is not on this machine")
    from yunshu_engine.engine import Engine

    monkeypatch.setenv("YUNSHU_APC_DISK", "0")

    async def go() -> None:
        engine = Engine(str(model))
        await engine.start()
        try:
            assert engine._batch_runner.driver.layer.name == TWINS[name][0]
            long = [{"role": "user", "content": "alpha beta gamma delta. " * 200}]
            asked = [
                await engine.generate(messages=long, max_tokens=8, temperature=0.0)
                for _ in range(2)
            ]
            assert asked[1]["cached_tokens"] > 0
        finally:
            await engine.stop()

    # SPEC-116: the runner's gate reads the host; the test is about the twins, not the machine
    with fixed_host(monkeypatch):
        asyncio.run(go())
