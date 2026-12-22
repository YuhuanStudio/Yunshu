"""Load / unload cycles with requests in between end where the first one did (R3 C3-C5).

A production server reloads models for weeks. The bounds are on what one process can account for: Metal active
bytes and the native heap pages (the footprint moves by hundreds of MiB with allocator caches, so it says nothing
here). Each cycle sends two requests at once (rows decoding together) and a JSON-schema one. Checkpoints: the tiny
Qwen4 with an MTP head, and Qwen3.5-0.8B with its MTP head and with a small random DFlash2 drafter built here; each
is skipped where absent.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.dflash_dir import write_dflash_drafter
from yunshu_verify import paths

CYCLES = 10
# Allocator bookkeeping and lazily built one-off tables, not a model.
ACTIVE_SLACK = 16 << 20
HEAP_SLACK = 200 << 20


def _checkpoint(*names: str) -> Path | None:
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    for name in names:
        if list((root / name).glob("*.safetensors")):
            return root / name
    return None


def _check(rows: list[dict]) -> None:
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn, tf_hc_forward
    from yunshu_engine.blocks import window_store
    from yunshu_engine.round_driver import replay

    first, last = rows[0], rows[-1]
    assert last["active"] - first["active"] <= ACTIVE_SLACK, rows
    assert last["n_tables"] == first["n_tables"], rows
    assert last["heap"] - first["heap"] <= HEAP_SLACK, rows
    assert not qwen4_gdn._STACKS and not tf_hc_forward._STATE["modules"]
    assert not replay._STORE and not window_store._STORE


def _run(model: Path) -> None:
    from scripts.research.reload_census import measure

    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn, tf_hc_forward
    from yunshu_engine.blocks import window_store
    from yunshu_engine.round_driver import replay

    # what another test of this worker left behind is not this engine's
    for store in (
        qwen4_gdn._STACKS,
        tf_hc_forward._STATE["modules"],
        replay._STORE,
        window_store._STORE,
    ):
        store.clear()

    _check(asyncio.run(measure(str(model), CYCLES)))


def test_qwen4_reload_cycles():
    model = _checkpoint("tiny/qwen4_moe", "qwen4_moe")
    if model is None:
        pytest.skip("tiny/qwen4_moe is not installed")
    _run(model)


@pytest.mark.parametrize("draft", ["mtp", "dflash"])
def test_qwen35_reload_cycles(draft, tmp_path, monkeypatch):
    model = _checkpoint("Qwen3.5-0.8B-MLX-bf16")
    if model is None:
        pytest.skip("Qwen3.5-0.8B-MLX-bf16 is not installed")
    drafter = "mtp"
    if draft == "dflash":
        drafter = str(write_dflash_drafter(model, tmp_path / "drafter"))
    monkeypatch.setenv("YUNSHU_DRAFT", drafter)
    from yunshu_engine.round_driver.driver import RoundDriver

    kinds: set[bool] = set()
    step = RoundDriver.step

    def seen(self, *a, **kw):
        kinds.add(self.dflash is not None)
        return step(self, *a, **kw)

    monkeypatch.setattr(RoundDriver, "step", seen)
    _run(model)
    assert kinds == {draft == "dflash"}, "the run did not use the drafter it is about"
