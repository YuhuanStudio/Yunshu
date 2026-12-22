"""Load / unload cycles with requests in between end where the first one did (R3 C3-C5).

A production server reloads models for weeks. The bounds are on what one process can account for: Metal active
bytes and the native heap pages (the footprint moves by hundreds of MiB with allocator caches, so it says nothing
here). Each cycle sends two requests at once (rows decoding together) and a JSON-schema one. Checkpoints: the tiny
Qwen4 with an MTP head, and Qwen3.5-0.8B with its MTP head and with a small random DFlash2 drafter built here; each
is skipped where absent.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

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


def _dflash_drafter(target: Path, out: Path) -> Path:
    """A two-layer random DFlash2 drafter that fits ``target``: its drafts are noise, its paths are real."""
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    text = json.loads((target / "config.json").read_text())["text_config"]
    layers = text["num_hidden_layers"]
    # the released drafters' config.json shape: the backbone's fields plus a dflash_config block
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": text["hidden_size"],
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": text["vocab_size"],
        "max_position_embeddings": 4096,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 32,
        "num_target_layers": layers,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 7,
            "target_layer_ids": [0, layers - 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
        },
    }
    cfg = DFlash2Config.from_dict(config)
    model = DFlash2DraftModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(out / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    return out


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
        drafter = str(_dflash_drafter(model, tmp_path / "drafter"))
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
