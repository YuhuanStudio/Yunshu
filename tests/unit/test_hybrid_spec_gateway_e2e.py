"""Packed MTP/DFlash requests match plain decode on a physical Metal device.

These cases used to live in the CPU gateway module. The serving lane now
installs Metal verify kernels, while a VM deliberately serves without
speculation; vocabulary availability does not make that a CPU feature.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.cpu_models import (  # noqa: E402
    build_dflash2_dir,
    build_qwen35_dir,
    qwen35_config,
    qwen_vocab_gguf,
    session_dir,
)
from tests.support.cpu_serve import chat, serve, user  # noqa: E402
from tests.support.gateway_snapshot import snapshot  # noqa: E402
from yunshu_engine.kernels import gpu_probe  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.xdist_group("metal-serve"),
    pytest.mark.skipif(
        qwen_vocab_gguf() is None,
        reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
    ),
    pytest.mark.skipif(
        not mx.metal.is_available() or gpu_probe.caps().paravirtual,
        reason="packed MTP/DFlash serving requires physical Metal; the VM driver offers neither speculation nor APC",
    ),
]


# ── speculative lanes: spec on == spec off ──


def _telemetry(resp, tokens):
    """The per-request telemetry the engine fills for a real request (not hand-set stats)."""
    xy = resp.json()["x_yunshu"]
    stages = xy["turn_stages_ms"]
    assert stages["total"] > 0 and {"add", "wait_first", "emit", "other"} <= set(stages)
    assert xy["itl_ms"]["n"] == tokens - 1
    assert 0 <= xy["itl_ms"]["p95"] <= xy["itl_ms"]["max"]
    return xy


def _speculative(resp):
    return resp.json()["x_yunshu"]["speculative"]


def _spec_on_off(on_dir, on_env, off_env, prompt=None, max_tokens=40):
    msgs = prompt or user("hello there " * 12)
    out = []
    for env in (on_env, off_env):
        with serve(on_dir, YUNSHU_APC_DISK=0, **env) as (client, _):
            r = chat(client, msgs, logprobs=True, top_logprobs=2, max_tokens=max_tokens)
            assert r.status_code == 200, r.text
            out.append(r)
    return out


@pytest.mark.parametrize("head", ["random", "repeater"])
def test_mtp_lane_matches_plain_decode(head):
    """Random weights never accept a draft (the reject path); the repeater checkpoint's head
    always predicts right (the accept path with its GDN state replay). Both must give exactly
    the plain-decode tokens AND logprobs."""
    path = build_qwen35_dir(
        session_dir(f"qwen35-mtp-{head}"),
        dtype=mx.bfloat16,
        lane_shape=True,
        mtp=True,
        repeater=head == "repeater",
    )
    # Forced, not auto-selected: with YUNSHU_DRAFT unset the engine also searches the model's parent directory for a
    # matching "*dflash*" drafter, and ``session_dir`` gives every test of this process one shared root, so whichever
    # xdist worker had already run the DFlash test below served MTP's checkpoint with that drafter (mode "dflash").
    on, off = _spec_on_off(
        path,
        {"YUNSHU_MTP": 1, "YUNSHU_DRAFT": "mtp"},
        {"YUNSHU_MTP": 0, "YUNSHU_DRAFT": "off"},
    )
    spec = _speculative(on)
    assert spec["mode"] == "mtp" and spec["drafted"] > 0
    assert _telemetry(on, 40)["reasons"]["spec"] == "drafting"
    assert _telemetry(off, 40)["reasons"]["spec"] == "no_drafter"
    if head == "random":
        assert spec["accepted"] == 0
    else:
        assert spec["acceptance_rate"] > 0.9
    assert on.json()["usage"]["completion_tokens"] == 40
    assert off.json()["x_yunshu"].get("speculative") is None
    assert snapshot(on) == snapshot(off), "spec on != spec off"


def test_dflash_lane_matches_plain_decode():
    lane_dir = build_qwen35_dir(
        session_dir("qwen35-lane"), dtype=mx.bfloat16, lane_shape=True
    )
    drafter = build_dflash2_dir(
        session_dir("dflash2"), target=qwen35_config(lane_shape=True)
    )
    on, off = _spec_on_off(
        lane_dir,
        {"YUNSHU_DRAFT": str(drafter), "YUNSHU_DRAFT_BITS": 0},
        {"YUNSHU_DRAFT": "off"},
    )
    spec = _speculative(on)
    assert spec["mode"] == "dflash" and spec["drafted"] > 0
    assert _telemetry(on, 40)["reasons"]["spec"] == "drafting"
    assert spec["block_size"] > 1
    assert snapshot(on) == snapshot(off), "spec on != spec off"
