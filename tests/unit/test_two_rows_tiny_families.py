"""Two requests at once on every tiny language-model family (B-570): a decode step that stacks rows must work for each.

Falcon-H1 failed both requests while one alone answered: its layer holds a recurrent cache beside the K/V."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support import rows_two, zeroadapt_census

# these do not get as far as a request on the CPU device (they are run on the GPU:
# YUNSHU_ROWS_TWO_GPU=1 python -m tests.support.rows_two TYPE, through gpuq)
NOT_ON_CPU = {
    "bitnet": "its load commits a Metal command buffer",
    "qwen3_5_text": "its load commits a Metal command buffer",
    "qwen3_5_moe_text": "its load commits a Metal command buffer",
    "phi3small": "its load segfaults on the CPU device",
    "olmo": "the text library's class needs the hf_olmo package",
}


@pytest.mark.parametrize("model_type", zeroadapt_census.vlm_types())
def test_two_requests_at_once(model_type):
    if model_type in NOT_ON_CPU:
        pytest.skip(NOT_ON_CPU[model_type])
    got = rows_two.isolated(model_type)
    if got["status"] == "untested":
        pytest.skip(got["msg"])
    assert got["status"] == "pass", got
