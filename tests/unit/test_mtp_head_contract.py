"""The packed MTP head's contract with the round driver, and why the two MTP heads are not one class (PU-5 check, SCOPE G-7).

The Qwen3.5 packed head (``arch/qwen35/mtp.MTPHead``) and the generic head (``round_driver/mtp_head.MtpHead`` / ``MtpDrafter``)
wrap different upstream drafter classes, so no single checkpoint runs through both: a draft-token parity check does not exist.
What a unification can break, and what this file pins, is the surface the driver uses on the packed head: every ``head.<name>``
the driver touches must exist on ``MTPHead`` with the parameters it is called with, and the upstream bases stay what they are.
The generic drafters' protocol conformance is pinned by test_gspec_drafter_protocol.py.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen35.mtp import MTPHead  # noqa: E402

DRIVER = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_engine"
    / "round_driver"
    / "driver.py"
)

# the head surface the driver relies on: method -> parameters after ``self``
SIGNATURES = {
    "make_cache": [],
    "restore": ["row"],
    "leave": ["gone"],
    "join": ["rows"],
    "absorb_prompt": ["rows"],
    "absorb_window": ["rows", "tokens", "hidden"],
}


def _used_by_the_driver() -> set[str]:
    return set(re.findall(r"\b(?:self\.)?head\.(\w+)", DRIVER.read_text()))


def _instance_attributes(cls) -> set[str]:
    init = ast.parse(inspect.getsource(cls.__init__).lstrip())
    return {
        node.attr
        for node in ast.walk(init)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and isinstance(node.ctx, ast.Store)
    }


def test_everything_the_driver_touches_on_the_head_exists_on_the_packed_head():
    provided = {
        n for n in dir(MTPHead) if not n.startswith("_")
    } | _instance_attributes(MTPHead)
    used = _used_by_the_driver()
    assert used, "the scan found no head.<name> use: the pattern is stale"
    assert used <= provided, sorted(used - provided)


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_the_head_methods_keep_the_parameters_the_driver_passes(name):
    params = list(inspect.signature(getattr(MTPHead, name)).parameters)[1:]
    assert params == SIGNATURES[name]


def test_draft_keeps_its_leading_parameters():
    params = tuple(inspect.signature(MTPHead.draft).parameters)[1:]
    assert params[:4] == ("rows", "heads", "depths", "first")


def test_the_two_heads_wrap_different_upstream_drafter_classes():
    from mlx_vlm.speculative.drafters.glm5_next_mtp.glm5_next_mtp import (
        Glm5NextMTPDraftModel,
    )
    from mlx_vlm.speculative.drafters.mtp_base import AutoregressiveMTPDraftModel
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
        Qwen3_5MTPDraftModel,
    )

    # the generic head drives the autoregressive base (GLM and its kin); the packed head drives the Qwen3.5 drafter, which is not one:
    assert issubclass(Glm5NextMTPDraftModel, AutoregressiveMTPDraftModel)
    assert not issubclass(Qwen3_5MTPDraftModel, AutoregressiveMTPDraftModel)


def test_the_scan_pattern_sees_the_calls_it_is_meant_to_pin():
    assert {
        "draft",
        "join",
        "leave",
        "absorb_prompt",
        "absorb_window",
    } <= _used_by_the_driver()
