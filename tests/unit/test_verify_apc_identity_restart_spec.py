"""Shape of apc_restore_identity_restart: the plain-path references (a fresh home, and a home with the prefix cache off) must match p1's B."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.spec import load_cells  # noqa: E402


def _phases():
    (c,) = [c for c in load_cells() if c.id == "apc_restore_identity_restart"]
    return c.params["phases"]


def test_last_phase_is_the_cache_off_reference_checked_for_text_and_logprobs():
    phases = _phases()
    last = phases[-1]
    assert last["home"] == "cacheoff"
    assert last["env"] == {"YUNSHU_APC_MEMORY_GB": "0"}
    (step,) = last["step"]
    checks = {e.get("json"): e for e in step["expect"] if "json" in e}
    assert checks["choices.0.message.content"]["eq"] == "${b_text}"
    assert checks["choices.0.logprobs.content"]["eq"] == "${b_lp}"


def test_the_cache_off_phase_asks_the_same_question_as_the_plain_phase():
    phases = _phases()
    plain = next(p for p in phases if p.get("home") == "plain")
    assert phases[-1]["step"][0]["json"] == plain["step"][0]["json"]
