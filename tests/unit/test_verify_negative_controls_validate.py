"""M16: negative controls for executor kinds: each kind's ``validate`` refuses a known-bad spec, and chat_contract's run FAILs on a 500."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


def _cell(kind: str, params: dict) -> Cell:
    return Cell(id="neg", covers=("x",), level="L1", kind=kind, params=params)


def test_validate_refuses_a_malformed_spec_of_every_kind():
    executors._load()
    BAD_SPECS = {
        "agent_eval": {"mode": "nope"},
        "agent_session": {"files": 0},
        "card_probe": {},
        "chat_contract": {"mode": "nope"},
        "engagement_case": {"counters": [], "request": []},
        "error_sweep": {"family": "nope"},
        "golden": {"mode": "nope"},
        "long_ladder": {"rungs": [8192, 4096]},
        "memory_ladder": {"rungs": [512, 256]},
        "modality": {"mode": "nope"},
        "quality_eval": {"scoring": "nope"},
        "reasoning_split": {},
        "round_profile": {"facts": []},
        "sdk_case": {"sdk": "nope"},
        "soak": {"minutes": 0},
        "tool_parse": {},
        "ws_case": {},
    }
    for kind, bad in BAD_SPECS.items():
        with pytest.raises(ValueError):
            executors._VALIDATE[kind](_cell(kind, bad))


def test_chat_contract_run_fails_when_the_server_answers_500():
    executors._load()
    resp = SimpleNamespace(status_code=500, text="boom", json=lambda: {})
    ok = SimpleNamespace(status_code=200, text="{}", json=lambda: {})
    client = SimpleNamespace(get=lambda *a, **k: ok, post=lambda *a, **k: resp)
    ctx = Ctx(client=client, model={"id": "m", "card": {}}, vars={"model": "m"})
    with pytest.raises(Fail):
        executors._RUN["chat_contract"](_cell("chat_contract", {"mode": "usage"}), ctx)
