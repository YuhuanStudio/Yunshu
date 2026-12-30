import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))

from kldcap import qauth  # noqa: E402

KLDCAP = Path(__file__).parents[2] / "scripts" / "kldcap"


def test_a_capture_server_is_started_with_this_runs_token():
    settings, env = qauth.lock({"YUNSHU_DRAFT": "off", "YUNSHU_AUTH_DISABLED": "1"})
    assert settings == {"YUNSHU_DRAFT": "off"}
    assert env == {"YUNSHU_AUTH_TOKEN": qauth.TOKEN} and len(qauth.TOKEN) == 32
    assert qauth.HEADERS["Authorization"] == f"Bearer {qauth.TOKEN}"


def test_a_capture_that_ran_a_foreign_prompt_is_no_capture(tmp_path):
    (tmp_path / "_engage.json").write_text(json.dumps({"prefill_foreign_segments": 26}))
    with pytest.raises(SystemExit):
        qauth.refuse_foreign(tmp_path, "B")
    qauth.refuse_foreign(
        tmp_path, "J"
    )  # a hand-over cell's prompts are not all planned
    (tmp_path / "_engage.json").write_text(json.dumps({}))
    qauth.refuse_foreign(tmp_path, "B")


def test_no_client_of_a_capture_sends_a_guessable_key():
    for path in KLDCAP.glob("*.py"):
        assert not re.search(r"Bearer k\b", path.read_text()), path.name
