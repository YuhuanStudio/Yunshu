"""The first start of the new console takes its old engine credential out of the files earlier builds left, and touches
nothing else. The layouts are those the earlier adapters wrote."""

from __future__ import annotations

import json
import logging

from yunshu_console.agent import legacy, orphans

KEY = "ys-old-engine-token-0123456789"


def layouts(root):
    pi = {
        "providers": {
            "yunshu": {"baseUrl": "http://127.0.0.1:8000/v1", "apiKey": KEY},
            "mine": {"apiKey": "the-persons-own"},
        }
    }
    files = {
        "pi/agent/models.json": json.dumps(pi),
        "pi/agent/auth.json": '{"other": "kept"}',
        "pi/sessions/a.jsonl": "{}\n",
        "codex/home/config.toml": 'env_key = "YUNSHU_API_KEY"\n',
        "codex/home/yunshu-models.json": "{}",
        "opencode/data/session.db": "x",
        "dsh/profiles/acp/cordis.patch.yml": '"apiKeyEnv": "YS_AGENT_API_KEY"\n',
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return files


def test_only_the_credential_the_console_wrote_is_taken_out(tmp_path):
    files = layouts(tmp_path)
    orphans.sweep(tmp_path / "running.json")
    told = json.loads((tmp_path / "pi/agent/models.json").read_text())["providers"]
    assert told["yunshu"] == {"baseUrl": "http://127.0.0.1:8000/v1", "apiKey": "none"}
    assert told["mine"] == {"apiKey": "the-persons-own"}
    for name, text in files.items():
        if name != "pi/agent/models.json":
            assert (tmp_path / name).read_text() == text, name


def test_a_file_that_cannot_be_read_is_left_and_named_once(tmp_path, caplog):
    path = tmp_path / "pi" / "agent" / "models.json"
    path.parent.mkdir(parents=True)
    path.write_text("{ not json " + KEY)
    with caplog.at_level(logging.WARNING):
        legacy.remove_credentials(tmp_path)
        legacy.remove_credentials(tmp_path)
    assert path.read_text() == "{ not json " + KEY
    assert len([r for r in caplog.records if str(path) in r.getMessage()]) == 1
    assert KEY not in caplog.text
