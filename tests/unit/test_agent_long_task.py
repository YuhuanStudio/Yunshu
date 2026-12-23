"""The long agent task (scripts/research/agent_compat/long_task.py): commands, verdicts, the repository."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts/research/agent_compat")
)
import long_task as lt  # noqa: E402


def test_a_later_turn_continues_the_session_and_carries_the_picture(tmp_path):
    pic = dict(prompt="look", image="pic.png")
    path = str(tmp_path / "pic.png")
    cc = ["claude", "-p", "PROMPT", "--verbose"]
    assert lt.continued("claude", cc, dict(prompt="hi"), True, tmp_path)[2] == "hi"
    assert lt.continued("claude", cc, pic, False, tmp_path)[-1] == "--continue"
    oc = ["opencode", "run", "--dir", "w", "PROMPT"]
    assert lt.continued("opencode", oc, pic, False, tmp_path)[-4:] == [
        "--continue",
        "look",
        "--file",
        path,
    ]
    cx = ["codex", "exec", "--ephemeral", "--json", "PROMPT"]
    first = lt.continued("codex", cx, dict(prompt="hi"), True, tmp_path)
    assert first == ["codex", "exec", "--json", "hi"]
    later = lt.continued("codex", cx, pic, False, tmp_path)
    assert later[-4:] == [f"--image={path}", "resume", "--last", "look"]


def _sse(*docs):
    return "".join(f"data: {json.dumps(d)}\n\n" for d in docs)


def test_requests_are_judged():
    rec = dict(
        method="POST",
        path="/v1/chat/completions?x=1",
        status=200,
        body={"stream": True},
        resp_body=_sse(
            {"choices": [{"delta": {"content": "<tool_call>{}"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 64},
                },
            },
        ),
    )
    row = lt.request_row(rec)
    assert row["call_as_text"] and not row["failed"] and not row["empty_reply"]
    assert (row["prompt_tokens"], row["cached_tokens"]) == (100, 64)
    assert lt.request_row(dict(rec, status=400, resp_body="no"))["failed"].startswith(
        "HTTP 400"
    )
    assert lt.request_row(dict(rec, resp_body=""))["empty_reply"]
    assert not lt.request_row(dict(rec, resp_body="", client_aborted=True))[
        "empty_reply"
    ]
    broke = _sse({"type": "error", "error": {"message": "x"}})
    assert lt.request_row(dict(rec, path="/v1/messages", resp_body=broke))["failed"]


def test_messages_and_responses_usage():
    messages = _sse(
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 10,
                    "cache_read_input_tokens": 90,
                    "output_tokens": 0,
                }
            },
        },
        {"type": "message_delta", "usage": {"output_tokens": 5}},
    )
    assert lt.usage_of(messages) == (100, 90)
    responses = _sse(
        {
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": 80,
                    "input_tokens_details": {"cached_tokens": 8},
                }
            },
        }
    )
    assert lt.usage_of(responses) == (80, 8)


def test_the_repository_starts_broken_and_the_checks_say_so(tmp_path):
    lt.make_repo(tmp_path)
    assert lt.check_work("tests", tmp_path).startswith("unittest rc=")
    assert lt.check_work("colors", tmp_path) == "colors.txt=None"
    src = (tmp_path / "stats.py").read_text().replace(" - 1)", ")")
    (tmp_path / "stats.py").write_text(src)
    assert lt.check_work("tests", tmp_path) == ""
    assert lt.SECRET in (tmp_path / "logs/c.log").read_text()
    assert (tmp_path / "pic.png").read_bytes().startswith(b"\x89PNG")
    subprocess.run(["git", "status", "--short"], cwd=tmp_path, check=True)


def test_only_claude_has_a_compact_command():
    assert "compact" in [t["name"] for t in lt.turns_for("claude")]
    assert "compact" not in [t["name"] for t in lt.turns_for("codex")]


def test_a_dry_run_reports_a_turn_that_did_not_reach_the_server():
    ok = dict(turn="fix", rc=0, generations=2, note="", stderr="")
    bad = dict(turn="feature", rc=2, generations=0, note="", stderr="unknown flag")
    got = lt.dry_problems([dict(agent="codex", turns=[ok, bad])])
    assert len(got) == 1 and "codex feature" in got[0] and "unknown flag" in got[0]
    ran = [dict(agent="codex", turns=[ok, bad]), dict(agent="claude", turns=[ok])]
    assert lt.dry_passed(ran) == ["claude"]


def test_two_jobs_do_not_share_an_agent_directory():
    a = lt.run_name("codex", Path("/d/out-1/dry"))
    assert a != lt.run_name("codex", Path("/d/out-2/dry"))
    assert a != lt.run_name("codex", Path("/d/out-1/real"))


def test_the_remote_compaction_arm_wants_an_answered_trigger(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[model_providers.yunshu]\nname = "x"\n')
    lt.remote_compaction(cfg)
    got = tomllib.loads(cfg.read_text())["model_providers"]["yunshu"]
    assert got["capabilities"] == {"remote_compaction": "v2"}
    req = {"stream": True, "input": [{"type": "compaction_trigger"}]}
    rec = dict(method="POST", path="/v1/responses", status=200, body=req)
    row = lt.request_row(dict(rec, resp_body=""))
    assert row["compaction"] and not row["empty_reply"]
    assert lt.compacted([dict(turns=[lt.turn_report("a", [row])])])
    failed = lt.request_row(dict(rec, status=400, resp_body="no"))
    assert not lt.compacted([dict(turns=[lt.turn_report("a", [failed])])])


def test_the_remote_arm_asks_nothing_about_a_picture_it_never_showed():
    turns = lt.remote_turns()
    assert [t["name"] for t in turns] == list(lt.REMOTE_TURNS)
    assert not any("pic" in t["prompt"] or t.get("image") for t in turns)


def test_only_the_named_turns_are_run_and_a_wrong_name_is_refused():
    turns = lt.pick(lt.turns_for("claude"), "goon,fix,cancelled")
    assert [t["name"] for t in turns] == ["fix", "cancelled", "goon"]
    with pytest.raises(ValueError):
        lt.pick(lt.turns_for("claude"), "gooon")
