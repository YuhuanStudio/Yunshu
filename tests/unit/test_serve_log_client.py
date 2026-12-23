"""The serve log names the client program from a fixed list, never the header itself (B-116)."""

import pytest

from yunshu_gateway import serve_log


@pytest.mark.parametrize(
    "agent,family",
    [
        ("claude-cli/2.1.285 (external, cli)", "claude-code"),
        ("codex_cli_rs/0.172.0", "codex"),
        ("opencode/1.18", "opencode"),
        ("Anthropic/Python 0.40", "anthropic-sdk"),
        ("OpenAI/Python 2.0", "openai-sdk"),
        ("secret-tool/1 user@host", "other"),
        ("", None),
    ],
)
def test_client_family(agent, family):
    assert serve_log.client_family(agent) == family
    event = serve_log.event_from_stats({}, {"client": serve_log.client_family(agent)})
    assert event["client"] == family
    assert agent == "" or agent not in str(event)
    assert serve_log.history_row({"client": "claude-code"})
