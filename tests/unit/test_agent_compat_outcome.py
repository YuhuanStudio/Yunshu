"""Why a scripted agent task ran no tool: model-limited only with complete evidence, fail-closed otherwise."""

import json
import sys

from tests.support.harness_path import harness_path

sys.path.insert(0, str(harness_path("agent_compat")))
import agent_outcome as ao  # noqa: E402
import agentcompat as ac  # noqa: E402

TEXT_ONLY = (
    'data: {"choices":[{"delta":{"content":"```bash\\necho hi\\n```"}}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
CHAT_CALL = (
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"bash"}}]}}]}\n\n'
    "data: [DONE]\n\n"
)
OC_TEXT = json.dumps({"type": "text", "part": {"text": "```bash```"}})
OC_TOOL = json.dumps({"type": "tool_use", "part": {"tool": "bash"}})


def capture(tmp_path, resp, tools=True, choice="auto", status=200):
    p = tmp_path / "requests.jsonl"
    body = {"model": "m", "messages": []}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "bash"}}]
        body["tool_choice"] = choice
    rec = {
        "method": "POST",
        "path": "/v1/chat/completions",
        "body": body,
        "status": status,
        "resp_body": resp,
    }
    p.write_text(json.dumps(rec) + "\n")
    return p


def test_text_answer_with_tools_offered_is_model_limited(tmp_path):
    ev = ao.model_limited(capture(tmp_path, TEXT_ONLY), "opencode", OC_TEXT)
    assert ev and ev["tools_offered"] == 1 and ev["agent_tool_events"] == 0


def test_a_tool_call_in_any_response_is_not_model_limited(tmp_path):
    assert ao.model_limited(capture(tmp_path, CHAT_CALL), "opencode", OC_TEXT) is None
    raw = (
        TEXT_ONLY + "<tool_call>{}</tool_call>"
    )  # unparsed markup is the gateway's, not the model's
    assert ao.model_limited(capture(tmp_path, raw), "opencode", OC_TEXT) is None


def test_missing_evidence_is_never_model_limited(tmp_path):
    assert ao.model_limited(capture(tmp_path, TEXT_ONLY), "opencode", OC_TOOL) is None
    assert ao.model_limited(capture(tmp_path, TEXT_ONLY), "claude", "") is None
    assert (
        ao.model_limited(capture(tmp_path, TEXT_ONLY, tools=False), "opencode", OC_TEXT)
        is None
    )
    assert (
        ao.model_limited(
            capture(tmp_path, TEXT_ONLY, choice="required"), "opencode", OC_TEXT
        )
        is None
    )
    assert (
        ao.model_limited(capture(tmp_path, TEXT_ONLY, status=500), "opencode", OC_TEXT)
        is None
    )
    assert ao.model_limited(tmp_path / "none.jsonl", "opencode", OC_TEXT) is None


def test_tool_events_per_agent():
    assert ao.tool_events("opencode", OC_TEXT + "\n" + OC_TOOL) == 1
    cx = json.dumps({"type": "item.completed", "item": {"type": "command_execution"}})
    msg = json.dumps({"type": "item.completed", "item": {"type": "agent_message"}})
    assert ao.tool_events("codex", cx + "\n" + msg) == 1
    assert ao.tool_events("claude", cx) is None


def test_response_shapes():
    anth = (
        'data: {"type":"content_block_start","content_block":{"type":"tool_use"}}\n\n'
    )
    resp = 'data: {"type":"response.output_item.added","item":{"type":"custom_tool_call"}}\n\n'
    assert ao.response_has_tool_call(anth) and ao.response_has_tool_call(resp)
    assert ao.response_has_tool_call('{"choices":[{"message":{"tool_calls":[{}]}}]}')
    assert not ao.response_has_tool_call('{"choices":[{"message":{"content":"x"}}]}')


def test_markup_failures_void_the_claim():
    ok = "response_done path=/v1/chat/completions tool_calls_parsed=0 tool_markup_failed=0"
    assert ac.markup_failures(ok) == 0
    assert ac.markup_failures(ok + "\n" + ok.replace("failed=0", "failed=2")) == 1


def _chat(*contents, finish="stop"):
    frames = [
        "data: " + json.dumps({"choices": [{"delta": {"content": c}}]}) + "\n\n"
        for c in contents
    ]
    last = {"choices": [{"delta": {}, "finish_reason": finish}]}
    last["usage"] = {"completion_tokens": 9}
    return "".join(frames) + "data: " + json.dumps(last) + "\n\n"


def test_markup_split_across_deltas_is_found(tmp_path):
    split = _chat("sure ", "<tool_", "call>{}")
    assert ao.response_has_tool_call(split)
    assert ao.model_limited(capture(tmp_path, split), "opencode", OC_TEXT) is None


def test_swallowed_call_is_not_a_model_choice(tmp_path):
    empty = _chat("")  # nothing visible, a normal stop: a call the server dropped
    assert ao.model_limited(capture(tmp_path, empty), "opencode", OC_TEXT) is None
    cut = _chat("a code block", finish="length")
    assert ao.model_limited(capture(tmp_path, cut), "opencode", OC_TEXT) is None


def test_evidence_carries_the_reply_and_usage(tmp_path):
    ev = ao.model_limited(capture(tmp_path, _chat("a ", "block")), "opencode", OC_TEXT)
    assert ev["final_reply_chars"] == 7 and ev["final_usage"] == {
        "completion_tokens": 9
    }


def test_real_opencode_tool_event_line():
    # a line from a real opencode run (agent-compat oc_bash, bash tool ran): the event is `tool_use`, part.tool the name
    line = '{"type":"tool_use","timestamp":1795701120699,"sessionID":"ses_x","part":{"type":"tool","tool":"bash","callID":"c1","state":{"status":"completed"}}}'
    assert ao.tool_events("opencode", line) == 1
