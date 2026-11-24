"""Scripted engine outputs shared by the stream goldens (chat, responses, anthropic, completions, Ollama, Gemini)."""

from __future__ import annotations

from collections.abc import Callable

from yunshu_engine.request import RequestOutput

_TOOLS_CHAT = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
]
_TOOLS_ANTH = [
    {
        "name": "f",
        "description": "d",
        "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
    }
]
_TOOLS_RESP = [
    {
        "type": "function",
        "name": "f",
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
    }
]
_CALL = '<tool_call>{"name":"f","arguments":{"x":1}}</tool_call>'


def _lp(n):
    return {
        "token": f"t{n}",
        "logprob": -float(n),
        "top_logprobs": [{"token": f"t{n}", "logprob": -float(n)}],
    }


def _o(text="", *, state="normal", finish=None, n=0, stop_hit=False, lp=False, **kw):
    return dict(
        new_text=text,
        current_state=state,
        finish_reason=finish,
        finished=finish is not None,
        prompt_tokens=kw.pop("prompt_tokens", 5),
        completion_tokens=n,
        stopped_by_stop_sequence=stop_hit,
        logprobs=[_lp(n)] if lp else None,
        **kw,
    )


# name -> (outputs, options)
SCENARIOS: dict[str, tuple[list[dict], dict]] = {
    "text": (
        [_o("Hel", n=1), _o("lo", n=2), _o(" there", n=3), _o("", n=3, finish="stop")],
        {},
    ),
    "text_length": ([_o("abc", n=1), _o("def", n=2, finish="length")], {}),
    "reasoning_text": (
        [
            _o("think ", state="reasoning", n=1, reasoning_tokens=1),
            _o("more", state="reasoning", n=2, reasoning_tokens=2),
            _o("answer", n=3, reasoning_tokens=2),
            _o("", n=3, finish="stop", reasoning_tokens=2),
        ],
        {},
    ),
    "reasoning_only": (
        [
            _o("hmm", state="reasoning", n=1, reasoning_tokens=1),
            _o("", state="reasoning", n=1, finish="length", reasoning_tokens=1),
        ],
        {},
    ),
    "tool_call": (
        [
            _o("Sure. ", n=1),
            _o("<tool_", n=2),
            _o(_CALL[len("<tool_") :], n=3),
            _o("", n=3, finish="stop"),
        ],
        {"tools": True},
    ),
    "tool_call_only": (
        [_o(_CALL[:20], n=1), _o(_CALL[20:], n=2), _o("", n=2, finish="stop")],
        {"tools": True},
    ),
    "two_tool_calls": (
        [_o(_CALL + _CALL, n=2), _o("", n=2, finish="stop")],
        {"tools": True},
    ),
    "tool_truncated": ([_o(_CALL[:30], n=1, finish="length")], {"tools": True}),
    "stop_text_trimmed": (
        [
            _o("one ", n=1),
            _o("two", n=2),
            _o("", n=3, finish="stop", stop_hit=True, matched_stop="END"),
        ],
        {"stop": ["END"]},
    ),
    "stop_two_seqs_trimmed": (
        [_o("a b", n=2), _o("", n=3, finish="stop", stop_hit=True, matched_stop="Y")],
        {"stop": ["X", "Y"]},
    ),
    "logprobs": (
        [_o("a", n=1, lp=True), _o("b", n=2, lp=True), _o("", n=2, finish="stop")],
        {"logprobs": True},
    ),
    "tool_logprobs": (
        [
            _o("a", n=1, lp=True),
            _o("<tool_", n=2, lp=True),
            _o(_CALL[len("<tool_") :], n=3, lp=True),
            _o("", n=3, finish="stop", lp=True),
        ],
        {"tools": True, "logprobs": True},
    ),
    "reasoning_logprobs": (
        [
            _o("hm", state="reasoning", n=1, lp=True, reasoning_tokens=1),
            _o("ok", n=2, lp=True, reasoning_tokens=1),
            _o("", n=2, finish="stop", lp=True, reasoning_tokens=1),
        ],
        {"logprobs": True},
    ),
    "reasoning_tool_logprobs": (
        [
            _o("hm", state="reasoning", n=1, lp=True, reasoning_tokens=1),
            _o("Sure. ", n=2, lp=True, reasoning_tokens=1),
            _o("<tool_", n=3, lp=True, reasoning_tokens=1),
            _o(_CALL[len("<tool_") :], n=4, lp=True, reasoning_tokens=1),
            _o("", n=4, finish="stop", lp=True, reasoning_tokens=1),
        ],
        {"tools": True, "logprobs": True},
    ),
    "text_whitespace_tool": (
        [_o("  ", n=1), _o("\n", n=2), _o(_CALL, n=3), _o("", n=3, finish="stop")],
        {"tools": True},
    ),
    "n2": (
        [_o("ab", n=1), _o("", n=1, finish="stop")],
        {"n": 2, "only": ["completions"]},
    ),
    "echo": (
        [_o("ab", n=1), _o("", n=1, finish="stop")],
        {"echo": True, "only": ["completions"]},
    ),
    "completion_logprobs": (
        [_o("a", n=1, lp=True), _o("b", n=2, lp=True), _o("", n=2, finish="stop")],
        {"logprobs": True, "only": ["completions"]},
    ),
    "cached": (
        [_o("a", n=1, cached_tokens=3), _o("", n=1, finish="stop", cached_tokens=4)],
        {},
    ),
    "empty": ([_o("", n=0, finish="stop")], {}),
    "no_outputs": ([], {}),
    "engine_error": ([_o("par", n=1), dict(error="boom")], {}),
    "timeout": ([_o("par", n=1), _o("", n=1, finish="timeout")], {}),
    "json_schema": (
        [_o('{"a":', n=1), _o("1}", n=2), _o("", n=2, finish="stop")],
        {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
    ),
}


class _Engine:
    _tokenizer = None
    tokenizer = None

    def __init__(self, outputs):
        self._outputs = outputs

    async def generate_stream(self, **kwargs):
        for kw in self._outputs:
            if "error" in kw:
                yield RequestOutput(request_id="t", error=kw["error"])
                return
            yield RequestOutput(request_id="t", **kw)


def scripted_chat_round(pick: Callable[[object], str]):
    """A ``chat_round`` replacement: the scenario ``pick(chat_req)`` names runs on the scripted engine
    through the real pipeline and ``ChatEncoder`` (what Ollama and Gemini consume)."""
    from yunshu_gateway.routers import chat

    async def chat_round(chat_req, request):
        outputs, opts = SCENARIOS[pick(chat_req)]
        req = chat_req.model_copy(
            update={
                "tools": _TOOLS_CHAT if opts.get("tools") else None,
                "stop": opts.get("stop"),
                "logprobs": opts.get("logprobs") or None,
                "top_logprobs": 1 if opts.get("logprobs") else None,
            }
        )
        return chat._open_chat_stream(
            _Engine(outputs),
            [],
            req,
            "chatcmpl-0123456789abcdef",
            opts.get("json_schema"),
        )

    return chat_round
