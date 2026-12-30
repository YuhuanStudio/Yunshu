"""Answer Claude Code's WebSearch call with the configured web search provider.

Claude Code runs WebSearch as a nested /v1/messages request that carries the
server-side web_search tool and one "Perform a web search for the query: ..."
user message. The model is not needed for that request: answer it directly with
the configured provider and skip a whole model round (omlx 6e8d36a7 parity).

The search itself runs through the SAME ServerToolRuntime the model-driven loop
uses (provider choice, cache, domain filtering, max_uses, deadline, error
outcomes), and the response blocks come from the loop's own builder, so the
shortcut and the loop cannot drift apart. Only the wire envelope is new:
server_tool_use + web_search_tool_result + text blocks, streaming and
non-streaming.
"""

from __future__ import annotations

import json
import logging
from urllib.parse import urlsplit

from fastapi.responses import JSONResponse, StreamingResponse

from .anthropic_loop import _new_id, _render_result_block, _sse

logger = logging.getLogger(__name__)

SEARCH_PROMPT_PREFIX = "Perform a web search for the query:"

# Anthropic's web_search_tool_result_error enum for the client (the loop's own
# codes are model-facing); anything unmapped answers "unavailable" like omlx.
_ERROR_CODES = {
    "invalid_tool_input": "invalid_tool_input",
    "query_too_long": "invalid_tool_input",
    "invalid_arguments": "invalid_tool_input",
    "rate_limited": "too_many_requests",
    "too_many_requests": "too_many_requests",
}


def _search_query(messages) -> str:
    """The query of Claude Code's nested WebSearch request, else ""."""
    message = messages[-1] if messages else None
    if message is None or message.role != "user":
        return ""
    content = message.content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(
            str(b.get("text") or "")
            for b in (content or [])
            if isinstance(b, dict) and b.get("type") == "text"
        )
    text = text.strip()
    if not text.startswith(SEARCH_PROMPT_PREFIX):
        return ""
    return text[len(SEARCH_PROMPT_PREFIX) :].strip()


def _declared_web_search_tool(req) -> dict | None:
    """The declared web_search_* tool spec (domains, max_uses, ...), else None.

    Two fields of the newer versions are read by nobody here, on purpose:
    `allowed_callers` (which tool kinds may call the search) and
    `response_inclusion` (web_search_20260318). Upstream, `response_inclusion`
    only decides whether the nested server_tool_use / web_search_tool_result
    pairs a *code execution* call produced while consuming a result are returned;
    a search made directly by the model is always returned in full. Every search
    answered here is such a direct call — the code-execution sandbox does not
    consume a search result — so the default ("full") is what this path emits and
    there is nothing to narrow. Both are kept on the spec by the parser
    (AnthropicTool allows extra fields) rather than refused: a client that sends
    them gets the same answer it would get upstream.
    """
    for t in req.tools or []:
        d = t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else dict(t)
        if str(d.get("type") or "").startswith("web_search_"):
            return d
    return None


def _domain_rules(domains) -> list[tuple[str, str]]:
    """("example.com", "/docs") per entry — a path prefix restricts the match."""
    rules = []
    for domain in domains or []:
        host, _, path = str(domain).strip().lower().partition("/")
        rules.append((host, f"/{path}" if path else ""))
    return rules


def _matches(url: str, rules: list[tuple[str, str]]) -> bool:
    parts = urlsplit(url)
    host = parts.hostname or ""
    return any(
        (host == rule_host or host.endswith("." + rule_host))
        and parts.path.startswith(rule_path)
        for rule_host, rule_path in rules
    )


def _path_filtered(results, spec: dict) -> list:
    """The tool's domain rules with path prefixes, on top of the runtime's
    host-only filter (netguard domain_matches ignores paths): allowed entries
    with a path narrow the result set; blocked entries with a path are already
    host-blocked by the runtime, and these rules never relax that."""
    allowed = _domain_rules(spec.get("allowed_domains"))
    blocked = _domain_rules(spec.get("blocked_domains"))
    return [
        r
        for r in results
        if not _matches(r.url, blocked) and (not allowed or _matches(r.url, allowed))
    ]


async def _stream(message: dict):
    """The Anthropic SSE envelope for a finished message built without a model."""
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {**message, "content": [], "stop_reason": None},
        },
    )
    for index, block in enumerate(message["content"]):
        delta = None
        if block["type"] == "server_tool_use":
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"]),
            }
            block = {**block, "input": {}}
        elif block["type"] == "text":
            delta = {"type": "text_delta", "text": block["text"]}
            block = {"type": "text", "text": ""}
        yield _sse(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": block},
        )
        if delta is not None:
            yield _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            )
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": index})
    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": message["usage"],
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


async def maybe_handle_anthropic_web_search(req, request):
    """Return the search response for Claude Code's WebSearch call, else None.

    Only that call: the web_search_* tool declared AND the last user message is
    the "Perform a web search for the query: ..." prompt. Any other request that
    declares the tool keeps the model-driven loop.
    """
    spec = _declared_web_search_tool(req)
    if spec is None:
        return None
    query = _search_query(req.messages)
    if not query:
        return None

    from .runtime import (
        WEB_SEARCH_SCHEMA,
        ServerToolDef,
        ServerToolRuntime,
        web_search_desc,
    )

    d = ServerToolDef(
        "web_search",
        "web_search",
        web_search_desc("anthropic"),
        WEB_SEARCH_SCHEMA,
        spec=spec,
    )
    rt = ServerToolRuntime(
        [d], request.app.state.registry if request is not None else None
    )
    if request is not None:
        from ..auth_guard import resolve_owner as _resolve_owner

        rt.owner = _resolve_owner(request)
    try:
        out = await rt.execute("web_search", {"action": "search", "query": query})
    finally:
        await rt.aclose()

    if out.is_error:
        out.error_code = _ERROR_CODES.get(out.error_code or "", "unavailable")
        # Claude Code shows the text block; the loop's model-facing error prose is not for it.
        text = f"Web search failed: {out.error_message or out.text}"
    else:
        out.results = _path_filtered(out.results, spec)
        # Claude Code keeps only title and url from the result blocks, so the
        # text block carries them (with the snippet) for display.
        text = "\n\n".join(f"{r.title}\n{r.url}\n{r.snippet}" for r in out.results)
        text = text or "No results found."

    tool_use_id = _new_id("srvtoolu_")
    message = {
        "id": _new_id("msg_"),
        "type": "message",
        "role": "assistant",
        "model": req.model,
        "content": [
            {
                "type": "server_tool_use",
                "id": tool_use_id,
                "name": "web_search",
                "input": {"query": query},
            },
            _render_result_block(d, tool_use_id, out),
            {"type": "text", "text": text},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "server_tool_use": {"web_search_requests": 1},
        },
    }
    logger.info(
        "anthropic web_search shortcut: query_chars=%d results=%d error=%s",
        len(query),  # the text itself stays out of the log, as in search.py
        len(out.results),
        out.error_code,
    )
    if req.stream:
        return StreamingResponse(
            _stream(message),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return JSONResponse(message)
