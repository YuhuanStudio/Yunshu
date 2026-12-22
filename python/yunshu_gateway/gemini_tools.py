"""Gemini hosted tools on the server tools: ``googleSearch`` / ``urlContext`` -> the web search loop, ``codeExecution`` -> the code interpreter.

A ``generateContent`` / ``streamGenerateContent`` request that declares one of them is rewritten into a Responses request and
run through the Responses server-tool loop (the one every API uses); the finished response is answered in Gemini's shape:
``groundingMetadata`` (webSearchQueries, groundingChunks, groundingSupports), ``urlContextMetadata`` and
``executableCode`` / ``codeExecutionResult`` parts. Streaming answers after the loop finishes, one chunk per part (the
search and the code run before the first token either way). The other hosted tools stay a 400 with their name.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi.responses import JSONResponse

SEARCH = (
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
)
URL = ("urlContext", "url_context")
CODE = ("codeExecution", "code_execution")
SUPPORTED = SEARCH + URL + CODE


def hosted_kinds(body: dict) -> set[str]:
    """Which of ``search`` / ``url`` / ``code`` the request declares."""
    out: set[str] = set()
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if any(t.get(k) is not None for k in SEARCH):
            out.add("search")
        if any(t.get(k) is not None for k in URL):
            out.add("url")
        if any(t.get(k) is not None for k in CODE):
            out.add("code")
    return out


def _grounding(
    output: list[dict], text_parts: list[tuple[int, dict]]
) -> tuple[dict, dict | None]:
    queries, urls = [], []
    for it in output:
        if it.get("type") == "web_search_call":
            a = it.get("action") or {}
            if a.get("type") == "search" and a.get("query"):
                queries.append(a["query"])
            if a.get("type") in ("open_page", "find_in_page") and a.get("url"):
                urls.append(a["url"])
    chunks: list[dict] = []
    index: dict[str, int] = {}
    supports: list[dict] = []
    for part_index, part in text_parts:
        text = part.get("text", "")
        for a in part.get("annotations") or []:
            if a.get("type") != "url_citation":
                continue
            i = index.setdefault(a["url"], len(index))
            if i == len(chunks):
                chunks.append(
                    {"web": {"uri": a["url"], "title": a.get("title") or a["url"]}}
                )
            s, e = a.get("start_index", 0), a.get("end_index", 0)
            if s == e:
                continue  # an end-of-text anchor (no [n] marker): the chunk lists the source
            supports.append(
                {
                    # offsets are bytes from the start of the part (Gemini Segment)
                    "segment": {
                        **({"partIndex": part_index} if part_index else {}),
                        "startIndex": len(text[:s].encode()),
                        "endIndex": len(text[:e].encode()),
                        "text": text[s:e],
                    },
                    "groundingChunkIndices": [i],
                }
            )
    grounding: dict[str, Any] = {}
    if queries:
        grounding["webSearchQueries"] = queries
    if chunks:
        grounding["groundingChunks"] = chunks
        grounding["groundingSupports"] = supports
    url_meta = (
        {
            "urlMetadata": [
                {
                    "retrievedUrl": u,
                    "urlRetrievalStatus": "URL_RETRIEVAL_STATUS_SUCCESS",
                }
                for u in dict.fromkeys(urls)
            ]
        }
        if urls
        else None
    )
    return grounding, url_meta


def gemini_parts(resp: dict) -> tuple[list[dict], dict, dict | None]:
    """``(parts, groundingMetadata, urlContextMetadata)`` of a finished Responses object."""
    parts: list[dict] = []
    text_parts: list[tuple[int, dict]] = []
    for it in resp.get("output") or []:
        ty = it.get("type")
        if ty == "message":
            for p in it.get("content") or []:
                if p.get("type") == "output_text" and p.get("text"):
                    text_parts.append((len(parts), p))
                    parts.append({"text": p["text"]})
        elif ty == "code_interpreter_call":
            if it.get("code"):
                parts.append(
                    {"executableCode": {"language": "PYTHON", "code": it["code"]}}
                )
            logs = "".join(
                o.get("logs", "")
                for o in it.get("outputs") or []
                if o.get("type") == "logs"
            )
            parts.append(
                {
                    "codeExecutionResult": {
                        "outcome": "OUTCOME_OK"
                        if it.get("status") == "completed"
                        else "OUTCOME_FAILED",
                        "output": logs,
                    }
                }
            )
        elif ty == "function_call":
            try:
                args = json.loads(it.get("arguments") or "{}")
            except ValueError:
                args = {}
            parts.append({"functionCall": {"name": it.get("name", ""), "args": args}})
    grounding, url_meta = _grounding(resp.get("output") or [], text_parts)
    return parts, grounding, url_meta


def gemini_body(resp: dict, model: str) -> dict:
    parts, grounding, url_meta = gemini_parts(resp)
    usage = resp.get("usage") or {}
    cand: dict[str, Any] = {
        "content": {"role": "model", "parts": parts or [{"text": ""}]},
        "finishReason": "MAX_TOKENS" if resp.get("status") == "incomplete" else "STOP",
        "index": 0,
    }
    if grounding:
        cand["groundingMetadata"] = grounding
    if url_meta:
        cand["urlContextMetadata"] = url_meta
    return {
        "candidates": [cand],
        "usageMetadata": {
            "promptTokenCount": usage.get("input_tokens", 0),
            "candidatesTokenCount": usage.get("output_tokens", 0),
            "totalTokenCount": usage.get("total_tokens", 0),
        },
        "modelVersion": model,
    }


def stream_chunks(full: dict) -> list[dict]:
    """The same answer as per-part chunks; the last carries finishReason, grounding and usage."""
    cand = full["candidates"][0]
    parts = cand["content"]["parts"]
    out = []
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        c: dict[str, Any] = {"content": {"role": "model", "parts": [part]}, "index": 0}
        if last:
            for k in ("finishReason", "groundingMetadata", "urlContextMetadata"):
                if k in cand:
                    c[k] = cand[k]
        chunk: dict[str, Any] = {
            "candidates": [c],
            "modelVersion": full["modelVersion"],
        }
        if last:
            chunk["usageMetadata"] = full["usageMetadata"]
        out.append(chunk)
    return out


async def run(body: dict, model: str, request, kinds: set[str]) -> dict:
    """Answer one Gemini request that declares hosted tools; returns the Gemini response body."""
    from .routers.chat import _chat_front
    from .server_tools.chat_bridge import to_responses_request
    from .server_tools.responses_loop import create_with_server_tools_responses
    from .wire.parsers.gemini import GeminiRequestError, to_chat_body
    from .wire.parsers.openai_chat import ChatCompletionRequest

    chat_body, opts = to_chat_body(body, model, stream=False)
    if opts.candidate_count != 1:
        raise GeminiRequestError("candidateCount other than 1 is not supported.")
    chat_body["stream"] = False
    req = ChatCompletionRequest(**chat_body)
    messages, _ = await _chat_front(req, request)
    rreq = to_responses_request(
        req, messages, web_search=bool(kinds & {"search", "url"})
    )
    if "code" in kinds:
        from .wire.parsers.responses import ResponseTool

        rreq.tools = [
            *(rreq.tools or []),
            ResponseTool.model_validate(
                {"type": "code_interpreter", "container": {"type": "auto"}}
            ),
        ]
        rreq.include = [*(rreq.include or []), "code_interpreter_call.outputs"]
    resp = await create_with_server_tools_responses(rreq, request)
    if not isinstance(resp, JSONResponse) or resp.status_code != 200:
        raise _HostedToolError(
            getattr(resp, "status_code", 500),
            bytes(resp.body).decode() if hasattr(resp, "body") else "",
        )
    return gemini_body(json.loads(bytes(resp.body)), model)


class _HostedToolError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(body)
        self.status, self.body = status, body
