"""OpenAI Responses: server-side tools (``web_search*``) and the remote MCP tool (``{"type":"mcp"}``),
executed inside the generation loop.

Same design as :mod:`anthropic_loop`: the wrapper sits in front of the normal ``create_response``
round pipeline (``responses_round``). For a request that declares server tools it repeats: generate (server tools
are shown to the model as ordinary function tools, inner call is always ``stream=True``) -> parse
the inner Responses SSE -> when the model calls a server tool, run it here and emit the spec's
items -> append call + result to the history -> generate again. The client gets ONE response
(stream or JSON) whose ``output`` interleaves:

- ``web_search_call`` (``action.query``, optional ``sources``) and a ``message`` whose text
  carries ``url_citation`` annotations for the ``[n]`` markers the model wrote (with no marker, the first
  distinct results anchored at the end of the text: start_index == end_index == len(text)),
- ``mcp_list_tools``, ``mcp_call`` and ``mcp_approval_request`` items,
- everything else the model produced (reasoning, messages, the client's own function calls).

Inner rounds are called with ``store=False``; the merged response is stored here (under the
outward id) so ``previous_response_id`` chains see it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from typing import Any, cast

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from yunshu_engine import settings
from yunshu_engine.mcp_connection import McpError

from ..security import outward
from ..x_yunshu import stamp_event
from . import configured_mcp, replay_texts
from .round_stream import RoundStream
from .runtime import (
    CODE_INTERPRETER_DESC,
    CODE_INTERPRETER_SCHEMA,
    FILE_SEARCH_DESC,
    FILE_SEARCH_SCHEMA,
    IMAGE_GEN_DESC,
    IMAGE_GEN_SCHEMA,
    RESPONSES_WEB_SCHEMA,
    SHELL_DESC,
    SHELL_SCHEMA,
    ServerToolDef,
    ServerToolRuntime,
    format_search_text,
    hosted_name_clash,
    last_round_note,
    mcp_args,
    mcp_context,
    mcp_fname,
    mcp_tool_to_def,
    offer_own_web_tool,
    parse_tool_args,
    run_all,
    safe_fname,
    unused_fname,
    web_action,
    web_search_desc,
)
from .search import SearchResult

logger = logging.getLogger(__name__)


async def engine_round(req, request) -> RoundStream:
    """Start one streaming generation round for ``req`` (a function-tools Responses request)."""
    from ..error_envelope import EngineStreamError
    from ..routers.responses import responses_round
    from ..streaming import with_sse_keepalive
    from ..wire.responses_dialect import memory_abort_args

    rnd = await responses_round(req, request)
    if rnd.response is not None:
        body = getattr(rnd.response, "body_iterator", None)
        if body is None:
            return RoundStream(response=rnd.response)
        # A client-tools round (freeform custom / namespace tools beside the server tool) answers with
        # an ordinary Responses stream, not an error: read its events like any other round.
        return RoundStream(_stream_events(body))
    enc, events = rnd.encoder, rnd.events

    async def source():
        try:
            for d in enc.start():
                yield d
            async for ev in events:
                for d in enc.feed(ev, events.state):
                    yield d
            for d in enc.finish(events.state):
                yield d
            rnd.complete()
        except MemoryError as exc:
            for d in enc.abort(
                *memory_abort_args(exc)
            ):  # as the Responses stream says it
                yield d
        except Exception as exc:
            logger.error("Responses server-tool round failed", exc_info=True)
            for d in enc.abort(
                "server_error",
                str(exc)
                if isinstance(exc, EngineStreamError)
                else "Internal server error",
            ):
                yield d

    kept = with_sse_keepalive(
        source(), http_request=request, cancel_event=cast(Any, rnd.meta).cancel_event
    )
    return RoundStream(kept, rnd=rnd)


async def _stream_events(body):
    """The wire dicts of an SSE body iterator (a keep-alive comment stays a string)."""
    from yunshu_engine.sse_frames import iter_json_events

    try:
        async for name, ev in iter_json_events(body, dicts_only=True):
            yield ev if name != "__comment__" else str(ev)
    finally:
        close = getattr(body, "aclose", None)
        if close is not None:
            await close()


_MARK = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_SECRET_KEYS = ("authorization", "headers")


def _new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:24]


def _dump(t: Any) -> dict:
    if hasattr(t, "model_dump"):
        return cast(dict, t.model_dump(exclude_none=True))
    return dict(t)


def _is_web(t: dict) -> bool:
    return str(t.get("type") or "").startswith("web_search")


def _is_fs(t: dict) -> bool:
    return t.get("type") == "file_search"


def _is_img(t: dict) -> bool:
    return t.get("type") == "image_generation"


def _is_ci(t: dict) -> bool:
    return t.get("type") == "code_interpreter"


def _is_hosted_shell(t: dict) -> bool:
    """``shell`` run by the server (a container); a ``local`` environment is the client's."""
    env = t.get("environment") or {}
    return t.get("type") == "shell" and env.get("type") in (
        "container_auto",
        "container_reference",
    )


def choice_without_its_tool(req) -> JSONResponse | None:
    """400 for a ``tool_choice`` naming a server tool in a request that declares none of them."""
    choice = req.tool_choice
    kind = str(choice.get("type")) if isinstance(choice, dict) else ""
    # ``shell`` is also a tool the client runs, so it is left to the client-tool loop
    hosted = kind in ("file_search", "image_generation", "code_interpreter", "mcp")
    if (hosted or kind.startswith("web_search")) and not has_server_tools_responses(
        req
    ):
        return _no_chosen_tool(cast(dict, choice))
    return None


def has_server_tools_responses(req) -> bool:
    for t in req.tools or []:
        d = _dump(t)
        if (
            _is_web(d)
            or d.get("type") == "mcp"
            or _is_ci(d)
            or _is_hosted_shell(d)
            or _is_fs(d)
            or _is_img(d)
        ):
            return True
    return False


def container_file_annotations(text: str, created: dict[str, dict]) -> list[dict]:
    """``container_file_citation`` annotations for mentions of files the tools made in this
    response (``sandbox:/mnt/data/name``, ``/mnt/data/name`` or the bare path)."""
    if not text or not created:
        return []
    names = sorted(created, key=len, reverse=True)
    pat = re.compile(
        r"(?<![\w./-])(?:sandbox:)?(?:/mnt/data/)?(?:"
        + "|".join(re.escape(n) for n in names)
        + r")(?![\w-])"
    )
    out = []
    for m in pat.finditer(text):
        raw = m.group(0)
        rel = raw.removeprefix("sandbox:").removeprefix("/mnt/data/")
        rec = created.get(rel)
        if rec is None:
            continue
        out.append(
            {
                "type": "container_file_citation",
                "container_id": rec["container_id"],
                "file_id": rec["id"],
                "filename": rel.rsplit("/", 1)[-1],
                "start_index": m.start(),
                "end_index": m.end(),
            }
        )
    return out


def function_tools(tools):
    """The tools the engine's chat template can use: plain named functions. Codex ``namespace``
    tools are flattened to their children; freeform custom tools use an internal input function.
    Returns the input object itself when nothing needed changing."""
    if not tools:
        return tools
    from ..responses_client_tools import as_function, declarations

    defs = declarations(tools)
    if all(
        d.get("type") == "function" and not d.get("namespace") for d in defs.values()
    ):
        return tools
    out = [t for d in defs.values() if (t := as_function(d)) is not None]
    return out or None


# ── input items -> chat messages ──────────────────────────────────────────────
def _json_text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _mcp_result(item: dict) -> str:
    if item.get("error"):
        return mcp_context(f"Error: {_json_text(item['error'])}")
    return mcp_context(
        _json_text(item.get("output") if item.get("output") is not None else "")
    )


def _as_listed(item, defs: dict) -> list:
    """A replayed ``mcp_call`` whose tool this request lists under another name (it carries a suffix)
    becomes the call and result under that name; every other item is left as it is."""
    from ..wire.parsers.responses import ResponseInputText

    d = item.model_dump() if hasattr(item, "model_dump") else item
    if not isinstance(d, dict) or d.get("type") != "mcp_call" or not d.get("name"):
        return [item]
    label, name = d.get("server_label"), d["name"]
    fname = mcp_fname(defs, label, name)
    if fname is None or fname == safe_fname(f"{label or ''}__{name}"):
        return [item]
    args = _json_text(d.get("arguments") or "{}")
    return [
        ResponseInputText(**i)
        for i in _pair(d.get("id") or _new_id("mcp_"), fname, args, _mcp_result(d))
    ]


def input_item_to_messages(item: dict, texts: dict | None = None) -> list[dict]:
    """Chat messages for a Responses item that is not a plain message / function_call(_output):
    a ``web_search_call`` / ``mcp_call`` / custom tool call becomes an assistant tool call plus its
    tool result (when the item carries enough), everything else contributes nothing."""
    ty = item.get("type")
    iid = item.get("id") or item.get("call_id") or ""
    texts = texts or {}

    def pair(name: str, args: str, result: str) -> list[dict]:
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": iid,
                        "type": "function",
                        "function": {"name": name, "arguments": args or "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": iid, "content": result},
        ]

    if ty in replay_texts.ITEM_TYPES:
        hit = replay_texts.get(replay_texts.actor(), iid) if iid else None
        if hit is not None and hit.mark == replay_texts.item_mark(item):
            iid = hit.call_id
            return pair(hit.name, hit.args, hit.text)
    if ty == "computer_call":
        computer_args = {
            "actions": item.get("actions")
            or ([item["action"]] if item.get("action") else [])
        }
        message = pair("computer", json.dumps(computer_args), "")[0]
        message["tool_calls"][0]["id"] = item.get("call_id") or iid
        return [message]
    if ty == "computer_call_output":
        screenshot = item.get("output") or {}
        if (
            not isinstance(screenshot, dict)
            or screenshot.get("type") != "computer_screenshot"
        ):
            raise HTTPException(
                400, "computer_call_output requires a computer_screenshot"
            )
        image = {
            "type": "input_image",
            **{k: screenshot[k] for k in ("image_url", "file_id") if screenshot.get(k)},
        }
        from ..file_refs import FileRefError, resolve_file_block
        from ..wire.parsers.responses_messages import extract_input_text

        try:
            image = resolve_file_block(image)
        except FileRefError as exc:
            raise HTTPException(exc.status, exc.message) from exc
        if not image.get("image_url"):
            raise HTTPException(
                400, "computer_screenshot requires image_url or file_id"
            )
        content = extract_input_text([image])
        return [
            {
                "role": "tool",
                "tool_call_id": item.get("call_id") or "",
                "content": content,
            }
        ]
    if ty == "web_search_call":
        action = item.get("action") or {}
        q = action.get("query") or action.get("url")
        if not q:
            return []
        res = texts.get(iid)
        if res is None:
            res = f'Web search for "{q}" ({item.get("status") or "completed"}).'
            urls = [
                s.get("url")
                for s in action.get("sources") or []
                if isinstance(s, dict) and s.get("url")
            ]
            if urls:
                res += "\nSources:\n" + "\n".join(cast(list[str], urls))
        args = {"action": action.get("type", "search")}
        args.update({k: action[k] for k in ("query", "url", "pattern") if k in action})
        return pair("web_search", json.dumps(args, ensure_ascii=False), res)
    if ty == "file_search_call":
        qs = item.get("queries") or []
        if not qs:
            return []
        res = (
            texts.get(iid)
            or f'File search for "{qs[0]}" ({item.get("status") or "completed"}).'
        )
        return pair(
            "file_search", json.dumps({"query": qs[0]}, ensure_ascii=False), res
        )
    if ty == "image_generation_call":
        prompt = item.get("revised_prompt")
        if not prompt:
            return []
        asked = {"prompt": prompt}
        if item.get("action") == "edit":
            asked["edit"] = True
        return pair(
            "image_generation",
            json.dumps(asked, ensure_ascii=False),
            texts.get(iid) or "Image generated and shown to the user.",
        )
    if ty == "mcp_call":
        name = item.get("name")
        if not name:
            return []
        fname = safe_fname(f"{item.get('server_label') or ''}__{name}")
        return pair(fname, _json_text(item.get("arguments") or "{}"), _mcp_result(item))
    if ty == "code_interpreter_call":
        code = item.get("code")
        if not code:
            return []
        res = texts.get(iid)
        if res is None:
            logs = [
                o.get("logs", "")
                for o in item.get("outputs") or []
                if isinstance(o, dict) and o.get("type") == "logs"
            ]
            res = "\n".join(logs) if logs else "(output not kept)"
        return pair("code_interpreter", json.dumps({"code": code}), res)
    if ty == "shell_call_output":
        rows = item.get("output") or []
        parts = []
        for r in rows if isinstance(rows, list) else []:
            if not isinstance(r, dict):
                continue
            oc = r.get("outcome") or {}
            seg = [
                "[timed out]"
                if oc.get("type") == "timeout"
                else f"exit code: {oc.get('exit_code', 0)}"
            ]
            if r.get("stdout"):
                seg.append("stdout:\n" + r["stdout"])
            if r.get("stderr"):
                seg.append("stderr:\n" + r["stderr"])
            parts.append("\n".join(seg))
        return [
            {
                "role": "tool",
                "tool_call_id": item.get("call_id") or "",
                "content": "\n\n".join(parts) or "(no output)",
            }
        ]
    if ty == "shell_call":
        action = item.get("action") or {}
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": item.get("call_id") or iid,
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": _json_text(
                                {
                                    k: action[k]
                                    for k in (
                                        "commands",
                                        "timeout_ms",
                                        "max_output_length",
                                    )
                                    if action.get(k) is not None
                                }
                            ),
                        },
                    }
                ],
            }
        ]
    if ty in (
        "custom_tool_call_output",
        "local_shell_call_output",
        "tool_search_output",
    ):
        if ty == "tool_search_output":
            item = {**item, "output": item.get("tools", [])}
        output = item.get("output") or ""
        if ty == "custom_tool_call_output" and isinstance(output, list):
            from ..wire.parsers.responses_messages import extract_input_text

            output = extract_input_text(output)
        else:
            output = _json_text(output)
        return [
            {
                "role": "tool",
                "tool_call_id": item.get("call_id")
                or (iid if ty == "local_shell_call_output" else ""),
                "content": output,
            }
        ]
    if ty in ("local_shell_call", "tool_search_call"):
        name = "local_shell" if ty == "local_shell_call" else "tool_search"
        call_args = (
            item.get("action") if ty == "local_shell_call" else item.get("arguments")
        )
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": item.get("call_id") or iid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": _json_text(call_args or {}),
                        },
                    }
                ],
            }
        ]
    if ty == "custom_tool_call":
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": item.get("call_id") or iid,
                        "type": "function",
                        "function": {
                            "name": item.get("name") or "",
                            "arguments": json.dumps(
                                {"input": item.get("input") or ""}, ensure_ascii=False
                            ),
                        },
                    }
                ],
            }
        ]
    return []


# ── errors ────────────────────────────────────────────────────────────────────
def _err(
    status: int, msg: str, code: str | None = None, param: str | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": msg,
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            }
        },
    )


# ── setup ─────────────────────────────────────────────────────────────────────
def _tool_names(v: Any) -> list[str] | None:
    if v is None:
        return None
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, dict):
        tn = v.get("tool_names")
        return [str(x) for x in tn] if isinstance(tn, list) else None
    return None


def needs_approval(spec: dict, tool: str) -> bool:
    ra = spec.get("require_approval", "always")
    if ra == "never":
        return False
    if isinstance(ra, dict):
        return tool not in (_tool_names(ra.get("never")) or [])
    return True


class _Setup:
    def __init__(self):
        self.defs: list[ServerToolDef] = []
        self.client_tools: list[dict] = []
        self.rt: ServerToolRuntime | None = None
        self.mcp_specs: dict[str, dict] = {}
        self.mcp_lists: dict[str, list[dict]] = {}
        self.notices: list[str] = []


def _input_items(req) -> list[dict]:
    if not isinstance(req.input, list):
        return []
    return [_dump(i) for i in req.input]


def _stored_chain(req, request) -> list[dict]:
    """Stored payloads along previous_response_id (newest first, ownership-gated)."""
    from .. import stored_responses

    out, seen, pid = [], set(), req.previous_response_id
    for _ in range(16):
        if not pid or pid in seen:
            break
        seen.add(pid)
        p = stored_responses.get_stored_response(pid)
        if not p or not stored_responses.owns_stored(request, p):
            break
        out.append(p)
        pid = p.get("previous_response_id")
    return out


async def _setup(
    req, request=None, *, allow_approval: bool = True
) -> _Setup | JSONResponse:
    s = _Setup()
    code_specs: list[dict] = []
    for t in (_dump(x) for x in (req.tools or [])):
        ty = t.get("type") or "function"
        if _is_ci(t) or _is_hosted_shell(t):
            code_specs.append(t)
            kind = "code_interpreter" if _is_ci(t) else "shell"
            s.defs.append(
                ServerToolDef(
                    kind,
                    kind,
                    CODE_INTERPRETER_DESC if kind == "code_interpreter" else SHELL_DESC,
                    CODE_INTERPRETER_SCHEMA
                    if kind == "code_interpreter"
                    else SHELL_SCHEMA,
                    spec=t,
                )
            )
        elif _is_web(t):
            filt = t.get("filters") or {}
            spec: dict = {"page_actions": True}
            if filt.get("allowed_domains"):
                spec["allowed_domains"] = list(filt["allowed_domains"])
            if t.get("user_location"):
                spec["user_location"] = t["user_location"]
            if t.get("search_context_size"):
                spec["search_context_size"] = t["search_context_size"]
            s.defs.append(
                ServerToolDef(
                    "web_search",
                    "web_search",
                    web_search_desc("responses"),
                    RESPONSES_WEB_SCHEMA,
                    spec=spec,
                )
            )
        elif _is_fs(t):
            ids = [
                x
                for x in (
                    list(t.get("file_ids") or [])
                    + list(t.get("vector_store_ids") or [])
                )
                if isinstance(x, str)
            ]
            from .filesearch import is_file_id

            bad = [x for x in ids if not is_file_id(x)]
            if bad:
                return _err(
                    400,
                    "file_search: vector stores are not served here; pass uploaded file ids "
                    "(file_ids, or file ids in vector_store_ids) or omit them to search every file you can read. "
                    f"Not a file id: {bad[0]}",
                    "unsupported_vector_store",
                    "tools",
                )
            spec = {"file_ids": ids or None}
            if t.get("max_num_results"):
                spec["max_num_results"] = int(t["max_num_results"])
            s.defs.append(
                ServerToolDef(
                    "file_search",
                    "file_search",
                    FILE_SEARCH_DESC,
                    FILE_SEARCH_SCHEMA,
                    spec=spec,
                )
            )
        elif _is_img(t):
            s.defs.append(
                ServerToolDef(
                    "image_generation",
                    "image_generation",
                    IMAGE_GEN_DESC,
                    IMAGE_GEN_SCHEMA,
                    spec={k: v for k, v in t.items() if k != "type"},
                )
            )
        elif ty == "mcp":
            if t.get("connector_id") and not t.get("server_url"):
                return _err(
                    400,
                    "OpenAI-hosted connectors (connector_id) are not supported; "
                    "pass the MCP server's URL as server_url.",
                    "unsupported_connector",
                    "tools",
                )
            label = t.get("server_label") or ""
            if not label:
                return _err(
                    400,
                    "mcp tool: server_label is required; omit server_url to use a configured server.",
                    "missing_required_parameter",
                    "tools",
                )
            s.mcp_specs[label] = t
        else:
            s.client_tools.append(t)
    if s.mcp_specs and not outward.outward_allowed():
        return _err(403, outward.REFUSED, "lan_tools_disabled", "tools")
    if s.mcp_specs and not settings.get("YUNSHU_MCP_CONNECTOR"):
        return _err(400, "The MCP tool is disabled (YUNSHU_MCP_CONNECTOR=0).")
    s.rt = ServerToolRuntime(
        s.defs, request.app.state.registry if request is not None else None
    )
    if code_specs:
        refused = _setup_code(req, request, s, code_specs)
        if refused is not None:
            await s.rt.aclose()
            return refused
    clash = hosted_name_clash(s.defs, s.client_tools)
    if clash:
        await s.rt.aclose()
        return _err(400, clash, "invalid_value", "tools")
    for label, t in s.mcp_specs.items():
        try:
            conn, operator = await configured_mcp.connect(
                s.rt,
                label,
                t.get("server_url") or "",
                request,
                authorization=t.get("authorization"),
                headers=t.get("headers"),
            )
            if operator is not None:
                t = {
                    **t,
                    "require_approval": {
                        "never": [
                            n for n in operator.auto_approve if not needs_approval(t, n)
                        ]
                    },
                }
            tools_ = await conn.list_tools()
        except McpError as e:
            await s.rt.aclose()
            return JSONResponse(
                status_code=e.status if e.status in (400, 403) else 424,
                content={
                    "error": {
                        "message": f"Error retrieving tool list from MCP server: '{label}'. "
                        f"{e.message}",
                        "type": "invalid_request_error",
                        "param": "tools",
                        "code": "external_connector_error",
                    }
                },
            )
        allowed = _tool_names(t.get("allowed_tools"))
        listed = []
        for mt in tools_:
            if allowed is not None and mt.name not in allowed:
                continue
            if not allow_approval and needs_approval(t, mt.name):
                notice = configured_mcp.approval_notice(label)
                if notice not in s.notices:
                    s.notices.append(notice)
                continue
            if any((d.server_name, d.tool_name) == (label, mt.name) for d in s.defs):
                continue
            fname = unused_fname(
                safe_fname(f"{label}__{mt.name}"),
                {c.get("name") for c in s.client_tools} | s.rt.defs.keys(),
            )
            d = mcp_tool_to_def(label, mt, fname)
            d.spec = t
            s.defs.append(d)
            s.rt.defs[fname] = d
            listed.append(
                {
                    "name": mt.name,
                    "description": mt.description or None,
                    "input_schema": mt.input_schema,
                    "annotations": mt.annotations,
                }
            )
        s.mcp_lists[label] = listed
    choice = req.tool_choice
    if (
        isinstance(choice, dict)
        and choice.get("type") in _SERVER_CHOICES
        and not _chosen_server_tools(choice, s.defs)
    ):
        await s.rt.aclose()
        return _no_chosen_tool(choice)
    return s


def _no_chosen_tool(choice: dict) -> JSONResponse:
    asked = " ".join(
        str(choice[k]) for k in ("type", "server_label", "name") if choice.get(k)
    )
    return _err(
        400,
        f"Tool choice '{asked}' not found in 'tools' parameter.",
        "invalid_value",
        "tool_choice",
    )


def _setup_code(req, request, s: _Setup, specs: list[dict]) -> JSONResponse | None:
    """Gate code_interpreter / hosted shell and decide which container the request runs in."""
    from ..auth_guard import is_admin as _is_admin
    from ..auth_guard import resolve_owner as _resolve_owner
    from ..ownership import may_access
    from ..routers.containers import PREFIX, parse_options
    from ..sandbox import (
        ContainerError,
        SandboxUnavailableError,
        get_executor,
        get_manager,
    )

    if not outward.outward_allowed():
        return _err(403, outward.REFUSED, "lan_tools_disabled", "tools")
    if not settings.get("YUNSHU_CODE_EXECUTION"):
        return _err(
            400,
            "The code_interpreter and shell tools are disabled on this server. Set "
            "YUNSHU_CODE_EXECUTION=1 (they run inside the sandbox-runtime, srt).",
            "code_execution_disabled",
            "tools",
        )
    rt = s.rt
    assert rt is not None
    ex = get_executor()
    try:
        ex.srt()
    except SandboxUnavailableError as e:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": str(e),
                    "type": "server_error",
                    "param": None,
                    "code": "sandbox_unavailable",
                }
            },
        )
    explicit: set[str] = set()
    auto: list[dict] = []
    for t in specs:
        if t.get("type") == "code_interpreter":
            c = t.get("container")
            if isinstance(c, str) and c:
                explicit.add(c)
            elif isinstance(c, dict) and c.get("type") == "auto":
                auto.append(c)
            else:
                return _err(
                    400,
                    "code_interpreter: 'container' is required (a container id or {type: 'auto'}).",
                    "missing_required_parameter",
                    "tools",
                )
        else:
            env = t.get("environment") or {}
            if env.get("type") == "container_reference":
                if not env.get("container_id"):
                    return _err(
                        400,
                        "shell: container_reference needs a container_id.",
                        "missing_required_parameter",
                        "tools",
                    )
                explicit.add(env["container_id"])
            else:
                auto.append(env)
    parsed = [parse_options(a) for a in auto]
    for o in parsed:
        if isinstance(o, tuple):
            return _err(o[0], o[1], o[2], "tools")
    if len(explicit) > 1 or (explicit and auto) or any(o != parsed[0] for o in parsed):
        return _err(
            400,
            "All code tools in one request must use the same container.",
            "invalid_value",
            "tools",
        )
    actor = _resolve_owner(request) if request is not None else ""
    admin = _is_admin(request) if request is not None else False
    mgr = get_manager()
    if explicit:
        cid = next(iter(explicit))
        try:
            c = mgr.get(cid)
        except ContainerError as e:
            return _err(400, e.message, "container_not_found", "tools")
        if not may_access(c.owner, actor, admin):
            return _err(
                400, f"Container '{cid}' was not found.", "container_not_found", "tools"
            )
        rt.container = c
        return None
    opts = dict(parsed[0])  # type: ignore[arg-type]
    rt.uploads = list(opts.pop("file_ids"))
    # a conversation keeps its container: reuse the one the previous response used
    for p in _stored_chain(req, request) if request is not None else []:
        for it in p.get("output") or []:
            prior = it.get("container_id") or (it.get("environment") or {}).get(
                "container_id"
            )
            if prior and str(prior).startswith(PREFIX + "_"):
                try:
                    old = mgr.get(prior)
                except ContainerError:
                    continue
                if may_access(old.owner, actor, admin):
                    rt.container = old
                    return None

    def make():
        return mgr.create(prefix=PREFIX, name="auto", owner=actor, **opts)

    rt.container_factory = make
    return None


def all_annotations(
    text: str, sources: list[SearchResult], created: dict[str, dict]
) -> list[dict]:
    anns = annotations_for(text, sources) + container_file_annotations(text, created)
    return sorted(anns, key=lambda a: (a["start_index"], a["end_index"]))


def annotations_for(text: str, sources: list[SearchResult]) -> list[dict]:
    """``url_citation`` annotations for each ``[n]`` marker that names a known source."""
    out = []
    for m in _MARK.finditer(text or ""):
        for n in re.split(r"\s*,\s*", m.group(1)):
            i = int(n)
            if 1 <= i <= len(sources):
                r = sources[i - 1]
                if r.url.startswith("file:"):
                    out.append(
                        {
                            "type": "file_citation",
                            "file_id": r.url[5:],
                            "filename": r.title,
                            "index": i - 1,
                            "start_index": m.start(),
                            "end_index": m.end(),
                        }
                    )
                    continue
                out.append(
                    {
                        "type": "url_citation",
                        "start_index": m.start(),
                        "end_index": m.end(),
                        "url": r.url,
                        "title": r.title,
                    }
                )
    if not out and sources and (text or "").strip():
        return _unmarked_citations(text, sources)
    return out


# The sources a reply is shown with when the model wrote no [n] marker: the first few distinct
# results, each anchored at the end of the text (start_index == end_index == len(text)).


def unmarked_sources(
    sources: list[SearchResult], limit: int = 5
) -> list[tuple[int, SearchResult]]:
    seen: set[str] = set()
    out = []
    for i, r in enumerate(sources):
        if r.url in seen:
            continue
        seen.add(r.url)
        out.append((i, r))
        if len(out) >= limit:
            break
    return out


def _unmarked_citations(text: str, sources: list[SearchResult]) -> list[dict]:
    end = len(text)
    out = []
    for i, r in unmarked_sources(sources):
        if r.url.startswith("file:"):
            out.append(
                {
                    "type": "file_citation",
                    "file_id": r.url[5:],
                    "filename": r.title,
                    "index": i,
                    "start_index": end,
                    "end_index": end,
                }
            )
        else:
            out.append(
                {
                    "type": "url_citation",
                    "start_index": end,
                    "end_index": end,
                    "url": r.url,
                    "title": r.title,
                }
            )
    return out


# Output items that hand a call to the client (it runs the tool and answers in the next request).
_CLIENT_CALL_ITEMS = (
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "computer_call",
    "tool_search_call",
)


class _Run:
    """Mutable state of one outward response."""

    def __init__(self, req, setup: _Setup, request=None):
        self.req = req
        self.setup = setup
        # A background response allocated its id (and told the client) before this ran.
        forced = getattr(getattr(request, "state", None), "_forced_response_id", None)
        self.id = forced or f"resp-{uuid.uuid4().hex[:24]}"
        self.created_at = int(time.time())
        self.seq = -1
        self.output: list[dict] = []
        self.usage: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        self.sources: list[SearchResult] = []
        self.tool_texts: dict[str, str] = {}
        self.stats: dict = {
            "rounds": 0,
            "tools": [],
            "round_usage": [],
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
        }
        self.final: dict | None = None
        self.error: tuple[int, dict] | None = None
        self.status = "completed"
        self.incomplete_reason: str | None = None
        self.total_calls = 0

    def ev(self, _t: str, **fields) -> bytes:
        self.seq += 1
        name = _t
        data = {"type": name, **fields, "sequence_number": self.seq}
        stamp_event(data)
        return (
            f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        )

    def add_usage(self, u: dict | None):
        u = u or {}
        # per round: a continuation should read the shared prefix from the cache
        self.stats["round_usage"].append(
            {
                "input_tokens": u.get("input_tokens"),
                "cached_tokens": (u.get("input_tokens_details") or {}).get(
                    "cached_tokens"
                ),
                "output_tokens": u.get("output_tokens"),
            }
        )
        # A client reads input + output as the context size it now holds (Codex compacts on it),
        # so the input side is the last round's; output is everything generated. The sums over the
        # rounds are in x_yunshu.server_tools, and the key is charged for every round.
        out, details = self.usage, self.usage["input_tokens_details"]
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens")
        if isinstance(u.get("input_tokens"), int):
            out["input_tokens"] = u["input_tokens"]
            details["cached_tokens"] = cached if isinstance(cached, int) else 0
            self.stats["input_tokens"] += out["input_tokens"]
            self.stats["cached_tokens"] += details["cached_tokens"]
        if isinstance(u.get("output_tokens"), int):
            out["output_tokens"] += u["output_tokens"]
            self.stats["output_tokens"] += u["output_tokens"]
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
        v = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
        if isinstance(v, int):
            out["output_tokens_details"]["reasoning_tokens"] += v

    def echo_tools(self) -> list[dict]:
        out = []
        for t in self.req.tools or []:
            d = (
                t.model_dump(exclude_unset=True)
                if hasattr(t, "model_dump")
                else dict(t)
            )
            out.append({k: v for k, v in d.items() if k not in _SECRET_KEYS})
        return out

    def envelope(self, status: str, output: list, terminal: bool) -> dict:
        req = self.req
        r: dict = {
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": req.model,
            "output": output,
            "instructions": req.instructions,
            "metadata": req.metadata or {},
            "tools": self.echo_tools(),
            "tool_choice": req.tool_choice or "auto",
            "parallel_tool_calls": req.parallel_tool_calls,
            "previous_response_id": req.previous_response_id,
            "store": bool(req.store),
            "error": None,
            "incomplete_details": None,
        }
        if terminal:
            r["usage"] = self.usage
            r["x_yunshu"] = {"server_tools": self.stats}
            if status == "completed":
                r["completed_at"] = int(time.time())
            if status == "incomplete":
                r["incomplete_details"] = {"reason": self.incomplete_reason}
        return r

    def history_pair(
        self, item: dict, call_id: str, name: str, args: str, text: str
    ) -> list[dict]:
        """The call and result the model reads next, kept for the turns that send ``item`` back."""
        mark = replay_texts.item_mark(item)
        entry = replay_texts.Replay(text, call_id, name, args, mark=mark)
        replay_texts.put(replay_texts.actor(), item["id"], entry)
        return _pair(call_id, name, args, text)

    def add_item(self, item: dict) -> int:
        self.output.append(item)
        return len(self.output) - 1


def _args_str(v: Any) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(v or {}, ensure_ascii=False)


def _parse_args(v: Any) -> dict:
    return parse_tool_args(v)


def _approval_items(req, request) -> tuple[list[dict], set[str], list[dict]]:
    """(approval decisions, labels whose tool list is already known, executed approval ids).

    A decision is ``{"request": <mcp_approval_request item>, "approve": bool, "reason": str}``."""
    items = _input_items(req)
    chain = _stored_chain(req, request)
    requests: dict[str, dict] = {}
    known: set[str] = set()
    done: set[str] = set()
    for it in items:
        if it.get("type") == "mcp_approval_request" and it.get("id"):
            requests[it["id"]] = it
        elif it.get("type") == "mcp_list_tools" and it.get("server_label"):
            known.add(it["server_label"])
        elif it.get("type") == "mcp_call" and it.get("approval_request_id"):
            done.add(it["approval_request_id"])
    for p in chain:
        for it in p.get("output") or []:
            if it.get("type") == "mcp_approval_request" and it.get("id"):
                requests.setdefault(it["id"], it)
            elif it.get("type") == "mcp_list_tools" and it.get("server_label"):
                known.add(it["server_label"])
            elif it.get("type") == "mcp_call" and it.get("approval_request_id"):
                done.add(it["approval_request_id"])
    decisions = []
    for it in items:
        if it.get("type") != "mcp_approval_response":
            continue
        rid = it.get("approval_request_id")
        if not rid or rid in done or rid not in requests:
            continue
        done.add(rid)
        decisions.append(
            {
                "request": requests[rid],
                "approve": bool(it.get("approve")),
                "reason": it.get("reason"),
            }
        )
    return decisions, known, []


#: ``tool_choice.type`` values that name a tool the server runs (OpenAI's "hosted tool" and MCP choices).
_SERVER_CHOICES = (
    "web_search",
    "web_search_preview",
    "file_search",
    "image_generation",
    "code_interpreter",
    "shell",
    "mcp",
)


def _chosen_server_tools(tool_choice, defs) -> list[str]:
    """The function names of the server tools a ``tool_choice`` object asks for ([] when it names none)."""
    if not isinstance(tool_choice, dict):
        return []
    kind = str(tool_choice.get("type"))
    if kind not in _SERVER_CHOICES:
        return []
    if kind.startswith("web_search"):
        kind = "web_search"
    if kind != "mcp":
        return [d.fname for d in defs if d.kind == kind]
    name = tool_choice.get("name")
    return [
        d.fname
        for d in defs
        if d.kind == "mcp"
        and d.server_name == tool_choice.get("server_label")
        and (not name or d.tool_name == name)
    ]


def _inner_request(
    req,
    items: list[dict],
    tools: list[dict],
    first: bool,
    used_output: int = 0,
    defs: dict | None = None,
):
    from ..wire.parsers.responses import ResponseInputText, ResponseTool

    base = list(req.input) if isinstance(req.input, list) else None
    if base is None:
        base = [ResponseInputText(type="message", role="user", content=req.input)]
    base = [x for item in base for x in _as_listed(item, defs or {})]
    tc = req.tool_choice
    # SPEC-63 (lead 12-19): no server-invented forcing — the client's tool_choice is the only
    # forcing channel (rsi/STUDY-63.md §7: no reference engine forces a tool call).
    if not first:
        tc = "auto"
    elif chosen := _chosen_server_tools(tc, (defs or {}).values()):
        if len(chosen) == 1:
            tc = {"type": "function", "name": chosen[0]}
        else:  # one MCP server, any of its tools
            tc = "required"
            tools = [t for t in tools if t.get("name") in chosen]
    upd: dict = {}
    if req.max_output_tokens is not None:
        # the caller's cap covers the whole outward response, not each round
        upd["max_output_tokens"] = max(1, req.max_output_tokens - used_output)
    return req.model_copy(
        update={
            **upd,
            "input": base + [ResponseInputText(**i) for i in items],
            "tools": [ResponseTool(**t) for t in tools] or None,
            "tool_choice": tc if tools else None,
            "stream": True,
            "store": False,
            "background": False,
        }
    )


async def run_stream(req, request, setup: _Setup, run: _Run):
    rt = setup.rt
    assert rt is not None
    max_iter = int(settings.get("YUNSHU_SERVER_TOOL_MAX_ITERATIONS"))
    cap = req.max_tool_calls
    include_sources = "web_search_call.action.sources" in (req.include or [])
    hist: list[dict] = []
    rt.note_messages(
        list(req.input)
        if isinstance(req.input, list)
        else [{"role": "user", "content": req.input}]
    )
    fn_tools = [
        {"name": d.fname, "description": d.description, "parameters": d.schema}
        for d in setup.defs
    ]
    try:
        yield run.ev(
            "response.created", response=run.envelope("in_progress", [], False)
        )
        yield run.ev(
            "response.in_progress", response=run.envelope("in_progress", [], False)
        )

        for notice in setup.notices:
            notice_part: dict[str, Any] = {
                "type": "output_text",
                "text": notice,
                "annotations": [],
            }
            notice_item: dict[str, Any] = {
                "id": _new_id("msg_"),
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [notice_part],
            }
            notice_index = run.add_item(notice_item)
            yield run.ev(
                "response.output_item.added",
                output_index=notice_index,
                item={**notice_item, "content": []},
            )
            yield run.ev(
                "response.content_part.added",
                output_index=notice_index,
                content_index=0,
                part={**notice_part, "text": ""},
            )
            yield run.ev(
                "response.output_text.delta",
                output_index=notice_index,
                content_index=0,
                delta=notice,
            )
            yield run.ev(
                "response.output_text.done",
                output_index=notice_index,
                content_index=0,
                text=notice,
            )
            yield run.ev(
                "response.content_part.done",
                output_index=notice_index,
                content_index=0,
                part=notice_part,
            )
            yield run.ev(
                "response.output_item.done", output_index=notice_index, item=notice_item
            )

        # mcp_list_tools for servers whose list the client has not already seen
        decisions, known, _ = _approval_items(req, request)
        for label, listed in setup.mcp_lists.items():
            if label in known:
                continue
            item: dict[str, Any] = {
                "id": _new_id("mcpl_"),
                "type": "mcp_list_tools",
                "server_label": label,
                "tools": [],
            }
            idx = run.add_item(item)
            yield run.ev("response.output_item.added", output_index=idx, item=item)
            yield run.ev(
                "response.mcp_list_tools.in_progress",
                item_id=item["id"],
                output_index=idx,
            )
            item = {**item, "tools": listed}
            run.output[idx] = item
            yield run.ev(
                "response.mcp_list_tools.completed",
                item_id=item["id"],
                output_index=idx,
            )
            yield run.ev("response.output_item.done", output_index=idx, item=item)

        # approvals the client answered: execute (or deny) the calls we paused on
        for dec in decisions:
            r = dec["request"]
            label, tname = r.get("server_label"), r.get("name")
            listed_as = mcp_fname(rt.defs, label, tname)
            fname = listed_as or safe_fname(f"{label}__{tname}")
            call = {
                "id": _new_id("mcp_"),
                "type": "mcp_call",
                "server_label": label,
                "name": tname,
                "arguments": _args_str(r.get("arguments")),
                "output": None,
                "error": None,
                "approval_request_id": r.get("id"),
                "status": "in_progress",
            }
            idx = run.add_item(call)
            yield run.ev("response.output_item.added", output_index=idx, item=call)
            yield run.ev(
                "response.mcp_call.in_progress", item_id=call["id"], output_index=idx
            )
            if dec["approve"] and listed_as:
                async for b in _finish_mcp(run, rt, idx, call, fname, cap):
                    yield b
            else:
                why = (
                    "The tool call was denied."
                    if not dec["approve"]
                    else f"MCP tool '{tname}' is not available."
                )
                if dec["approve"] is False and dec.get("reason"):
                    why = f"{why} Reason: {dec['reason']}"
                async for b in _fail_mcp(run, idx, call, why):
                    yield b
            hist += run.history_pair(
                run.output[idx],
                call["id"],
                fname,
                call["arguments"],
                run.tool_texts[call["id"]],
            )

        for rnd in range(max_iter):
            used = int(run.usage["output_tokens"])
            if req.max_output_tokens is not None and used >= req.max_output_tokens:
                run.status = "incomplete"
                run.incomplete_reason = "max_output_tokens"
                break
            run.stats["rounds"] += 1
            capped = cap is not None and run.total_calls >= cap
            # SPEC-63 (lead 12-19, ruling 3): the round that reaches the tool-iteration cap runs
            # with the server tools removed, so the model answers from what it gathered — the same
            # cap semantics both reference APIs implement: OpenAI ignores tool calls past
            # max_tool_calls ("Any further attempts to call a tool by the model will be ignored")
            # and Anthropic returns a max_uses_exceeded error result the model continues its turn
            # from (rsi/STUDY-63.md §7.4).
            final_round = rnd == max_iter - 1
            if final_round or capped:
                tools = setup.client_tools
            else:
                tools = setup.client_tools + fn_tools
            inner_req = _inner_request(
                req,
                # without it a model in the middle of its calls writes the next one as text
                [*hist, {"type": "message", "role": "user", "content": last_round_note}]
                if (final_round or capped) and rnd and fn_tools
                else hist,
                tools,
                first=(rnd == 0 and not hist),
                used_output=used,
                defs=rt.defs,
            )
            with contextlib.suppress(Exception):
                request.state._forced_response_id = run.id
            offer_own_web_tool(rt.defs, tools)
            src = await engine_round(inner_req, request)
            resp = src.response
            if resp is not None:
                body = resp.body.decode() if hasattr(resp, "body") else "{}"
                try:
                    err = json.loads(body)
                except ValueError:
                    err = {}
                run.error = (getattr(resp, "status_code", 500), err)
                e = (err or {}).get("error") or {}
                run.status = "failed"
                r = run.envelope("failed", run.output, True)
                r["error"] = {
                    "code": e.get("code") or "server_error",
                    "message": e.get("message") or "generation failed",
                }
                run.final = r
                yield run.ev("response.failed", response=r)
                yield b"data: [DONE]\n\n"
                return

            omap: dict[int, int] = {}
            swallowed: dict[int, dict] = {}
            ann_stash: dict[tuple[int, int], list[dict]] = {}
            round_text = ""
            round_reasoning: list[dict] = []
            client_call = False
            # a stream's logprobs ride on the deltas; the finished message item holds none
            logprobs: dict[tuple[int, int], list] = {}
            round_status = "completed"
            failed_ev = None
            try:
                async for name, ev in src:
                    if name == "__comment__":
                        yield (ev + "\n\n").encode()
                        continue
                    t = ev.get("type") or name
                    if t in ("response.created", "response.in_progress"):
                        continue
                    if t in (
                        "response.completed",
                        "response.incomplete",
                        "response.failed",
                    ):
                        r = ev.get("response") or {}
                        run.add_usage(r.get("usage"))
                        if t == "response.incomplete":
                            round_status = "incomplete"
                            run.incomplete_reason = (
                                r.get("incomplete_details") or {}
                            ).get("reason") or "max_output_tokens"
                        elif t == "response.failed":
                            round_status = "failed"
                            failed_ev = r.get("error") or {}
                        continue
                    if t == "error":
                        round_status = "failed"
                        failed_ev = ev.get("error") or {"message": ev.get("message")}
                        continue
                    i = ev.get("output_index")
                    if t == "response.output_item.added":
                        it = ev.get("item") or {}
                        if (
                            it.get("type") == "function_call"
                            and it.get("name") in rt.defs
                        ):
                            swallowed[i] = {
                                "def": rt.defs[it["name"]],
                                "args": it.get("arguments") or "",
                            }
                            continue
                        omap[i] = run.add_item(it)
                        if it.get("type") in _CLIENT_CALL_ITEMS:
                            client_call = True
                    if i is not None and i in swallowed:
                        sw = swallowed[i]
                        if t == "response.function_call_arguments.delta":
                            sw["args"] += ev.get("delta", "")
                        elif t == "response.function_call_arguments.done":
                            sw["args"] = ev.get("arguments", sw["args"])
                        elif t == "response.output_item.done":
                            sw["args"] = (ev.get("item") or {}).get("arguments") or sw[
                                "args"
                            ]
                        continue
                    if i is not None:
                        if i not in omap:
                            omap[i] = len(run.output)
                            run.output.append({})
                        ev = {**ev, "output_index": omap[i]}
                    oi = ev.get("output_index")
                    if t == "response.output_text.delta" and ev.get("logprobs"):
                        key = (oi, ev.get("content_index", 0))
                        logprobs.setdefault(key, []).extend(ev["logprobs"])
                    if t == "response.output_text.done" and (run.sources or rt.created):
                        anns = all_annotations(
                            ev.get("text", ""), run.sources, rt.created
                        )
                        ci = ev.get("content_index", 0)
                        ann_stash[(oi, ci)] = anns
                        for ai, a in enumerate(anns):
                            yield run.ev(
                                "response.output_text.annotation.added",
                                item_id=ev.get("item_id"),
                                output_index=oi,
                                content_index=ci,
                                annotation_index=ai,
                                annotation=a,
                            )
                    elif t == "response.content_part.done" and (
                        run.sources or rt.created
                    ):
                        part = dict(ev.get("part") or {})
                        anns = ann_stash.get(
                            (oi, ev.get("content_index", 0))
                        ) or all_annotations(
                            part.get("text", ""), run.sources, rt.created
                        )
                        part["annotations"] = anns
                        ev = {**ev, "part": part}
                    elif t == "response.output_item.done":
                        it = dict(ev.get("item") or {})
                        if it.get("type") == "reasoning":
                            round_reasoning.append(it)
                        if it.get("type") == "message":
                            parts = []
                            for ci, p in enumerate(it.get("content") or []):
                                if p.get("type") == "output_text":
                                    round_text += p.get("text", "")
                                    if run.sources or rt.created:
                                        p = {
                                            **p,
                                            "annotations": ann_stash.get((oi, ci))
                                            or all_annotations(
                                                p.get("text", ""),
                                                run.sources,
                                                rt.created,
                                            ),
                                        }
                                if (oi, ci) in logprobs:
                                    p = {**p, "logprobs": logprobs[(oi, ci)]}
                                parts.append(p)
                            it["content"] = parts
                        ev = {**ev, "item": it}
                        run.output[oi] = it
                    ev = {k: v for k, v in ev.items() if k != "sequence_number"}
                    ev.pop("type", None)
                    yield run.ev(t, **ev)
            finally:
                with contextlib.suppress(Exception):
                    await src.aclose()

            if round_status == "failed":
                run.status = "failed"
                r = run.envelope("failed", run.output, True)
                r["error"] = {
                    "code": (failed_ev or {}).get("code") or "server_error",
                    "message": (failed_ev or {}).get("message") or "generation failed",
                }
                run.final = r
                yield run.ev("response.failed", response=r)
                yield b"data: [DONE]\n\n"
                return
            if round_status == "incomplete":
                run.status = "incomplete"
                # a call the reply stopped inside is not part of the response
                run.output[:] = [
                    it
                    for it in run.output
                    if not (
                        it.get("type") == "function_call"
                        and it.get("status") != "completed"
                    )
                ]
                break
            calls = [swallowed[k] for k in sorted(swallowed)]
            has_client_call = client_call
            if not calls:
                # SPEC-63 (lead 12-19, ruling 1): no announce-retry guard — a reply that
                # announces a search and stops without calling the tool ends the request; the
                # client's tool_choice is the only forcing (rsi/STUDY-63.md §7.1).
                break

            # ── announce, execute, finish this round's server calls ──────────────────────
            hist.extend(round_reasoning)
            if round_text.strip():
                hist.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": round_text}],
                    }
                )
            paused = False
            running: list[dict] = []
            for c in calls:
                d: ServerToolDef = c["def"]
                args = (
                    mcp_args(c["args"]) if d.kind == "mcp" else _parse_args(c["args"])
                )
                c["args_obj"] = args
                if d.kind in ("code_interpreter", "shell"):
                    try:
                        box = await asyncio.to_thread(rt.ensure_box)
                    except Exception as e:  # noqa: BLE001 - reported to the model, not raised
                        box = None
                        c["box_error"] = str(e)
                    c["box"] = box
                    cid = box.id if box is not None else ""
                    if d.kind == "code_interpreter":
                        code: str = (
                            args["code"] if isinstance(args.get("code"), str) else ""
                        )
                        item = {
                            "id": _new_id("ci_"),
                            "type": "code_interpreter_call",
                            "status": "in_progress",
                            "container_id": cid,
                            "code": None,
                            "outputs": None,
                        }
                        idx = run.add_item(item)
                        c.update(item=item, idx=idx)
                        yield run.ev(
                            "response.output_item.added", output_index=idx, item=item
                        )
                        yield run.ev(
                            "response.code_interpreter_call.in_progress",
                            item_id=item["id"],
                            output_index=idx,
                        )
                        for k in range(0, len(code), 256):
                            yield run.ev(
                                "response.code_interpreter_call_code.delta",
                                item_id=item["id"],
                                output_index=idx,
                                delta=code[k : k + 256],
                            )
                        yield run.ev(
                            "response.code_interpreter_call_code.done",
                            item_id=item["id"],
                            output_index=idx,
                            code=code,
                        )
                        yield run.ev(
                            "response.code_interpreter_call.interpreting",
                            item_id=item["id"],
                            output_index=idx,
                        )
                        item = {**item, "code": code}
                        run.output[idx] = item
                        c["item"] = item
                    else:
                        cmds = args.get("commands")
                        cmds = [cmds] if isinstance(cmds, str) else cmds
                        cmds = (
                            [x for x in cmds if isinstance(x, str)]
                            if isinstance(cmds, list)
                            else []
                        )
                        action: dict[str, Any] = {"commands": cmds}
                        for opt in ("timeout_ms", "max_output_length"):
                            if isinstance(args.get(opt), int):
                                action[opt] = args[opt]
                        item = {
                            "id": _new_id("sh_"),
                            "type": "shell_call",
                            "call_id": _new_id("call_"),
                            "status": "in_progress",
                            "action": action,
                            "environment": {
                                "type": "container_reference",
                                "container_id": cid,
                            },
                        }
                        idx = run.add_item(item)
                        c.update(item=item, idx=idx)
                        yield run.ev(
                            "response.output_item.added", output_index=idx, item=item
                        )
                        for k, cmd in enumerate(cmds):
                            yield run.ev(
                                "response.shell_call_command.added",
                                output_index=idx,
                                command_index=k,
                                command=cmd,
                            )
                            yield run.ev(
                                "response.shell_call_command.delta",
                                output_index=idx,
                                command_index=k,
                                delta=cmd,
                            )
                            yield run.ev(
                                "response.shell_call_command.done",
                                output_index=idx,
                                command_index=k,
                                command=cmd,
                            )
                        item = {**item, "status": "completed"}
                        run.output[idx] = item
                        c["item"] = item
                        yield run.ev(
                            "response.output_item.done", output_index=idx, item=item
                        )
                    running.append(c)
                elif d.kind == "file_search":
                    item = {
                        "id": _new_id("fs_"),
                        "type": "file_search_call",
                        "status": "in_progress",
                        "queries": [str(args.get("query", ""))],
                        "results": None,
                    }
                    idx = run.add_item(item)
                    c.update(item=item, idx=idx)
                    yield run.ev(
                        "response.output_item.added", output_index=idx, item=item
                    )
                    for ev_name in ("in_progress", "searching"):
                        yield run.ev(
                            f"response.file_search_call.{ev_name}",
                            item_id=item["id"],
                            output_index=idx,
                        )
                    running.append(c)
                elif d.kind == "image_generation":
                    item = {
                        "id": _new_id("ig_"),
                        "type": "image_generation_call",
                        "status": "in_progress",
                        "result": None,
                    }
                    idx = run.add_item(item)
                    c.update(item=item, idx=idx)
                    yield run.ev(
                        "response.output_item.added", output_index=idx, item=item
                    )
                    for ev_name in ("in_progress", "generating"):
                        yield run.ev(
                            f"response.image_generation_call.{ev_name}",
                            item_id=item["id"],
                            output_index=idx,
                        )
                    running.append(c)
                elif d.kind == "web_search":
                    item = {
                        "id": _new_id("ws_"),
                        "type": "web_search_call",
                        "status": "in_progress",
                        "action": web_action(args),
                    }
                    idx = run.add_item(item)
                    c.update(item=item, idx=idx)
                    yield run.ev(
                        "response.output_item.added", output_index=idx, item=item
                    )
                    yield run.ev(
                        "response.web_search_call.in_progress",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    yield run.ev(
                        "response.web_search_call.searching",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    running.append(c)
                elif needs_approval(d.spec, d.tool_name or ""):
                    item = {
                        "id": _new_id("mcpr_"),
                        "type": "mcp_approval_request",
                        "server_label": d.server_name,
                        "name": d.tool_name,
                        "arguments": _args_str(args),
                    }
                    idx = run.add_item(item)
                    yield run.ev(
                        "response.output_item.added", output_index=idx, item=item
                    )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                    paused = True
                else:
                    item = {
                        "id": _new_id("mcp_"),
                        "type": "mcp_call",
                        "server_label": d.server_name,
                        "name": d.tool_name,
                        "arguments": _args_str(args),
                        "output": None,
                        "error": None,
                        "approval_request_id": None,
                        "status": "in_progress",
                    }
                    idx = run.add_item(item)
                    c.update(item=item, idx=idx)
                    yield run.ev(
                        "response.output_item.added", output_index=idx, item=item
                    )
                    yield run.ev(
                        "response.mcp_call.in_progress",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    yield run.ev(
                        "response.mcp_call_arguments.delta",
                        item_id=item["id"],
                        output_index=idx,
                        delta=item["arguments"],
                    )
                    yield run.ev(
                        "response.mcp_call_arguments.done",
                        item_id=item["id"],
                        output_index=idx,
                        arguments=item["arguments"],
                    )
                    running.append(c)
            # calls past the per-request cap are answered without running
            room = max(cap - run.total_calls, 0) if cap is not None else len(running)
            to_run = running[:room]
            skipped = running[room:]
            outcomes = await run_all(
                rt, [(c["def"].fname, c["args_obj"]) for c in to_run]
            )
            run.total_calls += len(to_run)
            for c, oc in zip(to_run, outcomes, strict=True):
                d = c["def"]
                item, idx = c["item"], c["idx"]
                if d.kind == "code_interpreter":
                    if c.get("box_error"):
                        oc.is_error, oc.text = True, f"Error: {c['box_error']}"
                    outputs = None
                    if "code_interpreter_call.outputs" in (req.include or []):
                        outputs = []
                        res = oc.code
                        logs = ""
                        if res is not None:
                            logs = res.stdout + (
                                ("\n" if res.stdout and res.stderr else "") + res.stderr
                            )
                        elif oc.is_error:
                            logs = oc.text
                        if logs:
                            outputs.append({"type": "logs", "logs": logs})
                        base = str(request.base_url).rstrip("/")
                        for f in oc.files:
                            if (
                                f["path"]
                                .lower()
                                .endswith((".png", ".jpg", ".jpeg", ".gif", ".webp"))
                            ):
                                outputs.append(
                                    {
                                        "type": "image",
                                        "url": f"{base}/v1/containers/{f['container_id']}"
                                        f"/files/{f['id']}/content",
                                    }
                                )
                    item = {
                        **item,
                        "status": "failed" if oc.is_error else "completed",
                        "outputs": outputs,
                    }
                    run.output[idx] = item
                    run.tool_texts[item["id"]] = oc.text
                    yield run.ev(
                        "response.code_interpreter_call.completed",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                elif d.kind == "shell":
                    rows = oc.shell
                    if not rows:  # refused before running (bad arguments, no sandbox)
                        rows = [
                            {
                                "stdout": "",
                                "stderr": oc.error_message or oc.text,
                                "timeout": False,
                                "exit_code": 1,
                            }
                        ]
                    outs = [
                        {
                            "stdout": r["stdout"],
                            "stderr": r["stderr"],
                            "outcome": {"type": "timeout"}
                            if r["timeout"]
                            else {"type": "exit", "exit_code": r["exit_code"]},
                        }
                        for r in rows
                    ]
                    out_item = {
                        "id": _new_id("sho_"),
                        "type": "shell_call_output",
                        "call_id": item["call_id"],
                        "status": "in_progress",
                        "max_output_length": item["action"].get("max_output_length"),
                        "output": [],
                    }
                    oidx = run.add_item(out_item)
                    yield run.ev(
                        "response.output_item.added", output_index=oidx, item=out_item
                    )
                    for k, o in enumerate(outs):
                        yield run.ev(
                            "response.shell_call_output_content.delta",
                            item_id=out_item["id"],
                            output_index=oidx,
                            command_index=k,
                            delta={"stdout": o["stdout"], "stderr": o["stderr"]},
                        )
                        yield run.ev(
                            "response.shell_call_output_content.done",
                            item_id=out_item["id"],
                            output_index=oidx,
                            command_index=k,
                            output=[o],
                        )
                    out_item = {**out_item, "status": "completed", "output": outs}
                    run.output[oidx] = out_item
                    run.tool_texts[item["id"]] = oc.text
                    yield run.ev(
                        "response.output_item.done", output_index=oidx, item=out_item
                    )
                elif d.kind == "file_search":
                    if not oc.is_error and oc.results:
                        off = len(run.sources)
                        run.sources.extend(oc.results)
                        oc.text = format_search_text(
                            oc.query or "", oc.results, start=off + 1
                        ).replace("Web search", "File search")
                    item = {**item, "status": "failed" if oc.is_error else "completed"}
                    if (
                        "file_search_call.results" in (req.include or [])
                        and not oc.is_error
                    ):
                        item["results"] = [
                            {
                                "file_id": r.url[5:],
                                "filename": r.title,
                                "score": None,
                                "text": r.snippet,
                                "attributes": {},
                            }
                            for r in oc.results
                        ]
                    run.output[idx] = item
                    run.tool_texts[item["id"]] = oc.text
                    if not oc.is_error:
                        yield run.ev(
                            "response.file_search_call.completed",
                            item_id=item["id"],
                            output_index=idx,
                        )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                elif d.kind == "image_generation":
                    item = {**item, "status": "failed" if oc.is_error else "completed"}
                    if not oc.is_error:
                        item.update(
                            result=oc.image,
                            revised_prompt=oc.revised_prompt,
                            size=oc.size,
                            output_format="png",
                            action="edit" if oc.edited else "generate",
                        )
                    else:
                        item["x_yunshu"] = {
                            "error": {
                                "code": oc.error_code,
                                "message": oc.error_message,
                            }
                        }
                    run.output[idx] = item
                    run.tool_texts[item["id"]] = oc.text
                    yield run.ev(
                        "response.image_generation_call.completed",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                elif d.kind == "web_search":
                    if not oc.is_error:
                        off = len(run.sources)
                        run.sources.extend(oc.results)
                        oc.text = format_search_text(
                            oc.query or "", oc.results, start=off + 1
                        )
                    item = {**item, "status": "failed" if oc.is_error else "completed"}
                    if (
                        include_sources
                        and not oc.is_error
                        and item["action"]["type"] == "search"
                    ):
                        item["action"] = {
                            **item["action"],
                            "sources": [
                                {"type": "url", "url": r.url} for r in oc.results
                            ],
                        }
                    run.output[idx] = item
                    run.tool_texts[item["id"]] = oc.text
                    if not oc.is_error:
                        yield run.ev(
                            "response.web_search_call.completed",
                            item_id=item["id"],
                            output_index=idx,
                        )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                else:
                    item = {
                        **item,
                        "status": "failed" if oc.is_error else "completed",
                        "output": None
                        if oc.is_error
                        else (oc.mcp_output if oc.mcp_output is not None else oc.text),
                        "content": oc.mcp_content,
                        "result": oc.mcp_result,
                        "error": (oc.error_message or oc.text) if oc.is_error else None,
                    }
                    run.output[idx] = item
                    run.tool_texts[item["id"]] = oc.text
                    yield run.ev(
                        "response.mcp_call.failed"
                        if oc.is_error
                        else "response.mcp_call.completed",
                        item_id=item["id"],
                        output_index=idx,
                    )
                    yield run.ev(
                        "response.output_item.done", output_index=idx, item=item
                    )
                run.stats["tools"].append(
                    {
                        "tool": d.fname,
                        "kind": d.kind,
                        "ok": not oc.is_error,
                        "error_code": oc.error_code,
                        "ms": round(oc.elapsed * 1000, 1),
                        "query": oc.query,
                        "provider": oc.provider,
                        **({"hint": oc.hint} if oc.hint else {}),
                    }
                )
                hist += run.history_pair(
                    run.output[c["idx"]],
                    item.get("call_id") or item["id"],
                    d.fname,
                    _args_str(c["args_obj"]),
                    oc.text,
                )
            for c in skipped:
                item, idx = c["item"], c["idx"]
                msg = "Error: the request's max_tool_calls was reached."
                run.tool_texts[item["id"]] = msg
                if c["def"].kind in (
                    "web_search",
                    "code_interpreter",
                    "file_search",
                    "image_generation",
                ):
                    item = {**item, "status": "failed"}
                elif c["def"].kind == "shell":
                    item = {**item, "status": "incomplete"}
                else:
                    item = {**item, "status": "failed", "error": msg}
                run.output[idx] = item
                yield run.ev("response.output_item.done", output_index=idx, item=item)
                hist += run.history_pair(item, item["id"], c["def"].fname, "{}", msg)

            if paused or has_client_call:
                break
            if rnd == max_iter - 1:
                run.status = "incomplete"
                run.incomplete_reason = "max_tool_calls"

        terminal = (
            "response.completed" if run.status == "completed" else "response.incomplete"
        )
        run.final = run.envelope(run.status, run.output, True)
        _persist(req, request, run)
        yield run.ev(terminal, response=run.final)
        yield b"data: [DONE]\n\n"
    finally:
        with contextlib.suppress(Exception):
            request.state._forced_response_id = None
        with contextlib.suppress(Exception):
            await rt.aclose()


def _pair(call_id: str, fname: str, args: str, result: str) -> list[dict]:
    return [
        {"type": "function_call", "call_id": call_id, "name": fname, "arguments": args},
        {"type": "function_call_output", "call_id": call_id, "output": result},
    ]


async def _finish_mcp(run: _Run, rt, idx: int, call: dict, fname: str, cap):
    if cap is not None and run.total_calls >= cap:
        # approved calls replayed by the client count against max_tool_calls like any other
        async for b in _fail_mcp(run, idx, call, "max_tool_calls was reached"):
            yield b
        return
    [oc] = await run_all(rt, [(fname, mcp_args(call["arguments"]))])
    run.total_calls += 1
    call = {
        **call,
        "status": "failed" if oc.is_error else "completed",
        "output": None
        if oc.is_error
        else (oc.mcp_output if oc.mcp_output is not None else oc.text),
        "content": oc.mcp_content,
        "result": oc.mcp_result,
        "error": (oc.error_message or oc.text) if oc.is_error else None,
    }
    run.output[idx] = call
    run.tool_texts[call["id"]] = oc.text
    yield run.ev(
        "response.mcp_call.failed" if oc.is_error else "response.mcp_call.completed",
        item_id=call["id"],
        output_index=idx,
    )
    yield run.ev("response.output_item.done", output_index=idx, item=call)


async def _fail_mcp(run: _Run, idx: int, call: dict, why: str):
    call = {**call, "status": "failed", "error": why}
    run.output[idx] = call
    run.tool_texts[call["id"]] = f"Error: {why}"
    yield run.ev("response.mcp_call.failed", item_id=call["id"], output_index=idx)
    yield run.ev("response.output_item.done", output_index=idx, item=call)


def _persist(req, request, run: _Run):
    if not req.store or run.final is None:
        return
    from .. import stored_responses
    from ..auth_guard import resolve_owner as _resolve_owner
    from ..wire.parsers.responses_messages import convert_to_messages

    payload = dict(run.final)
    payload["_input_messages"] = convert_to_messages(
        req.model_copy(update={"instructions": None})
    )
    payload["_owner"] = _resolve_owner(request)
    payload["_server_tool_texts"] = dict(run.tool_texts)
    stored_responses.store_response(run.id, payload)


# A client's idle timer counts parsed events, not SSE comments (Codex gives up after 300 s),
# and a round can queue, prefill or run a tool for longer than that.
KEEPALIVE_SECONDS = 10.0


async def _with_live_events(gen, request, run: _Run):
    """``gen`` with a real ``response.in_progress`` whenever it has sent no event for a while
    (engine queue and prefill, running tools, rounds whose own status events are folded away)."""
    from ..streaming import with_sse_keepalive

    async def events_only():
        try:
            async for frame in gen:
                if not frame.startswith(b":"):
                    yield frame
        finally:
            await gen.aclose()

    def alive():
        if run.seq < 0:  # response.created is not out yet
            return b": keep-alive\n\n"
        return run.ev(
            "response.in_progress",
            response=run.envelope("in_progress", [], False),
        )

    async for chunk in with_sse_keepalive(
        events_only(),
        http_request=request,
        interval=KEEPALIVE_SECONDS,
        keepalive=alive,
    ):
        yield chunk.encode() if isinstance(chunk, str) else chunk


async def create_with_server_tools_responses(
    req, request, *, allow_approval: bool = True
):
    """Entry point from the Responses handler; returns a Response."""
    setup = await _setup(req, request, allow_approval=allow_approval)
    if isinstance(setup, JSONResponse):
        return setup
    run = _Run(req, setup, request)
    gen = run_stream(req, request, setup, run)
    if req.stream:
        return StreamingResponse(
            _with_live_events(gen, request, run),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    async for _ in gen:
        pass
    if run.error is not None:
        return JSONResponse(status_code=run.error[0], content=run.error[1])
    return JSONResponse(content=run.final or {})


__all__ = [
    "create_with_server_tools_responses",
    "has_server_tools_responses",
    "function_tools",
    "input_item_to_messages",
    "annotations_for",
]
