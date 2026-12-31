"""``/v1/yunshu/agent/*``: the embedded coding agent's HTTP surface (console process).

Access (user 12-18): any authenticated console user with the admin scope (the engine token, or an API key with the admin
scope), from loopback, the LAN or through a key; the person at this Mac (``local_operator``) as everywhere in the console.
Anyone else, and a key without the admin scope, gets 403. Saying yes takes more: an agent's own commands run on this
Mac and pass that rule, so an approval, "always allow" and leaving plan mode need the secret that the answer to
``POST /sessions`` carried (header ``X-Yunshu-Approval-Secret``), or a credential presented from another machine.
Watching and stopping need neither. The agent works only inside the configured workspace roots and
every write and shell command goes through the harness's approval, surfaced here as ``approval`` events. A session or a
message may ask for ``plan`` mode, which only an adapter whose harness enforces it offers (``modes`` in ``/harnesses``):
nothing is written or changed, and nothing is asked.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from yunshu_engine import settings

from . import lease, workspace
from .adapters import registry
from .harness import HarnessError
from .manager import AgentManager

PREFIX = "/v1/yunshu/agent"
_SECRET_HEADER = "x-yunshu-approval-secret"


def _presented(headers: Any) -> str | None:
    auth = str(headers.get("authorization", ""))
    if auth.startswith("Bearer "):
        return auth[7:]
    key = headers.get("x-api-key")
    return str(key) if key else None


def check_agent_access(request: Request) -> None:
    from yunshu_common.keys import KeyFileReader
    from yunshu_common.token_compare import tokens_equal
    from yunshu_gateway.local_operator import local_operator

    if not local_operator(request) and not settings.get("YUNSHU_AGENT_FROM_LAN"):
        # whatever the credential: it edits files and runs commands on this Mac
        raise HTTPException(
            403,
            "The coding agent is only available on the Mac that runs Yunshu. "
            "Set YUNSHU_AGENT_FROM_LAN=1 there to allow other machines.",
        )
    token = settings.get("YUNSHU_AUTH_TOKEN")
    presented = _presented(request.headers)
    if presented and not settings.get("YUNSHU_AUTH_DISABLED"):
        if token and tokens_equal(presented, str(token)):
            return
        keys = KeyFileReader()
        if keys.has_scope(presented, "admin"):
            return
        if keys.is_valid(presented):
            raise HTTPException(
                403, "This key cannot use the agent: it needs the admin scope."
            )
    if local_operator(request):
        return
    raise HTTPException(
        403, "The agent needs the admin token or an API key with the admin scope."
    )


def needs_secret(request: Request) -> bool:
    """Whether this caller approves only with the session's secret: any caller on this Mac, whatever key it presents,
    for the agent's commands run here too and may hold one. The socket's peer decides, never a forwarding header."""
    from yunshu_gateway.net.loopback import is_this_machine_peer

    client = request.client
    return client is None or is_this_machine_peer(client.host)


def check_may_approve(request: Request, secret: str) -> None:
    """After ``check_agent_access``, which has judged the key of a caller from elsewhere."""
    from yunshu_common.token_compare import tokens_equal

    if tokens_equal(request.headers.get(_SECRET_HEADER), secret):
        return
    if not needs_secret(request) and _presented(request.headers):
        return
    raise HTTPException(
        403,
        "Only the page that started this session can approve here. You can watch it or stop it; "
        "to approve, start a new session.",
    )


class CreateProject(BaseModel):
    name: str


class CreateSession(BaseModel):
    harness: str
    project: str
    model: str | None = None
    auto_approve_edits: bool = False
    mode: Literal["build", "plan"] = "build"
    # the settings page; an agent acts on those its ``honours`` lists and ignores the rest
    max_steps: int | None = Field(default=None, ge=1, le=500)
    subagents: bool = True
    sandbox: bool = False
    project_map: bool = True
    engine_tools: bool = False  # offer the engine's MCP tools to this session


class Attachment(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    mime: str = Field(default="", max_length=100)
    data: str = Field(max_length=12_000_000)  # base64


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    attachments: list[Attachment] = Field(default_factory=list, max_length=4)
    mode: Literal["build", "plan"] | None = None


class Answer(BaseModel):
    decision: str


def build_router(
    engine_url: str | Any, engine_token: Any, manager: AgentManager | None = None
) -> APIRouter:
    """``engine_url`` may be a callable returning the current origin (discovery can retarget the console)."""
    router = APIRouter(prefix=PREFIX)
    mgr = manager or AgentManager(registry())
    router.state = mgr  # type: ignore[attr-defined]

    def origin() -> str:
        return str(engine_url() if callable(engine_url) else engine_url).rstrip("/")

    def credential(request: Request) -> str:
        # build_from_settings chose it: the admin token only for an engine on this Mac
        return (engine_token() if callable(engine_token) else engine_token) or ""

    async def model_info(
        request: Request, model: str | None
    ) -> tuple[str, dict[str, Any]]:
        headers = (
            {"authorization": f"Bearer {credential(request)}"}
            if credential(request)
            else {}
        )
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.get(f"{origin()}/v1/models", headers=headers)
                r.raise_for_status()
                items = r.json().get("data", [])
        except httpx.HTTPError as e:
            raise HTTPException(
                502, f"The engine at {origin()} did not list its models: {e}"
            ) from e
        chat = [m for m in items if isinstance(m, dict) and m.get("id")]
        if model:
            hit = next((m for m in chat if m["id"] == model), None)
            if hit is None:
                raise HTTPException(
                    404, f"The engine does not serve a model named {model!r}."
                )
        else:
            hit = chat[0] if chat else None
            if hit is None:
                raise HTTPException(409, "The engine lists no models.")
        return str(hit["id"]), hit

    @router.get("/harnesses")
    async def harnesses(request: Request) -> dict[str, Any]:
        check_agent_access(request)
        found = await asyncio.to_thread(mgr.detect)
        return {"object": "list", "data": [d.as_dict() for d in found]}

    @router.get("/projects")
    async def projects(request: Request) -> dict[str, Any]:
        check_agent_access(request)
        workspace.ensure_default()
        return {
            "roots": [str(r) for r in workspace.roots()],
            "configured": [str(r) for r in settings.get("YUNSHU_AGENT_ROOTS")],
            "projects": workspace.projects(),
        }

    @router.post("/projects")
    async def create_project(request: Request, body: CreateProject) -> dict[str, str]:
        check_agent_access(request)
        try:
            path = workspace.create_project(body.name)
        except workspace.WorkspaceError as e:
            raise HTTPException(400, str(e)) from e
        return {"path": str(path), "name": path.name, "root": str(path.parent)}

    @router.get("/sessions")
    async def list_sessions(request: Request) -> dict[str, Any]:
        check_agent_access(request)
        ask = needs_secret(request)
        return {
            "object": "list",
            "data": [
                {**s.summary(), "approval_needs_secret": ask}
                for s in mgr.sessions.values()
            ],
        }

    @router.post("/sessions")
    async def create(request: Request, body: CreateSession) -> dict[str, Any]:
        check_agent_access(request)
        model_id, item = await model_info(request, body.model)
        from yunshu_cli.integrations.agent_config import ModelInfo

        info = ModelInfo.from_models_item(item)
        try:
            session = await mgr.create(
                {
                    "harness": body.harness,
                    "project": body.project,
                    "model": model_id,
                    "engine_url": origin(),
                    "auto_approve_edits": body.auto_approve_edits,
                    "mode": body.mode,
                    "max_steps": body.max_steps,
                    "subagents": body.subagents,
                    "sandbox": body.sandbox,
                    "project_map": body.project_map,
                    "engine_tools": body.engine_tools,
                    "context": info.context,
                    "max_output": info.max_output,
                    "reasoning": info.reasoning,
                    "tools": info.tools,
                    "vision": info.vision,
                },
                lend=partial(lease.inference_credential, origin(), credential(request)),
            )
        except workspace.WorkspaceError as e:
            raise HTTPException(403, str(e)) from e
        except HarnessError as e:
            raise HTTPException(400, str(e)) from e
        # the one time the secret leaves this process
        return {
            **session.summary(),
            "approval_needs_secret": needs_secret(request),
            "approval_secret": session.secret,
        }

    def find(sid: str):
        s = mgr.get(sid)
        if s is None:
            raise HTTPException(404, "No such agent session.")
        return s

    @router.get("/sessions/{sid}")
    async def get_session(request: Request, sid: str) -> dict[str, Any]:
        check_agent_access(request)
        return {**find(sid).summary(), "approval_needs_secret": needs_secret(request)}

    @router.get("/sessions/{sid}/events")
    async def stream(request: Request, sid: str, after: int = 0) -> StreamingResponse:
        check_agent_access(request)
        s = find(sid)
        last = request.headers.get("last-event-id")
        if last and last.isdigit():
            after = max(after, int(last))

        async def gen() -> AsyncIterator[str]:
            backlog, q = s.subscribe(after)
            try:
                for ev in backlog:
                    yield f"id: {ev['seq']}\ndata: {json.dumps(ev)}\n\n"
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if ev is None:
                        return
                    yield f"id: {ev['seq']}\ndata: {json.dumps(ev)}\n\n"
            finally:
                s.unsubscribe(q)

        return StreamingResponse(
            gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @router.post("/sessions/{sid}/messages", status_code=202)
    async def message(request: Request, sid: str, body: Message) -> dict[str, Any]:
        check_agent_access(request)
        session = find(sid)
        if body.mode == "build" and session.spec.mode == "plan":  # asks less
            check_may_approve(request, session.secret)
        try:
            await mgr.send(
                session,
                body.text,
                body.mode,
                [a.model_dump() for a in body.attachments],
            )
        except HarnessError as e:
            raise HTTPException(409, str(e)) from e
        return {"accepted": True}

    @router.post("/sessions/{sid}/approvals/{approval_id}")
    async def approve(
        request: Request, sid: str, approval_id: str, body: Answer
    ) -> dict[str, Any]:
        check_agent_access(request)
        session = find(sid)
        check_may_approve(request, session.secret)
        try:
            await mgr.answer(session, approval_id, body.decision)
        except HarnessError as e:
            raise HTTPException(409, str(e)) from e
        return {"answered": True}

    @router.post("/sessions/{sid}/cancel")
    async def cancel(request: Request, sid: str) -> dict[str, Any]:
        check_agent_access(request)
        await mgr.cancel(find(sid))
        return {"cancelled": True}

    @router.delete("/sessions/{sid}")
    async def close(request: Request, sid: str) -> dict[str, Any]:
        check_agent_access(request)
        await mgr.close(find(sid))
        return {"closed": True}

    return router
