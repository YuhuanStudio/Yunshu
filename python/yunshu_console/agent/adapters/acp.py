"""A client for the Agent Client Protocol (https://agentclientprotocol.com): JSON-RPC 2.0 over a harness's stdio.

Harnesses that speak ACP (DeepSeek Harness' ``acp`` profile; opencode's ``acp`` command) need no per-harness event mapping:
``session/update`` notifications carry message and thought chunks and tool calls, and ``session/request_permission`` is the
approval. ``AcpProcess`` is the shared client; a subclass says how to launch the harness and what config to write.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from typing import Any

from .. import events
from ..harness import (
    Emit,
    HarnessError,
    HarnessProcess,
    SessionSpec,
    read_lines,
    stop_tree,
)
from .opencode import unified_new_file, unified_replace

PROTOCOL = 1
KINDS = {"execute": "shell", "edit": "edit", "delete": "edit", "move": "edit"}
VERBS = {
    "read": "read",
    "edit": "edit",
    "execute": "bash",
    "search": "grep",
    "fetch": "webfetch",
    "delete": "edit",
    "move": "edit",
}
STATUS = {
    "pending": "running",
    "in_progress": "running",
    "completed": "done",
    "failed": "error",
}


_KNOWN = {"read", "write", "edit", "bash", "grep", "glob", "find", "ls", "webfetch"}


def _name(call: dict[str, Any]) -> str:
    """The tool's name in the console's vocabulary: ACP's ``kind`` when it has one, else the title when that is a tool name."""
    kind = str(call.get("kind") or "")
    if kind in VERBS:
        return VERBS[kind]
    title = str(call.get("title") or "").split(" ")[0].lower()
    return title if title in _KNOWN else (kind or "tool")


def diff_of(content: Any) -> tuple[str | None, str | None]:
    """The unified diff and the file path of an ACP tool call's ``diff`` content item, if it has one."""
    for item in content or []:
        if isinstance(item, dict) and item.get("type") == "diff":
            path = str(item.get("path", ""))
            old, new = item.get("oldText"), str(item.get("newText", ""))
            return (
                unified_replace(path, str(old), new)
                if old
                else unified_new_file(path, new)
            ), path
    return None, None


def text_of(content: Any) -> str:
    parts: list[str] = []
    for item in content or []:
        if isinstance(item, dict) and item.get("type") == "content":
            block = item.get("content") or {}
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
    return "".join(parts)


class AcpProcess(HarnessProcess):
    """Subclasses implement ``launch`` (argv, env, cwd) and may override ``prepare`` to write the harness's config."""

    def __init__(self, spec: SessionSpec, emit: Emit, argv: list[str]) -> None:
        super().__init__(spec, emit)
        self.argv = argv
        self.proc: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._permissions: dict[
            str, tuple[Any, list[dict[str, Any]]]
        ] = {}  # approval id -> (rpc id, options)
        self._tools: dict[str, dict[str, Any]] = {}
        self._closed = False
        self._stderr = ""
        self.session_id = ""
        self._msg = 0
        self._last_kind = ""

    # ── subclass hooks ──────────────────────────────────────────────────────
    def prepare(self) -> dict[str, str]:  # pragma: no cover - overridden
        """Write the harness's config and return its extra environment."""
        return {}

    def launch_args(self) -> list[str]:  # pragma: no cover - overridden
        return []

    # ── lifecycle ───────────────────────────────────────────────────────────
    async def start(self) -> None:
        from ..harness import clean_env

        env = clean_env(self.prepare())
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                *self.launch_args(),
                cwd=str(self.spec.project),
                env=env,
                start_new_session=True,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as e:
            raise HarnessError(f"{self.argv[0]} could not start: {e}") from e
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._tasks.append(
            asyncio.create_task(self._read(self.proc.stdout), name="acp-stdout")
        )
        self._tasks.append(
            asyncio.create_task(
                read_lines(self.proc.stderr, self._on_stderr), name="acp-stderr"
            )
        )
        self._tasks.append(asyncio.create_task(self._watch_exit(), name="acp-exit"))
        init = await self._call(
            "initialize",
            {
                "protocolVersion": PROTOCOL,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False}
                },
            },
            timeout=90,
        )
        if "error" in init:
            raise HarnessError(f"initialize failed: {init['error'].get('message')}")
        made = await self._call(
            "session/new", {"cwd": str(self.spec.project), "mcpServers": []}, timeout=60
        )
        if "error" in made:
            raise HarnessError(f"session/new failed: {made['error'].get('message')}")
        self.session_id = made["result"]["sessionId"]
        await self._select_model(made["result"].get("configOptions") or [])

    async def _select_model(self, options: list[dict[str, Any]]) -> None:
        """Pick the session's model when the agent offers a choice (ACP session config option ``model``): the one named like ours."""
        model = next(
            (
                o
                for o in options
                if o.get("id") == "model" or o.get("category") == "model"
            ),
            None,
        )
        if not model:
            return
        flat = [
            c
            for g in model.get("options", [])
            for c in (
                (g.get("options") or [])
                if isinstance(g, dict) and "options" in g
                else [g]
            )
        ]
        mine = next((c for c in flat if c.get("name") == self.spec.model), None)
        if mine is None:
            raise HarnessError(
                f"The agent does not offer the model {self.spec.model!r}."
            )
        if mine.get("value") != model.get("currentValue"):
            res = await self._call(
                "session/set_config_option",
                {
                    "sessionId": self.session_id,
                    "configId": model["id"],
                    "value": mine["value"],
                },
                timeout=30,
            )
            if "error" in res:
                raise HarnessError(
                    f"The agent refused the model: {res['error'].get('message')}"
                )

    def _on_stderr(self, line: str) -> None:
        if line.strip():
            self._stderr = (self._stderr + "\n" + line.strip())[-600:]

    async def _watch_exit(self) -> None:
        assert self.proc is not None
        code = await self.proc.wait()
        if not self._closed:
            self.emit(
                events.error(
                    f"{self.argv[0]} exited unexpectedly (code {code}). {self._stderr}".strip()
                )
            )
            self.emit(events.status("error"))

    # ── wire ────────────────────────────────────────────────────────────────
    def _write(self, obj: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **obj}).encode() + b"\n")

    async def _call(
        self, method: str, params: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:8]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        self._write({"id": rid, "method": method, "params": params})
        return await asyncio.wait_for(fut, timeout) if timeout else await fut

    async def _read(self, stream: asyncio.StreamReader) -> None:
        while True:
            line = await stream.readline()
            if not line:
                return
            try:
                msg = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            self.handle(msg)

    # ── commands ────────────────────────────────────────────────────────────
    async def send(self, text: str) -> None:
        async def run() -> None:
            res = await self._call(
                "session/prompt",
                {
                    "sessionId": self.session_id,
                    "prompt": [{"type": "text", "text": text}],
                },
            )
            if "error" in res:
                self.emit(
                    events.error(str(res["error"].get("message", "the agent failed")))
                )
            reason = (res.get("result") or {}).get("stopReason")
            self.emit(events.status("cancelled" if reason == "cancelled" else "idle"))

        self._tasks.append(asyncio.create_task(run(), name="acp-prompt"))

    async def answer(self, approval_id: str, decision: str) -> None:
        rpc_id, options = self._permissions.pop(approval_id, (None, []))
        if rpc_id is None:
            raise HarnessError("That approval is no longer pending.")
        want = {
            "once": "allow_once",
            "always": "allow_always",
            "reject": "reject_once",
        }[decision]
        pick = next((o for o in options if o.get("kind") == want), None) or next(
            (
                o
                for o in options
                if str(o.get("kind", "")).startswith(
                    "allow" if decision != "reject" else "reject"
                )
            ),
            None,
        )
        outcome = (
            {"outcome": "selected", "optionId": pick["optionId"]}
            if pick
            else {"outcome": "cancelled"}
        )
        self._write({"id": rpc_id, "result": {"outcome": outcome}})
        self.emit(events.event(events.APPROVAL_DONE, id=approval_id, decision=decision))
        self.emit(events.status("running"))

    async def cancel(self) -> None:
        if self.proc is not None and self.proc.returncode is None and self.session_id:
            self._write(
                {"method": "session/cancel", "params": {"sessionId": self.session_id}}
            )
            for rpc_id, _o in list(self._permissions.values()):
                self._write(
                    {"id": rpc_id, "result": {"outcome": {"outcome": "cancelled"}}}
                )
            self._permissions.clear()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc is not None and self.proc.stdin is not None:
            with contextlib.suppress(Exception):
                self.proc.stdin.close()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self.proc is not None:
            await stop_tree(self.proc)

    # ── incoming ────────────────────────────────────────────────────────────
    def handle(self, msg: dict[str, Any]) -> None:
        if "method" not in msg:  # a response to one of our calls
            fut = self._pending.pop(str(msg.get("id")), None)
            if fut and not fut.done():
                fut.set_result(msg)
            return
        method, params = msg["method"], msg.get("params") or {}
        if method == "session/update":
            self._update(params.get("update") or {})
        elif method == "session/request_permission":
            self._permission(msg.get("id"), params)
        elif (
            "id" in msg
        ):  # a request we do not serve (fs/*, terminal/*): refuse so the agent is never left waiting
            self._write(
                {
                    "id": msg["id"],
                    "error": {
                        "code": -32601,
                        "message": f"{method} is not supported by this client",
                    },
                }
            )

    def _update(self, u: dict[str, Any]) -> None:
        kind = u.get("sessionUpdate")
        block = u.get("content") or {}
        if (
            kind in ("agent_message_chunk", "agent_thought_chunk")
            and isinstance(block, dict)
            and block.get("type") == "text"
        ):
            if kind != self._last_kind:
                self._msg += 1
            self._last_kind = str(kind)
            part = f"m{self._msg}"
            self.emit(
                (events.text if kind == "agent_message_chunk" else events.reasoning)(
                    part, str(block.get("text", ""))
                )
            )
        elif kind in ("tool_call", "tool_call_update"):
            self._last_kind = ""
            self._tool(u)

    def _tool(self, u: dict[str, Any]) -> None:
        cid = str(u.get("toolCallId", ""))
        prev = self._tools.setdefault(cid, {})
        for k in ("title", "kind", "status", "rawInput", "content", "locations"):
            if u.get(k) is not None:
                prev[k] = u[k]
        diff, path = diff_of(prev.get("content"))
        raw = prev.get("rawInput") if isinstance(prev.get("rawInput"), dict) else {}
        locations = prev.get("locations") or []
        file = (
            path
            or (
                locations[0].get("path")
                if locations and isinstance(locations[0], dict)
                else None
            )
            or (raw or {}).get("path")
            or (raw or {}).get("file_path")
        )
        status = STATUS.get(str(prev.get("status", "pending")), "running")
        out = text_of(prev.get("content"))
        self.emit(
            events.event(
                events.TOOL,
                id=cid,
                name=_name(prev),
                title=str(prev.get("title") or prev.get("kind") or "tool"),
                status=status,
                input=raw or None,
                output=out[:4000] if out else None,
                diff=diff,
                file=str(file) if file else None,
            )
        )

    def _permission(self, rpc_id: Any, p: dict[str, Any]) -> None:
        call = p.get("toolCall") or {}
        cid = str(call.get("toolCallId", ""))
        known = self._tools.get(cid, {})
        kind = KINDS.get(str(call.get("kind") or known.get("kind") or ""), "other")
        diff, path = diff_of(call.get("content") or known.get("content"))
        raw = (
            call.get("rawInput")
            if isinstance(call.get("rawInput"), dict)
            else known.get("rawInput") or {}
        )
        aid = uuid.uuid4().hex[:10]
        self._permissions[aid] = (rpc_id, list(p.get("options") or []))
        command = raw.get("command") if isinstance(raw, dict) else None
        self.emit(
            events.event(
                events.APPROVAL,
                id=aid,
                tool=cid or None,
                kind=kind,
                title=str(call.get("title") or known.get("title") or "Approval"),
                detail=str(command) if command else None,
                diff=diff,
                file=path,
                options=list(events.DECISIONS),
            )
        )
        self.emit(events.status("waiting_approval"))
