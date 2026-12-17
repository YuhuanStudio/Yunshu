"""Codex (Apache-2.0, https://github.com/openai/codex) through ``codex app-server``: JSON-RPC over stdio.

``CODEX_HOME`` is private to the console; its ``config.toml`` and model catalog are the ones ``yunshu launch codex`` writes
(one provider, Yunshu's Responses endpoint). A thread starts with approval policy ``untrusted`` and the ``workspace-write``
sandbox, so file changes and commands come to the console as ``item/fileChange/requestApproval`` and
``item/commandExecution/requestApproval`` server requests; the answer is ``accept``, ``acceptForSession`` or ``decline``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from typing import Any

from .. import events
from ..harness import (
    Adapter,
    Emit,
    HarnessError,
    HarnessProcess,
    SessionSpec,
    clean_env,
    read_lines,
    stop_tree,
)
from .opencode import unified_new_file, unified_replace


class CodexProcess(HarnessProcess):
    def __init__(self, spec: SessionSpec, emit: Emit, argv: list[str]) -> None:
        super().__init__(spec, emit)
        self.argv = argv
        self.proc: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._requests: dict[
            str, tuple[Any, str]
        ] = {}  # approval id -> (rpc id, method)
        self._closed = False
        self._stderr = ""
        self.thread_id = ""
        self.turn_id = ""
        self._kinds: dict[str, str] = {}  # item id -> agentMessage / reasoning / ...
        self._items: dict[str, dict[str, Any]] = {}

    # ── config ──────────────────────────────────────────────────────────────
    def prepare(self) -> dict[str, str]:
        from yunshu_cli.integrations.agent_config import (
            ModelInfo,
            codex_catalog,
            codex_provider_toml,
        )

        s = self.spec
        home = s.home / "codex" / "home"
        home.mkdir(parents=True, exist_ok=True)
        info = ModelInfo(
            id=s.model,
            context=s.context,
            max_output=s.max_output,
            reasoning=s.reasoning,
            tools=s.tools,
        )
        catalog = home / "yunshu-models.json"
        catalog.write_text(json.dumps(codex_catalog(info)))
        (home / "config.toml").write_text(
            codex_provider_toml(info, s.engine_url, str(catalog))
        )
        return {"CODEX_HOME": str(home), "YUNSHU_API_KEY": s.api_key or "none"}

    # ── lifecycle ───────────────────────────────────────────────────────────
    async def start(self) -> None:
        env = clean_env(self.prepare())
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                "app-server",
                cwd=str(self.spec.project),
                env=env,
                start_new_session=True,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as e:
            raise HarnessError(f"codex could not start: {e}") from e
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._tasks.append(
            asyncio.create_task(self._read(self.proc.stdout), name="codex-stdout")
        )
        self._tasks.append(
            asyncio.create_task(
                read_lines(self.proc.stderr, self._on_stderr), name="codex-stderr"
            )
        )
        self._tasks.append(asyncio.create_task(self._watch_exit(), name="codex-exit"))
        init = await self._call(
            "initialize",
            {
                "clientInfo": {
                    "name": "yunshu-console",
                    "title": "Yunshu console",
                    "version": "1",
                }
            },
            timeout=60,
        )
        if "error" in init:
            raise HarnessError(f"initialize failed: {init['error'].get('message')}")
        self._notify("initialized", None)
        made = await self._call(
            "thread/start",
            {
                "cwd": str(self.spec.project),
                "model": self.spec.model,
                "modelProvider": "yunshu",
                "approvalPolicy": "untrusted",
                "sandbox": "workspace-write",
            },
            timeout=60,
        )
        if "error" in made:
            raise HarnessError(f"thread/start failed: {made['error'].get('message')}")
        self.thread_id = made["result"]["thread"]["id"]

    def _on_stderr(self, line: str) -> None:
        if line.strip():
            self._stderr = (self._stderr + "\n" + line.strip())[-600:]

    async def _watch_exit(self) -> None:
        assert self.proc is not None
        code = await self.proc.wait()
        if not self._closed:
            self.emit(
                events.error(
                    f"codex exited unexpectedly (code {code}). {self._stderr}".strip()
                )
            )
            self.emit(events.status("error"))

    # ── wire ────────────────────────────────────────────────────────────────
    def _write(self, obj: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj).encode() + b"\n")

    def _notify(self, method: str, params: dict[str, Any] | None) -> None:
        self._write(
            {"method": method, **({"params": params} if params is not None else {})}
        )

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
        res = await self._call(
            "turn/start",
            {
                "threadId": self.thread_id,
                "input": [{"type": "text", "text": text, "text_elements": []}],
            },
            timeout=60,
        )
        if "error" in res:
            raise HarnessError(
                f"codex refused the message: {res['error'].get('message')}"
            )
        self.turn_id = ((res.get("result") or {}).get("turn") or {}).get("id", "")

    async def answer(self, approval_id: str, decision: str) -> None:
        rpc_id, _method = self._requests.pop(approval_id, (None, ""))
        if rpc_id is None:
            raise HarnessError("That approval is no longer pending.")
        value = {"once": "accept", "always": "acceptForSession", "reject": "decline"}[
            decision
        ]
        self._write({"id": rpc_id, "result": {"decision": value}})
        self.emit(events.event(events.APPROVAL_DONE, id=approval_id, decision=decision))
        self.emit(events.status("running"))

    async def cancel(self) -> None:
        if self.proc is not None and self.proc.returncode is None and self.thread_id:
            for rpc_id, _m in list(self._requests.values()):
                self._write({"id": rpc_id, "result": {"decision": "cancel"}})
            self._requests.clear()
            await self._call(
                "turn/interrupt",
                {"threadId": self.thread_id, "turnId": self.turn_id},
                timeout=10,
            )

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
        if "method" not in msg:
            fut = self._pending.pop(str(msg.get("id")), None)
            if fut and not fut.done():
                fut.set_result(msg)
            return
        method, params = msg["method"], msg.get("params") or {}
        if "id" in msg:
            self._server_request(msg["id"], method, params)
            return
        if params.get("threadId") not in (None, self.thread_id):
            return
        if method == "turn/started":
            self.emit(events.status("running"))
        elif method == "turn/completed":
            turn = params.get("turn") or {}
            status = turn.get("status")
            if turn.get("error"):
                self.emit(
                    events.error(
                        str((turn["error"] or {}).get("message") or turn["error"])
                    )
                )
            self.emit(events.status("cancelled" if status == "interrupted" else "idle"))
        elif method == "error":
            if not params.get("willRetry"):
                self.emit(
                    events.error(
                        str((params.get("error") or {}).get("message", "error"))
                    )
                )
        elif method == "item/started" or method == "item/completed":
            self._item(params.get("item") or {}, done=method == "item/completed")
        elif method == "item/agentMessage/delta":
            self.emit(
                events.text(str(params.get("itemId")), str(params.get("delta", "")))
            )
        elif method in ("item/reasoning/textDelta", "item/reasoning/summaryTextDelta"):
            self.emit(
                events.reasoning(
                    str(params.get("itemId")), str(params.get("delta", ""))
                )
            )
        elif method == "thread/tokenUsage/updated":
            last = (params.get("tokenUsage") or {}).get("last") or {}
            self.emit(
                events.event(
                    events.USAGE,
                    input=last.get("inputTokens"),
                    output=last.get("outputTokens"),
                )
            )

    def _item(self, item: dict[str, Any], done: bool) -> None:
        kind, iid = item.get("type"), str(item.get("id", ""))
        self._items[iid] = item
        if kind == "commandExecution":
            status = {"completed": "done", "failed": "error", "declined": "error"}.get(
                str(item.get("status")), "running"
            )
            self.emit(
                events.event(
                    events.TOOL,
                    id=iid,
                    name="bash",
                    title=str(item.get("command", "")),
                    status=status,
                    input={"command": item.get("command")},
                    output=(str(item.get("aggregatedOutput") or "")[:4000] or None)
                    if done
                    else None,
                )
            )
        elif kind == "fileChange":
            changes = item.get("changes") or []
            diff = "".join(_change_diff(c) for c in changes)
            status = {"completed": "done", "failed": "error", "declined": "error"}.get(
                str(item.get("status")), "running"
            )
            self.emit(
                events.event(
                    events.TOOL,
                    id=iid,
                    name="edit",
                    title="apply_patch",
                    status=status,
                    diff=diff or None,
                    file=str(changes[0].get("path")) if changes else None,
                )
            )
        elif kind == "agentMessage" and done and item.get("text"):
            # Deltas carry the text while it streams; nothing more to say when the item completes.
            pass

    def _server_request(self, rpc_id: Any, method: str, p: dict[str, Any]) -> None:
        if method in (
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
        ):
            iid = str(p.get("itemId", ""))
            item = self._items.get(iid, {})
            aid = uuid.uuid4().hex[:10]
            self._requests[aid] = (rpc_id, method)
            shell = method.startswith("item/commandExecution")
            changes = item.get("changes") or []
            diff = "".join(_change_diff(c) for c in changes) or None
            command = p.get("command") or item.get("command")
            self.emit(
                events.event(
                    events.APPROVAL,
                    id=aid,
                    tool=iid or None,
                    kind="shell" if shell else "edit",
                    title=(
                        f"Run {command}"
                        if shell
                        else f"Edit {changes[0].get('path')}"
                        if changes
                        else "Apply changes"
                    ),
                    detail=str(command) if command else p.get("reason"),
                    diff=diff,
                    file=str(changes[0].get("path")) if changes else None,
                    options=list(events.DECISIONS),
                )
            )
            self.emit(events.status("waiting_approval"))
        else:  # user-input, permissions, auth refresh ...: nothing the console can answer
            self._write(
                {
                    "id": rpc_id,
                    "error": {
                        "code": -32601,
                        "message": f"{method} is not supported by this client",
                    },
                }
            )


def _change_diff(change: dict[str, Any]) -> str:
    """Codex sends the file's diff, or the new content when the file is created."""
    path, diff = str(change.get("path", "")), str(change.get("diff", ""))
    if diff.startswith(("---", "@@", "diff ")) or "\n@@" in diff:
        return diff if diff.endswith("\n") else diff + "\n"
    kind = change.get("kind")
    created = (kind.get("type") if isinstance(kind, dict) else kind) in (
        "add",
        "create",
    )
    return unified_new_file(path, diff) if created else unified_replace(path, "", diff)


class CodexAdapter(Adapter):
    name = "codex"
    label = "Codex"
    package = "@openai/codex"
    binary = "codex"

    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess:
        argv, _via = self.executable()
        if not argv:
            raise HarnessError("codex is not installed (npm install -g @openai/codex)")
        return CodexProcess(spec, emit, argv)


def new_adapter() -> Adapter:
    return CodexAdapter()
