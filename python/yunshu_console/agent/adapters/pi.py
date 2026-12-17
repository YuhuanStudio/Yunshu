"""pi (MIT, https://github.com/badlogic/pi-mono, npm ``@earendil-works/pi-coding-agent``) in RPC mode.

``pi --mode rpc`` is a JSONL protocol on stdin/stdout. The agent dir (``models.json``) holds one provider, Yunshu's own
OpenAI-compatible endpoint. pi asks nothing before it runs a tool, so ``pi_gate.mjs`` is loaded as an extension: it puts
writes, edits and shell commands behind ``ctx.ui.select``, which RPC mode forwards as ``extension_ui_request``; the answer
goes back as ``extension_ui_response``. Events (``message_update``, ``tool_execution_*``, ``agent_settled``) are normalized.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from pathlib import Path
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
from .opencode import tool_diff

MARKER = "YS_APPROVAL "
GATE = Path(__file__).with_name("pi_gate.mjs")


class PiProcess(HarnessProcess):
    def __init__(self, spec: SessionSpec, emit: Emit, argv: list[str]) -> None:
        super().__init__(spec, emit)
        self.argv = argv
        self.proc: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._closed = False
        self._msg = 0  # assistant message counter, for stable part ids
        self._pending: dict[str, dict[str, Any]] = {}
        self._tools: dict[str, dict[str, Any]] = {}
        self._last_error: str | None = None

    def models_json(self) -> dict[str, Any]:
        s = self.spec
        return {
            "providers": {
                "yunshu": {
                    "baseUrl": s.engine_url.rstrip("/") + "/v1",
                    "api": "openai-completions",
                    "apiKey": s.api_key or "none",
                    "models": [
                        {
                            "id": s.model,
                            "name": s.model,
                            "reasoning": s.reasoning,
                            "contextWindow": s.context,
                            "maxTokens": min(s.max_output, 32768),
                            "input": ["text"],
                        }
                    ],
                }
            }
        }

    async def start(self) -> None:
        agent_dir = self.spec.home / "pi" / "agent"
        sessions = self.spec.home / "pi" / "sessions"
        agent_dir.mkdir(parents=True, exist_ok=True)
        sessions.mkdir(parents=True, exist_ok=True)
        (agent_dir / "models.json").write_text(json.dumps(self.models_json(), indent=2))
        env = clean_env(
            {
                "PI_CODING_AGENT_DIR": str(agent_dir),
                "PI_OFFLINE": "1",
                "YS_PI_AUTO_EDITS": "1" if self.spec.auto_approve_edits else "0",
            }
        )
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                "--mode",
                "rpc",
                "--provider",
                "yunshu",
                "--model",
                self.spec.model,
                "--session-dir",
                str(sessions),
                "--extension",
                str(GATE),
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-approve",
                cwd=str(self.spec.project),
                env=env,
                start_new_session=True,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as e:
            raise HarnessError(f"pi could not start: {e}") from e
        assert self.proc.stdout is not None and self.proc.stderr is not None
        self._tasks.append(
            asyncio.create_task(self._read(self.proc.stdout), name="pi-stdout")
        )
        self._tasks.append(
            asyncio.create_task(
                read_lines(self.proc.stderr, self._stderr), name="pi-stderr"
            )
        )
        self._tasks.append(asyncio.create_task(self._watch_exit(), name="pi-exit"))
        # The first command proves the process is alive and the model resolves.
        state = await asyncio.wait_for(self._command({"type": "get_state"}), 60)
        if not state.get("success"):
            raise HarnessError(f"pi did not start: {state.get('error')}")

    def _stderr(self, line: str) -> None:
        if line.strip():
            self._last_error = line.strip()[-300:]

    async def _watch_exit(self) -> None:
        assert self.proc is not None
        code = await self.proc.wait()
        if not self._closed:
            self.emit(
                events.error(
                    f"pi exited unexpectedly (code {code}). {self._last_error or ''}".strip()
                )
            )
            self.emit(events.status("error"))

    # ── wire ────────────────────────────────────────────────────────────────
    _waiting: dict[str, asyncio.Future[dict[str, Any]]]

    def _write(self, obj: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj).encode() + b"\n")

    async def _command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(self, "_waiting"):
            self._waiting = {}
        rid = uuid.uuid4().hex[:8]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._waiting[rid] = fut
        self._write({**cmd, "id": rid})
        return await fut

    async def _read(self, stream: asyncio.StreamReader) -> None:
        while True:
            line = await stream.readline()
            if not line:
                return
            try:
                rec = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            if rec.get("type") == "response" and rec.get("id") in getattr(
                self, "_waiting", {}
            ):
                self._waiting.pop(rec["id"]).set_result(rec)
            else:
                self.handle(rec)

    # ── commands ────────────────────────────────────────────────────────────
    async def send(self, text: str) -> None:
        r = await self._command({"type": "prompt", "message": text})
        if not r.get("success"):
            raise HarnessError(f"pi refused the message: {r.get('error')}")

    async def answer(self, approval_id: str, decision: str) -> None:
        self._write(
            {"type": "extension_ui_response", "id": approval_id, "value": decision}
        )
        self._pending.pop(approval_id, None)
        self.emit(events.event(events.APPROVAL_DONE, id=approval_id, decision=decision))
        self.emit(events.status("running"))

    async def cancel(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            self._write({"type": "abort"})
            for aid in list(self._pending):
                self._write(
                    {"type": "extension_ui_response", "id": aid, "cancelled": True}
                )
            self._pending.clear()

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

    # ── events ──────────────────────────────────────────────────────────────
    def handle(self, rec: dict[str, Any]) -> None:
        kind = rec.get("type")
        if kind == "agent_start":
            self.emit(events.status("running"))
        elif kind == "agent_settled":
            self.emit(events.status("cancelled" if rec.get("aborted") else "idle"))
        elif (
            kind == "message_start"
            and (rec.get("message") or {}).get("role") == "assistant"
        ):
            self._msg += 1
        elif kind == "message_update":
            ev = rec.get("assistantMessageEvent") or {}
            pid = f"m{self._msg}-{ev.get('contentIndex', 0)}"
            if ev.get("type") == "text_delta":
                self.emit(events.text(pid, str(ev.get("delta", ""))))
            elif ev.get("type") == "thinking_delta":
                self.emit(events.reasoning(pid, str(ev.get("delta", ""))))
        elif kind == "message_end":
            msg = rec.get("message") or {}
            if msg.get("role") == "assistant":
                if msg.get("stopReason") == "error" and msg.get("errorMessage"):
                    self.emit(events.error(str(msg["errorMessage"])))
                u = msg.get("usage") or {}
                if u.get("input") or u.get("output"):
                    self.emit(
                        events.event(
                            events.USAGE, input=u.get("input"), output=u.get("output")
                        )
                    )
        elif kind == "tool_execution_start":
            args = rec.get("args") or {}
            self._tools[rec.get("toolCallId", "")] = args
            self.emit(self._tool(rec, args, "running", None))
        elif kind == "tool_execution_end":
            args = self._tools.pop(rec.get("toolCallId", ""), {})
            out = "".join(
                c.get("text", "")
                for c in (rec.get("result") or {}).get("content", [])
                if isinstance(c, dict)
            )
            self.emit(
                self._tool(rec, args, "error" if rec.get("isError") else "done", out)
            )
        elif kind == "extension_ui_request":
            self._ui(rec)

    def _tool(
        self, rec: dict[str, Any], args: dict[str, Any], status: str, output: str | None
    ) -> dict[str, Any]:
        name = str(rec.get("toolName", ""))
        path = args.get("path") or args.get("file_path") or args.get("filePath")
        norm = {
            "filePath": path,
            "content": args.get("content"),
            "oldString": args.get("oldText"),
            "newString": args.get("newText"),
        }
        diff = tool_diff(
            "write" if name == "write" else "edit" if name == "edit" else "",
            {k: v for k, v in norm.items() if v is not None},
        )
        if name == "edit" and not diff:
            diff = _edits_diff(str(path or ""), args.get("edits"))
        return events.event(
            events.TOOL,
            id=rec.get("toolCallId"),
            name=name,
            title=f"{name} {path or args.get('command') or ''}".strip(),
            status=status,
            input=args or None,
            output=output[:4000] if output else None,
            diff=diff,
            file=str(path) if path else None,
        )

    def _ui(self, rec: dict[str, Any]) -> None:
        method, rid = rec.get("method"), str(rec.get("id", ""))
        title = str(rec.get("title", ""))
        if method == "select" and title.startswith(MARKER):
            try:
                p = json.loads(title[len(MARKER) :])
            except ValueError:
                p = {}
            kind = p.get("kind", "other")
            args = p.get("input") or {}
            diff = (
                tool_diff(
                    "write" if p.get("tool") == "write" else "edit",
                    {
                        "filePath": p.get("file"),
                        "content": args.get("content"),
                        "oldString": args.get("oldText"),
                        "newString": args.get("newText"),
                    },
                )
                if kind == "edit"
                else None
            )
            if kind == "edit" and not diff:
                diff = _edits_diff(str(p.get("file") or ""), args.get("edits"))
            self._pending[rid] = p
            self.emit(
                events.event(
                    events.APPROVAL,
                    id=rid,
                    tool=p.get("toolCallId"),
                    kind=kind,
                    title=("Run " + str(p.get("command")))
                    if kind == "shell"
                    else f"Edit {p.get('file')}",
                    detail=p.get("command") or p.get("file"),
                    diff=diff,
                    file=p.get("file"),
                    options=list(events.DECISIONS),
                )
            )
            self.emit(events.status("waiting_approval"))
        elif method in ("select", "confirm", "input", "editor"):
            # Any other dialog is not something the console can show: refuse it rather than hang the run.
            self._write({"type": "extension_ui_response", "id": rid, "cancelled": True})


def _edits_diff(path: str, edits: Any) -> str | None:
    if not isinstance(edits, list) or not path:
        return None
    from .opencode import unified_replace

    out = []
    for e in edits:
        if isinstance(e, dict) and "oldText" in e and "newText" in e:
            out.append(unified_replace(path, str(e["oldText"]), str(e["newText"])))
    return "".join(out) or None


class PiAdapter(Adapter):
    name = "pi"
    label = "pi"
    package = "@earendil-works/pi-coding-agent"
    binary = "pi"

    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess:
        argv, _via = self.executable()
        if not argv:
            raise HarnessError(
                "pi is not installed (npm install -g @earendil-works/pi-coding-agent)"
            )
        return PiProcess(spec, emit, argv)


def new_adapter() -> Adapter:
    return PiAdapter()
