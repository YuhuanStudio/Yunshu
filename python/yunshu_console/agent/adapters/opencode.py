"""opencode (MIT, https://github.com/sst/opencode) through its headless server.

``opencode serve`` is started in the project directory with a config that holds one provider, Yunshu's own
OpenAI-compatible endpoint (the same entry ``yunshu launch opencode`` writes). The adapter drives it over HTTP on
loopback behind a random Basic-auth password: ``POST /session``, ``POST /session/:id/prompt_async``,
``POST /permission/:id/reply``, ``POST /session/:id/abort``, and one SSE stream, ``GET /event``, whose
``message.part.*``, ``permission.*`` and ``session.*`` events become the normalized events.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import json
import re
import secrets
from typing import Any

import httpx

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

LISTENING = re.compile(r"listening on (https?://\S+)")


def _lines(text: str) -> list[str]:
    """Lines that all end in a newline, so a changed last line does not run into the next one in the diff."""
    return [
        line if line.endswith("\n") else line + "\n" for line in text.splitlines(True)
    ]


def unified_new_file(path: str, content: str) -> str:
    return "".join(difflib.unified_diff([], _lines(content), "/dev/null", path))


def unified_replace(path: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(_lines(old), _lines(new), path, path))


def tool_diff(tool: str, args: dict[str, Any]) -> str | None:
    """A diff for an edit tool call whose harness did not send one (auto-approved edits)."""
    path = str(args.get("filePath") or args.get("path") or "")
    if tool == "write" and path and "content" in args:
        return unified_new_file(path, str(args["content"]))
    if tool == "edit" and path and "oldString" in args and "newString" in args:
        return unified_replace(path, str(args["oldString"]), str(args["newString"]))
    return None


class OpenCodeProcess(HarnessProcess):
    def __init__(self, spec: SessionSpec, emit: Emit, argv: list[str]) -> None:
        super().__init__(spec, emit)
        self.argv = argv
        self.proc: asyncio.subprocess.Process | None = None
        self.http: httpx.AsyncClient | None = None
        self.session_id = ""
        self._tasks: list[asyncio.Task[Any]] = []
        self._roles: dict[str, str] = {}  # messageID -> user | assistant
        self._parts: dict[str, str] = {}  # partID -> text | reasoning
        self._streamed: set[str] = set()  # parts whose text arrived as deltas
        self._diffs: dict[str, str] = {}  # callID -> diff of a pending edit
        self._tool_names: dict[str, str] = {}
        self._closed = False

    # ── config ──────────────────────────────────────────────────────────────
    def config(self) -> dict[str, Any]:
        from yunshu_cli.integrations.agent_config import ModelInfo, opencode_provider

        s = self.spec
        info = ModelInfo(
            id=s.model,
            context=s.context,
            max_output=s.max_output,
            reasoning=s.reasoning,
            tools=s.tools,
        )
        return {
            "$schema": "https://opencode.ai/config.json",
            "model": f"yunshu/{s.model}",
            "autoupdate": False,
            "share": "disabled",
            "provider": {"yunshu": opencode_provider(info, s.engine_url, s.api_key)},
            # Every file write and shell command asks; "auto-approve edits" only relaxes edits, never bash.
            "permission": {
                "edit": "allow" if s.auto_approve_edits else "ask",
                "bash": "ask",
                "webfetch": "ask",
            },
        }

    # ── lifecycle ───────────────────────────────────────────────────────────
    async def start(self) -> None:
        base = self.spec.home / "opencode"
        for sub in ("config", "data", "state", "cache"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        self._password = secrets.token_urlsafe(24)
        env = clean_env(
            {
                "OPENCODE_CONFIG_CONTENT": json.dumps(self.config()),
                "OPENCODE_SERVER_PASSWORD": self._password,
                "XDG_CONFIG_HOME": str(base / "config"),
                "XDG_DATA_HOME": str(base / "data"),
                "XDG_STATE_HOME": str(base / "state"),
                "XDG_CACHE_HOME": str(base / "cache"),
            }
        )
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                "serve",
                "--port",
                "0",
                "--hostname",
                "127.0.0.1",
                "--pure",
                cwd=str(self.spec.project),
                env=env,
                start_new_session=True,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except OSError as e:
            raise HarnessError(f"opencode could not start: {e}") from e
        assert self.proc.stdout is not None
        url = await self._wait_listening(self.proc.stdout)
        self.http = httpx.AsyncClient(
            base_url=url,
            auth=httpx.BasicAuth("opencode", self._password),
            timeout=httpx.Timeout(30, read=None),
        )
        created = await self.http.post("/session", json={"title": "Yunshu console"})
        created.raise_for_status()
        self.session_id = created.json()["id"]
        ready = asyncio.get_running_loop().create_future()
        self._tasks.append(
            asyncio.create_task(self._events(ready), name="opencode-events")
        )
        self._tasks.append(
            asyncio.create_task(self._watch_exit(), name="opencode-exit")
        )
        await asyncio.wait_for(ready, 15)

    async def _wait_listening(self, stream: asyncio.StreamReader) -> str:
        async def find() -> str:
            while True:
                line = await stream.readline()
                if not line:
                    raise HarnessError("opencode exited before it was ready")
                m = LISTENING.search(line.decode("utf-8", "replace"))
                if m:
                    return m.group(1)

        try:
            url = await asyncio.wait_for(find(), 30)
        except TimeoutError as e:
            raise HarnessError(
                "opencode did not report a listening address within 30 s"
            ) from e
        # Keep draining its output so the pipe never fills.
        self._tasks.append(asyncio.create_task(read_lines(stream, lambda _l: None)))
        return url

    async def _watch_exit(self) -> None:
        assert self.proc is not None
        code = await self.proc.wait()
        if not self._closed:
            self.emit(events.error(f"opencode exited unexpectedly (code {code})"))
            self.emit(events.status("error"))

    # ── commands ────────────────────────────────────────────────────────────
    async def send(self, text: str) -> None:
        assert self.http is not None
        r = await self.http.post(
            f"/session/{self.session_id}/prompt_async",
            json={
                "parts": [{"type": "text", "text": text}],
                "model": {"providerID": "yunshu", "modelID": self.spec.model},
            },
        )
        if r.status_code >= 400:
            raise HarnessError(
                f"opencode refused the message ({r.status_code}): {r.text[:200]}"
            )

    async def answer(self, approval_id: str, decision: str) -> None:
        assert self.http is not None
        r = await self.http.post(
            f"/permission/{approval_id}/reply", json={"reply": decision}
        )
        if r.status_code >= 400:
            raise HarnessError(
                f"opencode refused the answer ({r.status_code}): {r.text[:200]}"
            )

    async def cancel(self) -> None:
        if self.http is not None and self.session_id:
            with contextlib.suppress(httpx.HTTPError):
                await self.http.post(f"/session/{self.session_id}/abort")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self.http is not None:
            await self.http.aclose()
        if self.proc is not None:
            await stop_tree(self.proc)

    # ── event stream ────────────────────────────────────────────────────────
    async def _events(self, ready: asyncio.Future[None]) -> None:
        assert self.http is not None
        try:
            async with self.http.stream("GET", "/event") as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        data = json.loads(line[5:])
                    except ValueError:
                        continue
                    if data.get("type") == "server.connected" and not ready.done():
                        ready.set_result(None)
                    self.handle(data)
        except (httpx.HTTPError, asyncio.CancelledError):
            if not ready.done():
                ready.set_exception(
                    HarnessError("opencode's event stream did not open")
                )
            raise

    def handle(self, ev: dict[str, Any]) -> None:
        """One opencode event to zero or more normalized events (a pure function of the stream so far)."""
        kind = ev.get("type", "")
        p = ev.get("properties") or {}
        if p.get("sessionID") not in (None, self.session_id):
            return
        if kind == "message.updated":
            info = p.get("info") or {}
            self._roles[info.get("id", "")] = info.get("role", "")
            err = info.get("error")
            if err:
                data = err.get("data") or {}
                self.emit(
                    events.error(
                        str(data.get("message") or err.get("name") or "model error")
                    )
                )
        elif kind == "message.part.updated":
            self._part_updated(p.get("part") or {})
        elif kind == "message.part.delta":
            pid = p.get("partID", "")
            if (
                p.get("field") == "text"
                and self._parts.get(pid)
                and self._roles.get(p.get("messageID", "")) != "user"
            ):
                self._streamed.add(pid)
                emit = events.text if self._parts[pid] == "text" else events.reasoning
                self.emit(emit(pid, str(p.get("delta", ""))))
        elif kind == "permission.asked":
            self._approval(p)
        elif kind == "permission.replied":
            self.emit(
                events.event(
                    events.APPROVAL_DONE, id=p.get("requestID"), decision=p.get("reply")
                )
            )
        elif kind == "session.status":
            state = (p.get("status") or {}).get("type")
            if state == "busy":
                self.emit(events.status("running"))
        elif kind == "session.idle":
            self.emit(events.status("idle"))
        elif kind == "session.error":
            err = p.get("error") or {}
            self.emit(
                events.error(
                    str(
                        (err.get("data") or {}).get("message")
                        or err.get("name")
                        or "session error"
                    )
                )
            )

    def _part_updated(self, part: dict[str, Any]) -> None:
        pid, ptype = part.get("id", ""), part.get("type")
        if self._roles.get(part.get("messageID", "")) == "user":
            return
        if ptype in ("text", "reasoning"):
            self._parts[pid] = ptype
            # A part that never streamed deltas (a short answer, a replay) arrives whole in its updates.
            text = str(part.get("text") or "")
            if (
                text
                and pid not in self._streamed
                and part.get("time", {}).get("end") is not None
            ):
                self._streamed.add(pid)
                self.emit(
                    (events.text if ptype == "text" else events.reasoning)(pid, text)
                )
        elif ptype == "tool":
            self._tool(part)
        elif ptype == "step-finish":
            tok = part.get("tokens") or {}
            self.emit(
                events.event(
                    events.USAGE,
                    input=tok.get("input"),
                    output=tok.get("output"),
                    reasoning=tok.get("reasoning"),
                )
            )

    def _tool(self, part: dict[str, Any]) -> None:
        state = part.get("state") or {}
        status = state.get("status")
        call = part.get("callID") or part.get("id", "")
        name = str(part.get("tool", ""))
        self._tool_names[call] = name
        args = state.get("input") or {}
        diff = self._diffs.get(call) or (tool_diff(name, args) if args else None)
        if status == "pending":
            return
        mapped = {"running": "running", "completed": "done", "error": "error"}.get(
            status or "", "running"
        )
        output = state.get("output") if status == "completed" else state.get("error")
        self.emit(
            events.event(
                events.TOOL,
                id=call,
                name=name,
                title=state.get("title") or _title(name, args),
                status=mapped,
                input=args or None,
                output=str(output)[:4000] if output is not None else None,
                diff=diff,
                file=str(args.get("filePath") or args.get("path") or "") or None,
            )
        )

    def _approval(self, p: dict[str, Any]) -> None:
        perm = str(p.get("permission", ""))
        kind = "edit" if perm == "edit" else "shell" if perm == "bash" else "other"
        meta = p.get("metadata") or {}
        patterns = [str(x) for x in (p.get("patterns") or [])]
        call = (p.get("tool") or {}).get("callID")
        if meta.get("diff") and call:
            self._diffs[call] = str(meta["diff"])
        self.emit(
            events.event(
                events.APPROVAL,
                id=p.get("id"),
                tool=call,
                kind=kind,
                title=_approval_title(kind, perm, patterns),
                detail=str(
                    meta.get("command")
                    or meta.get("description")
                    or ", ".join(patterns)
                )
                or None,
                diff=meta.get("diff"),
                file=meta.get("filepath"),
                options=list(events.DECISIONS),
            )
        )
        self.emit(events.status("waiting_approval"))


def _title(name: str, args: dict[str, Any]) -> str:
    target = (
        args.get("filePath")
        or args.get("path")
        or args.get("command")
        or args.get("pattern")
        or ""
    )
    return f"{name} {target}".strip()


def _approval_title(kind: str, perm: str, patterns: list[str]) -> str:
    what = ", ".join(patterns) or perm
    return {"edit": f"Edit {what}", "shell": f"Run {what}"}.get(kind, f"{perm}: {what}")


class OpenCodeAdapter(Adapter):
    name = "opencode"
    label = "opencode"
    package = "opencode-ai"
    binary = "opencode"

    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess:
        argv, _via = self.executable()
        if not argv:
            raise HarnessError("opencode is not installed (npm install -g opencode-ai)")
        return OpenCodeProcess(spec, emit, argv)


def new_adapter() -> Adapter:
    return OpenCodeAdapter()
