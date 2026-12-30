"""Run tool calls for one container: bash under srt, the text editor in-process (path-confined)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

from yunshu_engine import settings

from . import editor as sandbox_editor
from . import files as cfiles
from .containers import (
    MAX_CONTAINER_BYTES,
    MEMORY_LIMITS,
    Container,
    ContainerManager,
    get_manager,
    on_busy,
    on_delete,
)
from .repl import ReplError, ReplOutcome, get_pool
from .result import ExecResult, clip, model_text, note_refused
from .srt import SrtInfo, build_settings, find_srt, host_allowed, parse_allowlist
from .supervisor import run_supervised

logger = logging.getLogger("yunshu.sandbox")

MAX_FILES_PER_CALL = 20
MAX_CONCURRENT = 2
INSTALL_HINT = (
    "Code execution needs Anthropic's sandbox-runtime: `npm install -g "
    "@anthropic-ai/sandbox-runtime` (Node >= 22.12), then restart Yunshu."
)


def _refusal(name: str, size: int, err: Exception) -> dict:
    """What the result says about an output file the Files store did not take."""
    from ..files_store import StoreFullError

    if isinstance(err, StoreFullError):
        return {
            "filename": name,
            "bytes": size,
            "reason": err.reason,
            "needed_bytes": err.needed_bytes,
        }
    return {"filename": name, "bytes": size, "reason": str(err), "needed_bytes": 0}


class SandboxUnavailableError(RuntimeError):
    """srt is missing or cannot run; the request must fail (never run unsandboxed)."""


def _srt_tmp() -> str:
    d = Path("/tmp") / f"yunshu-srt-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    return str(d)


class CodeExecutor:
    def __init__(self, manager: ContainerManager | None = None):
        self._manager = manager
        self._locks: dict[str, asyncio.Lock] = {}
        self._sem: asyncio.Semaphore | None = None

    @property
    def manager(self) -> ContainerManager:
        return self._manager or get_manager()

    def srt(self) -> SrtInfo:
        info = find_srt()
        if info is None:
            raise SandboxUnavailableError(
                "The sandbox runtime (srt) is not installed. " + INSTALL_HINT
            )
        if info.problem:
            raise SandboxUnavailableError(
                f"srt cannot run: {info.problem}. " + INSTALL_HINT
            )
        return info

    def memory_bytes(self, c: Container) -> int:
        mb = int(settings.get("YUNSHU_CODE_EXECUTION_MEMORY_MB"))
        if c.memory_limit in MEMORY_LIMITS:
            mb = min(mb, MEMORY_LIMITS[c.memory_limit])
        return mb * 1024 * 1024

    def network_allow(self, c: Container) -> list[str]:
        """What the sandbox may reach: a container can only narrow the server's list, never widen it."""
        server = parse_allowlist(settings.get("YUNSHU_CODE_EXECUTION_NETWORK_ALLOW"))
        if c.network_allow is None:
            return server
        return [h for h in c.network_allow if host_allowed(h, server)]

    def srt_argv(
        self, c: Container, inner: list[str], info: SrtInfo | None = None
    ) -> list[str]:
        info = info or self.srt()
        settings_path = c.path.parent / ".meta" / f"{c.id}.srt.json"
        settings_path.write_text(
            json.dumps(build_settings(c.path, network_allow=self.network_allow(c)))
        )
        return info.argv(settings_path, inner)

    def env(self, c: Container, out_dir: Path) -> dict[str, str]:
        return self._env(c, out_dir)

    def _lock(self, cid: str) -> asyncio.Lock:
        return self._locks.setdefault(cid, asyncio.Lock())

    def forget(self, cid: str) -> None:
        """A deleted container's lock goes with it (one lock per container ever used would otherwise stay for the process lifetime)."""
        self._locks.pop(cid, None)

    def busy(self, cid: str) -> bool:
        """Something is running in this container: a bash or editor run holds the container's lock
        for its whole duration, a Python cell is a live or paused session of the container's
        process. Container GC reads this before it deletes anything."""
        lock = self._locks.get(cid)
        if lock is not None and lock.locked():
            return True
        return get_pool().busy(cid)

    def _env(self, c: Container, out_dir: Path) -> dict[str, str]:
        py_bin = os.path.join(sys.base_prefix, "bin")
        return {
            "PATH": f"{py_bin}:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(c.home),
            # srt itself puts unix sockets under its TMPDIR (a path length limit applies), so the
            # process env carries a short one and `env` hands the command its container tmp
            "TMPDIR": _srt_tmp(),
            "OUTPUT_DIR": str(out_dir),
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "TERM": "dumb",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
            "MPLBACKEND": "Agg",
        }

    def stage_file(self, c: Container, file_id: str) -> str:
        """Copy a Files API file into the container's work directory; returns the file name."""
        from ..files_store import FileStoreError, get_store

        store = get_store()
        # the container's owner is the actor; an unowned container is the single-user case
        meta = store.get_meta_for(file_id, c.owner, not c.owner)
        name = os.path.basename(meta.get("filename") or file_id) or file_id
        rel = cfiles.clean_relpath(name) or file_id
        try:
            cfiles.write_file(c, rel, store.read(file_id))
        except cfiles.FileOpError as e:
            raise FileStoreError(400, f"cannot stage {name}: {e.message}") from e
        self.manager.add_user_file(c.id, rel)
        return rel

    async def bash(
        self, c: Container, command: str, timeout: float | None = None
    ) -> ExecResult:
        t0 = time.monotonic()
        if not isinstance(command, str) or not command.strip():
            return ExecResult(False, "invalid_tool_input", text="command is required")
        info = self.srt()
        limit = float(settings.get("YUNSHU_CODE_EXECUTION_TIMEOUT"))
        if timeout:
            limit = max(1.0, min(limit, float(timeout)))
        mem = self.memory_bytes(c)
        if self._sem is None:
            self._sem = asyncio.Semaphore(MAX_CONCURRENT)
        async with self._lock(c.id):
            call = uuid.uuid4().hex[:12]
            out_dir = cfiles.make_output_dir(c, call)
            argv = self.srt_argv(
                c,
                [
                    "/usr/bin/env",
                    f"TMPDIR={c.tmp}/",
                    f"TMPPREFIX={c.tmp / 'zsh'}",
                    "/bin/bash",
                    "-c",
                    command,
                ],
                info,
            )
            try:
                async with self._sem:
                    try:
                        r = await run_supervised(
                            argv,
                            env=self._env(c, out_dir),
                            cwd=str(c.work),
                            timeout=limit,
                            mem_bytes=mem,
                            disk_dir=str(c.path),
                            disk_bytes=MAX_CONTAINER_BYTES,
                        )
                    except FileNotFoundError as e:
                        raise SandboxUnavailableError(
                            f"The sandbox runtime cannot be started ({e}). "
                            + INSTALL_HINT
                        ) from e
                files, refused = await asyncio.to_thread(self._capture, c, call)
            finally:
                cfiles.drop_output_dir(c, call)
        res = ExecResult(
            stdout=clip(r.stdout, r.stdout_truncated),
            stderr=clip(r.stderr, r.stderr_truncated),
            return_code=r.return_code,
            files=files,
            elapsed=time.monotonic() - t0,
        )
        note_refused(res, refused)
        violations = res.stderr.count("Operation not permitted") + res.stderr.count(
            "sandbox_violations"
        )
        if r.timed_out:
            res.ok, res.error_code = False, "execution_time_exceeded"
            res.text = f"exceeded {limit:g} s"
        elif r.oom:
            res.ok, res.error_code = False, "unavailable"
            res.text = f"killed: memory above {mem // 2**20} MB"
        elif r.output_overflow:
            res.ok, res.error_code = False, "output_file_too_large"
            res.text = "output exceeded 1 MiB"
        elif r.disk_exceeded:
            res.ok, res.error_code = False, "output_file_too_large"
            res.text = (
                f"killed: container files above {MAX_CONTAINER_BYTES // 2**20} MB"
            )
        # metadata only: never the command, its output or file contents
        logger.info(
            "code_exec container=%s rc=%s ms=%d out_bytes=%d files=%d timed_out=%s oom=%s "
            "overflow=%s violations=%d",
            c.id,
            r.return_code,
            res.elapsed * 1000,
            len(r.stdout) + len(r.stderr),
            len(files),
            r.timed_out,
            r.oom,
            r.output_overflow,
            violations,
        )
        res.text = res.text or model_text(res)
        return res

    def _capture(self, c: Container, call: str) -> tuple[list[dict], list[dict]]:
        """Top-level regular files left in $OUTPUT_DIR become Files API entries; ``(stored, refused)``."""
        from ..files_store import FileStoreError, get_store

        found: list[dict] = []
        refused: list[dict] = []
        for name, size, data in cfiles.read_output_dir(c, call, MAX_FILES_PER_CALL):
            try:
                if data is None:
                    raise FileStoreError(413, "the file is too large")
                meta = get_store().put(
                    data,
                    name,
                    purpose="code_execution_output",
                    downloadable=True,
                    owner=c.owner,
                )
            except FileStoreError as e:
                logger.warning("code_exec output %s not stored: %s", name, e)
                refused.append(_refusal(name, size, e))
                continue
            found.append({"file_id": meta["id"], "filename": name})
        return found, refused

    # ── python REPL (persistent process per container) ───────────────────────
    def _repl_tools(self, tools: list[dict] | None) -> list[dict]:
        out = []
        for t in tools or []:
            props = (t.get("schema") or {}).get("properties") or {}
            req = (t.get("schema") or {}).get("required") or []
            order = [k for k in req if k in props] + [k for k in props if k not in req]
            out.append({"name": t["name"], "params": order})
        return out

    async def python(
        self,
        c: Container,
        code: str,
        *,
        tools: list[dict] | None = None,
        timeout: float | None = None,
        fresh: bool = False,
        meta: dict | None = None,
    ) -> ExecResult:
        """Run a cell in the container's Python process. ``tools`` ([{name, schema}]) are awaitable
        in the cell; a cell that calls one returns with ``calls`` set and waits for
        :meth:`python_resume`. ``fresh`` starts a clean process first (stateless call)."""
        if not isinstance(code, str) or not code.strip():
            return ExecResult(False, "invalid_tool_input", text="code is required")
        self.srt()
        limit = float(settings.get("YUNSHU_CODE_EXECUTION_TIMEOUT"))
        if timeout:
            limit = max(1.0, min(limit, float(timeout)))
        sess = get_pool().get(self, c)
        before = await asyncio.to_thread(cfiles.snapshot, c)
        m = dict(meta or {})
        m["before"] = before
        m["limit"] = limit
        try:
            out = await sess.run(
                code,
                self._repl_tools(tools),
                timeout=limit,
                mem_bytes=self.memory_bytes(c),
                meta=m,
                fresh=fresh,
            )
        except ReplError as e:
            return ExecResult(False, "unavailable", text=e.message)
        return await self._python_result(c, sess, out)

    async def python_resume(
        self, c: Container, results: dict[str, tuple[object, bool]]
    ) -> ExecResult:
        sess = get_pool().peek(c.id)
        if sess is None:
            return ExecResult(
                False, "unavailable", text="the code execution is no longer running"
            )
        try:
            out = await sess.resume(results)
        except ReplError as e:
            return ExecResult(False, "unavailable", text=e.message)
        return await self._python_result(c, sess, out)

    def python_pending(self, c: Container) -> dict[str, dict] | None:
        sess = get_pool().peek(c.id)
        return dict(sess.pending) if sess is not None and sess.paused else None

    async def _python_result(self, c: Container, sess, out: ReplOutcome) -> ExecResult:
        res = ExecResult(
            stdout=out.stdout,
            stderr=out.stderr,
            return_code=out.return_code,
            elapsed=out.elapsed,
            state_lost=out.state_lost,
        )
        limit = sess.meta.get("limit")
        if out.status == "tool_calls":
            res.calls = out.calls
            res.text = "waiting for tool results"
            return res
        if out.status == "timeout":
            res.ok, res.error_code = False, "execution_time_exceeded"
            res.text = f"exceeded {limit:g} s; the Python process was restarted"
        elif out.status == "oom":
            res.ok, res.error_code = False, "unavailable"
            res.text = (
                f"killed: memory above {self.memory_bytes(c) // 2**20} MB; "
                "the Python process was restarted"
            )
        elif out.status == "overflow":
            res.ok, res.error_code = False, "output_file_too_large"
            res.text = "output exceeded 1 MiB; the Python process was restarted"
        elif out.status == "disk":
            res.ok, res.error_code = False, "output_file_too_large"
            res.text = (
                f"killed: container files above {MAX_CONTAINER_BYTES // 2**20} MB; "
                "the Python process was restarted"
            )
        elif out.status == "too_many_calls":
            res.ok, res.error_code = False, "too_many_requests"
            res.text = (
                "the code made too many tool calls (or one call was too large); "
                "the Python process was restarted"
            )
        elif out.status == "crashed":
            res.ok, res.error_code = False, "unavailable"
            res.text = "the Python process exited" + (
                f": {out.stderr.strip()[-300:]}" if out.stderr.strip() else ""
            )
        else:
            before = sess.meta.get("before") or {}
            res.changed = await asyncio.to_thread(cfiles.changed_since, c, before)
        logger.info(
            "code_exec_python container=%s status=%s rc=%s ms=%d out_bytes=%d changed=%d",
            c.id,
            out.status,
            out.return_code,
            out.elapsed * 1000,
            len(out.stdout) + len(out.stderr),
            len(res.changed),
        )
        res.text = res.text or model_text(res)
        return res

    def store_outputs(
        self, c: Container, entries: list
    ) -> tuple[list[dict], list[dict]]:
        """Copy files a cell created into the Files API (Anthropic returns them as file ids); ``(stored, refused)``."""
        from ..files_store import FileStoreError, get_store

        found: list[dict] = []
        refused: list[dict] = []
        for e in entries[:MAX_FILES_PER_CALL]:
            try:
                data = cfiles.read_file(c, e.rel, max_bytes=64 * 1024 * 1024)
                meta = get_store().put(
                    data,
                    os.path.basename(e.rel),
                    purpose="code_execution_output",
                    downloadable=True,
                    owner=c.owner,
                )
            except (cfiles.FileOpError, FileStoreError) as err:
                logger.warning("code_exec output not stored: %s", err)
                refused.append(
                    _refusal(os.path.basename(e.rel), getattr(e, "size", 0) or 0, err)
                )
                continue
            found.append({"file_id": meta["id"], "filename": os.path.basename(e.rel)})
        return found, refused

    # ── text editor (runs in the gateway, confined to the container) ─────────
    async def editor(self, c: Container, args: dict) -> ExecResult:
        t0 = time.monotonic()
        cmd = args.get("command") if isinstance(args, dict) else None
        p = sandbox_editor.resolve(
            c, args.get("path") if isinstance(args, dict) else None
        )
        if p is None or cmd not in ("view", "create", "str_replace"):
            return ExecResult(False, "invalid_tool_input", text="bad command or path")
        async with self._lock(c.id):
            r = await asyncio.to_thread(sandbox_editor.edit, p, cmd, args, str(c.path))
        r.elapsed = time.monotonic() - t0
        logger.info("code_exec_editor container=%s cmd=%s ok=%s", c.id, cmd, r.ok)
        return r


_executor: CodeExecutor | None = None


def get_executor() -> CodeExecutor:
    global _executor
    if _executor is None:
        _executor = CodeExecutor()
        on_delete(_executor.forget)
        on_busy(_executor.busy)
    return _executor
