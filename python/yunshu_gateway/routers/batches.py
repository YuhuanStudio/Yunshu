"""Batch APIs: OpenAI ``/v1/batches`` and Anthropic ``/v1/messages/batches``.

A single background worker drains queued batches one request at a time by
calling this same server over loopback HTTP, so auth, model routing, prefix
cache and tools behave exactly as on the normal routes. The lines are background
requests: they run only while nobody else is being served. Batch state lives in
the file store, so unfinished batches resume after a restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import time
from typing import Any, cast

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from yunshu_engine import settings

from ..anthropic_version import is_strict, validate_request_body
from ..auth_guard import actor as _actor
from ..files_store import FileStore, FileStoreError, get_store, new_id
from ..ownership import may_access
from ..request_class import BACKGROUND, retry_delay
from ..security import outward
from ..x_yunshu import cancel_by_id
from ._api_common import auth, error_response, iso, paginate_ids

logger = logging.getLogger(__name__)
router = APIRouter(tags=["batches"])

OPENAI_ENDPOINTS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
)
MAX_OPENAI_LINES = 50_000
MAX_ANTHROPIC_REQUESTS = 100_000


def _cap(hard: int) -> int:
    """The protocol limit, lowered by YUNSHU_BATCH_MAX_ITEMS."""
    return min(hard, int(settings.get("YUNSHU_BATCH_MAX_ITEMS")))


WINDOW_SECONDS = 86_400
ACTIVE = ("validating", "in_progress", "cancelling", "finalizing")
# Result files the store or the disk had no room for are tried again this often.
FINALIZE_RETRY_SECONDS = 30.0
_CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
# While serving is paused or a line waits to be retried, cancel and expiry are looked at this often.
PAUSE_POLL_SECONDS = 1.0
WATCH_SECONDS = 1.0
# a cancelled generation answers within one step; after this its request is dropped
CANCEL_GRACE_SECONDS = 10.0
# Outside a pause, a line that keeps getting 503 / 529 fails after this long: every try counts
# against the key's request quota and the batches behind it wait.
BUSY_GIVE_UP_SECONDS = 900.0


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


_INTERNAL_BASE = "http://yunshu.internal"


def _default_client(base_url: str, headers: dict[str, str]) -> httpx.AsyncClient:
    # In-process ASGI dispatch: the worker never follows the submitter's Host header, so its
    # credentials cannot be sent to another server.
    if runner.app is None:
        raise RuntimeError("batch runner has no app bound")
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=runner.app, client=outward.IN_PROCESS),
        base_url=base_url,
        headers=headers,
        timeout=settings.get("YUNSHU_BATCH_TIMEOUT") or None,
    )


class BatchJobRunner:
    def __init__(self) -> None:
        self.client_factory = _default_client
        self.app: Any = None
        self.autostart = True
        self.yield_seconds = 0.05
        self._task: asyncio.Task | None = None
        self._gc_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def ensure_started(self) -> None:
        if not self.autostart:
            return
        loop = asyncio.get_running_loop()
        if self._task is not None and not self._task.done() and self._loop is loop:
            if self._wake is not None:
                self._wake.set()
            return
        self._loop = loop
        self._wake = asyncio.Event()
        self._task = loop.create_task(self._run(), name="yunshu-batch-runner")
        self._gc_task = loop.create_task(self._gc_loop(), name="yunshu-batch-gc")

    async def stop(self) -> None:
        tasks = (self._task, self._gc_task)
        self._task = self._gc_task = None
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _gc_loop(self) -> None:
        while True:
            try:
                await asyncio.to_thread(get_store().gc)
            except Exception:
                logger.exception("batch cleanup error")
            await asyncio.sleep(600)

    async def _run(self) -> None:
        while True:
            try:
                bid = self.next_batch(get_store())
                if bid is None:
                    self._wake.clear()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._wake.wait(), 30)
                    continue
                await self.process(bid)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("batch runner error")
                await asyncio.sleep(1)

    @staticmethod
    def next_batch(store: FileStore) -> str | None:
        active = [
            r
            for api in ("openai", "anthropic")
            for r in store.list_batches(api)
            if r["status"] in ACTIVE and r.get("retry_at", 0) <= time.time()
        ]
        if not active:
            return None
        return min(active, key=lambda r: (r["created_at"], r["id"]))["id"]

    def paused(self) -> bool:
        """Whether serving is paused for maintenance: no line is started then."""
        registry = getattr(getattr(self.app, "state", None), "registry", None)
        manager = getattr(registry, "model_manager", None)
        return isinstance(getattr(manager, "paused", None), dict)

    async def _wait(self, store: FileStore, rec: dict, seconds: float) -> bool:
        """Sleep ``seconds``; False once the batch is cancelled, expired or gone."""
        end = time.monotonic() + seconds
        while True:
            cur = store.load_batch(rec["id"])
            if cur is None or cur["status"] == "cancelling":
                return False
            if time.time() >= rec["expires_at"]:
                return False
            left = end - time.monotonic()
            await asyncio.sleep(max(min(left, PAUSE_POLL_SECONDS), 0))
            if left <= PAUSE_POLL_SECONDS:
                return True

    async def process_all(self) -> None:
        """Drain every queued batch (used by tests and on demand)."""
        store = get_store()
        while (bid := self.next_batch(store)) is not None:
            await self.process(bid)

    # -- one batch ---------------------------------------------------------
    async def process(self, bid: str) -> None:
        store = get_store()
        rec = store.load_batch(bid)
        if rec is None or rec["status"] not in ACTIVE:
            return
        lines = await asyncio.to_thread(store.read_lines, bid, "in")
        if len(lines) < rec["total"]:
            store.update_batch(
                bid,
                status="failed",
                failed_at=int(time.time()),
                errors={
                    "object": "list",
                    "data": [
                        {
                            "code": "invalid_input_file",
                            "message": "Batch input is missing or has fewer valid lines than expected.",
                        }
                    ],
                },
            )
            return
        done = {
            ln["custom_id"]
            for k in ("out", "err")
            for ln in await asyncio.to_thread(store.read_lines, bid, k)
        }
        if rec["status"] == "finalizing":  # interrupted while storing the results
            await self._end(store, rec, lines, rec.get("ending") or "completed")
            return
        # decided from the record as it is now: a cancel that arrived while the input was read stays a cancel (B-597)
        taken, _ = store.change_batch(
            bid,
            lambda cur: (
                None
                if cur["status"] == "cancelling"
                else {
                    "status": "in_progress",
                    "in_progress_at": cur.get("in_progress_at") or int(time.time()),
                }
            ),
        )
        rec = taken or rec
        headers = self._headers(rec)
        end = "completed"
        async with self.client_factory(_INTERNAL_BASE, headers) as client:
            for line in lines:
                if line["custom_id"] in done:
                    continue
                cur = store.load_batch(bid)
                if cur is None:
                    return  # deleted mid-run
                rec = cur
                if rec["status"] == "cancelling":
                    end = "cancelled"
                    break
                if time.time() >= rec["expires_at"]:
                    end = "expired"
                    break
                await self._run_one(store, rec, client, line)
                await asyncio.sleep(self.yield_seconds)
        await self._end(store, rec, lines, end)

    async def _end(
        self, store: FileStore, rec: dict, lines: list[dict], end: str
    ) -> None:
        try:
            # file work per line: off the loop, a large batch would stall every stream
            await asyncio.to_thread(self._finalize, store, rec, lines, end)
        except (FileStoreError, OSError) as exc:
            # The answers stay on disk and the batch "finalizing" (which the runner and a restart
            # pick up again) until they are stored or the user cancels; other batches go on.
            logger.warning("batch %s: could not store its results: %s", rec["id"], exc)
            from yunshu_engine import fallbacks

            fallbacks.record("batch_output_refused", lambda exc=exc: str(exc))
            why = getattr(exc, "message", None) or str(exc)
            with contextlib.suppress(OSError):
                store.update_batch(
                    rec["id"],
                    retry_at=time.time() + FINALIZE_RETRY_SECONDS,
                    errors={
                        "object": "list",
                        "data": [
                            {
                                "code": getattr(exc, "code", None)
                                or "output_not_stored",
                                "message": f"The results are kept but could not be stored ({why}). "
                                "Free space (delete files) or cancel the batch.",
                            }
                        ],
                    },
                )

    @staticmethod
    def _headers(rec: dict[str, Any]) -> dict[str, str]:
        from yunshu_gateway.security.principal import (
            INTERNAL_HEADER,
            INTERNAL_KEY_HEADER,
            INTERNAL_SECRET,
        )

        h: dict[str, str] = dict(BACKGROUND)
        if rec.get("principal"):
            # Run as the submitting key: its scopes, quotas and token accounting.
            h[INTERNAL_HEADER] = INTERNAL_SECRET
            h[INTERNAL_KEY_HEADER] = rec["principal"]
        elif token := settings.get("YUNSHU_AUTH_TOKEN"):
            # A batch recorded before submitters were (or with auth off).
            h["Authorization"] = f"Bearer {token}"
            h["x-api-key"] = str(token)
        if rec.get("lan"):
            h[outward.HEADER] = "1"
        if rec["api"] == "anthropic":
            h["anthropic-version"] = "2023-06-01"
        return h

    async def _post(
        self, store: FileStore, rec: dict, client: httpx.AsyncClient, url: str, body
    ) -> httpx.Response | None:
        """Send one line. A line is background work and can be paused for hours, so the batch's end (cancelled, expired,
        deleted) is watched meanwhile: then the generation is cancelled, not only its request. None: ended that way."""
        rid = f"req_{secrets.token_hex(12)}"
        task = asyncio.create_task(
            client.post(url, json=body, headers={"X-Request-Id": rid})
        )
        try:
            while not (await asyncio.wait({task}, timeout=WATCH_SECONDS))[0]:
                if not await self._wait(store, rec, 0):
                    cancel_by_id(rid)
                    await asyncio.wait({task}, timeout=CANCEL_GRACE_SECONDS)
                    return None
            return task.result()
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _run_one(
        self, store: FileStore, rec: dict, client: httpx.AsyncClient, line: dict
    ) -> None:
        cid = line["custom_id"]
        body = dict(line["body"])
        body["stream"] = False
        status = 0
        request_id = None
        payload: Any = None
        exc_msg = None
        try:
            busy_since = None
            while True:
                if self.paused():
                    busy_since = None
                    if not await self._wait(store, rec, PAUSE_POLL_SECONDS):
                        return  # left unrun: _finalize marks it cancelled or expired
                    continue
                if (
                    resp := await self._post(store, rec, client, line["url"], body)
                ) is None:
                    return
                if (delay := retry_delay(resp)) is None:
                    break
                if resp.status_code != 429 and not self.paused():
                    busy_since = busy_since or time.monotonic()
                    if time.monotonic() - busy_since >= BUSY_GIVE_UP_SECONDS:
                        break
                if not await self._wait(store, rec, delay):
                    return
            status = resp.status_code
            request_id = resp.headers.get("x-request-id")
            try:
                payload = resp.json()
            except ValueError:
                payload = {"error": {"message": resp.text[:2000]}}
        except Exception as exc:  # transport failure
            exc_msg = f"{type(exc).__name__}: {exc}"
        request_id = request_id or f"req_{secrets.token_hex(12)}"
        ok = exc_msg is None and 200 <= status < 300
        c = rec["counts"]
        if rec["api"] == "openai":
            out = {
                "id": new_id("batch_req"),
                "custom_id": cid,
                "response": None
                if exc_msg
                else {"status_code": status, "request_id": request_id, "body": payload},
                "error": {"code": "request_failed", "message": exc_msg}
                if exc_msg
                else None,
            }
        else:
            if ok:
                if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                    payload["usage"]["service_tier"] = "batch"
                result = {"type": "succeeded", "message": payload}
            else:
                err = (
                    payload
                    if isinstance(payload, dict) and payload.get("type") == "error"
                    else None
                )
                if err is None:
                    detail = (
                        payload.get("error", payload)
                        if isinstance(payload, dict)
                        else payload
                    )
                    msg = (
                        detail.get("message")
                        if isinstance(detail, dict)
                        else str(detail)
                    )
                    err = {
                        "type": "error",
                        "error": {
                            "type": "api_error"
                            if status >= 500 or exc_msg
                            else "invalid_request_error",
                            "message": exc_msg or msg or f"HTTP {status}",
                        },
                    }
                result = {"type": "errored", "error": err}
            out = {"custom_id": cid, "result": result}
        kind = "out" if (ok or rec["api"] == "anthropic") else "err"
        if not await self._write_answer(store, rec, kind, out):
            return
        c["succeeded" if ok else "errored"] += 1
        with contextlib.suppress(OSError):  # _finalize counts from the answers
            store.update_batch(rec["id"], counts=c)

    async def _write_answer(
        self, store: FileStore, rec: dict, kind: str, out: dict
    ) -> bool:
        """Append a finished answer, trying the write again for as long as it fails: the model
        ran and the key paid once. False when the batch was deleted or cancelled meanwhile."""
        warned = False
        while True:
            try:
                store.append_line(rec["id"], kind, out)
                return True
            except OSError as exc:
                if not warned:
                    warned = True
                    logger.warning(
                        "batch %s: cannot write an answer: %s", rec["id"], exc
                    )
                await asyncio.sleep(FINALIZE_RETRY_SECONDS)
            with contextlib.suppress(OSError):
                # written after all (the sync failed): appending again would double it
                cid = out["custom_id"]
                if any(
                    x.get("custom_id") == cid
                    for x in await asyncio.to_thread(store.read_lines, rec["id"], kind)
                ):
                    return True
            cur = store.load_batch(rec["id"])
            if cur is None or cur["status"] == "cancelling":
                return False

    @staticmethod
    def _counted(store: FileStore, rec: dict) -> dict[str, int]:
        c = dict.fromkeys(("succeeded", "errored", "canceled", "expired"), 0)
        if rec["api"] == "anthropic":
            for ln in store.read_lines(rec["id"], "out"):
                c[ln["result"]["type"]] += 1
        else:
            c["succeeded"] = len(store.read_lines(rec["id"], "out"))
            c["errored"] = len(store.read_lines(rec["id"], "err"))
        return c

    def _finalize(
        self, store: FileStore, rec: dict, lines: list[dict], end: str
    ) -> None:
        now = int(time.time())
        c = rec["counts"] = BatchJobRunner._counted(store, rec)
        if rec["api"] == "anthropic":
            done = {ln["custom_id"] for ln in store.read_lines(rec["id"], "out")}
            kind = {"cancelled": "canceled", "expired": "expired"}.get(end)
            for ln in lines:
                if ln["custom_id"] not in done and kind:
                    store.append_line(
                        rec["id"],
                        "out",
                        {"custom_id": ln["custom_id"], "result": {"type": kind}},
                    )
                    c[kind] += 1
                    store.update_batch(rec["id"], counts=c)
        else:
            rec["finalizing_at"] = now
            store.change_batch(
                rec["id"],
                _unless_given_up(status="finalizing", finalizing_at=now, ending=end),
            )
            for kind, key in (("out", "output_file_id"), ("err", "error_file_id")):
                data = store.batch_file(rec["id"], kind)
                if data.exists() and data.stat().st_size and not rec.get(key):
                    rec[key] = store.put(
                        data.read_bytes(),
                        f"{rec['id']}_{'output' if kind == 'out' else 'error'}.jsonl",
                        "batch_output" if kind == "out" else "batch_error",
                        "application/x-jsonl",
                        owner=rec.get("owner") or "",
                    )["id"]
                    store.update_batch(rec["id"], **{key: rec[key]})
        ts_key = {
            "completed": "completed_at",
            "cancelled": "cancelled_at",
            "expired": "expired_at",
        }[end]
        _, written = store.change_batch(
            rec["id"],
            _unless_given_up(
                counts=c,
                status=end,
                errors=None,
                retry_at=0,
                **{ts_key: now},
                **{
                    k: rec[k]
                    for k in ("output_file_id", "error_file_id", "finalizing_at")
                    if k in rec
                },
            ),
        )
        if not written:
            return
        if rec["api"] == "openai":  # the results are files now
            for kind in ("in", "out", "err"):
                store.batch_file(rec["id"], kind).unlink(missing_ok=True)


runner = BatchJobRunner()


def start_runner(app: Any = None) -> None:
    """Called from the gateway lifespan: resume unfinished batches."""
    if app is not None:
        runner.app = app
    try:
        runner.ensure_started()  # also runs periodic expiration when no batch is active
        # any unfinished one, also one still inside its retry wait (next_batch skips those)
        if any(
            r["status"] in ACTIVE
            for api in ("openai", "anthropic")
            for r in get_store().list_batches(api)
        ):
            runner.ensure_started()
    except Exception:
        logger.warning("could not resume batches", exc_info=True)


async def stop_runner() -> None:
    await runner.stop()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _base(request: Request) -> str:
    return f"{request.url.scheme}://{request.url.netloc}"


def _submitter(request: Request) -> str | None:
    """The key id the batch's lines run as (the static token by its name); None with
    auth off."""
    principal = getattr(getattr(request, "state", None), "principal", None)
    if principal is None:
        return None
    return cast("str | None", principal.key_id or principal.name)


def _owner(request) -> str:
    return _actor(request)[0] if request is not None else ""


def _mine(request: Request, rec: dict[str, Any]) -> bool:
    """The one ownership rule; a batch recorded without an owner stays open."""
    return may_access(rec.get("owner"), *_actor(request))


def _new_record(api: str, prefix: str, request: Request, total: int) -> dict[str, Any]:
    now = int(time.time())
    return {
        "id": new_id(prefix),
        "api": api,
        "principal": _submitter(request),
        "status": "validating",
        "created_at": now,
        "expires_at": now + WINDOW_SECONDS,
        "in_progress_at": None,
        "finalizing_at": None,
        "completed_at": None,
        "failed_at": None,
        "expired_at": None,
        "cancelling_at": None,
        "cancelled_at": None,
        "errors": None,
        "output_file_id": None,
        "error_file_id": None,
        "owner": _owner(request),
        **({"lan": True} if outward.forward_headers() else {}),
        "metadata": None,
        "total": total,
        "counts": {"succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
    }


def _write_input(store: FileStore, rec: dict, lines: list[dict]) -> None:
    store.write_batch_input(
        rec["id"],
        b"".join(json.dumps(x, separators=(",", ":")).encode() + b"\n" for x in lines),
    )


def _link_input(store: FileStore, rec: dict, fid: str, lines: list[dict]) -> None:
    try:
        os.link(store.blob_path(fid), store.batch_file(rec["id"], "in"))
    except OSError:
        _write_input(store, rec, lines)


async def _json_body(request: Request, anthropic: bool):
    try:
        body = await request.json()
    except Exception:
        return None, error_response(
            request, 400, "Request body must be valid JSON", anthropic=anthropic
        )
    if not isinstance(body, dict):
        return None, error_response(
            request, 400, "Request body must be a JSON object", anthropic=anthropic
        )
    return body, None


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def openai_batch(rec: dict[str, Any]) -> dict[str, Any]:
    c = rec["counts"]
    return {
        "id": rec["id"],
        "object": "batch",
        "endpoint": rec["endpoint"],
        "errors": rec["errors"],
        "input_file_id": rec["input_file_id"],
        "completion_window": "24h",
        "status": rec["status"],
        "output_file_id": rec["output_file_id"],
        "error_file_id": rec["error_file_id"],
        "created_at": rec["created_at"],
        "in_progress_at": rec["in_progress_at"],
        "expires_at": rec["expires_at"],
        "finalizing_at": rec["finalizing_at"],
        "completed_at": rec["completed_at"],
        "failed_at": rec["failed_at"],
        "expired_at": rec["expired_at"],
        "cancelling_at": rec["cancelling_at"],
        "cancelled_at": rec["cancelled_at"],
        "request_counts": {
            "total": rec["total"],
            "completed": c["succeeded"],
            "failed": c["errored"],
        },
        "metadata": rec["metadata"],
    }


def _validate_openai_input(raw: bytes, endpoint: str) -> tuple[list[dict], list[dict]]:
    lines: list[dict] = []
    errors: list[dict] = []
    seen: set[str] = set()

    def bad(n: int, code: str, msg: str, param: str | None = None) -> None:
        if len(errors) < 20:
            errors.append({"code": code, "message": msg, "param": param, "line": n})

    n = 0
    for n, raw_line in enumerate(raw.split(b"\n"), 1):
        try:
            text = raw_line.decode("utf-8")
        except UnicodeDecodeError:
            bad(n, "invalid_utf8", "This line is not valid UTF-8.")
            continue
        if not text.strip():
            continue
        if len(lines) >= (limit := _cap(MAX_OPENAI_LINES)):
            bad(
                n,
                "batch_request_limit_exceeded",
                f"Batches are limited to {limit} requests",
            )
            break
        try:
            obj = json.loads(text)
        except ValueError:
            bad(n, "invalid_json_line", "This line is not parseable as valid JSON.")
            continue
        if not isinstance(obj, dict):
            bad(n, "invalid_request", "Each line must be a JSON object.")
            continue
        cid = obj.get("custom_id")
        if not isinstance(cid, str) or not cid:
            bad(n, "missing_custom_id", "Missing required 'custom_id'.", "custom_id")
            continue
        if cid in seen:
            bad(n, "duplicate_custom_id", f"Duplicate custom_id: {cid}", "custom_id")
            continue
        seen.add(cid)
        if obj.get("method") != "POST":
            bad(n, "invalid_method", "The 'method' must be POST.", "method")
        if obj.get("url") != endpoint:
            bad(
                n,
                "invalid_url",
                f"The 'url' must match the batch endpoint {endpoint}.",
                "url",
            )
        body = obj.get("body")
        if not isinstance(body, dict):
            bad(n, "invalid_request", "The 'body' must be a JSON object.", "body")
        elif body.get("stream"):
            bad(
                n,
                "invalid_request",
                "Streaming is not supported in batches.",
                "body.stream",
            )
        lines.append(
            {"custom_id": cid, "method": "POST", "url": endpoint, "body": body}
        )
    if not lines and not errors:
        bad(0, "empty_file", "The input file is empty.")
    return lines, errors


@router.post("/batches")
async def create_batch(request: Request):
    if (r := auth(request, False)) is not None:
        return r
    body, err = await _json_body(request, False)
    if err:
        return err
    store = get_store()
    fid, endpoint = body.get("input_file_id"), body.get("endpoint")
    if not isinstance(fid, str) or not fid:
        return error_response(
            request,
            400,
            "'input_file_id' is required",
            "missing_required_parameter",
            "input_file_id",
            False,
        )
    if endpoint not in OPENAI_ENDPOINTS:
        return error_response(
            request,
            400,
            f"'endpoint' must be one of {', '.join(OPENAI_ENDPOINTS)}",
            "invalid_value",
            "endpoint",
            False,
        )
    if body.get("completion_window") != "24h":
        return error_response(
            request,
            400,
            "'completion_window' must be '24h'",
            "invalid_value",
            "completion_window",
            False,
        )
    meta_in = body.get("metadata")
    if meta_in is not None and (
        not isinstance(meta_in, dict)
        or len(meta_in) > 16
        or any(not isinstance(v, str) for v in meta_in.values())
    ):
        return error_response(
            request,
            400,
            "'metadata' must be an object of up to 16 string values",
            "invalid_value",
            "metadata",
            False,
        )
    try:
        info = store.get_meta_for(fid, *_actor(request))
        if info["purpose"] != "batch":
            return error_response(
                request,
                400,
                f"File '{fid}' has purpose '{info['purpose']}', expected 'batch'",
                "invalid_value",
                "input_file_id",
                False,
            )
        raw = await asyncio.to_thread(store.read, fid)
    except FileStoreError as exc:
        return error_response(
            request, 400, exc.message, exc.code, "input_file_id", False
        )
    lines, errors = await asyncio.to_thread(_validate_openai_input, raw, endpoint)
    rec = _new_record("openai", "batch", request, len(lines))
    rec.update(endpoint=endpoint, input_file_id=info["id"], metadata=meta_in)
    if errors:
        rec.update(
            status="failed",
            failed_at=int(time.time()),
            errors={"object": "list", "data": errors},
        )
        store.save_batch(rec)
        return openai_batch(rec)
    try:
        await asyncio.to_thread(_link_input, store, rec, fid, lines)
    except FileStoreError as exc:
        return error_response(
            request, exc.status, exc.message, exc.code, anthropic=False
        )
    store.save_batch(rec)
    runner.app = request.app
    runner.ensure_started()
    return openai_batch(rec)


def _openai_get(store: FileStore, bid: str, request: Request) -> dict | None:
    try:
        rec = store.load_batch(normalize_batch(bid))
    except FileStoreError:
        return None
    return rec if rec and rec["api"] == "openai" and _mine(request, rec) else None


def _unless_given_up(**fields: Any):
    """A change for ``change_batch`` that a user's cancel of a blocked batch overrides."""
    return lambda rec: None if rec.get("status") == "cancelled" else fields


def _cancel_fields(rec: dict[str, Any]) -> dict[str, Any] | None:
    """What a cancel changes, from the record as it is now; None when nothing."""
    now = int(time.time())
    if rec["status"] in ("validating", "in_progress"):
        return {"status": "cancelling", "cancelling_at": now}
    if rec["status"] == "finalizing" and rec.get("errors"):
        # given up on storing the results
        return {"status": "cancelled", "cancelling_at": now, "cancelled_at": now}
    return None


def normalize_batch(bid: str) -> str:
    return bid.replace("batch-", "batch_", 1) if bid.startswith("batch-") else bid


@router.get("/batches/{batch_id}")
async def retrieve_batch(batch_id: str, request: Request):
    if (r := auth(request, False)) is not None:
        return r
    rec = _openai_get(get_store(), batch_id, request)
    if rec is None:
        return error_response(
            request,
            404,
            f"No batch found with id '{batch_id}'.",
            "batch_not_found",
            anthropic=False,
        )
    return openai_batch(rec)


@router.post("/batches/{batch_id}/cancel")
async def cancel_batch(batch_id: str, request: Request):
    if (r := auth(request, False)) is not None:
        return r
    store = get_store()
    rec = _openai_get(store, batch_id, request)
    if rec is None:
        return error_response(
            request,
            404,
            f"No batch found with id '{batch_id}'.",
            "batch_not_found",
            anthropic=False,
        )
    rec, written = store.change_batch(rec["id"], _cancel_fields)
    if rec is None:
        return error_response(
            request,
            404,
            f"No batch found with id '{batch_id}'.",
            "batch_not_found",
            anthropic=False,
        )
    if written and rec["status"] == "cancelling":
        runner.app = request.app
        runner.ensure_started()
    elif not written and rec["status"] != "cancelling":
        return error_response(
            request,
            409,
            f"Cannot cancel a batch with status '{rec['status']}'.",
            "invalid_state",
            anthropic=False,
        )
    return openai_batch(rec)


@router.get("/batches")
async def list_batches(request: Request):
    if (r := auth(request, False)) is not None:
        return r
    try:
        limit = int(request.query_params.get("limit", 20))
        if not 1 <= limit <= 100:
            raise ValueError
    except ValueError:
        return error_response(
            request,
            400,
            "'limit' must be an integer between 1 and 100",
            param="limit",
            anthropic=False,
        )
    after = request.query_params.get("after")
    page, more = paginate_ids(
        [r for r in get_store().list_batches("openai") if _mine(request, r)],
        limit,
        normalize_batch(after) if after else None,
    )
    data = [openai_batch(x) for x in page]
    return {
        "object": "list",
        "data": data,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
        "has_more": more,
    }


# ---------------------------------------------------------------------------
# Anthropic Message Batches
# ---------------------------------------------------------------------------


def anthropic_batch(rec: dict[str, Any], request: Request) -> dict[str, Any]:
    c = rec["counts"]
    ended = rec["status"] not in ACTIVE
    end_ts = next(
        (
            rec[k]
            for k in ("completed_at", "cancelled_at", "expired_at", "failed_at")
            if rec.get(k)
        ),
        None,
    )
    processing = 0 if ended else max(0, rec["total"] - sum(c.values()))
    return {
        "id": rec["id"],
        "type": "message_batch",
        "processing_status": "ended"
        if ended
        else ("canceling" if rec["status"] == "cancelling" else "in_progress"),
        "request_counts": {
            "processing": processing,
            "succeeded": c["succeeded"],
            "errored": c["errored"],
            "canceled": c["canceled"],
            "expired": c["expired"],
        },
        "ended_at": iso(end_ts) if ended and end_ts else None,
        "created_at": iso(rec["created_at"]),
        "expires_at": iso(rec["expires_at"]),
        "cancel_initiated_at": iso(rec["cancelling_at"])
        if rec.get("cancelling_at")
        else None,
        "results_url": f"{_base(request)}/v1/messages/batches/{rec['id']}/results"
        if ended
        else None,
    }


def _anth_get(store: FileStore, bid: str, request: Request) -> dict | None:
    try:
        rec = store.load_batch(bid)
    except FileStoreError:
        return None
    return rec if rec and rec["api"] == "anthropic" and _mine(request, rec) else None


def _aerr(request: Request, status: int, message: str) -> JSONResponse:
    return error_response(request, status, message, anthropic=True)


@router.post("/messages/batches")
async def create_message_batch(request: Request):
    if (r := auth(request, True)) is not None:
        return r
    body, err = await _json_body(request, True)
    if err:
        return err
    reqs = body.get("requests")
    if not isinstance(reqs, list) or not reqs:
        return _aerr(request, 400, "requests: must be a non-empty list")
    if len(reqs) > (limit := _cap(MAX_ANTHROPIC_REQUESTS)):
        return _aerr(
            request,
            413,
            f"requests: a batch may hold at most {limit} requests",
        )
    lines, seen = [], set()
    for i, item in enumerate(reqs):
        cid = item.get("custom_id") if isinstance(item, dict) else None
        params = item.get("params") if isinstance(item, dict) else None
        if not isinstance(cid, str) or not _CUSTOM_ID_RE.match(cid):
            return _aerr(
                request,
                400,
                f"requests.{i}.custom_id: must match ^[a-zA-Z0-9_-]{{1,64}}$",
            )
        if cid in seen:
            return _aerr(
                request, 400, f"requests.{i}.custom_id: duplicate custom_id '{cid}'"
            )
        seen.add(cid)
        if not isinstance(params, dict):
            return _aerr(request, 400, f"requests.{i}.params: Field required")
        for key in ("model", "max_tokens", "messages"):
            if key not in params:
                return _aerr(request, 400, f"requests.{i}.params.{key}: Field required")
        if is_strict(request.headers.get("anthropic-version")) and (
            bad := validate_request_body(params, f"requests.{i}.params.")
        ):
            return _aerr(request, 400, bad)
        lines.append(
            {"custom_id": cid, "method": "POST", "url": "/v1/messages", "body": params}
        )
    store = get_store()
    rec = _new_record("anthropic", "msgbatch", request, len(lines))
    rec["status"] = "in_progress"
    try:
        await asyncio.to_thread(_write_input, store, rec, lines)
    except FileStoreError as exc:
        return _aerr(request, exc.status, exc.message)
    store.save_batch(rec)
    runner.app = request.app
    runner.ensure_started()
    return anthropic_batch(rec, request)


@router.get("/messages/batches")
async def list_message_batches(request: Request):
    if (r := auth(request, True)) is not None:
        return r
    q = request.query_params
    try:
        limit = int(q.get("limit", 20))
        if not 1 <= limit <= 1000:
            raise ValueError
    except ValueError:
        return _aerr(request, 400, "limit: must be an integer between 1 and 1000")
    page, more = paginate_ids(
        [r for r in get_store().list_batches("anthropic") if _mine(request, r)],
        limit,
        q.get("after_id"),
        q.get("before_id"),
    )
    data = [anthropic_batch(x, request) for x in page]
    return {
        "data": data,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
        "has_more": more,
    }


@router.get("/messages/batches/{batch_id}")
async def retrieve_message_batch(batch_id: str, request: Request):
    if (r := auth(request, True)) is not None:
        return r
    rec = _anth_get(get_store(), batch_id, request)
    if rec is None:
        return _aerr(request, 404, f"Message batch {batch_id} not found")
    return anthropic_batch(rec, request)


@router.post("/messages/batches/{batch_id}/cancel")
async def cancel_message_batch(batch_id: str, request: Request):
    if (r := auth(request, True)) is not None:
        return r
    store = get_store()
    rec = _anth_get(store, batch_id, request)
    if rec is None:
        return _aerr(request, 404, f"Message batch {batch_id} not found")
    rec, written = store.change_batch(rec["id"], _cancel_fields)
    if rec is None:
        return _aerr(request, 404, f"Message batch {batch_id} not found")
    if written:
        runner.app = request.app
        runner.ensure_started()
    elif rec["status"] != "cancelling":
        return _aerr(request, 400, "Cannot cancel a batch that has already ended")
    return anthropic_batch(rec, request)


@router.delete("/messages/batches/{batch_id}")
async def delete_message_batch(batch_id: str, request: Request):
    if (r := auth(request, True)) is not None:
        return r
    store = get_store()
    rec = _anth_get(store, batch_id, request)
    if rec is None:
        return _aerr(request, 404, f"Message batch {batch_id} not found")
    if rec["status"] in ACTIVE:
        return _aerr(
            request,
            400,
            "Cannot delete a batch that is still processing; cancel it first",
        )
    store.delete_batch(rec["id"])
    return {"id": rec["id"], "type": "message_batch_deleted"}


@router.get("/messages/batches/{batch_id}/results")
async def message_batch_results(batch_id: str, request: Request):
    if (r := auth(request, True)) is not None:
        return r
    store = get_store()
    rec = _anth_get(store, batch_id, request)
    if rec is None:
        return _aerr(request, 404, f"Message batch {batch_id} not found")
    if rec["status"] in ACTIVE:
        return _aerr(
            request, 409, "Results are available only after the batch has ended"
        )
    p = store.batch_file(rec["id"], "out")
    if not p.exists():
        p.write_bytes(b"")
    return FileResponse(p, media_type="application/x-jsonl")
