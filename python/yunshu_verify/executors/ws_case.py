"""``ws_case``: a WebSocket conversation with declared expectations, in-process or against a served model.

    step = [
      {connect = "/v1/realtime?model=${model}", expect = [{json = "accepted", eq = true}]},
      {recv = {until = "session.created"}, within = 30, expect = [{json = "last_type", eq = "session.created"}]},
      {send = {type = "session.update", session = {type = "realtime"}}, expect = [{json = "sent", eq = true}]},
      {send_raw = "{not json", expect = [{json = "sent", eq = true}]},
      {recv = {count = 1}, expect = [{json = "last_type", eq = "error"}]},
      {recv = {until = ["response.done"]}, within = 120, save = {rid = "last.response.id"}, expect = [...]},
      {close = true, expect = [{json = "closed", eq = true}]},
    ]

An ``http`` step (``{http = {method, path, json, auth}, retry_409 = seconds}``) calls the server between socket steps (unload a model, then
lazy-load it through the socket); its record is ``{http_status, body, elapsed_s}`` and ``{status = n}`` judges the HTTP status.

Each step is one of ``connect`` (a path, with ``headers``), ``send`` (a JSON object), ``send_raw`` (a string), ``recv``
(``until`` one event type or a list of them, or ``count`` events) and ``close``; every step has an expectation, and
the first step is a ``connect``. The expectations are judged on the step's record: ``{accepted, close_code, http_status}``
for a connect, ``{sent}`` for a send, ``{events, types, last, last_type, count}`` for a recv and ``{closed}`` for a close.

A socket the server closes before the awaited event is a FAIL that names the close code and the events seen so far; a
handshake the server refuses is ``accepted = false`` (an expectation can assert the refusal). No event within
``within`` seconds is a FAIL. A transport that cannot be reached at all is an INFRA error (not a pass).

The in-process app (Starlette ``TestClient``) and a served model (the ``websockets`` sync client, the one ``route_checks``
uses) are both supported; the same steps run against either.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Any, cast

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from .http_case import _sub

ACTIONS = ("connect", "send", "send_raw", "recv", "close", "http")
STEP_KEYS = {
    "connect",
    "send",
    "send_raw",
    "recv",
    "close",
    "http",
    "headers",
    "retry_409",
    "wait",
    "within",
    "expect",
    "save",
}
RECV_KEYS = {"until", "count"}
CLOSED_NAMES = {
    "WebSocketDisconnect",
    "ConnectionClosed",
    "ConnectionClosedOK",
    "ConnectionClosedError",
}
DEFAULT_WITHIN = 60.0


def validate(cell: Cell) -> None:
    steps = cell.params.get("step")
    if not steps or not isinstance(steps, list):
        raise ValueError("ws_case needs a non-empty `step` list")
    for n, st in enumerate(steps):
        where = f"step {n}"
        if not isinstance(st, dict):
            raise ValueError(f"{where}: a step is a table")
        if set(st) - STEP_KEYS:
            raise ValueError(f"{where}: unknown keys {sorted(set(st) - STEP_KEYS)}")
        acts = [a for a in ACTIONS if a in st]
        if len(acts) != 1:
            raise ValueError(f"{where}: a step has exactly one action of {ACTIONS}")
        if n == 0 and acts[0] not in ("connect", "http"):
            raise ValueError(
                "the first step of a ws_case is a connect (or an http step that prepares the server)"
            )
        if acts[0] == "http":
            h = st["http"]
            if (
                not isinstance(h, dict)
                or not str(h.get("path", "")).startswith("/")
                or h.get("method") not in ("GET", "POST", "DELETE")
            ):
                raise ValueError(
                    f'{where}: http takes {{method = GET|POST|DELETE, path = "/...", json = {{...}}}}'
                )
        if acts[0] == "connect" and not str(st["connect"]).startswith("/"):
            raise ValueError(f"{where}: connect takes a path that starts with /")
        if acts[0] == "send" and not isinstance(st["send"], dict):
            raise ValueError(
                f"{where}: send takes a JSON object (use send_raw for a string)"
            )
        if acts[0] == "send_raw" and not isinstance(st["send_raw"], str):
            raise ValueError(f"{where}: send_raw takes a string")
        if acts[0] == "recv":
            spec = st["recv"]
            if not isinstance(spec, dict) or set(spec) - RECV_KEYS or len(spec) != 1:
                raise ValueError(
                    f"{where}: recv takes exactly one of {sorted(RECV_KEYS)}"
                )
            if "until" in spec:
                until = spec["until"]
                ok = (isinstance(until, str) and until) or (
                    isinstance(until, list)
                    and until
                    and all(isinstance(x, str) for x in until)
                )
                if not ok:
                    raise ValueError(
                        f"{where}: recv.until is an event type or a non-empty list of them"
                    )
            elif not (
                isinstance(spec["count"], int)
                and not isinstance(spec["count"], bool)
                and spec["count"] >= 1
            ):
                raise ValueError(f"{where}: recv.count is an integer >= 1")
        if "within" in st and (
            not isinstance(st["within"], (int, float))
            or isinstance(st["within"], bool)
            or st["within"] <= 0
        ):
            raise ValueError(f"{where}: within is a number of seconds > 0")
        if not st.get("expect"):
            raise ValueError(f"{where}: a step without an expectation proves nothing")
        for e in st["expect"]:
            ex.validate(e, where)


# ── sockets ────────────────────────────────────────────────────────────────────────────


class _ClosedError(Exception):
    """The server closed the socket (used by the stand-in transports in tests)."""


def _is_closed(exc: BaseException) -> bool:
    return type(exc).__name__ in CLOSED_NAMES or isinstance(exc, _ClosedError)


def _status_of(exc: BaseException) -> int | None:
    """The HTTP status of a refused handshake (websockets ``InvalidStatus`` or Starlette's denial response)."""
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None) if resp is not None else None
    if code is None:
        code = getattr(exc, "status_code", None)
    return int(code) if isinstance(code, int) else None


def _ws_url(base: str, path: str) -> str:
    """``http://host:port`` plus a path becomes ``ws://host:port`` plus that path (``wss`` for ``https``)."""
    base = base.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return base + path


class _Sock:
    """One open socket: the in-process TestClient session or a ``websockets`` sync connection."""

    def __init__(self, raw: Any, kind: str, cm: Any = None):
        self.raw, self.kind, self.cm = raw, kind, cm
        self.open = True
        self._pending: queue.Queue | None = (
            None  # a test-side receive that a timed-out wait left running
        )

    def send(self, text: str) -> None:
        if self.kind == "test":
            self.raw.send_text(text)
        else:
            self.raw.send(text)

    def recv(self, timeout: float) -> str:
        if self.kind != "test":
            return cast("str", self.raw.recv(timeout=timeout))
        # Starlette's receive has no timeout: a daemon thread waits for the frame (a daemon, so a receive that never
        # returns cannot hold the process at exit); a timed-out wait keeps its pending receive for the next call
        if self._pending is None:
            box: queue.Queue = queue.Queue(maxsize=1)

            def _receive() -> None:
                try:
                    box.put(("frame", self.raw.receive_text()))
                except BaseException as exc:  # noqa: BLE001 - handed to the caller, which judges it
                    box.put(("error", exc))

            threading.Thread(target=_receive, name="ws_case-recv", daemon=True).start()
            self._pending = box
        try:
            kind, value = self._pending.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        self._pending = None
        if kind == "error":
            raise value
        return cast("str", value)

    def close(self) -> None:
        if not self.open:
            return
        self.open = False
        try:
            if self.kind == "test":
                self.cm.__exit__(None, None, None)
            else:
                self.raw.close()
        except Exception:  # noqa: BLE001 - a socket already closed by the server is not an error here
            pass


def _auth_headers(client: Any) -> dict[str, str]:
    h = getattr(client, "headers", None) or {}
    return {k: v for k, v in dict(h).items() if k.lower() == "authorization"}


def _connect(ctx: Ctx, path: str, headers: dict) -> tuple[dict, _Sock | None]:
    """Open the socket. A refused handshake is a record with ``accepted = false``; an unreachable server raises (INFRA)."""
    hdrs = {**_auth_headers(ctx.client), **headers}
    if hasattr(ctx.client, "websocket_connect"):  # the in-process app
        cm = ctx.client.websocket_connect(path, headers=hdrs)
        try:
            ws = cm.__enter__()
        except Exception as exc:  # noqa: BLE001 - a refusal is judged by the cell, anything else re-raised
            if not _is_closed(exc) and _status_of(exc) is None:
                raise
            code = getattr(exc, "code", None)
            return {
                "accepted": False,
                "close_code": code,
                "http_status": _status_of(exc),
            }, None
        return {"accepted": True, "close_code": None, "http_status": 101}, _Sock(
            ws, "test", cm
        )
    from websockets.exceptions import InvalidStatus  # noqa: PLC0415 - only the served path needs it
    from websockets.sync.client import connect  # noqa: PLC0415

    url = _ws_url(str(ctx.client.base_url), path)
    try:
        ws = connect(
            url,
            additional_headers=hdrs or None,
            open_timeout=30,
            close_timeout=10,
            max_size=None,
        )
    except InvalidStatus as exc:
        return {
            "accepted": False,
            "close_code": None,
            "http_status": _status_of(exc),
        }, None
    return {"accepted": True, "close_code": None, "http_status": 101}, _Sock(ws, "wire")


# ── steps ──────────────────────────────────────────────────────────────────────────────


def _event(raw: Any) -> dict:
    text = (
        raw.decode("utf-8", "replace")
        if isinstance(raw, (bytes, bytearray))
        else str(raw)
    )
    try:
        obj = json.loads(text)
    except ValueError:
        return {"type": None, "raw": text[:500]}
    return obj if isinstance(obj, dict) else {"type": None, "value": obj}


def _recv(sock: _Sock, spec: dict, within: float, label: str) -> dict:
    until = spec.get("until")
    want = [until] if isinstance(until, str) else list(until or [])
    count = spec.get("count")
    deadline = time.monotonic() + within
    events: list[dict] = []

    def seen() -> str:
        return (
            f"after {len(events)} events, types {[e.get('type') for e in events][-8:]}"
        )

    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            want_s = want or f"{count} events"
            raise Fail(f"{label}: no {want_s} within {within:g}s {seen()}")
        try:
            raw = sock.recv(left)
        except TimeoutError:
            continue  # the deadline check above reports it
        except Exception as exc:  # noqa: BLE001 - a close is a verdict; any other failure is the transport's
            if _is_closed(exc):
                raise Fail(
                    f"{label}: the server closed the websocket (code {getattr(exc, 'code', None)}) "
                    f"{seen()}, before {want or f'{count} events'}"
                ) from None
            raise
        ev = _event(raw)
        events.append(ev)
        if want and ev.get("type") in want:
            break
        if count and len(events) >= count:
            break
    return {
        "events": events,
        "types": [e.get("type") for e in events],
        "last": events[-1],
        "last_type": events[-1].get("type"),
        "count": len(events),
        "closed": False,
    }


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    saved: dict = dict(ctx.vars)
    sock: _Sock | None = None
    accepted: bool | None = None
    seen = []
    try:
        for n, st in enumerate(cell.params["step"]):
            action = next(a for a in ACTIONS if a in st)
            label = f"step {n} {action}"
            if action not in ("connect", "http") and sock is None:
                raise Fail(f"{label}: no open socket (the connect was refused)")
            status = 101 if sock is not None else 0
            if action == "connect":
                path = _sub(st["connect"], saved)
                label = f"step {n} connect {path}"
                rec, sock = _connect(ctx, path, _sub(st.get("headers", {}), saved))
                accepted = rec["accepted"]
                status = rec["http_status"] or 0
            elif action == "http":
                h = _sub(st["http"], saved)
                label = f"step {n} http {h['method']} {h['path']}"
                hdrs = (
                    {"Authorization": f"Bearer {saved['auth_token']}"}
                    if h.get("auth") == "token"
                    else {}
                )
                t_http = time.monotonic()
                deadline = t_http + float(st.get("retry_409", 0))
                wait = st.get(
                    "wait"
                )  # {field, op, value, within}: repeat until body.<field> <op> value (a poll of an active-generations count)
                wdead = time.monotonic() + float(wait["within"]) if wait else 0.0
                while True:  # a socket's model lease is released a few ms after its close: a 409 unload is retried
                    r = ctx.client.request(
                        h["method"],
                        h["path"],
                        json=h.get("json"),
                        headers=hdrs,
                        timeout=300,
                    )
                    try:
                        body = r.json()
                    except ValueError:
                        body = None
                    if wait and r.status_code == 200:
                        got = ex.lookup({"body": body}, "body." + wait["field"])
                        if got is not ex.MISSING and ex.OPS[wait["op"]](
                            got, wait["value"]
                        ):
                            break
                        if time.monotonic() >= wdead:
                            raise Fail(
                                f"{label}: body.{wait['field']} never became {wait['op']} {wait['value']} (last {got!r})"
                            )
                        time.sleep(0.5)
                        continue
                    if r.status_code != 409 or time.monotonic() >= deadline:
                        break
                    time.sleep(0.1)
                rec = {
                    "http_status": r.status_code,
                    "body": body,
                    "elapsed_s": round(time.monotonic() - t_http, 3),
                }
                status = r.status_code
            elif action == "send":
                cast("_Sock", sock).send(json.dumps(_sub(st["send"], saved)))
                rec = {"sent": True}
            elif action == "send_raw":
                cast("_Sock", sock).send(_sub(st["send_raw"], saved))
                rec = {"sent": True}
            elif action == "recv":
                rec = _recv(
                    cast("_Sock", sock),
                    st["recv"],
                    float(st.get("within", DEFAULT_WITHIN)),
                    label,
                )
            else:
                cast("_Sock", sock).close()
                rec = {"closed": True}
                sock = None
            text = json.dumps(rec, default=str)
            bad = [
                m
                for e in st["expect"]
                if (m := ex.check(_sub(e, saved), status, {}, rec, text))
            ]
            if bad:
                raise Fail(f"{label}: " + "; ".join(bad))
            for name, path in st.get("save", {}).items():
                got = ex.lookup(rec, path)
                if got is ex.MISSING:
                    raise Fail(f"{label}: cannot save {name}: json {path} is absent")
                saved[name] = got
            seen.append([action, status])
    finally:
        if sock is not None:
            sock.close()
    return Outcome(evidence={"steps": seen, "accepted": accepted})


register("ws_case", run, validate)
