"""What the replay keeps about a request that did not pass: the failure payload, never just "terminal event response.failed".

Pure Python (no server) so it unit-tests on CPU. `attach` is fail-closed: a non-passing request whose payload could not be
extracted gets one more problem saying so, so a failure is never recorded as a bare verdict.
"""

from __future__ import annotations

import json
from pathlib import Path

LOG_LINES = 40
LOG_CHARS = 6000
TEXT_CHARS = 2000


def log_size(log_path) -> int | None:
    """Bytes the server log holds now (the offset a request starts at), None when there is no readable log."""
    try:
        return Path(log_path).stat().st_size if log_path else None
    except OSError:
        return None


def log_tail(log_path, span=None) -> str | None:
    """What the server logged while one request ran (bytes `span` of its log); the last lines when no span is known;
    None when the replay has no readable log (--url without --server-log)."""
    if not log_path:
        return None
    try:
        data = Path(log_path).read_bytes()
    except OSError:
        return None
    if span and span[0] is not None and span[1] is not None and span[1] > span[0]:
        data = data[span[0] : span[1]]
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-LOG_LINES:])[
        -LOG_CHARS:
    ]


def _error_of(obj) -> object:
    """The error object of one wire event: response.failed carries it in response.error, an `error` event in error."""
    if not isinstance(obj, dict):
        return None
    resp = obj.get("response")
    if isinstance(resp, dict) and resp.get("error"):
        return resp["error"]
    return obj.get("error")


def payload(events, text: str) -> dict:
    """The failure payload of one response: the error objects of its stream (or the body) and the terminal event."""
    out: dict = {}
    errors = [e for _, d in events or [] if (e := _error_of(d))]
    if errors:
        out["errors"] = errors[:5]
    if events:
        out["terminal"] = json.dumps(events[-1][1], ensure_ascii=False)[:TEXT_CHARS]
        out["last_non_done"] = [
            n or (d.get("type") if isinstance(d, dict) else None) for n, d in events
        ][-6:]
    elif text:
        out["body"] = text[:TEXT_CHARS]
    return out


def attach(rec: dict, events, text: str, log_path=None, span=None) -> None:
    """Add `failure` to `rec` when the request did not pass (status -1 / non-2xx / problems), else leave it alone."""
    bad = (
        rec.get("status") == -1
        or not 200 <= int(rec.get("status") or 0) < 300
        and not rec.get("skipped")
        or bool(rec.get("problems"))
    )
    if not bad:
        return
    fail = payload(events, text)
    if rec.get("error"):
        fail["exception"] = rec["error"]
    tail = log_tail(log_path, span)
    fail["server_log"] = (
        tail
        if tail is not None
        else "unavailable: no server log given (--url without --server-log) or it is unreadable"
    )
    rec["failure"] = fail
    if not (fail.get("errors") or fail.get("body") or fail.get("exception")):
        rec["problems"] = [
            *rec.get("problems", []),
            "failure payload not recorded (no error object, body or exception)",
        ]
