"""``http_case``: a sequence of HTTP requests with declared expectations, against the in-process app or a server.

    step = [
      {method = "POST", path = "/v1/conversations", json = {}, expect = [{status = 200}], save = {cid = "id"}},
      {method = "GET",  path = "/v1/conversations/${cid}", expect = [{status = 200}, {json = "id", eq = "${cid}"}]},
    ]

Step keys: ``method path json data files params headers stream expect save``. ``${name}`` in any string takes a value
saved by an earlier step (a string that is only ``${name}`` keeps the value's type). ``stream = true`` reads server-sent events; the expectation body is then
``{"events": [...], "done": bool}``. A cell stops at its first failing step (the later ones depend on it).
"""

from __future__ import annotations

import json
import re

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, register

METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
STEP_KEYS = {
    "method",
    "path",
    "json",
    "data",
    "files",
    "params",
    "headers",
    "stream",
    "expect",
    "save",
    "timeout",
}
_VAR = re.compile(r"\$\{(\w+)\}")


def validate(cell: Cell) -> None:
    steps = cell.params.get("step")
    if not steps or not isinstance(steps, list):
        raise ValueError("http_case needs a non-empty `step` list")
    for n, st in enumerate(steps):
        where = f"step {n}"
        if set(st) - STEP_KEYS:
            raise ValueError(f"{where}: unknown keys {sorted(set(st) - STEP_KEYS)}")
        if st.get("method") not in METHODS or not str(st.get("path", "")).startswith(
            "/"
        ):
            raise ValueError(
                f"{where}: method must be one of {sorted(METHODS)} and path must start with /"
            )
        if not st.get("expect"):
            raise ValueError(f"{where}: a step without an expectation proves nothing")
        for e in st["expect"]:
            ex.validate(e, where)
        if "json" in st and "files" in st:
            raise ValueError(f"{where}: json and files cannot be combined")


def _sub(value, saved: dict):
    if isinstance(value, str):
        whole = _VAR.fullmatch(value)
        if (
            whole and whole.group(1) in saved
        ):  # a lone ${name} keeps the saved value's type (a number, a list)
            return saved[whole.group(1)]

        def one(m):
            if m.group(1) not in saved:
                raise Fail(
                    f"variable ${{{m.group(1)}}} was never saved by an earlier step"
                )
            return str(saved[m.group(1)])

        return _VAR.sub(one, value)
    if isinstance(value, list):
        return [_sub(v, saved) for v in value]
    if isinstance(value, dict):
        return {k: _sub(v, saved) for k, v in value.items()}
    return value


def _sse(lines) -> dict:
    events, done = [], False
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            continue
        try:
            events.append(json.loads(payload))
        except json.JSONDecodeError:
            events.append(payload)
    return {"events": events, "done": done}


def _send(client, st: dict, saved: dict):
    kw: dict = {"headers": _sub(st.get("headers", {}), saved)}
    if "params" in st:
        kw["params"] = _sub(st["params"], saved)
    if "json" in st:
        kw["json"] = _sub(st["json"], saved)
    if "files" in st:
        kw["files"] = {
            k: (
                v["filename"],
                v["content"].encode(),
                v.get("type", "application/octet-stream"),
            )
            for k, v in st["files"].items()
        }
    if "data" in st:
        kw["data"] = _sub(st["data"], saved)
    if "timeout" in st:
        kw["timeout"] = st["timeout"]
    path = _sub(st["path"], saved)
    if st.get("stream"):
        with client.stream(st["method"], path, **kw) as r:
            text = "".join(r.iter_text())
            return r.status_code, dict(r.headers), _sse(text.splitlines()), text
    r = client.request(st["method"], path, **kw)
    try:
        body = r.json()
    except ValueError:
        body = ex.MISSING
    return r.status_code, dict(r.headers), body, r.text


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    saved: dict = dict(ctx.vars)
    seen = []
    for n, st in enumerate(cell.params["step"]):
        label = f"step {n} {st['method']} {_sub(st['path'], saved)}"
        status, headers, body, text = _send(ctx.client, st, saved)
        seen.append([st["method"], _sub(st["path"], saved), status])
        bad = [
            m
            for e in st["expect"]
            if (m := ex.check(_sub(e, saved), status, headers, body, text))
        ]
        if bad:
            raise Fail(f"{label}: " + "; ".join(bad))
        for name, path in st.get("save", {}).items():
            got = ex.lookup(body, path)
            if got is ex.MISSING:
                raise Fail(f"{label}: cannot save {name}: json {path} is absent")
            saved[name] = got
    return Outcome(evidence={"requests": seen})


register("http_case", run, validate)
