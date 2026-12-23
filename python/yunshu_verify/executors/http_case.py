"""``http_case``: a sequence of HTTP requests with declared expectations, against the in-process app or a server.

    step = [
      {method = "POST", path = "/v1/conversations", json = {}, expect = [{status = 200}], save = {cid = "id"}},
      {method = "GET",  path = "/v1/conversations/${cid}", expect = [{status = 200}, {json = "id", eq = "${cid}"}]},
      {method = "GET",  path = "/v1/batches/${bid}", poll = {until = ["completed", "failed"], every = 1, within = 600}, expect = [{json = "status", eq = "completed"}]},
      {method = "POST", path = "/v1/chat/completions", json = {messages = [{role = "user", content = "${over}"}]}, expect = [{status = 400}], over_context = {var = "over", ratio = 1.2}},
    ]

Step keys: ``method path json data files params headers stream expect save poll over_context auth``. ``${name}`` in any
string takes a value saved by an earlier step (a string that is only ``${name}`` keeps the value's type); multipart
``files`` content is substituted too.

A ``files`` part is ``{filename, content, type}`` (text) or ``{filename, gen, type}`` with a binary fixture generated in
the executor (``executors/binary.py``: a WAV sine, silent or corrupt, a PNG, arbitrary bytes). ``expect`` takes
``{bytes = true, len_eq = n, starts_with = "RIFF"}`` on the raw body of a binary answer.

``auth = "token"`` sends ``Authorization: Bearer`` with the session's token (``YUNSHU_AUTH_TOKEN``, set by a cell's
``env``); ``auth = "none"`` (the default) sends no token. A ``token`` step in a session without a token fails. ``stream = "open"`` opens an endless event stream and judges its status and headers (a read of up to 3 s, then closed); ``stream = {events = N, within = S}`` reads a named-event stream until N complete frames (body ``{events: [{event, id, data}], names, count}``) or S seconds; ``stream = true`` reads server-sent events; the expectation body is then
``{"events": [...], "done": bool}``. A cell stops at its first failing step (the later ones depend on it).

``poll = {until = [...], field = "status", every = 0.5, within = 900}`` repeats the request (GET, for a job) until the
JSON ``field`` is one of ``until``; the expectations judge the last response. A non-2xx poll response, an absent field
or no terminal state within ``within`` seconds fails the step at once.

``over_context = {var = "name", ratio = 1.2}`` reads the served model card's context length (``context.length``) before
the request (``yunshu.context.length``, else ``context_length``) and saves ``${name}`` as a prompt of about ``length * ratio`` words (one token per word, so the prompt is
longer than the window); the step's expectations then check the refusal.

``process = true`` on the cell starts a process on this machine that only sleeps, for routes that act on one; its id is
``${process.pid}``, and it is ended with the cell.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, _wire, binary, register
from . import _fake_upstream as fake

METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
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
    "poll",
    "over_context",
    "auth",
    "upstream_saw",
    "background",
    "join",
    "model_exceptions",
}
AUTH = ("none", "token")
SAW_KEYS = {"name", "path", "method", "rpc", "count", "min", "max"}
POLL_KEYS = {"until", "field", "every", "within", "any"}
OVER_KEYS = {"var", "ratio", "words"}
_VAR = re.compile(r"\$\{([\w.]+)\}")


def validate(cell: Cell) -> None:
    steps = cell.params.get("step")
    if not steps or not isinstance(steps, list):
        raise ValueError("http_case needs a non-empty `step` list")
    if not isinstance(cell.params.get("process", False), bool):
        raise ValueError("http_case: process is true or false")
    names = set()
    for st in steps:
        names |= {
            s["name"]
            for s in st.get("upstream_saw", [])
            if isinstance(s, dict) and isinstance(s.get("name"), str)
        }
    if "upstream" in cell.params:
        fake.validate(cell.params["upstream"], "http_case", names)
    elif names:
        raise ValueError("upstream_saw needs an upstream list in the cell")
    joined = {st["join"] for st in steps if isinstance(st.get("join"), str)}
    if unjoined := {st["background"] for st in steps if "background" in st} - joined:
        raise ValueError(f"background steps never joined: {sorted(unjoined)}")
    for n, st in enumerate(steps):
        where = f"step {n}"
        if set(st) - STEP_KEYS:
            raise ValueError(f"{where}: unknown keys {sorted(set(st) - STEP_KEYS)}")
        for saw in st.get("upstream_saw", []):
            _validate_saw(saw, where)
        if "join" in st:
            if set(st) != {"join"} or not isinstance(st["join"], str):
                raise ValueError(
                    f'{where}: a join step is only {{join = "name"}}; the expectations are the background step\'s'
                )
            if st["join"] not in {b.get("background") for b in steps[:n]}:
                raise ValueError(
                    f"{where}: join {st['join']!r} names no earlier background step"
                )
            continue
        if "background" in st and (st.get("poll") or st.get("stream")):
            raise ValueError(
                f"{where}: a background step is a plain request (no poll or stream)"
            )
        if st.get("method") not in METHODS or not str(st.get("path", "")).startswith(
            "/"
        ):
            raise ValueError(
                f"{where}: method must be one of {sorted(METHODS)} and path must start with /"
            )
        if not st.get("expect"):
            raise ValueError(f"{where}: a step without an expectation proves nothing")
        for mid, why in (st.get("model_exceptions") or {}).items():
            if not (isinstance(why, str) and len(why.strip()) >= 10):
                raise ValueError(
                    f"{where}: model_exceptions[{mid}] needs a source (the measured job and what it showed)"
                )
        for e in st["expect"]:
            ex.validate(e, where)
        for name, sv in st.get("save", {}).items():
            if not (
                isinstance(sv, str)
                or (
                    isinstance(sv, dict)
                    and set(sv) == {"path", "sub"}
                    and isinstance(sv["path"], str)
                    and isinstance(sv["sub"], list)
                    and len(sv["sub"]) == 2
                    and all(isinstance(x, str) for x in sv["sub"])
                )
            ):
                raise ValueError(
                    f"{where}: save {name} is a json path or {{path, sub = [pattern, replacement]}}"
                )
        if "json" in st and "files" in st:
            raise ValueError(f"{where}: json and files cannot be combined")
        if st.get("auth", "none") not in AUTH:
            raise ValueError(f"{where}: auth must be one of {AUTH}")
        for name, part in st.get("files", {}).items():
            _validate_part(part, f"{where} file {name}")
        if "poll" in st:
            _validate_poll(st["poll"], where)
            if st.get("stream"):
                raise ValueError(f"{where}: poll and stream cannot be combined")
        if isinstance(st.get("stream"), dict) and not (
            set(st["stream"]) <= {"events", "within"}
            and isinstance(st["stream"].get("events"), int)
            and st["stream"]["events"] >= 1
        ):
            raise ValueError(f"{where}: stream = {{events = N >= 1, within = seconds}}")
        if "over_context" in st:
            _validate_over(st["over_context"], where)


def _validate_part(part, where: str) -> None:
    if not isinstance(part, dict) or not isinstance(part.get("filename"), str):
        raise ValueError(f"{where}: a file part is {{filename, content | gen, type}}")
    if ("content" in part) == ("gen" in part):
        raise ValueError(
            f"{where}: a file part has exactly one of content (text) and gen (binary fixture)"
        )
    if "gen" in part:
        binary.validate(part["gen"], where)
    extra = set(part) - {"filename", "content", "gen", "type"}
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)}")


def _validate_saw(saw, where: str) -> None:
    if (
        not isinstance(saw, dict)
        or set(saw) - SAW_KEYS
        or not isinstance(saw.get("name"), str)
    ):
        raise ValueError(
            f"{where}: upstream_saw takes name, path, method, rpc and one of count, min, max"
        )
    if not str(saw.get("path", "")).startswith("/"):
        raise ValueError(f"{where}: upstream_saw.path must start with /")
    bounds = [k for k in ("count", "min", "max") if k in saw]
    if not bounds or any(
        not isinstance(saw[k], int) or isinstance(saw[k], bool) or saw[k] < 0
        for k in bounds
    ):
        raise ValueError(
            f"{where}: upstream_saw needs count, min or max as a count >= 0"
        )


def _number(v, lo_open: bool, where: str, what: str) -> None:
    ok = isinstance(v, (int, float)) and not isinstance(v, bool)
    if not ok or (v <= 0 if lo_open else v < 0):
        raise ValueError(
            f"{where}: {what} must be a number {'> 0' if lo_open else '>= 0'}"
        )


def _validate_poll(p, where: str) -> None:
    if not isinstance(p, dict) or set(p) - POLL_KEYS:
        raise ValueError(f"{where}: poll takes {sorted(POLL_KEYS)}")
    until = p.get("until")
    if not (
        isinstance(until, list)
        and until
        and all(isinstance(x, (str, bool)) for x in until)
    ):
        raise ValueError(f"{where}: poll.until is a non-empty list of states")
    if "within" not in p:
        raise ValueError(f"{where}: poll.within (seconds) is required")
    _number(p["within"], True, where, "poll.within")
    _number(p.get("every", 0.5), False, where, "poll.every")
    if "field" in p and not isinstance(p["field"], str):
        raise ValueError(f"{where}: poll.field is a json path")


def _validate_over(o, where: str) -> None:
    if (
        not isinstance(o, dict)
        or set(o) - OVER_KEYS
        or not isinstance(o.get("var"), str)
    ):
        raise ValueError(f"{where}: over_context takes var (a name) and ratio")
    if (
        "words" in o
    ):  # an absolute prompt of that many words (about one token each), not tied to the window
        if "ratio" in o or not (
            isinstance(o["words"], int)
            and not isinstance(o["words"], bool)
            and 100 <= o["words"] <= 200000
        ):
            raise ValueError(
                f"{where}: over_context.words is an integer in [100, 200000] and excludes ratio"
            )
        return
    ratio = o.get("ratio", 1.2)
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or ratio <= 1:
        raise ValueError(
            f"{where}: over_context.ratio must exceed 1 (the prompt must be longer than the window)"
        )


_GEN = re.compile(
    r"\$\{(speech_b64|speech_uri|speech_pcm_b64|png_uri|png_b64|mp4_uri):([^}]*)\}"
)
_GEN_CACHE: dict = {}


def _gen(m) -> str:
    """A generated binary fixture inlined into a JSON body: ``${speech_b64:text}`` (base64 of a spoken WAV), ``${speech_uri:text}``
    (the same as a data: URI), ``${speech_pcm_b64:text}`` (raw 24 kHz PCM16 of the speech, the Realtime input), ``${png_uri:r,g,b[,size]}`` (a flat PNG, 16x16 unless a size is given, as a data: URI; ``png_b64`` the bare base64), ``${mp4_uri:red,green,blue}`` (a 256x256 MP4 of
    one second per named colour, as a data: URI; names red green blue yellow white black)."""
    import base64

    kind, arg = m.group(1), m.group(2)
    key = (kind, arg)
    if key not in _GEN_CACHE:
        if kind in ("png_uri", "png_b64"):
            *rgb, size = (
                [int(x) for x in arg.split(",")]
                if arg.count(",") >= 3
                else [*(int(x) for x in arg.split(",")), 16]
            )
            raw = binary.build(
                {"kind": "png", "width": size, "height": size, "rgb": rgb}
            )
            b64 = base64.b64encode(raw).decode()
            _GEN_CACHE[key] = (
                "data:image/png;base64," + b64 if kind == "png_uri" else b64
            )
        elif kind == "mp4_uri":
            names = [n.strip() for n in arg.split(",") if n.strip()]
            unknown = [n for n in names if n not in binary.COLOURS]
            if unknown or not names:
                raise ValueError(
                    f"mp4_uri colours must be among {sorted(binary.COLOURS)}, got {arg!r}"
                )
            raw = binary.build(
                {"kind": "mp4", "colours": [list(binary.COLOURS[n]) for n in names]}
            )
            _GEN_CACHE[key] = "data:video/mp4;base64," + base64.b64encode(raw).decode()
        elif (
            kind == "speech_pcm_b64"
        ):  # raw mono int16 PCM at 24 kHz: the Realtime input format
            wav = binary.build({"kind": "speech", "text": arg, "rate": 24000})
            at = wav.index(b"data") + 8
            _GEN_CACHE[key] = base64.b64encode(wav[at:]).decode()
        else:
            raw = binary.build({"kind": "speech", "text": arg, "rate": 16000})
            b64 = base64.b64encode(raw).decode()
            _GEN_CACHE[key] = (
                b64 if kind == "speech_b64" else "data:audio/wav;base64," + b64
            )
    return cast("str", _GEN_CACHE[key])


def _sub(value, saved: dict):
    if isinstance(value, str):
        if "${" in value and _GEN.search(value):
            value = _GEN.sub(_gen, value)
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
        return {
            (str(_sub(k, saved)) if isinstance(k, str) and "${" in k else k): _sub(
                v, saved
            )
            for k, v in value.items()
        }
    return value


def _sse(lines) -> dict:
    events, done, progress = [], False, []
    for line in lines:
        if line.startswith(
            ": yunshu-progress "
        ):  # a comment line a strict client ignores: queue / prefill progress
            try:
                progress.append(json.loads(line[len(": yunshu-progress ") :]))
            except json.JSONDecodeError:
                progress.append({"unparsed": line})
            continue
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
    return {"events": events, "done": done, "progress": progress}


def _over_context(ctx: Ctx, spec: dict, saved: dict) -> None:
    """Save ``${var}``: a prompt of about the served model's context length times ``ratio`` words (or of ``words`` words)."""
    if "words" in spec:
        saved[spec["var"]] = " ".join(["word"] * int(spec["words"]))
        return
    card = _wire.card(ctx)
    length = next(
        (
            v
            for v in (
                ex.lookup(card, p) for p in ("yunshu.context.length", "context_length")
            )
            if v is not ex.MISSING
        ),
        ex.MISSING,
    )
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise Fail(
            "the model card declares no context length (yunshu.context.length), so no over-context prompt can be sized"
        )
    words = int(length * float(spec.get("ratio", 1.2)))
    saved[spec["var"]] = " ".join(["word"] * words)
    saved.setdefault("_over_meta", {})[spec["var"]] = {"window": length, "words": words}


def _server_log(ctx, since: int = 0) -> str:
    """The session server's log from byte ``since`` on (engagement lines such as 'expert streaming: 48 layers'); empty when the server has no log."""
    path = ctx.vars.get("server_log")
    try:
        return (
            Path(path).read_bytes()[since:].decode("utf-8", errors="replace")
            if path
            else ""
        )
    except OSError:
        return ""


def _log_size(ctx) -> int:
    path = ctx.vars.get("server_log")
    try:
        return Path(path).stat().st_size if path else 0
    except OSError:
        return 0


def _frames(text: str) -> list[dict]:
    """Named SSE frames of ``text``: ``{event, id, data}`` with ``data`` parsed as JSON when it is."""
    out = []
    for block in text.split("\n\n"):
        name: str | None = None
        fid: Any = None
        data = []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("id:"):
                fid = line[3:].strip()
                fid = int(fid) if fid.isdigit() else fid
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if name is None:
            continue
        raw = "\n".join(data)
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = raw
        out.append({"event": name, "id": fid, "data": payload})
    return out


def _complete(text: str) -> list[dict]:
    """The named frames that are complete (end in a blank line) in what has arrived so far."""
    return _frames(text.rsplit("\n\n", 1)[0] + "\n\n") if "\n\n" in text else []


def _read_events(client, st: dict, path: str, kw: dict):
    import httpx

    want, within = int(st["stream"]["events"]), float(st["stream"].get("within", 15))
    kw["timeout"] = httpx.Timeout(10.0, read=within)
    raw = b""
    deadline = time.monotonic() + within
    with client.stream(st["method"], path, **kw) as r:
        try:
            for chunk in r.iter_raw():
                raw += chunk
                if (
                    len(_complete(raw.decode("utf-8", errors="replace"))) >= want
                    or time.monotonic() >= deadline
                ):
                    break
        except httpx.ReadTimeout:
            pass
        text = raw.decode("utf-8", errors="replace")
        frames = _complete(text)
        return (
            r.status_code,
            dict(r.headers),
            {
                "events": frames,
                "names": [f["event"] for f in frames],
                "count": len(frames),
            },
            text,
            raw,
        )


def _poll(client, st: dict, saved: dict, label: str):
    """Repeat the request until the polled field reaches a terminal state; returns the last response and the count."""
    spec = st["poll"]
    field = spec.get("field", "status")
    deadline = time.monotonic() + float(spec["within"])
    polls = 0
    while True:
        status, headers, body, text, raw = _send_raw(client, st, saved)
        polls += 1
        if not 200 <= status < 300:
            raise Fail(f"{label}: poll {polls} answered {status}")
        got = ex.lookup(body, field)
        if got is ex.MISSING:
            raise Fail(f"{label}: poll {polls}: json {field} is absent")
        if (
            any(x in spec["until"] for x in got)
            if spec.get("any") and isinstance(got, list)
            else got in spec["until"]
        ):
            return status, headers, body, text, raw, polls
        if time.monotonic() >= deadline:
            raise Fail(
                f"{label}: {field} is still {got!r} after {spec['within']}s and {polls} polls (waiting for {spec['until']})"
            )
        time.sleep(float(spec.get("every", 0.5)))


def _file_part(v: dict, saved: dict) -> tuple:
    content = (
        binary.build(v["gen"]) if "gen" in v else _sub(v["content"], saved).encode()
    )
    return (
        _sub(v["filename"], saved),
        content,
        v.get("type", "application/octet-stream"),
    )


def _send(client, st: dict, saved: dict):
    status, headers, body, text, _ = _send_raw(client, st, saved)
    return status, headers, body, text


def _send_raw(client, st: dict, saved: dict):
    """One request; returns the status, headers, parsed JSON (or MISSING), decoded text and the raw body bytes."""
    headers = _sub(st.get("headers", {}), saved)
    if st.get("auth") == "token":
        token = saved.get("auth_token")
        if not token:
            raise Fail(
                "auth = token, but the session serves no YUNSHU_AUTH_TOKEN (the cell needs env = {YUNSHU_AUTH_TOKEN = ...})"
            )
        headers = {**headers, "Authorization": f"Bearer {token}"}
    kw: dict = {"headers": headers}
    if "params" in st:
        kw["params"] = _sub(st["params"], saved)
    if "json" in st:
        kw["json"] = _sub(st["json"], saved)
    if "files" in st:
        kw["files"] = {k: _file_part(v, saved) for k, v in st["files"].items()}
    if "data" in st:
        kw["data"] = _sub(st["data"], saved)
    if "timeout" in st:
        kw["timeout"] = st["timeout"]
    path = _sub(st["path"], saved)
    if isinstance(
        st.get("stream"), dict
    ):  # {events = N, within = S}: read a named-event stream until N events (frames with an `event:` line) or S seconds, then close
        return _read_events(client, st, path, kw)
    if (
        st.get("stream") == "open"
    ):  # an endless event stream (logs/stream): the status and headers prove it opened; read what arrives within 3 s, then close
        import httpx

        kw["timeout"] = httpx.Timeout(10.0, read=3.0)
        first = b""
        with client.stream(st["method"], path, **kw) as r:
            try:
                for chunk in r.iter_raw():
                    first += chunk
                    break
            except httpx.ReadTimeout:
                pass
            return (
                r.status_code,
                dict(r.headers),
                {"opened": True, "first_bytes": len(first)},
                first.decode("utf-8", errors="replace"),
                first,
            )
    if st.get("stream"):
        with client.stream(st["method"], path, **kw) as r:
            raw = b"".join(r.iter_bytes())
            text = raw.decode("utf-8", errors="replace")
            return r.status_code, dict(r.headers), _sse(text.splitlines()), text, raw
    r = client.request(st["method"], path, **kw)
    try:
        body = r.json()
    except ValueError:
        body = ex.MISSING
    return (
        r.status_code,
        dict(r.headers),
        body,
        r.text,
        getattr(r, "content", b""),
    )  # fakes without a body buffer still work (bytes expectations need the real one)


def run(cell: Cell, ctx: Ctx, saved: dict | None = None) -> Outcome | None:
    """``saved`` (optional): the variable dict to run against and update, so a caller (restart_case) keeps saved values across phases."""
    saved = dict(ctx.vars) if saved is None else saved
    seen: list[Any] = []
    polls: dict[Any, Any] = {}
    with (
        fake.serving(cell.params.get("upstream", [])) as ups,
        _process(bool(cell.params.get("process"))) as pid,
    ):
        saved["process.pid"] = pid
        for name, up in ups.items():
            saved[f"upstream.{name}"] = up.url
        return _steps(cell, ctx, saved, seen, polls, ups)


@contextlib.contextmanager
def _process(wanted: bool) -> Iterator[int | None]:
    if not wanted:
        yield None
        return
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True
    )
    try:
        yield p.pid
    finally:
        p.kill()  # also ends a stopped one
        p.wait(10)


def _steps(
    cell: Cell, ctx: Ctx, saved: dict, seen: list, polls: dict, ups: dict
) -> Outcome | None:
    background: dict = {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    try:
        return _run_steps(cell, ctx, saved, seen, polls, ups, background, pool)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _run_steps(cell, ctx, saved, seen, polls, ups, background, pool) -> Outcome | None:
    exceptions: list[dict] = []
    for n, st0 in enumerate(cell.params["step"]):
        st = st0
        if "join" in st0:
            st, fut = background.pop(st0["join"])
            label = f"step {n} join {st['method']} {_sub(st['path'], saved)}"
            try:
                status, headers, body, text, raw = fut.result(
                    timeout=float(st.get("timeout", 300))
                )
            except concurrent.futures.TimeoutError:
                raise Fail(f"{label}: the background request did not finish") from None
            if not (
                bad := [
                    m
                    for e in st["expect"]
                    if (m := ex.check(_sub(e, saved), status, headers, body, text, raw))
                ]
            ):
                seen.append([st["method"], _sub(st["path"], saved), status])
                continue
            raise Fail(f"{label}: " + "; ".join(bad))
        label = f"step {n} {st['method']} {_sub(st['path'], saved)}"
        if "background" in st:
            background[st["background"]] = (
                st,
                pool.submit(_send_raw, ctx.client, st, saved),
            )
            continue
        if "over_context" in st:
            _over_context(ctx, st["over_context"], saved)
        log_from = _log_size(
            ctx
        )  # `{log = "step"}` judges only what the server logged from this step on
        if "poll" in st:
            status, headers, body, text, raw, count = _poll(
                ctx.client, st, saved, label
            )
            polls[n] = count
        else:
            status, headers, body, text, raw = _send_raw(ctx.client, st, saved)
        seen.append([st["method"], _sub(st["path"], saved), status])
        bad = [
            m
            for e in st["expect"]
            if (
                m := ex.check(
                    _sub(e, saved),
                    status,
                    headers,
                    body,
                    (
                        _server_log(ctx, log_from if e["log"] == "step" else 0)
                        if "log" in e
                        else text
                    ),
                    raw,
                )
            )
        ]
        bad += [m for s in st.get("upstream_saw", []) if (m := fake.check_saw(s, ups))]
        excused = (
            st["model_exceptions"].get(_wire.model_key(ctx))
            if st.get("model_exceptions")
            else None
        )
        if (
            bad and excused
        ):  # a sourced per-model exception: noted in the evidence, not a FAIL
            exceptions.append(
                {
                    "step": n,
                    "model": _wire.model_key(ctx),
                    "source": excused,
                    "failed": bad,
                }
            )
        elif bad:
            raise Fail(f"{label}: " + "; ".join(bad))
        for name, path in st.get("save", {}).items():
            sub = None
            if isinstance(
                path, dict
            ):  # {path = "id", sub = ["^voice_", "file_"]}: the saved string with a regex substitution (a file id derived from a voice id)
                path, sub = path["path"], path["sub"]
            got = ex.lookup(body, path)
            if got is ex.MISSING and excused:
                got = []  # the excused reply has nothing to save; later steps send an empty list
            elif got is ex.MISSING:
                raise Fail(f"{label}: cannot save {name}: json {path} is absent")
            saved[name] = re.sub(sub[0], sub[1], got) if sub else got
    evidence = {"requests": seen}
    if exceptions:
        evidence["model_exceptions"] = exceptions
    if ups:
        evidence["upstream_requests"] = {k: len(u.requests) for k, u in ups.items()}
    if polls:
        evidence["polls"] = polls
    meta = saved.get("_over_meta")
    if meta:
        evidence["over_context"] = meta
    return Outcome(evidence=evidence)


register("http_case", run, validate)
