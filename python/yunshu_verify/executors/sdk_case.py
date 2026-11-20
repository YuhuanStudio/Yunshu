"""``sdk_case``: calls through the official ``openai`` / ``anthropic`` Python SDKs, then the usual expectations on the
parsed result. The SDK's own pydantic models do the parsing, so a response the real clients cannot read fails here even
when the raw JSON looks right (the API spec is the official SDKs' view, see docs/guides/API_SURFACE.md).

    [cell.sdk_count_tokens]
    kind = "sdk_case"
    sdk = "anthropic"                    # openai | anthropic
    step = [
      {call = "messages.count_tokens", args = {model = "${model}", messages = [...]}, expect = [{json = "input_tokens", gte = 1}], save = {n = "input_tokens"}},
      {call = "messages.create", args = {model = "${model}", max_tokens = 1, messages = [...]}, expect = [{json = "usage.input_tokens", eq = "${n}"}]},
    ]

Step keys: ``call`` (dotted method path on the client), ``args``, ``expect`` (``expect.py`` expectations over the result's
``model_dump(mode="json")``; a streamed call, ``args.stream = true``, yields ``{events: [...], done: true}``), ``save``,
``error`` (the call must raise an API error with this HTTP status; ``expect`` then reads ``{status, body}``) and
``validate`` (``"module:Type"``: every event of a streamed call must validate strictly against that pydantic type; the SDK's stream parser
only constructs models, so a malformed event passes it), ``bytes`` (the call returns binary content; ``expect`` reads ``{size, text}``), ``sum`` (``{name = ["path", ...]}``: the numbers at those paths added, an absent or null one counting 0: Anthropic's usage splits
the prompt into fresh, cache-read and cache-written tokens), ``join`` (``{name = "path"}``: the text
pieces at a path, ``null`` ones skipped, joined and saved: the text of a streamed answer). An argument ``file = {filename,
content | gen, type}`` (``gen``: a generated binary fixture, executors/binary.py) becomes the SDK's upload tuple. ``${name}`` takes a saved value (a lone
``${name}`` keeps its type) and ``${model}`` / ``${nonce}`` the session's.
"""

from __future__ import annotations

import re

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, binary, register
from . import _fake_upstream as fake
from .http_case import _GEN, _gen

SDKS = ("openai", "anthropic")
STEP_KEYS = {
    "call",
    "args",
    "expect",
    "save",
    "join",
    "sum",
    "error",
    "bytes",
    "validate",
    "ws",
    "until",
    "upstream_saw",
}
_VAR = re.compile(r"\$\{([\w.]+)\}")


def validate(cell: Cell) -> None:
    p = cell.params
    if p.get("sdk") not in SDKS:
        raise ValueError(f"sdk must be one of {SDKS}")
    steps = p.get("step")
    if not steps or not isinstance(steps, list):
        raise ValueError("sdk_case needs a non-empty `step` list")
    names = {
        s["name"]
        for st in steps
        for s in st.get("upstream_saw", [])
        if isinstance(s, dict) and isinstance(s.get("name"), str)
    }
    if "upstream" in p:
        fake.validate(p["upstream"], "sdk_case", names)
    elif names:
        raise ValueError("upstream_saw needs an upstream list in the cell")
    for n, st in enumerate(steps):
        where = f"step {n}"
        if set(st) - STEP_KEYS:
            raise ValueError(f"{where}: unknown keys {sorted(set(st) - STEP_KEYS)}")
        if "ws" in st:
            if (
                st["ws"] != "responses"
                or not isinstance(st.get("until"), list)
                or not st["until"]
            ):
                raise ValueError(
                    f'{where}: ws = "responses" needs args (the response.create fields) and until (terminal event types)'
                )
        elif not re.fullmatch(r"[a-z_]+(\.[a-z_]+)*", str(st.get("call", ""))):
            raise ValueError(f"{where}: call must be a dotted method path")
        if not st.get("expect") and "error" not in st:
            raise ValueError(f"{where}: a step without an expectation proves nothing")
        if "validate" in st and not re.fullmatch(r"[\w.]+:\w+", str(st["validate"])):
            raise ValueError(f"{where}: validate is `module:Type`")
        for e in st.get("expect", []):
            ex.validate(e, where)


def sub(value, saved: dict):
    if isinstance(value, str):
        if "${" in value and _GEN.search(
            value
        ):  # a generated fixture: ${png_b64:r,g,b[,size]}, ${speech_b64:text}, ...
            value = _GEN.sub(_gen, value)
        whole = _VAR.fullmatch(value)
        if whole:
            if whole.group(1) not in saved:
                raise Fail(
                    f"variable ${{{whole.group(1)}}} was never saved by an earlier step"
                )
            return saved[whole.group(1)]
        return _VAR.sub(
            lambda m: (
                str(saved[m.group(1)]) if m.group(1) in saved else _missing(m.group(1))
            ),
            value,
        )
    if isinstance(value, list):
        return [sub(v, saved) for v in value]
    if isinstance(value, dict):
        return {k: sub(v, saved) for k, v in value.items()}
    return value


def _missing(name: str):
    raise Fail(f"variable ${{{name}}} was never saved by an earlier step")


def _bridge(http):
    """A transport for the anthropic SDK's own HTTP library (httpx2) that sends through ``http``: the in-process app or the
    served model's client. Bodies are buffered (the cells that use it do not stream)."""
    import httpx2

    class Bridge(httpx2.BaseTransport):
        def handle_request(self, request):
            r = http.request(
                request.method,
                str(request.url),
                headers=dict(request.headers),
                content=request.read(),
            )
            skip = {"content-encoding", "content-length", "transfer-encoding"}
            return httpx2.Response(
                r.status_code,
                headers={k: v for k, v in r.headers.items() if k.lower() not in skip},
                content=r.content,
                request=request,
            )

    return httpx2.Client(transport=Bridge(), base_url=str(http.base_url))


def client(sdk: str, http):
    base = str(http.base_url).rstrip("/")
    if sdk == "openai":
        import openai

        return openai.OpenAI(
            base_url=base + "/v1", api_key="verify", http_client=http, max_retries=0
        )
    import anthropic

    return anthropic.Anthropic(
        base_url=base, api_key="verify", http_client=_bridge(http), max_retries=0
    )


def _files(args: dict) -> dict:
    """Any argument ``{filename, content | gen, type}`` becomes the SDK's upload tuple (``file``, ``recording``, ``audio_sample``...)."""
    out = dict(args)
    for k, f in args.items():
        if isinstance(f, dict) and "filename" in f:
            out[k] = (
                f["filename"],
                binary.build(f["gen"]) if "gen" in f else f["content"].encode(),
                *([f["type"]] if f.get("type") else []),
            )
    return out


def dump(obj):
    return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj


def _validate_events(spec: str, events: list, label: str) -> None:
    import importlib

    from pydantic import TypeAdapter, ValidationError

    mod, name = spec.split(":")
    adapter = TypeAdapter(getattr(importlib.import_module(mod), name))
    for i, e in enumerate(events):
        try:
            adapter.validate_python(e)
        except ValidationError as exc:
            raise Fail(
                f"{label}: event {i} ({e.get('type') if isinstance(e, dict) else '?'}) is not a valid {name}: {str(exc)[:160]}"
            ) from exc


def _ws_responses(http, args: dict, until: list, within: float = 180.0) -> dict:
    """The openai SDK's own Responses websocket client (``responses.connect``): one ``response.create``, events until a terminal type."""
    import asyncio

    import openai

    async def go():
        cl = openai.AsyncOpenAI(
            base_url=str(http.base_url).rstrip("/") + "/v1",
            api_key="verify",
            max_retries=0,
        )
        events = []
        async with cl.responses.connect() as conn:
            await conn.response.create(**args)
            async for ev in conn:
                events.append(dump(ev))
                if ev.type in until:
                    break
        return events

    events = asyncio.run(asyncio.wait_for(go(), within))
    return {
        "events": events,
        "types": [e.get("type") for e in events],
        "last_type": events[-1].get("type") if events else None,
    }


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    sdk = client(cell.params["sdk"], ctx.client)
    saved: dict = dict(ctx.vars)
    seen = []
    with fake.serving(cell.params.get("upstream", [])) as ups:
        for name, up in ups.items():
            saved[f"upstream.{name}"] = up.url
        for n, st in enumerate(cell.params["step"]):
            if "ws" in st:
                label = f"step {n} ws responses"
                try:
                    body = _ws_responses(
                        ctx.client, sub(st.get("args", {}), saved), st["until"]
                    )
                except Exception as exc:  # noqa: BLE001
                    raise Fail(
                        f"{label}: {type(exc).__name__}: {str(exc)[:200]}"
                    ) from exc
                if bad := [
                    m
                    for e in st["expect"]
                    if (m := ex.check(sub(e, saved), 200, {}, body, str(body)))
                ]:
                    raise Fail(f"{label}: " + "; ".join(bad))
                seen.append(["ws.responses", 200])
                continue
            fn = sdk
            for part in st["call"].split("."):
                fn = getattr(fn, part)
            args = _files(sub(st.get("args", {}), saved))
            label = f"step {n} {st['call']}"
            status = 200
            try:
                res = fn(**args)
            except Exception as exc:  # noqa: BLE001
                code = getattr(exc, "status_code", None)
                if "error" not in st or code is None:
                    raise Fail(
                        f"{label}: {type(exc).__name__}: {str(exc)[:200]}"
                    ) from exc
                status, body = (
                    code,
                    {"status": code, "body": getattr(exc, "body", None)},
                )
            else:
                if "error" in st:
                    raise Fail(
                        f"{label}: expected an API error {st['error']}, the call succeeded"
                    )
                if args.get("stream"):
                    body = {"events": [dump(e) for e in res], "done": True}
                elif "bytes" in st:
                    data = res.read() if hasattr(res, "read") else bytes(res)
                    body = {"size": len(data), "text": data.decode("utf-8", "replace")}
                else:
                    body = dump(res)
            if "error" in st and status != st["error"]:
                raise Fail(f"{label}: API error {status}, expected {st['error']}")
            if "validate" in st and isinstance(body, dict) and "events" in body:
                _validate_events(st["validate"], body["events"], label)
            bad = [
                m
                for e in st.get("expect", [])
                if (m := ex.check(sub(e, saved), status, {}, body, str(body)))
            ]
            bad += [
                m for sw in st.get("upstream_saw", []) if (m := fake.check_saw(sw, ups))
            ]
            if bad:
                raise Fail(f"{label}: " + "; ".join(bad))
            for name, path in st.get("save", {}).items():
                got = ex.lookup(body, path)
                if got is ex.MISSING:
                    raise Fail(f"{label}: cannot save {name}: {path} is absent")
                saved[name] = got
            for name, paths in st.get("sum", {}).items():
                vals = [ex.lookup(body, p) for p in paths]
                saved[name] = sum(
                    v
                    for v in vals
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                )
            for name, path in st.get("join", {}).items():
                got = ex.lookup(body, path)
                saved[name] = "".join(
                    x
                    for x in (got if isinstance(got, list) else [got])
                    if isinstance(x, str)
                )
            seen.append([st["call"], status])
    return Outcome(evidence={"calls": seen})


register("sdk_case", run, validate)
