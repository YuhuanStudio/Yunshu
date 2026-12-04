"""``stream_client_case``: drives the served ``/v1/stream`` socket through the shipped Python client (``yunshu_client.YunshuStream``).

The ``ws_case`` cells speak raw frames; this one proves the client SDK itself (session limits, request ids, the
multiplexed event queue, ``with_done``) against a real served model, not only a fake engine.

    [cell.stream_client_chat]
    kind = "stream_client_case"
    requests = [
      {id = "c1", api = "chat.completions", body = {model = "${model}", messages = [...], max_tokens = 16, temperature = 0},
       expect = [{json = "done.reason", in = ["completed", "max_tokens"]}, {json = "text", matches = "\\\\S"}]},
    ]

Each request runs on one open session; its record is ``{session, types, text, done, events}`` (``text`` joins the
streamed ``choices[0].delta.content`` pieces) and ``expect`` uses the usual ``expect.py`` expectations over it.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from .http_case import _sub

DEFAULT_WITHIN = 120.0


def validate(cell: Cell) -> None:
    reqs = cell.params.get("requests")
    if not reqs or not isinstance(reqs, list):
        raise ValueError("stream_client_case needs a non-empty `requests` list")
    for n, r in enumerate(reqs):
        if not isinstance(r, dict) or set(r) - {
            "id",
            "api",
            "body",
            "expect",
            "within",
        }:
            raise ValueError(f"request {n}: keys are id, api, body, expect, within")
        if not r.get("api") or not isinstance(r.get("body"), dict):
            raise ValueError(f"request {n}: api and a body table are required")
        if not r.get("expect"):
            raise ValueError(f"request {n}: an expect list is required")


async def _drive(url: str, token: str | None, reqs: list, saved: dict) -> list[dict]:
    from yunshu_client import YunshuStream  # noqa: PLC0415 - the client is the thing under test

    out = []
    async with YunshuStream(url, token=token) as conn:
        for r in reqs:
            events: list[Any] = []

            async def pump(r=r, events=events):
                async for m in conn.request(
                    r["api"], _sub(r["body"], saved), id=r.get("id"), with_done=True
                ):
                    events.append(m)

            try:
                await asyncio.wait_for(pump(), float(r.get("within", DEFAULT_WITHIN)))
            except TimeoutError:
                raise Fail(
                    f"request {r.get('id')}: no terminal message within {r.get('within', DEFAULT_WITHIN)}s"
                ) from None
            text = "".join(
                ((e.get("data") or {}).get("choices") or [{}])[0]
                .get("delta", {})
                .get("content")
                or ""
                for e in events
                if e.get("type") == "event" and (e.get("data") or {}).get("choices")
            )
            done = events[-1] if events else {}
            out.append(
                {
                    "session": conn.session,
                    "types": [e.get("type") for e in events],
                    "text": text,
                    "done": done,
                    "events": len(events),
                }
            )
    return out


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    base = str(ctx.client.base_url).rstrip("/")
    ws = (
        "wss://" + base[8:] if base.startswith("https://") else "ws://" + base[7:]
    ) + "/v1/stream"
    auth = dict(getattr(ctx.client, "headers", None) or {})
    token = next(
        (
            v[7:]
            for k, v in auth.items()
            if k.lower() == "authorization" and v.startswith("Bearer ")
        ),
        None,
    )
    reqs = cell.params["requests"]
    records = asyncio.run(_drive(ws, token, reqs, dict(ctx.vars)))
    for r, rec in zip(reqs, records, strict=True):
        text = json.dumps(rec, default=str)
        bad = [m for e in r["expect"] if (m := ex.check(e, 200, {}, rec, text))]
        if bad:
            raise Fail(f"request {r.get('id')}: " + "; ".join(bad))
    return Outcome(
        evidence={
            "requests": [
                {"id": r.get("id"), "events": rec["events"]}
                for r, rec in zip(reqs, records, strict=True)
            ]
        }
    )


register("stream_client_case", run, validate)
