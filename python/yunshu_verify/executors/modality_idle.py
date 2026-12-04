"""``modality`` mode ``idle_return``: a non-LLM engine's memory goes back to its baseline once it has been idle.

One embedding / speech / image request on a server that serves only that engine. The cell settles first (a warm request, then
quiet past the idle trim, so one-time lazy allocations exist at the baseline as at the end), takes the baseline snapshot, makes
the request, and after the next idle trim compares: Metal active within ``active_slack_gib`` of the baseline, the allocator pool
back under ``pool_return_gib``, the trim counted, and the engine's own idle releaser counted (``idle.releasers`` of
``GET /v1/yunshu/memory``). A server that never trims after a non-LLM request fails on the counters, not on a timing guess.

    [cell.idle_return_image]
    kind = "modality"
    mode = "idle_return"
    request = "image"
"""

from __future__ import annotations

from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome
from ._client import post_ok
from .memory_ladder import GIB, idle_trims, idle_wait, snapshot, wait_for_trim
from .modality_common import PHRASE
from .modality_speech import _first_voice, _wav_seconds
from .modality_vision import _png_image

REQUESTS = ("embeddings", "tts", "image")
KNOBS = {"active_slack_gib": 0.5, "pool_return_gib": 0.25, "drain_s": 120.0}


def validate(params: dict) -> None:
    if params.get("request") not in REQUESTS:
        raise ValueError(f"idle_return request must be one of {REQUESTS}")


def one_request(ctx: Ctx, kind: str, seed: int) -> None:
    model = ctx.vars["model"]
    if kind == "embeddings":
        post_ok(
            ctx,
            "/v1/embeddings",
            json={"model": model, "input": [PHRASE, "another sentence"]},
        )
    elif kind == "tts":
        body = {"model": model, "input": PHRASE, "response_format": "wav"}
        card = ctx.client.get(f"/v1/models/{model}")
        voice = _first_voice(card.json()) if card.status_code == 200 else None
        if voice:
            body["voice"] = voice
        if _wav_seconds(post_ok(ctx, "/v1/audio/speech", json=body).content) < 0.3:
            raise Fail("the speech request returned under 0.3 s of audio")
    else:
        _png_image(ctx, "a vivid red apple on a white table", "512x512", 4, seed)


def releaser_counts(ctx: Ctx) -> dict[str, dict]:
    r = ctx.client.get("/v1/yunshu/memory")
    if r.status_code != 200:
        raise Fail(f"GET /v1/yunshu/memory -> {r.status_code}")
    idle = r.json().get("idle")
    if not isinstance(idle, dict) or "releasers" not in idle:
        raise Fail("GET /v1/yunshu/memory has no idle.releasers block")
    return cast("dict[str, dict[Any, Any]]", idle["releasers"])


def _gib(n: int) -> float:
    return round(n / GIB, 3)


def run(cell: Cell, ctx: Ctx) -> Outcome:
    kind = cell.params["request"]
    k = {**KNOBS, **{n: cell.params[n] for n in KNOBS if n in cell.params}}
    idle_s = float(cell.params.get("idle_s") or idle_wait({"idle_s": None}))
    drain_s = float(k["drain_s"])
    # settle: the first request builds lazy state; quiet past the trim returns what it left
    before = idle_trims(ctx)
    one_request(ctx, kind, 1)
    wait_for_trim(ctx, before, idle_s, drain_s)
    base = snapshot(ctx)
    counts0 = releaser_counts(ctx)
    trims0 = idle_trims(ctx)
    one_request(ctx, kind, 2)
    hot = snapshot(ctx)
    wait_for_trim(ctx, trims0, idle_s, drain_s)
    after = snapshot(ctx)
    counts1 = releaser_counts(ctx)
    bad: list[str] = []
    if idle_trims(ctx) <= trims0:
        bad.append(
            f"no idle trim ran within {idle_s + drain_s:.0f} s of the last {kind} request"
        )
    # the engine's own releaser: named after the model (a ModalityEngine), or the LLM runner's when the checkpoint is served
    # through the text engine (an embedding model on the round driver)
    mine = {
        n: counts1[n]["count"] - counts0.get(n, {}).get("count", 0) for n in counts1
    }
    if not mine:
        bad.append(f"the {kind} engine registered no idle releaser")
    elif not any(v > 0 for v in mine.values()):
        bad.append(f"the {kind} engine's idle releaser did not run ({mine})")
    growth = (after["active"] - base["active"]) / GIB
    if growth > float(k["active_slack_gib"]):
        bad.append(
            f"Metal active is {growth:.2f} GiB above the baseline after the idle trim (limit {k['active_slack_gib']})"
        )
    if after["cache"] / GIB > float(k["pool_return_gib"]):
        bad.append(
            f"the allocator pool kept {_gib(after['cache'])} GiB after the idle trim (limit {k['pool_return_gib']})"
        )
    evidence = {
        "request": kind,
        "base_active_gib": _gib(base["active"]),
        "base_cache_gib": _gib(base["cache"]),
        "hot_active_gib": _gib(hot["active"]),
        "hot_cache_gib": _gib(hot["cache"]),
        "hot_footprint_gib": _gib(hot["footprint"]),
        "after_active_gib": _gib(after["active"]),
        "after_cache_gib": _gib(after["cache"]),
        "after_footprint_gib": _gib(after["footprint"]),
        "releaser_runs": mine,
        "releaser_bytes": {n: counts1[n]["bytes"] for n in mine},
    }
    metrics = [
        {
            "name": "mem_idle_active_gib",
            "value": _gib(after["active"]),
            "unit": "GiB",
            "kind": "memory",
        },
        {
            "name": "mem_idle_cache_gib",
            "value": _gib(after["cache"]),
            "unit": "GiB",
            "kind": "memory",
        },
    ]
    return Outcome("FAIL" if bad else "PASS", bad, metrics, evidence)
