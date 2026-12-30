"""The client of the ``busy`` suite that gives up a request at a moment the server can prove, instead of at a moment on the clock.

``qrun.give_up`` sends the leaver's long prompt, sleeps 0.25 s and closes. Admission happens at a scheduler step boundary, so on a slow model the row is
often not there yet: in the 27B run of 2026-12-29 (job 1229-161038) 82 of the 96 prompt-cut leavers had **no row at all** when the client closed, 14 were
in the prompt and 27 in the reply, against ``qbusy.MIN_REMOVED`` = 24 of each. The capture then failed on its own bar rather than on the engine, and a
longer fixed sleep would only move the number around. So this module asks the server instead.

The gateway already answers ``GET /v1/requests/{X-Request-Id}`` with the row's ``phase`` (``queued``/``starting``/``prefill``/``decode``/``done``), and
``RunStats.phase`` says ``prefill`` exactly when the row exists, was admitted and its prompt is being computed — the moment the ``prompt`` cut wants. The
client sends its own ``X-Request-Id`` (the gateway honours one matching its own pattern), polls until it sees that phase and only then closes; a phase it
never sees is an error, never a quiet close. No product code changes, and only the ``busy`` suite runs this: ``qidentity`` hashes this module for that
suite alone, so no other suite's fingerprint moves.
"""

from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.parse
import uuid

PROMPT = "prompt"  # the cut of this module: leave while the prompt is being computed
PREFILL = "prefill"  # the phase that means it
# phases past it: the prompt is over, so closing now would be a reply cut
PAST = ("decode", "done")
FIRST_GAP = 0.05  # the first poll, right after the request is sent
# polls slow down to here, and no further: the fastest model computes the leaver's whole prompt in about a second, so a
# gap of half a second can step over the prefill and the run then dies with "in decode before its prompt was seen".
MAX_GAP = 0.1
DEADLINE = 30.0  # seconds to wait for admission and the first prefill atom; then the run fails, closed

_ORIGINAL = None  # qrun.give_up as it is on disk, for every ``when`` but ``prompt``


def _new_id() -> str:
    """An id the gateway accepts and keys its registry by: it must match the gateway's own ``_ID_OK``."""
    return "qleave." + uuid.uuid4().hex


def _poll(host, request_id: str) -> str:
    """The ``phase`` of one request, or ``""`` when the gateway does not know it yet (the request may not have reached the registry, or may be over)."""
    con = http.client.HTTPConnection(host.hostname or "", host.port, timeout=30)
    try:
        con.request(
            "GET", f"/v1/requests/{request_id}", None, {"Authorization": "Bearer k"}
        )
        reply = con.getresponse()
        payload = reply.read()
        if reply.status != 200:
            return ""
        return str(json.loads(payload).get("phase") or "")
    finally:
        con.close()


def wait_for_prefill(host, request_id: str, sleep=time.sleep) -> float:
    """Poll ``request_id`` until its phase is ``prefill``; return how long that took. Raises when the reply was already over, or when the phase never
    came: a leaver that closed at the wrong moment is what this module exists to prevent, so it fails closed instead."""
    t0 = time.perf_counter()
    gap = FIRST_GAP
    last = ""
    while time.perf_counter() - t0 < DEADLINE:
        sleep(gap)
        gap = min(MAX_GAP, gap * 1.6)
        last = _poll(host, request_id)
        if last == PREFILL:
            return time.perf_counter() - t0
        if last in PAST:
            raise RuntimeError(
                f"the request to give up was in {last} before its prompt was seen: the poll is too slow for this model"
            )
    raise RuntimeError(
        f"the request to give up never showed phase {PREFILL} in {DEADLINE} s (last phase {last or 'unknown'}): "
        "the row was never admitted, so closing it now would count as no row at all"
    )


def give_up(url: str, model: str, text: str, when: str) -> bool:
    """``qrun.give_up`` with the ``prompt`` cut timed by the server; every other ``when`` is the original function, unchanged."""
    original = _original()
    if when != PROMPT:
        return original(url, model, text, when)
    host = urllib.parse.urlsplit(url)
    request_id = _new_id()
    body = dict(model=model, prompt=text, max_tokens=256, temperature=0, stream=True)
    con = http.client.HTTPConnection(host.hostname or "", host.port, timeout=600)
    try:
        con.request(
            "POST",
            "/v1/completions",
            json.dumps(body),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer k",
                "X-Request-Id": request_id,
            },
        )
        wait_for_prefill(host, request_id)
        return True
    finally:
        con.close()


def _original():
    if _ORIGINAL is None:
        raise RuntimeError("give_up ran before install(): qrun.give_up was never saved")
    return _ORIGINAL


def install() -> None:
    """Put this module's ``give_up`` in place of ``qrun.give_up`` for as long as the process runs. Idempotent. Called from ``qbusy.given_up`` with a lazy
    import, because ``qrun`` imports ``qbusy`` and must not import this at module level. A capture runs as ``python -m kldcap.qrun``: there the running
    module is ``__main__``, and ``kldcap.qrun`` is a second copy nobody calls, so both get it."""
    global _ORIGINAL
    from . import qrun

    if _ORIGINAL is None:
        _ORIGINAL = qrun.give_up
    qrun.give_up = give_up
    main = sys.modules.get("__main__")
    if getattr(getattr(main, "__spec__", None), "name", None) == qrun.__name__:
        main.give_up = give_up
