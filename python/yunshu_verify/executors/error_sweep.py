"""``error_sweep``: every probe is a request the server must refuse with a client error in the API family's error shape.

A strict server never answers a malformed request with a 200, a 5xx or a body that is not that family's error object.
Each probe is a ``body`` (an object; ``model`` is added unless it has one) or a ``raw`` string sent as it is with a JSON
content type (bodies TOML cannot hold: null, integers above int64, bytes that are not JSON). A probe marked ``served = true`` is judged by the engine and runs only against a served model. A probe's ``status`` narrows
the accepted client errors (default: 400 and 422, so a 404 for an unknown model cannot stand in for validation).

    [cell.request_validation_chat]
    kind = "error_sweep"
    path = "/v1/chat/completions"        # or a list of paths: every probe is sent to each
    family = "openai"                       # openai | anthropic | ollama
    probe = [
      {name = "n_zero", body = {messages = [{role = "user", content = "hi"}], n = 0}},
      {name = "null_body", raw = "null"},
    ]
"""

from __future__ import annotations

from ..spec import Cell
from . import Ctx, Fail, Outcome, register

FAMILIES = ("openai", "anthropic", "ollama")
DEFAULT_STATUS = (400, 422)


def validate(cell: Cell) -> None:
    p = cell.params
    if p.get("family", "openai") not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if not all(str(x).startswith("/") for x in _paths(p)) or not _paths(p):
        raise ValueError("path (a string or a list) must start with /")
    probes = p.get("probe")
    if not probes or not isinstance(probes, list):
        raise ValueError("error_sweep needs a non-empty `probe` list")
    names = set()
    for n, pr in enumerate(probes):
        if not pr.get("name") or pr["name"] in names:
            raise ValueError(f"probe {n}: needs a unique name")
        names.add(pr["name"])
        if ("body" in pr) == ("raw" in pr):
            raise ValueError(f"probe {pr['name']}: exactly one of body and raw")
        if set(pr) - {"name", "body", "raw", "status", "served"}:
            raise ValueError(
                f"probe {pr['name']}: unknown keys {sorted(set(pr) - {'name', 'body', 'raw', 'status'})}"
            )


def _paths(p: dict) -> list[str]:
    path = p.get("path", [])
    return list(path) if isinstance(path, list) else [path]


def _probes(p: dict, ctx: Ctx) -> list[dict]:
    """A probe marked ``served`` is refused by the engine (it needs a loaded model), so it runs only against a server."""
    return [pr for pr in p["probe"] if ctx.model is not None or not pr.get("served")]


def error_shape(family: str, body) -> str | None:
    """None when ``body`` is a non-empty error object of the family, else what is wrong with it."""
    if not isinstance(body, dict):
        return "body is not a JSON object"
    err = body.get("error")
    if family == "ollama":
        return (
            None
            if isinstance(err, str) and err
            else "not the Ollama error shape (error must be a non-empty string)"
        )
    if family == "anthropic":
        ok = (
            body.get("type") == "error"
            and isinstance(err, dict)
            and err.get("type")
            and err.get("message")
        )
        return (
            None
            if ok
            else "not the Anthropic error shape (type=error, error.type, error.message)"
        )
    ok = isinstance(err, dict) and err.get("message") and err.get("type")
    return None if ok else "not the OpenAI error shape (error.message and error.type)"


def check_probe(client, path: str, family: str, model: str, pr: dict) -> str | None:
    if "raw" in pr:
        r = client.post(
            path,
            content=pr["raw"].encode(),
            headers={"content-type": "application/json"},
        )
    else:
        r = client.post(path, json={"model": model, **pr["body"]})
    want = tuple(pr.get("status", DEFAULT_STATUS))
    if r.status_code not in want:
        return f"{pr['name']}: status {r.status_code} {r.text[:80]!r}, expected {list(want)}"
    try:
        shape = error_shape(family, r.json())
    except ValueError:
        shape = "body is not JSON"
    return f"{pr['name']}: {shape}" if shape else None


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    model = ctx.vars.get("model", "verify-probe-model")
    bad = [
        f"{path} {m}"
        for path in _paths(p)
        for pr in _probes(p, ctx)
        if (m := check_probe(ctx.client, path, p.get("family", "openai"), model, pr))
    ]
    n = len(_probes(p, ctx)) * len(_paths(p))
    if bad:
        raise Fail(
            f"{len(bad)} of {n} probes accepted or mis-shaped: " + " | ".join(bad[:6])
        )
    return Outcome(evidence={"probes": n})


register("error_sweep", run, validate)
