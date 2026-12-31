"""frontend/docs/api/overview.mdx names only routes the gateway really registers.

The page is a hand-written overview (docs/guides/API_SURFACE.md carries the full route matrix, kept honest by
test_route_coverage.py and test_api_surface_verified.py), so this guard cannot regenerate it. It reads every route
the page states, as a table row (``| METHOD | `path`, `path` | notes |``), a ``### METHOD `path` `` heading or a
``METHOD /path`` token in the prose, and fails when the app does not serve that method and path: a route renamed
or removed in the code but still documented is drift. Path variable names are ignored (``{id}`` == ``{response_id}``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.support.routes import enumerate_routes

API_MD = (
    Path(__file__).resolve().parents[2] / "frontend" / "docs" / "api" / "overview.mdx"
)
_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "WS")
_METHOD_LIST = r"(?:(?:GET|POST|PUT|PATCH|DELETE|WS)(?:/|\b))+"


def _norm(path: str) -> str:
    return re.sub(
        r"\{([^}]*)\}",
        lambda m: "{*}" if m[1].endswith(":path") else "{}",
        path.rstrip("/") or "/",
    )


def is_served(method, path, served):
    return any(
        (method == "*" or method == registered_method)
        and re.fullmatch(re.escape(registered_path).replace(r"\{\*\}", ".+"), path)
        for registered_method, registered_path in served
    )


def _split_methods(text: str) -> list[str]:
    return [m for m in re.split(r"[/,\s]+", text.strip()) if m in _METHODS]


def documented_routes(text: str) -> set[tuple[str, str]]:
    """(method, normalised path) for every route API.md states; method '*' means any."""
    found: set[tuple[str, str]] = set()
    for line in text.splitlines():
        row = re.match(r"^\|\s*(" + _METHOD_LIST + r")\s*\|([^|]+)\|", line)
        if row:
            methods = _split_methods(row.group(1))
            cell = row.group(2)
            under_v1 = "also under `/v1`" in cell
            cell = cell.replace("(also under `/v1`)", "")
            for path in re.findall(r"`(/[^`\s]*)`", cell):
                for m in methods:
                    found.add((m, _norm(path)))
                if under_v1 and not path.startswith("/v1"):
                    for m in methods:
                        found.add((m, _norm("/v1" + path)))
            continue
        head = re.match(r"^#{2,4}\s+(" + _METHOD_LIST + r")\s+`(/[^`\s]*)`", line)
        if head:
            for m in _split_methods(head.group(1)):
                found.add((m, _norm(head.group(2))))
    for methods, path in re.findall(r"`(" + _METHOD_LIST + r")\s+(/[^`\s,]+)`", text):
        for m in _split_methods(methods):
            found.add((m, _norm(path)))
    for path in re.findall(r"`(/api/[a-z_/{}]+)`", text):
        found.add(("*", _norm(path)))
    return found


@pytest.fixture(scope="module")
def served() -> set[tuple[str, str]]:
    from yunshu_gateway.main import create_app

    out: set[tuple[str, str]] = set()
    for route in enumerate_routes(create_app()):
        method, path = route.split(" ", 1)
        out.add((method, _norm(path)))
    return out


def test_parser_reads_tables_headings_and_prose():
    text = "\n".join(
        [
            "| POST/GET | `/v1/a`, `/v1/b/{id}` | n |",
            "| POST | `/tokenize` (also under `/v1`) | n |",
            "### WS `/v1/rt` — x",
            "see `GET/POST /v1/c/{x}`",
            "`/api/chat`, `/api/tags`",
        ]
    )
    got = documented_routes(text)
    assert {
        ("POST", "/v1/a"),
        ("GET", "/v1/a"),
        ("POST", "/v1/b/{}"),
        ("GET", "/v1/b/{}"),
    } <= got
    assert (
        ("WS", "/v1/rt") in got
        and ("GET", "/v1/c/{}") in got
        and ("POST", "/v1/c/{}") in got
    )
    assert ("*", "/api/chat") in got and ("*", "/api/tags") in got


def test_every_route_api_md_states_is_served(served):
    documented = documented_routes(API_MD.read_text())
    assert len(documented) > 30, (
        "the parser found almost nothing: did the page format change?"
    )
    missing = sorted(f"{m} {p}" for m, p in documented if not is_served(m, p, served))
    assert not missing, (
        "frontend/docs/api/overview.mdx states routes the gateway does not serve (renamed or removed in the code): "
        f"{missing}"
    )


def test_path_converter_covers_gemini_actions_without_accepting_other_routes():
    routes = {("POST", _norm("/v1beta/models/{model_action:path}"))}
    assert is_served("POST", _norm("/v1beta/models/{model}:generateContent"), routes)
    assert not is_served("GET", _norm("/v1beta/models/{model}:generateContent"), routes)
    assert not is_served("POST", "/v1beta/missing", routes)
