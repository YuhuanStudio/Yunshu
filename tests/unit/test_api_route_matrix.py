"""docs/guides/API_SURFACE.md "Route matrix": the table and the app list the same routes.

The matrix is one row per served route (`| METHOD | `path` | family | fidelity | notes |`). A route renamed or removed in the code
but still in the matrix, a new route with no row, a duplicate row, an unknown fidelity or a `gaps` row without a note is drift.
The app is built with YUNSHU_DEBUG_ROUTES=1 so the `/debug/*` routes (off by default) are rows too. The other route tables of the
page (first cell `` `METHOD /path` ``) must also name routes the app serves.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.support.routes import enumerate_routes

DOC = Path(__file__).resolve().parents[2] / "docs" / "guides" / "API_SURFACE.md"
FIDELITY = {"spec", "gaps", "compat", "extension", "framework"}
FAMILIES = {
    "OpenAI",
    "Anthropic",
    "Gemini",
    "Ollama",
    "LM Studio",
    "MCP",
    "Tavily",
    "vLLM / llama.cpp",
    "Yunshu",
    "Console",
    "Ops",
    "Framework",
}
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "WS")


def _norm(path: str) -> str:
    """Path variables are anonymous; a Gemini `{model}:action` suffix is dropped (one route serves every action)."""
    path = re.sub(r"\{[^}]*\}", "{}", path.rstrip("/") or "/")
    return re.sub(r"(?<=\{\}):[A-Za-z]+$", "", path)


def matrix_rows(text: str) -> list[tuple[str, str, str, str, str]]:
    """(method, path, family, fidelity, notes) of the rows under '## Route matrix'."""
    rows = []
    in_section = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = line.strip() == "## Route matrix"
            continue
        if not in_section:
            continue
        m = re.match(
            r"^\|\s*(GET|POST|PUT|PATCH|DELETE|WS)\s*\|\s*`(/[^`]*)`\s*\|(.*)$", line
        )
        if m:
            cells = [c.strip() for c in m.group(3).split("|")]
            rows.append((m.group(1), m.group(2), *cells[:3]))
    return rows


@pytest.fixture(scope="module")
def served(monkeypatch_module=None):
    import os

    prev = os.environ.get("YUNSHU_DEBUG_ROUTES")
    os.environ["YUNSHU_DEBUG_ROUTES"] = "1"
    try:
        from yunshu_gateway.main import create_app

        routes = enumerate_routes(create_app())
    finally:
        if prev is None:
            os.environ.pop("YUNSHU_DEBUG_ROUTES", None)
        else:
            os.environ["YUNSHU_DEBUG_ROUTES"] = prev
    out = set()
    for r in routes:
        method, path = r.split(" ", 1)
        out.add((method, _norm(path)))
    return out


def test_parser_reads_rows_only_from_the_matrix_section():
    text = "\n".join(
        [
            "## Other",
            "| POST | `/v1/x` | OpenAI | spec | n |",
            "## Route matrix",
            "| Method | Route | Family | Fidelity | Notes |",
            "|---|---|---|---|---|",
            "| GET | `/v1/a/{id}` | OpenAI | spec | |",
            "| WS | `/v1/rt` | OpenAI | gaps | note |",
            "## OpenAI",
            "| GET | `/v1/y` | OpenAI | spec | |",
        ]
    )
    assert matrix_rows(text) == [
        ("GET", "/v1/a/{id}", "OpenAI", "spec", ""),
        ("WS", "/v1/rt", "OpenAI", "gaps", "note"),
    ]


def test_matrix_is_present_and_well_formed():
    rows = matrix_rows(DOC.read_text())
    assert len(rows) > 150, "the Route matrix is missing or its format changed"
    seen = set()
    for method, path, family, fidelity, notes in rows:
        key = (method, _norm(path))
        assert key not in seen, f"duplicate matrix row: {method} {path}"
        seen.add(key)
        assert family in FAMILIES, f"{method} {path}: unknown family {family!r}"
        assert fidelity in FIDELITY, f"{method} {path}: unknown fidelity {fidelity!r}"
        if fidelity == "gaps":
            assert notes, (
                f"{method} {path}: a gaps row must say what is accepted and ignored"
            )


def test_every_matrix_row_is_served(served):
    missing = sorted(
        f"{m} {p}"
        for m, p, *_ in matrix_rows(DOC.read_text())
        if (m, _norm(p)) not in served
    )
    assert not missing, (
        "API_SURFACE.md Route matrix lists routes the app does not serve "
        f"(renamed or removed in the code): {missing}"
    )


def test_every_served_route_has_a_matrix_row(served):
    listed = {(m, _norm(p)) for m, p, *_ in matrix_rows(DOC.read_text())}
    undocumented = sorted(f"{m} {p}" for m, p in served - listed)
    assert not undocumented, (
        "routes the app serves with no row in the API_SURFACE.md Route matrix "
        f"(add a row with its family and fidelity): {undocumented}"
    )


def _first_cell_routes(text: str) -> set[tuple[str, str]]:
    """(method, path) tokens in the first cell of every other table row: `POST /v1/x`, `GET/POST/DELETE /v1/y/{id}`."""
    out = set()
    skip = False
    for line in text.splitlines():
        if line.startswith("## "):
            # the matrix is checked on its own; "Removed" lists routes that are gone on purpose
            skip = line.strip() in ("## Route matrix", "## Removed")
        if skip or not line.startswith("| `"):
            continue
        first = line.split("|")[1]
        for methods, path in re.findall(
            r"`((?:(?:GET|POST|PUT|PATCH|DELETE|WS)/?)+) (/[A-Za-z0-9_\-./{}:*]+)`",
            first,
        ):
            if path.endswith("/*") or "*" in path:
                continue
            for m in methods.split("/"):
                if m in METHODS:
                    out.add((m, _norm(path)))
    return out


def test_route_tables_name_only_served_routes(served):
    served_paths = {p for _, p in served}
    missing = sorted(
        f"{m} {p}"
        for m, p in _first_cell_routes(DOC.read_text())
        if (m, p) not in served
        # a table row may name the same path under every method of a family: only a path nobody serves is drift
        and p not in served_paths
    )
    assert not missing, (
        f"API_SURFACE.md tables name routes the app does not serve: {missing}"
    )
