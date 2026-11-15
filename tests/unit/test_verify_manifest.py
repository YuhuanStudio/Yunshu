"""The coverage guard: every item the code declares is mapped, excluded or in the shrink-only baseline.

A new setting, route, CLI command, feature cell, engine kind, kernel, console page or catalog model that no test
spec or written exclusion names fails here (`yunshu-verify coverage` prints the same list). The CPU-only manifest
needs the gateway app and the CLI importable, nothing else.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import manifest  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return manifest.build()


@pytest.fixture(scope="module")
def report(items):
    return cov.evaluate_repo(items)


def test_every_source_yields_items(items):
    by = manifest.counts(items)
    for kind in manifest.SOURCES:
        assert by[kind] > 0, f"source {kind} produced nothing"
    assert by["route"] > 150 and by["setting"] > 300 and by["feature"] > 400


def test_settings_cover_the_whole_registry(items):
    from yunshu_verify.sources.settings import _registry

    named = {
        i.id.split(":", 1)[1].split("=", 1)[0]
        for i in items.values()
        if i.kind == "setting"
    }
    assert named == set(_registry())


def test_routes_include_http_websocket_and_console_admin(items):
    for r in ("route:POST /v1/chat/completions", "route:WS /v1/realtime"):
        assert r in items
    assert any(
        i.startswith("route:") and "/admin" in i or "/yunshu/" in i for i in items
    )


def test_cli_tree_has_commands(items):
    assert "cli:yunshu serve" in items and "cli:yunshu cache gc" in items
    assert "cli:yunshu models list" not in items  # an alias of `model`, one item


def test_nothing_unmapped_and_baseline_is_current(report):
    assert not report.problems, "\n".join(report.problems[:40])


def test_baseline_is_sorted_and_unique():
    ids = cov.load_baseline()
    assert ids == sorted(set(ids))


def test_baseline_holds_only_real_gaps(items, report):
    for b in cov.load_baseline():
        assert items[b].auto_exclusion is None, (
            f"{b} is excluded by its source; it does not belong in the baseline"
        )


def test_legacy_items_cover_every_old_tool(items):
    tools = {
        i.split(":", 1)[1].split(".", 1)[0]
        for i, it in items.items()
        if it.kind == "legacy"
    }
    assert {
        "yv",
        "verify",
        "route_checks",
        "regression",
        "gate",
        "fullcmp",
        "m3sweep",
        "famcheck",
        "capmatrix",
        "realmodel",
    } <= tools
