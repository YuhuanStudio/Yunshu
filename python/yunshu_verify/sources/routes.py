"""`route:METHOD /path` from the live FastAPI app (websockets as `WS`), console admin routes included."""

from __future__ import annotations

import logging
import sys

from .. import REPO_ROOT
from ..items import Item
from .legacy import route_checks


def _walk(routes):
    # FastAPI keeps included routers as lazy nodes in recent versions and flattens them in older ones.
    for r in routes:
        if hasattr(r, "effective_candidates"):
            yield from _walk(r.effective_candidates())
            continue
        orig = getattr(r, "original_route", r)
        path = getattr(r, "path", "") or getattr(orig, "path", "")
        if "WebSocket" in type(orig).__name__:
            yield "WS " + path
        else:
            for m in getattr(orig, "methods", None) or ():
                if m not in ("HEAD", "OPTIONS"):
                    yield f"{m} {path}"


def served_routes() -> set[str]:
    python_dir = str(REPO_ROOT / "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    from yunshu_gateway.main import create_app

    logging.getLogger("yunshu_gateway.main").setLevel(
        logging.ERROR
    )  # the no-auth-token warning is not news here

    return set(_walk(create_app().routes))


def extract() -> list[Item]:
    checks, exempt = route_checks()
    items = []
    for route in sorted(served_routes()):
        auto = ("legacy-exempt", exempt[route]) if route in exempt else None
        cover = tuple(
            f"legacy:route_checks.{name}"
            for name, served, routes in checks
            if served and route in routes
        )
        items.append(
            Item(
                f"route:{route}",
                "route",
                "python/yunshu_gateway/routers",
                "",
                auto,
                cover,
            )
        )
    return items
