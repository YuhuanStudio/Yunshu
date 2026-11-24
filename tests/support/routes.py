"""Route enumeration shared by test_route_coverage.py and test_api_doc.py."""

from __future__ import annotations


def enumerate_routes(app) -> set[str]:
    """Every (method, path) the app serves, websockets included, as 'METHOD /path'.

    FastAPI 0.13x keeps included routers as lazy `_IncludedRouter` nodes, older versions flatten
    them; both are walked. HEAD (implied by GET) and OPTIONS are not separate routes."""

    def walk(routes):
        for r in routes:
            if hasattr(r, "effective_candidates"):
                yield from walk(r.effective_candidates())
                continue
            orig = getattr(r, "original_route", r)
            path = getattr(r, "path", "") or getattr(orig, "path", "")
            if "WebSocket" in type(orig).__name__:
                yield "WS " + path
            else:
                for m in getattr(orig, "methods", None) or ():
                    if m not in ("HEAD", "OPTIONS"):
                        yield f"{m} {path}"

    return set(walk(app.routes))
