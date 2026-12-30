"""Launcher for the SPEC-48 e2e: runs the CLI in this process with every server-side web search recorded as a JSON line.

Used by s48_e2e.py (set ``S48_SEARCH_TRACE`` to the output file); it records what the model really sent and what the search
pipeline returned, which the HTTP response does not carry: the query, the providers that accept it, whether a weather row
(wttr.in / Open-Meteo URL) came back and the top-5 URLs.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import sys
import time

LIVE_HOSTS = ("wttr.in", "open-meteo.com")


def is_weather_row(url: str) -> bool:
    """A row from a weather source (wttr.in or Open-Meteo), judged by the row's own URL."""
    from urllib.parse import urlsplit

    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in LIVE_HOSTS)


def trace_record(query: str, provider, name: str, rows: list, error: str = "") -> dict:
    """One trace line for a finished search (pure: unit-tested without a server)."""
    accepted = [p.name for p in getattr(provider, "providers", []) if p.accepts(query)]
    return {
        "t": round(time.time(), 2),
        "query": query,
        "provider": name,
        "accepting": accepted,
        "weather_row": any(is_weather_row(r.url) for r in rows),
        "urls": [r.url for r in rows[:5]],
        "titles": [r.title for r in rows[:5]],
        "error": error,
    }


def wrap(run_search, get_provider, path: str):
    def write(record: dict) -> None:
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def traced(query, *a, **kw):
        try:
            name, rows = await run_search(query, *a, **kw)
        except Exception as exc:
            write(
                trace_record(
                    query, get_provider(), "", [], f"{type(exc).__name__}: {exc}"
                )
            )
            raise
        write(trace_record(query, get_provider(), name, rows))
        return name, rows

    return traced


def main() -> None:
    _hermetic.scrub(in_place=True)
    import os

    path = os.environ["S48_SEARCH_TRACE"]
    from yunshu_gateway.server_tools import runtime, search

    traced = wrap(search.run_search, search.get_provider, path)
    runtime.run_search = traced
    search.run_search = (
        traced  # routes that import it at call time (Ollama /api/web_search)
    )
    from yunshu_cli import main as cli_main

    sys.argv = ["yunshu", *sys.argv[1:]]
    cli_main()


if __name__ == "__main__":
    main()
