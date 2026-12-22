"""SPEC-51 addendum: recover the open_page failure REASON for the urls a telemetry run recorded.

Neither production surface exposes the FetchError code behind a failed open_page call (the chat
extras carry {query, status}; the tool-result text — which does carry url+reason — never leaves
the server; the WARNING log is metadata-only by design). This script re-fetches every recorded
failed open_page url CLIENT-SIDE with the repo's own research/fetcher.py — the same code
production runs — and classifies what the fetcher says:

    blocked            FetchError url_not_allowed (robots.txt, domain filter, cross-origin redirect)
    not_found          url_not_accessible "HTTP 404" — the url is dead (a hallucinated or rotted
                       link the model proposed), not a slow network
    http_4xx http_5xx  any other HTTP status the origin answered with (403, 500, ...)
    timeout            TimeoutError, or url_not_accessible "timed out" / an httpx *Timeout
    network_error      url_not_accessible with any other transport message (ConnectError,
                       too many redirects, ...)
    rate_limited       FetchError too_many_requests (origin admission table)
    thin_js_likely     the fetch succeeded but the text is near-empty (a JS-only page renders
                       nothing server-side; production counts this a SUCCESS with useless content)
    retry_succeeded    the fetch succeeds now — the production failure was transient (admission
                       state, a slow moment, the 4 s open_page deadline)

Usage:
    uv run python scripts/research/s51_openpage_reasons.py \
        --telemetry /path/prod_op_telemetry.jsonl --out /path/openpage_reasons.jsonl
No GPU work; it is an HTTP client like the measurement harness. A url already classified is
skipped when --resume is given (appends otherwise).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

THIN_CHARS = 500  # below this a fetched page is near-empty: JS-only rendering or a stub


def classify(exc_or_text):
    """(category, detail) from a fetch outcome: the exception the fetcher raised, or its text."""
    if isinstance(exc_or_text, BaseException):
        code = getattr(exc_or_text, "code", None)
        msg = getattr(exc_or_text, "message", "") or str(exc_or_text)
        if code == "url_not_allowed":
            return "blocked", msg[:160]
        if code == "too_many_requests":
            return "rate_limited", msg[:160]
        if code == "url_not_accessible" or isinstance(exc_or_text, TimeoutError):
            # webfetch raises url_not_accessible for four distinct things: "timed out",
            # "HTTP <status>" (a real response the origin refused), httpx transport errors
            # ("ConnectError: ...", "ReadTimeout: ...") and "too many redirects". Only the
            # first two timeout shapes are timeouts; a 404 is a dead url, not a slow network.
            m = re.match(r"HTTP (\d{3})", msg)
            if m:
                status = int(m.group(1))
                if status == 404:
                    return "not_found", msg[:160]
                return f"http_{status // 100}xx", msg[:160]
            if isinstance(exc_or_text, TimeoutError) or "timeout" in msg.lower():
                return "timeout", msg[:160]
            return "network_error", msg[:160]
        return "other_error", f"{code}: {msg}"[:160]
    text = exc_or_text or ""
    if len(text) < THIN_CHARS:
        return "thin_js_likely", f"text_chars={len(text)}"
    return "retry_succeeded", f"text_chars={len(text)}"


async def fetch_one(url: str):
    from yunshu_gateway.server_tools.research.fetcher import page

    try:
        result = await asyncio.wait_for(page(url, automated=True), timeout=15)
        return result.text or ""
    except Exception as e:  # noqa: BLE001
        return e


async def main_async(args) -> None:
    seen: set[str] = set()
    mode = "w"
    if args.resume and Path(args.out).exists():
        mode = "a"
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["url"])
                except (ValueError, KeyError):
                    continue

    failed_urls: dict[str, list[str]] = {}  # url -> message ids
    with open(args.telemetry, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            for c in rec.get("calls") or []:
                if (
                    c.get("type") == "open_page"
                    and c.get("status") == "failed"
                    and c.get("url")
                ):
                    failed_urls.setdefault(c["url"], []).append(rec.get("id", "?"))
    todo = [(u, ids) for u, ids in failed_urls.items() if u not in seen]
    print(
        f"telemetry: {sum(len(v) for v in failed_urls.values())} failed open_page calls "
        f"across {len(failed_urls)} urls; {len(todo)} to classify",
        flush=True,
    )

    sem = asyncio.Semaphore(4)  # the fetcher's own global cap is 4; match it
    with open(args.out, mode, encoding="utf-8") as out:

        async def one(url: str, ids: list[str]):
            async with sem:
                outcome = await fetch_one(url)
            cat, detail = classify(outcome)
            rec = {
                "url": url,
                "host": urlsplit(url).hostname or "?",
                "message_ids": ids[:8],
                "category": cat,
                "detail": detail,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{cat:16} {url[:90]} ({detail[:60]})", flush=True)

        await asyncio.gather(*(one(u, i) for u, i in todo))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry", required=True, help="prod_op_telemetry.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
