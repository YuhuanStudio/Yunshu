"""Parallel providers, bounded deadlines, RRF and a query-free health snapshot."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from yunshu_engine import settings

from .search import (
    FallbackChain,
    SearchError,
    SearchProvider,
    SearchResult,
    _clean,
    _filter,
    _raise_http,
)

logger = logging.getLogger(__name__)


class Marginalia(SearchProvider):
    """Independent small-web index; a configured key is an explicit opt-in."""

    name = "marginalia"

    def __init__(self, key):
        self.key = key

    async def search(self, query, *, limit, client, options=None, **kwargs):
        r = await client.get(
            "https://api2.marginalia-search.com/search",
            params={
                "query": query,
                "count": min(100, max(1, limit * 2)),
                "nsfw": int(bool((options or {}).get("safe_search"))),
            },
            headers={"API-Key": self.key},
        )
        _raise_http(r, "Marginalia")
        return [
            SearchResult(
                _clean(x.get("title"), 300), x["url"], _clean(x.get("description"))
            )
            for x in r.json().get("results", [])
            if x.get("url")
        ][: limit * 2]


class Mojeek(SearchProvider):
    """Official independent-index API; no model or additional service required."""

    name = "mojeek"
    capabilities = {"content": False, "freshness": True, "domain_filter": False}

    def __init__(self, key):
        self.key = key

    async def search(
        self, query, *, limit, client, options=None, user_location=None, **kwargs
    ):
        options = options or {}
        params = {
            "q": query,
            "api_key": self.key,
            "fmt": "json",
            "t": min(10, max(1, limit * 2)),
            "date": 1,
            "safe": int(bool(options.get("safe_search"))),
        }
        language = options.get("language")
        if language and len(language) == 2:
            params.update(lb=language.upper(), lbb=100)
        if user_location and user_location.get("country"):
            params.update(rb=user_location["country"].upper(), rbb=10)
        # The local date filter remains authoritative (Mojeek's `before` is exclusive).
        for field, upstream in (("start_date", "since"), ("end_date", "before")):
            if options.get(field):
                from datetime import date, timedelta

                day = date.fromisoformat(options[field])
                if field == "end_date":
                    if day == date.max:
                        continue
                    day += timedelta(days=1)
                params[upstream] = day.strftime("%Y%m%d")
        r = await client.get("https://api.mojeek.com/search", params=params)
        _raise_http(r, "Mojeek")
        data = r.json()["response"]
        if data.get("status") != "OK":
            # Never echo upstream text: it can contain query strings or credentials.
            raise SearchError("unavailable", "Mojeek returned an API error")
        return [
            SearchResult(
                _clean(x.get("title"), 300),
                x["url"],
                _clean(x.get("desc")),
                x.get("date"),
            )
            for x in data.get("results", [])
            if x.get("url")
        ][: limit * 2]


class Mwmbl(SearchProvider):
    name = "mwmbl"

    async def search(self, query, *, limit, client, **kwargs):
        r = await client.get(
            "https://api.mwmbl.org/api/v2/search/", params={"q": query}
        )
        _raise_http(r, "Mwmbl")
        return [
            SearchResult(
                _clean(x.get("title"), 300), x["url"], _clean(x.get("content"))
            )
            for x in r.json().get("results", [])
            if x.get("url")
        ][: limit * 2]


@dataclass
class Health:
    requests: int = 0
    successes: int = 0
    consecutive_failures: int = 0
    latency_ms: float = 0
    disabled_until: float = 0
    last_error: str = ""
    probing: bool = False
    # calls on the local day ``day`` (YYYY-MM-DD): the paid-provider daily cap and the console's usage column
    day: str = ""
    today: int = 0
    # the last thing this source said, to a search or to a test by hand
    last_reason: str = ""
    last_status: int | None = None
    last_at: float = 0
    last_test: bool = False

    def answered(self, reason: str, status: int | None, *, test: bool) -> None:
        self.last_reason, self.last_status = reason, status
        self.last_at, self.last_test = time.time(), test


def failure(exc: BaseException) -> tuple[str, int | None]:
    """``(reason, HTTP status)`` of a failed search, for people."""
    if isinstance(exc, SearchError):
        return exc.reason or exc.code, exc.status
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout", None
    if isinstance(exc, httpx.HTTPError):
        return "network", None
    return "layout", None  # the answer could not be read


def record_test(
    provider, error: BaseException | None, status: int | None = None
) -> None:
    """A test by hand is not counted as a request; a success ends the pause."""
    state = _health.setdefault(_identity(provider), Health())
    if error is None:
        state.answered("ok", status, test=True)
        state.disabled_until, state.consecutive_failures, state.last_error = 0, 0, ""
    else:
        state.answered(*failure(error), test=True)
    save_health()


def health_of(provider) -> dict | None:
    """This provider's row (by its current key or address), from memory else from the saved file."""
    ident = _identity(provider)
    return health_snapshot().get(ident) or (read_health().get("providers") or {}).get(
        ident
    )


_health: dict[str, Health] = {}


def canonical_url(url):
    parts = urlsplit(url)
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid")
    ]
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path or "/",
            urlencode(query),
            "",
        )
    )


def health_snapshot():
    now = time.time()
    return {
        name: {
            **asdict(value),
            "success_rate": value.successes / value.requests
            if value.requests
            else None,
            "backoff_seconds": max(0, value.disabled_until - now),
        }
        for name, value in _health.items()
    }


def snapshot_path():
    return Path(settings.get("YUNSHU_WEB_SEARCH_HEALTH_FILE")).expanduser()


def read_health():
    try:
        path = snapshot_path()
        if path.stat().st_size > 65536:
            return {}
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_health():
    # Contains provider names, health and timings only; no queries, URLs or keys.
    try:
        path = snapshot_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"updated_at": time.time(), "providers": health_snapshot()})
        )
        tmp.replace(path)
    except OSError:
        logger.debug("Could not write provider health", exc_info=True)


_SKIPPED = (
    object()
)  # a provider that does not answer this kind of query: neither a result nor a failure


async def _first_then_grace(tasks, grace, required=frozenset()):
    """Return as soon as one provider has rows, giving the rest `grace` more seconds.

    Slow providers are cancelled (their circuit is not charged); with no rows yet we
    keep waiting, so the per-provider timeout stays the only hard deadline. A ``required`` task (a live-data source chosen
    by intent routing: the weather or news answer itself) is always waited for up to that timeout, grace or not.
    """
    pending = set(tasks)
    done_batches = []
    deadline = None
    while pending:
        timeout = None if deadline is None else max(0, deadline - time.monotonic())
        done, pending = await asyncio.wait(
            pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if not done:
            if pending & required:
                deadline = None  # the grace is for general providers only
                continue
            break
        for task in done:
            done_batches.append(task.result())
            if deadline is None and task.result()[1]:
                deadline = time.monotonic() + grace
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    return done_batches


# metered providers (each call spends the user's credits or money): asked only when the free sources fall short
PAID = frozenset({"brave", "tavily", "exa", "serper", "perplexity", "mojeek"})
FREE_ENOUGH = 3  # rows from the free sources that make a paid call unnecessary


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _restore_usage() -> None:
    """Carry today's per-provider call counts across a restart (the daily cap must not reset with the process)."""
    snap = read_health().get("providers") or {}
    for ident, row in snap.items():
        if isinstance(row, dict) and row.get("day") == _today():
            state = _health.setdefault(ident, Health())
            if state.day != _today():
                state.day, state.today = _today(), int(row.get("today") or 0)


def _identity(provider) -> str:
    # Credential/config changes get a new circuit without disclosing the key.
    return str(provider.name) + (
        ""
        + ":"
        + hashlib.sha256(
            str((getattr(provider, "base", ""), getattr(provider, "key", ""))).encode()
        ).hexdigest()[:12]
    )


def paid_capped(provider) -> bool:
    """True when a paid provider has used today's YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT (0 = no cap)."""
    cap = int(settings.get("YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT") or 0)
    if provider.name not in PAID or cap <= 0:
        return False
    state = _health.get(_identity(provider))
    return state is not None and state.day == _today() and state.today >= cap


class Metasearch(FallbackChain):
    """Same provider interface as the older chain. Free sources run together first; paid ones (PAID) are asked only when
    the free sources return fewer than FREE_ENOUGH rows, and each paid one stops for the day at its daily cap (12-17: every
    query went to every keyed provider and a measurement run used up the user's Tavily credits)."""

    def __init__(self, providers):
        super().__init__(providers)
        self.name = "metasearch"
        _restore_usage()

    async def search(self, query, *, limit, client, **kwargs):
        """Free tier, then the paid tier if needed. Per tier: one round; when every provider asked failed (a deadline, a
        cancel, an error) and none gave rows, one more round with fresh deadlines. With no rows at all, ``unavailable``: an
        empty success would tell the model the web has nothing."""
        free = [p for p in self.providers if p.name not in PAID]
        paid = [p for p in self.providers if p.name in PAID and not paid_capped(p)]
        rows: list = []
        asked, errors = 0, []
        named: list[str] = []
        for tier in (free, paid):
            if not tier or len(rows) >= FREE_ENOUGH:
                continue
            for _ in (1, 2):
                got, n, errs = await self._round(
                    query, limit=limit, client=client, providers=tier, **kwargs
                )
                asked, errors = asked + n, errors + errs
                if got or not n or len(errs) < n:
                    break
            if got:
                named.append(
                    self.name
                )  # set by _round: the one contributor, or "metasearch"
            seen = {canonical_url(r.url) for r in rows}
            rows += [r for r in got if canonical_url(r.url) not in seen]
        self.name = named[0] if len(named) == 1 else "metasearch"
        if rows or not asked or len(errors) < asked:
            return rows
        raise SearchError(
            "unavailable",
            f"All {asked} providers asked failed or timed out ({', '.join(errors)}); try again",
        )

    async def _round(self, query, *, limit, client, providers=None, **kwargs):
        providers = self.providers if providers is None else providers

        async def one(provider):
            identity = _identity(provider)
            if not provider.accepts(query):
                return provider.name, [], _SKIPPED
            state = _health.setdefault(identity, Health())
            now = time.time()
            if state.disabled_until > now or state.probing or provider.paused() > 0:
                return provider.name, [], SearchError("unavailable", "circuit open")
            half_open = state.consecutive_failures >= 3
            if half_open:
                state.probing = True
            start = time.perf_counter()
            state.requests += 1
            if state.day != _today():
                state.day, state.today = _today(), 0
            state.today += 1
            error = None
            try:
                timeout = float(settings.get("YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT"))
                options = kwargs.get("options") or {}
                timeout = min(timeout, float(options.get("provider_timeout", timeout)))
                provider_query = query
                allowed = kwargs.get("allowed_domains")
                if allowed and not provider.capabilities["domain_filter"]:
                    provider_query += (
                        " ("
                        + " OR ".join("site:" + domain for domain in allowed[:10])
                        + ")"
                    )
                async with asyncio.timeout(timeout):
                    rows = await provider.search(
                        provider_query, limit=limit, client=client, **kwargs
                    )
                state.successes += 1
                state.consecutive_failures = 0
                state.disabled_until = 0
                state.last_error = ""
                state.answered("ok", None, test=False)
                rows = _filter(
                    rows, kwargs.get("allowed_domains"), kwargs.get("blocked_domains")
                )
            except (
                SearchError,
                httpx.HTTPError,
                TimeoutError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                state.consecutive_failures += 1
                state.last_error = (
                    exc.code if isinstance(exc, SearchError) else type(exc).__name__
                )
                state.answered(*failure(exc), test=False)
                if (
                    state.consecutive_failures >= 3
                    or isinstance(exc, SearchError)
                    and exc.code == "too_many_requests"
                ):
                    asked_for = getattr(exc, "retry_after", None) or 0
                    state.disabled_until = time.time() + max(
                        asked_for,
                        min(3600, 30 * 2 ** min(7, state.consecutive_failures)),
                    )
                rows, error = [], exc
            finally:
                state.latency_ms = (time.perf_counter() - start) * 1000
                state.probing = False
            return provider.name, rows, error

        grace = (kwargs.get("options") or {}).get("serp_grace")
        if grace is None:
            batches = await asyncio.gather(*(one(p) for p in providers))
        else:
            tasks = [asyncio.ensure_future(one(p)) for p in providers]
            required = {
                t
                for t, p in zip(tasks, providers, strict=True)
                if getattr(p, "live", False) and p.accepts(query)
            }
            batches = await _first_then_grace(tasks, grace, required)
        await asyncio.to_thread(save_health)
        scores, results, contributors = {}, {}, []
        errors: list[str] = []
        asked = 0
        for name, rows, error in batches:
            if error is not _SKIPPED:
                asked += 1
            if error is not None and error is not _SKIPPED:
                errors.append(name)
            if rows:
                contributors.append(name)
            seen = set()
            for pos, row in enumerate(rows):
                url = canonical_url(row.url)
                if url in seen:
                    continue
                seen.add(url)
                weight = next((p.weight for p in providers if p.name == name), 1.0)
                scores[url] = scores.get(url, 0) + weight / (61 + pos)
                if url not in results or len(row.snippet) > len(results[url].snippet):
                    results[url] = row
        self.name = contributors[0] if len(contributors) == 1 else "metasearch"
        ordered = [
            results[url] for url in sorted(results, key=lambda url: (-scores[url], url))
        ]
        return ordered, asked, errors
