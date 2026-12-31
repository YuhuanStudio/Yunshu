"""The console process: the web console, a reverse proxy to the engine API, and the history.

One light ASGI app (FastAPI, httpx, SQLite; it never imports MLX):

* ``/console/``     the built web console and docs (revalidated shell, immutable hashed assets);
* ``/v1/yunshu/metrics/history``, ``/v1/yunshu/requests/history``, ``/v1/yunshu/console``
                    answered here from the history store, so they work while the engine is down;
* everything else   proxied to the engine unchanged (methods, bodies, streams, WebSockets), so the
                    browser talks to this one origin. The caller's ``Authorization`` / ``x-api-key``
                    reach the engine as sent; when the engine is unreachable the proxy answers 502
                    ``engine_unreachable`` at once.

The engine does not depend on this process: if it dies, the engine is unaffected, and while the
engine restarts or crashes this process keeps serving the console and recording the gap.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import logging
import re
import sqlite3
import time as _time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from starlette.background import BackgroundTask
from starlette.datastructures import Headers
from starlette.responses import (
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from . import credentials
from .agent import orphans
from .discovery import Discovery
from .pause import Pause
from .poller import FIELDS, Poller
from .source_hash import source_dir, source_hash
from .store import HistoryStore

logger = logging.getLogger(__name__)

# Hop-by-hop headers (RFC 9110 7.6.1) are for one connection and never forwarded either way.
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
# Not forwarded to the engine: it would see the browser's origin, not a same-origin caller.
DROP_REQUEST = HOP | {"host", "origin", "referer", "content-length"}
DROP_RESPONSE = HOP | {"content-length"}


async def _event_stream_until_switch(upstream: httpx.Response, switched: asyncio.Event):
    """End a proxied event stream promptly when discovery selects another engine."""
    iterator = upstream.aiter_raw().__aiter__()
    try:
        while not switched.is_set():
            chunk = asyncio.ensure_future(anext(iterator))
            change = asyncio.create_task(switched.wait())
            try:
                done, _ = await asyncio.wait(
                    {chunk, change}, return_when=asyncio.FIRST_COMPLETED
                )
                if change in done:
                    break
                try:
                    yield chunk.result()
                except StopAsyncIteration:
                    break
            finally:
                for task in (chunk, change):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(chunk, change, return_exceptions=True)
    finally:
        await upstream.aclose()


def default_static_dir() -> Path:
    """The built console, next to the engine package (found without importing it)."""
    spec = importlib.util.find_spec("yunshu_gateway")
    base = (
        Path(list(spec.submodule_search_locations)[0])
        if spec and spec.submodule_search_locations
        else Path(__file__).parent
    )
    return base / "console_static"


class ConsoleStaticFiles(StaticFiles):
    """Hash-routed Vite assets rooted at the console build directory."""

    def __init__(self, directory: Path) -> None:
        self._root = directory
        super().__init__(
            directory=str(directory), html=True, check_dir=False, follow_symlink=False
        )

    async def check_config(self) -> None:
        """An absent build is a request-time 404, not a startup failure."""

    async def get_response(self, path: str, scope: Scope):
        if not self._root.is_dir() or not (self._root / "index.html").is_file():
            return Response(
                "Yunshu Console is not built. Run `cd frontend && pnpm build` to create python/yunshu_gateway/console_static.",
                status_code=404,
                media_type="text/plain",
            )
        response = await super().get_response(path, scope)
        # The page shell is revalidated on every load so a new build is picked up at once.
        if path in ("", ".", "index.html") or path.endswith("/"):
            response.headers["Cache-Control"] = "no-cache"
        return response


def _presented(headers) -> str | None:
    auth = str(headers.get("authorization", ""))
    if auth.startswith("Bearer "):
        return auth[7:]
    key = headers.get("x-api-key")
    return str(key) if key else None


_KEYS: Any = None


def _key_reader():
    """The process-wide read-only view of the key file (the gateway's store writes it)."""
    global _KEYS
    if _KEYS is None:
        from yunshu_common.keys import KeyFileReader

        _KEYS = KeyFileReader()
    return _KEYS


_AGENT_PREFIX = "/v1/yunshu/agent"
_AGENT_KEY_MESSAGE = (
    "Yunshu is behind a proxy, so it cannot tell that you are at this Mac. Enter an admin key or the admin "
    "token in the console's Settings to use the coding agent."
)


class AgentKeyMiddleware:
    """Behind a proxy no address is enough for the agent, which edits files and runs commands: its HTTP and
    WebSocket routes want the admin credential there. Its routes go on to judge who the caller is. Plain ASGI, so
    that no other answer of the console is wrapped."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket") and scope["path"].startswith(
            _AGENT_PREFIX
        ):
            headers = Headers(scope=scope)
            if _agent_needs_key(headers) and not _holds_agent_key(headers):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    refused = JSONResponse(
                        {"detail": _AGENT_KEY_MESSAGE, "code": "agent_key_required"},
                        status_code=403,
                    )
                    await refused(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _agent_needs_key(headers) -> bool:
    from yunshu_engine import settings
    from yunshu_gateway.local_operator import came_through_proxy

    return bool(settings.get("YUNSHU_BEHIND_PROXY")) or came_through_proxy(headers)


def _holds_agent_key(headers) -> bool:
    from yunshu_common.token_compare import tokens_equal
    from yunshu_engine import settings

    presented = _presented(headers)
    if not presented:
        return False
    token = settings.get("YUNSHU_AUTH_TOKEN")
    if token and tokens_equal(presented, str(token)):
        return True
    return bool(_key_reader().has_scope(presented, "admin"))


_VERDICT_TTL_S = 5.0
_VERDICT_MAX = 256


async def _ask_engine(
    request: Request, presented: str | None
) -> tuple[int, str] | None:
    """What the engine this console follows says about the caller: ``(200, "")`` or ``(401|403|429, why)``;
    None when it cannot be asked. With a credential: may it read the key list (admin only)? Without one: is the
    engine open to this caller at all? A key is good only for the engine that answered."""
    from yunshu_gateway.local_operator import came_through_proxy

    state = request.app.state
    cache: dict = state.verdicts
    slot = (
        state.engine_url,
        hashlib.sha256((presented or "").encode("utf-8", "surrogatepass")).hexdigest(),
        request.client.host if request.client else "",
        request.headers.get("x-forwarded-for", ""),
        came_through_proxy(request.headers),
    )
    now = _time.monotonic()
    held: tuple[float, tuple[int, str]] | None = cache.get(slot)
    if held is not None and now < held[0]:
        return held[1]
    path = "v1/yunshu/keys" if presented else "v1/models"
    try:
        answer = await state.http.get(
            proxy_url(state.engine_url, path),
            headers=proxy_headers(request),
            timeout=3.0,
        )
    except (httpx.HTTPError, httpx.InvalidURL):
        return None
    if answer.status_code == 200:
        verdict = (200, "")
    elif answer.status_code in (401, 403, 429):
        try:
            why = str(answer.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            why = "The engine refused this credential."
        verdict = (answer.status_code, why)
    else:
        return None
    if len(cache) >= _VERDICT_MAX:
        cache.clear()
    cache[slot] = (now + _VERDICT_TTL_S, verdict)
    return verdict


async def check_access(request: Request) -> str:
    """Who may read the console's own routes (history, requests, the engine list): the person at this Mac, a
    caller whose credential the followed engine accepts as admin, or anyone when that engine is open. The
    console's own key file is not the authority (it may run with another HOME than the engine); it is used only
    while the engine cannot be asked. Fails closed. Returns "disabled", "operator", "key" or "open"."""
    from yunshu_common.token_compare import tokens_equal
    from yunshu_engine import settings
    from yunshu_gateway.local_operator import local_operator

    if settings.get("YUNSHU_AUTH_DISABLED"):
        return "disabled"
    if local_operator(request):
        return "operator"
    token = str(settings.get("YUNSHU_AUTH_TOKEN") or "")
    keys = _key_reader()
    configured = bool(token) or keys.has_keys()
    presented = _presented(request.headers)
    bearer = {"WWW-Authenticate": "Bearer"}
    if presented:
        verdict = await _ask_engine(request, presented)
        if verdict is not None:
            if verdict[0] == 200:
                return "key"
            raise HTTPException(
                verdict[0], verdict[1], headers=bearer if verdict[0] == 401 else None
            )
        if (token and tokens_equal(presented, token)) or keys.has_scope(
            presented, "admin"
        ):
            return "key"
        if keys.is_valid(presented):
            raise HTTPException(
                403, "This key cannot read the console: it needs the admin scope."
            )
    elif not configured:
        verdict = await _ask_engine(request, None)
        if verdict is not None and verdict[0] == 200:
            return "open"
    raise HTTPException(401, "Invalid or missing Authorization header", headers=bearer)


def _require_operator_when_open(access: str, request: Request) -> None:
    """On an open engine, changes and the request history (which the engine refuses to others) stay on this
    Mac."""
    from yunshu_gateway.local_operator import local_operator

    if access == "open" and not local_operator(request):
        raise HTTPException(
            403, "Only the person at this Mac can do this without a key."
        )


def proxy_url(base: str, path: str, query: bytes = b"") -> httpx.URL:
    """Use the attached origin exactly as the reverse proxy does."""
    return httpx.URL(base).copy_with(path="/" + path.lstrip("/"), query=query or None)


def proxy_headers(request: Request | WebSocket) -> list[tuple[str, str]]:
    """Shared caller-auth forwarding policy for proxy and local docs inference."""
    headers = [
        (k, v)
        for k, v in request.headers.items()
        if k.lower() not in DROP_REQUEST and k.lower() != "x-forwarded-for"
    ]
    # One chain, the peer last: a second header would let the engine read the caller's own
    # (first) entry, so a LAN browser could claim 127.0.0.1.
    chain = [v for v in request.headers.getlist("x-forwarded-for") if v.strip()]
    if request.client:
        chain.append(request.client.host)
    if chain:
        headers.append(("x-forwarded-for", ", ".join(chain)))
    from yunshu_engine import settings
    from yunshu_gateway.local_operator import came_through_proxy, cross_origin_write

    if (
        _unvouched_loopback(request)
        or cross_origin_write(request)
        # a WebSocket carries only the two address headers on, so say what the others said
        or came_through_proxy(request.headers)
        or settings.get("YUNSHU_BEHIND_PROXY")
    ):
        # A write or socket by a page of another origin is never this Mac, whatever key it claims: only the
        # engine can tell a real key from a made-up one. Host and Origin are dropped here, so say what the engine can no longer see (RFC 7239).
        headers.append(("forwarded", "for=unknown"))
    return headers


def _unvouched_loopback(request: Request | WebSocket) -> bool:
    """A loopback caller whose Host or Origin a web page could have chosen (DNS rebinding, another
    site's page): the engine must not take it for the person at this Mac."""
    from yunshu_gateway.middleware.host_guard import rebind_proof
    from yunshu_gateway.net.loopback import is_loopback_peer

    if not request.client or not is_loopback_peer(request.client.host):
        return False  # a remote caller is already named by x-forwarded-for
    host = request.headers.get("host")
    if host and not rebind_proof(host):
        return True
    origin = request.headers.get("origin")
    if not origin:
        return False
    parts = urlsplit(origin)
    if parts.scheme not in ("http", "https", ""):
        return False  # app://, vscode-webview://: not a page a DNS name can serve
    return not (parts.netloc and rebind_proof(parts.netloc))


class StampConsole:
    """Pure ASGI middleware: every answer says it came through the console process.

    The web console reads that header on its status poll and only then asks for the recorded
    history (an engine without a console process has none), so a direct engine connection makes no
    requests that can only fail."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def stamped(message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-yunshu-console", b"1")]
            await send(message)

        await self.app(scope, receive, stamped)


def create_app(
    engine_url: str,
    *,
    store: HistoryStore | None = None,
    poller: Poller | None = None,
    static_dir: Path | None = None,
    poll: bool = True,
    client: httpx.AsyncClient | None = None,
    discovery: Discovery | None = None,
    engine_token: Any = None,
    bind_host: str = "127.0.0.1",
) -> FastAPI:
    """Build the app. ``poll=False`` serves and proxies without the recorder (tests).

    ``bind_host``: the address this console listens on; the Host check follows it, not the engine's.

    ``engine_token``: the console's own engine credential. The person at this Mac (``local_operator``) who
    presents none gets it on proxied requests, so the Playground and Studio work on a keyed engine without
    typing a key (12-14: every send answered 401 "Check the access token"). A LAN browser still needs its own key.
    """
    engine_url = engine_url.rstrip("/")
    http = client or httpx.AsyncClient(
        base_url=engine_url,
        timeout=httpx.Timeout(connect=2.0, read=None, write=60.0, pool=None),
        follow_redirects=False,
    )
    owns_client = client is None
    switched = asyncio.Event()
    if poller is None and poll:
        poller = Poller(engine_url, store)
    if discovery is not None:
        engine_url = discovery.current_url
        if poller is not None:
            poller.retarget(engine_url)

        def _on_switch(old: str | None, new: str) -> None:
            nonlocal switched
            switched.set()
            switched = asyncio.Event()
            app.state.engine_url = new
            if poller is not None:
                poller.retarget(new)

        discovery.on_change = _on_switch

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(orphans.sweep)
        if store is not None:
            store.start()
        task = None
        found = None
        if discovery is not None:
            found = asyncio.get_running_loop().create_task(
                discovery.run(), name="yunshu-console-discovery"
            )
        if poller is not None and poll:
            task = asyncio.get_running_loop().create_task(
                poller.run(), name="yunshu-console-poller"
            )
        try:
            yield
        finally:
            # first: they can still edit files, and this process may not be given long
            await app.state.agent.shutdown()
            if found is not None:
                found.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await found
            if discovery is not None:
                await discovery.aclose()
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if poller is not None:
                await poller.aclose()
            if store is not None:
                store.close()
            if owns_client:
                await http.aclose()

    app = FastAPI(
        title="Yunshu Console",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(StampConsole)
    # The console proxies to the engine with Host/Origin dropped, so the engine cannot tell a
    # rebinding page from the console UI: refuse it here, at the browser-facing port.
    from yunshu_gateway.middleware.host_guard import HostGuardMiddleware, origin_ok

    app.add_middleware(HostGuardMiddleware, bind=bind_host)

    app.add_middleware(AgentKeyMiddleware)
    app.state.store = store
    app.state.poller = poller
    app.state.http = http
    app.state.verdicts = {}
    app.state.engine_url = engine_url
    app.state.discovery = discovery

    # ── the embedded coding agent (admin only; before the catch-all proxy) ──
    from .agent.routes import build_router as agent_router

    agent = agent_router(lambda: app.state.engine_url, engine_token)
    app.include_router(agent)
    app.state.agent = agent.state  # type: ignore[attr-defined]

    shell = (static_dir or default_static_dir()) / "index.html"
    seen: tuple = (None, None, None)  # (mtime, build id, source hash)

    def served_build() -> tuple[str | None, str | None]:
        """The identity of the build on disk, which is what the pages come from: a build copied in while this process
        runs is the served one from then on."""
        nonlocal seen
        try:
            stamp = shell.stat().st_mtime_ns
            if stamp != seen[0]:
                text = shell.read_text()
                ids = [
                    m.group(1) if (m := re.search(rx, text)) else None
                    for rx in (
                        r'<meta name="yunshu-build" content="([^"<>]+)"',
                        r'<meta name="yunshu-source" content="([0-9a-f]+)"',
                    )
                ]
                seen = (stamp, *ids)
        except OSError:
            return None, None
        return seen[1], seen[2]

    checkout = source_dir(static_dir or default_static_dir())

    # ── local answers (work with the engine down) ───────────────────────
    @app.get("/console/https.json", include_in_schema=False)
    async def https_side() -> dict:
        """Where the same console answers in HTTPS, asked by a page whose browser gives it no microphone."""
        return {"port": (getattr(app.state, "https", None) or {}).get("port")}

    @app.get("/console/authority.crt", include_in_schema=False)
    async def authority_certificate() -> Response:
        """The certificate other devices may trust; public by nature, its key never leaves this Mac."""
        made = getattr(app.state, "https", None)
        if not made:
            raise HTTPException(404, "This console does not serve HTTPS")
        return Response(
            await asyncio.to_thread(Path(made["authority"]).read_bytes),
            media_type="application/x-x509-ca-cert",
            headers={
                "Content-Disposition": 'attachment; filename="yunshu-authority.crt"'
            },
        )

    @app.get("/v1/yunshu/console")
    async def console_state(request: Request) -> dict:
        await check_access(request)
        state = poller.state() if poller is not None else {"up": None}
        console_build, built_from = served_build()
        return {
            "object": "yunshu.console",
            "build_id": console_build,
            # a source checkout edited after the last `pnpm build`
            "build_stale": checkout is not None
            and built_from is not None
            and await asyncio.to_thread(source_hash, checkout) != built_from,
            "recording": store is not None,
            "store": (
                {
                    "path": str(store.path),
                    "bytes": store.size_bytes(),
                    "errors": store.errors,
                }
                if store is not None
                else None
            ),
            "outages": (
                await asyncio.to_thread(store.outage_stats, _time.time() - 86_400)
                if store is not None
                else None
            ),
            **state,
        }

    @app.get("/v1/yunshu/metrics/history")
    async def metrics_history(
        request: Request,
        since: float | None = None,
        until: float | None = None,
        step: float | None = Query(None, ge=0),
    ) -> dict:
        """The recorded history: 1 s for the last hour, 10 s for 24 h, 1 min beyond (the finest
        table that still covers ``since`` and is no finer than ``step``). Spans with no samples
        (the engine was down, or this process was) come back in ``gaps`` and ``events``; they are
        never interpolated."""
        await check_access(request)
        if since is not None and until is not None and until <= since:
            raise HTTPException(400, "until must be after since")
        if store is None:
            return {
                "object": "yunshu.metrics_history",
                "enabled": False,
                "tier": None,
                "resolution_s": None,
                "fields": list(FIELDS),
                "series": {"t": [], **{f: [] for f in FIELDS}},
                "gaps": [],
                "events": [],
            }
        out = await asyncio.to_thread(store.read, since, until, step)
        return {"enabled": True, **out}

    @app.get("/v1/yunshu/requests/history")
    async def requests_history(
        request: Request,
        limit: int = 50,
        before: str | None = None,
        model: str | None = None,
    ) -> dict:
        """Finished requests, newest first, from the recorded log (metadata only)."""
        access = await check_access(request)
        _require_operator_when_open(access, request)  # as the engine answers this path
        if not 1 <= limit <= 512:
            raise HTTPException(400, "limit must be between 1 and 512")
        if store is None:
            return {
                "object": "list",
                "enabled": False,
                "data": [],
                "count": 0,
                "next_cursor": None,
            }
        try:
            page = await asyncio.to_thread(store.requests_page, limit, before, model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {
            "object": "list",
            "enabled": True,
            "limited": bool(poller is not None and poller.limited),
            # finished requests the recorder could not read before the engine's ring dropped them
            "missed": poller.requests_missed if poller is not None else 0,
            **page,
        }

    @app.get("/v1/yunshu/key-help")
    async def key_help(request: Request) -> Response:
        """The engine's answer plus the address it came from; public like the engine's."""
        base = app.state.engine_url
        try:
            answer = await http.get(
                proxy_url(base, "v1/yunshu/key-help"),
                headers=proxy_headers(request),
                timeout=3.0,
            )
            body = answer.json() if answer.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            body = {}
        return JSONResponse({**body, "engine": base})

    # ── engines (auto-follow) ───────────────────────────────────────────
    def _pause_state() -> dict | None:
        src = poller if poller is not None else discovery
        pause = getattr(src, "pause", None)
        return pause.state() if pause is not None else None

    @app.get("/console/api/engines")
    @app.get("/v1/yunshu/console/engines")
    async def engines(request: Request) -> dict:
        await check_access(request)
        paused = _pause_state()
        if discovery is not None:
            return {**discovery.snapshot(), "pause": paused}
        eng = poller.engine if poller is not None else {}
        return {
            "object": "yunshu.console.engines",
            "mode": "fixed",
            "selected": app.state.engine_url,
            "pinned": None,
            "waiting": False,
            "pause": paused,
            "data": [
                {
                    "url": app.state.engine_url,
                    "port": httpx.URL(app.state.engine_url).port,
                    "model": (eng.get("models") or [None])[0],
                    "models": eng.get("models") or [],
                    "uptime_seconds": eng.get("uptime_s"),
                    "state": eng.get("state"),
                    "selected": True,
                    "pinned": False,
                }
            ],
        }

    @app.post("/console/api/engines")
    @app.post("/v1/yunshu/console/engines")
    async def pin_engine(request: Request) -> dict:
        """Body ``{"url": "http://127.0.0.1:18990"}`` (or ``{"port": 18990}``) pins that live
        engine; ``{"url": null}`` unpins and returns to automatic selection."""
        access = await check_access(request)
        _require_operator_when_open(
            access, request
        )  # it changes where everyone's requests go
        if discovery is None:
            raise HTTPException(
                409, "the console follows a fixed engine (not --engine auto)"
            )
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise HTTPException(400, "expected a JSON object")
        url = body.get("url")
        if url is None and isinstance(body.get("port"), int):
            url = f"http://127.0.0.1:{body['port']}"
        if url is not None and not isinstance(url, str):
            raise HTTPException(400, "url must be a string or null")
        if not discovery.pin(url):
            raise HTTPException(404, "that engine is not a live discovered engine")
        return discovery.snapshot()

    from .docs_ask import router_for

    app.include_router(
        router_for(app, static_dir or default_static_dir(), check_access, _pause_state)
    )

    # ── the web console ─────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/console/", status_code=307)

    app.mount(
        "/console",
        ConsoleStaticFiles(static_dir or default_static_dir()),
        name="console",
    )

    # ── the engine API, proxied ─────────────────────────────────────────
    def unreachable(reason: str) -> JSONResponse:
        engine_url = app.state.engine_url
        if discovery is not None and discovery.selected is None:
            reason = f"waiting for an engine: {reason}"
        since = poller.since if poller is not None and poller.up is False else None
        return JSONResponse(
            {
                "error": {
                    "message": f"The Yunshu engine at {engine_url} is not reachable ({reason}).",
                    "type": "engine_unreachable",
                    "param": None,
                    "code": "engine_unreachable",
                },
                "since": since,
            },
            status_code=502,
        )

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    async def forward(path: str, request: Request) -> Response:
        if _foreign_page_without_key(request):
            # the engine will not see Origin and Host, so the rule is applied here
            from yunshu_gateway.local_operator import CROSS_ORIGIN_MESSAGE

            return JSONResponse(
                {"error": {"message": CROSS_ORIGIN_MESSAGE, "type": "forbidden"}},
                status_code=403,
            )
        headers = proxy_headers(request)
        if _lend_token(request, engine_token):
            headers.append(("authorization", f"Bearer {_value(engine_token)}"))
        stream_switch = switched
        base = discovery.current_url if discovery is not None else engine_url
        raw_path = request.scope.get("raw_path", request.url.path.encode())
        query = request.scope.get("query_string", b"")
        url = httpx.URL(base).copy_with(
            raw_path=raw_path + (b"?" + query if query else b"")
        )
        has_body = (
            request.method not in ("GET", "HEAD", "OPTIONS")
            or "content-length" in request.headers
        )
        upstream_request = http.build_request(
            request.method,
            url,
            headers=headers,
            content=request.stream() if has_body else None,
        )
        try:
            upstream = await http.send(upstream_request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            return unreachable(type(exc).__name__)
        except httpx.HTTPError as exc:
            return unreachable(type(exc).__name__)
        response = StreamingResponse(
            (
                _event_stream_until_switch(upstream, stream_switch)
                if discovery is not None
                and upstream.headers.get("content-type", "")
                .lower()
                .startswith("text/event-stream")
                else upstream.aiter_raw()
            ),
            status_code=upstream.status_code,
            background=BackgroundTask(upstream.aclose),
        )
        # Exactly the engine's headers (repeated ones, such as Set-Cookie, included).
        response.raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in upstream.headers.multi_items()
            if k.lower() not in DROP_RESPONSE
        ]
        return response

    @app.websocket("/{path:path}")
    async def forward_ws(websocket: WebSocket, path: str) -> None:
        # The proxy hides Origin from the engine, so the engine's WebSocket Origin check cannot run:
        # a page on another site must not reach a credential-less engine through this port.
        origin = websocket.headers.get("origin")
        if origin and not origin_ok(origin, websocket.headers.get("host")):
            await websocket.close(code=1008)
            return
        if _foreign_page_without_key(websocket):
            await websocket.close(code=1008)
            return
        await _proxy_websocket(
            websocket,
            discovery.current_url if discovery is not None else engine_url,
            path,
            lend=_value(engine_token) if _lend_token(websocket, engine_token) else None,
        )

    return app


def _foreign_page_without_key(conn) -> bool:
    """A write by a page of another origin that carries no credential: refused here, with the reason. With a
    credential it is forwarded as a caller that is not this Mac (``proxy_headers``), and the engine judges the
    key. A local page on another port that chats without a key uses the engine's own port."""
    from yunshu_gateway.local_operator import cross_origin_write

    keyed = _presented(conn.headers) is not None
    return cross_origin_write(conn) and not keyed and not _protocol_key(conn)


def _protocol_key(conn) -> bool:
    """The key a browser's WebSocket carries in its subprotocol."""
    offered = conn.headers.get("sec-websocket-protocol", "")
    return "openai-insecure-api-key." in offered


def _value(token: Any) -> str | None:
    """A credential given as a string, or looked up on each use."""
    value: str | None = token() if callable(token) else token
    return value


def _lend_token(conn, engine_token: Any) -> bool:
    """The console's engine credential goes only to a caller with none of its own who is this Mac's operator."""
    if not engine_token or _presented(conn.headers) is not None:
        return False
    from yunshu_engine import settings
    from yunshu_gateway.local_operator import (
        is_console_path,
        is_guarded_write,
        local_operator,
    )

    path = conn.url.path
    if path.startswith(("/api/copy", "/api/delete", "/api/pull", "/metrics")):
        return False  # managing model files takes the caller's own admin key
    if is_guarded_write(path, getattr(conn, "method", "GET")):
        # or any program on this Mac would make these writes through the console's token or key
        return False

    # On a keyed engine the console's own pages need no credential from this Mac, and an infer
    # key would shut them: lend nothing there.
    if (
        is_console_path(path, getattr(conn, "method", "GET"))
        and not settings.get("YUNSHU_AUTH_TOKEN")
        and _key_reader().has_keys()
    ):
        return False

    # looked up last: it may make the browser key, only for the person at this Mac
    return local_operator(conn) and bool(_value(engine_token))


async def _proxy_websocket(
    websocket: WebSocket, engine_url: str, path: str, lend: str | None = None
) -> None:
    """Pipe a WebSocket both ways (the Realtime and text streaming sockets)."""
    import websockets
    from websockets.typing import Subprotocol

    raw_path = websocket.scope.get("raw_path", ("/" + path).encode()).decode("ascii")
    ws_url = engine_url.replace("http", "ws", 1).rstrip("/") + raw_path
    query = websocket.scope.get("query_string", b"")
    if query:
        ws_url += "?" + query.decode("ascii")
    wanted = websocket.headers.get("sec-websocket-protocol")
    subprotocols = [p.strip() for p in wanted.split(",")] if wanted else None
    extra = {
        k: v
        for k, v in websocket.headers.items()
        if k.lower() in ("authorization", "x-api-key", "cookie")
    }
    if lend:
        extra["authorization"] = f"Bearer {lend}"
    # the same caller address the HTTP proxy sends
    extra.update(
        (k, v)
        for k, v in proxy_headers(websocket)
        if k in ("x-forwarded-for", "forwarded")
    )
    try:
        upstream = await websockets.connect(
            ws_url,
            additional_headers=extra,
            subprotocols=[Subprotocol(p) for p in subprotocols]
            if subprotocols
            else None,
            max_size=None,
        )
    except Exception:
        await websocket.close(code=1013)  # try again later: the engine is not reachable
        return
    await websocket.accept(subprotocol=upstream.subprotocol)

    async def up() -> None:
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("text") is not None:
                    await upstream.send(message["text"])
                elif message.get("bytes") is not None:
                    await upstream.send(message["bytes"])
        finally:
            await upstream.close()

    async def down() -> None:
        try:
            async for message in upstream:
                if isinstance(message, str):
                    await websocket.send_text(message)
                else:
                    await websocket.send_bytes(message)
        finally:
            with contextlib.suppress(Exception):
                await websocket.close()

    tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(BaseException):
            await task


def _damaged(exc: Exception) -> bool:
    text = str(exc)
    return "not a database" in text or "malformed" in text


def open_store(path: Path | None = None) -> HistoryStore | None:
    """The history store from settings, or None when ``YUNSHU_CONSOLE_HISTORY`` is off or the disk
    refuses (the console still serves and proxies)."""
    from yunshu_engine import paths, settings

    if not settings.get("YUNSHU_CONSOLE_HISTORY"):
        return None
    try:
        configured = settings.get("YUNSHU_CONSOLE_DB")
        db = Path(
            path
            or (Path(str(configured)).expanduser() if configured else None)
            or paths.home() / "console-history.sqlite"
        )
        kw: dict[str, Any] = {
            "retention_days": float(
                settings.get("YUNSHU_CONSOLE_RETENTION_DAYS") or 30
            ),
            "max_bytes": int(
                float(settings.get("YUNSHU_CONSOLE_DB_MAX_MB") or 64) * 1048576
            ),
        }
        try:
            return HistoryStore(db, FIELDS, **kw)
        except sqlite3.DatabaseError as exc:
            if not _damaged(exc):
                raise  # locked, full or unwritable: the file may be fine
            aside = f"{db.name}.damaged-{int(_time.time())}"
            logger.error(
                "console history %s is damaged (%s): kept as %s, starting a new one",
                db,
                exc,
                aside,
            )
            for suffix in ("", "-wal", "-shm"):
                part = db.with_name(db.name + suffix)
                if part.exists():
                    part.rename(db.with_name(aside + suffix))
            return HistoryStore(db, FIELDS, **kw)
    except Exception:
        logger.warning("console history store unavailable", exc_info=True)
        return None


def build_from_settings(
    engine_url: str | None = None,
    static_dir: str | Path | None = None,
    bind_host: str | None = None,
) -> FastAPI:
    """The app as ``yunshu console`` runs it: settings decide the engine, token, store and cadence."""
    from yunshu_engine import settings

    from .discovery import DEFAULT_PORTS, candidate_urls, listening_ports, parse_ports

    url = engine_url or settings.get("YUNSHU_CONSOLE_ENGINE") or "http://127.0.0.1:8000"
    auto = url.strip().lower() == "auto"
    from yunshu_engine import paths

    configured = None
    if auto:
        url = "http://127.0.0.1:8000"
    from yunshu_common.keys import read_console_token
    from yunshu_common.local_address import is_this_machine

    # The credential `yunshu service install` left for a keyed engine is the last resort.
    local = is_this_machine(url)

    def token() -> str | None:
        return (
            settings.get("YUNSHU_CONSOLE_ENGINE_TOKEN")
            or (settings.get("YUNSHU_AUTH_TOKEN") if local else None)
            or (read_console_token() if local else None)
        )

    lent: Any = None if local else token()
    collector: Any = lent
    if local:
        creds = credentials.Credentials(
            token, lambda: settings.get("YUNSHU_AUTH_TOKEN")
        )
        collector = creds.recorder
        lent = creds.lent

    store = open_store()
    pause = Pause(settings.get("YUNSHU_CONSOLE_PAUSE_FILE"))
    poller = Poller(
        url,
        store,
        token=collector,
        pause=pause,
        interval_s=float(settings.get("YUNSHU_CONSOLE_POLL_S") or 1.0),
    )
    discovery = None
    if auto:
        own = settings.get("YUNSHU_CONSOLE_PORT")
        spec = (settings.get("YUNSHU_CONSOLE_DISCOVER_PORTS") or DEFAULT_PORTS).strip()
        every_port = spec.lower() == "all"
        skip = int(own) if own else None
        discovery = Discovery(
            candidate_urls(
                [] if every_port else parse_ports(spec), configured, skip_port=skip
            ),
            port_source=listening_ports if every_port else None,
            skip_port=skip,
            pin_file=paths.home() / "console-pinned-engine",
            default_url=url,
            token=collector,
            pause=pause,
            interval_s=float(settings.get("YUNSHU_CONSOLE_DISCOVER_S") or 2.0),
        )
    return create_app(
        url,
        store=store,
        poller=poller,
        static_dir=Path(static_dir) if static_dir else None,
        discovery=discovery,
        engine_token=lent,
        bind_host=bind_host or settings.get("YUNSHU_CONSOLE_HOST") or "127.0.0.1",
    )


__all__ = [
    "create_app",
    "build_from_settings",
    "open_store",
    "ConsoleStaticFiles",
    "check_access",
]
