"""The one HTTP client the CLI uses against a running gateway: URL option, auth, timeouts, error mapping."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Never

import typer

from ._output import auth_headers, refused_key

if TYPE_CHECKING:  # httpx costs ~25 ms to import: `yunshu --help` must not pay it
    import httpx

logger = logging.getLogger(__name__)

_PREFERRED = ("qwen", "llama", "gemma", "mistral", "phi", "deepseek")


def url_option(help: str = "Server URL.") -> Any:
    """The ``--url`` option every server-facing command takes (``YUNSHU_GATEWAY_URL`` overrides the default)."""
    return typer.Option(
        "http://localhost:8000", "--url", "-u", envvar="YUNSHU_GATEWAY_URL", help=help
    )


def http_kwargs(url: str) -> dict[str, Any]:
    """httpx keyword arguments for a request to ``url``: a loopback host (127.0.0.0/8, ::1, localhost) goes direct,
    never through an HTTP_PROXY / ALL_PROXY from the environment (a proxy answers 503 for a local port, or hijacks
    local traffic); any other host keeps httpx's defaults."""
    import ipaddress
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return {}
    if host == "localhost" or host.endswith(".localhost"):
        return {"trust_env": False}
    try:
        return {"trust_env": False} if ipaddress.ip_address(host).is_loopback else {}
    except ValueError:
        return {}


def unreachable(url: str) -> Never:
    """The one "no server there" failure for every server-facing command: what failed, why, what to do.
    Exit 1 (a failure, not a usage error: the command line was valid)."""
    from ._output import fail

    fail(
        f"Cannot connect to {url}: nothing is listening there. Start a server with `yunshu serve` "
        "(or `yunshu service start`), or point at another one with --url / YUNSHU_GATEWAY_URL.",
        code=1,
        url=url,
        kind="unreachable",
    )


def check_url(url: str) -> str:
    """The URL a command was given, or a usage error (exit 2) when it is not an http(s) address.
    Without this ``--url nonsense`` was reported as "nothing is listening there"."""
    from urllib.parse import urlsplit

    from ._output import fail

    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError for a non-numeric / out-of-range port
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
        fail(
            f"--url {url!r} is not a server address. Use http://host:port, for example http://localhost:8000 "
            "(or set YUNSHU_GATEWAY_URL).",
            code=2,
        )
    return url


class GatewayError(Exception):
    """The gateway refused the request or could not be reached.

    ``status`` is 0 when no response came back; ``connect`` is True when the connection itself failed;
    ``detail`` is the server's own message (the ``error.message`` / ``detail`` of an error body)."""

    def __init__(
        self, message: str, status: int = 0, *, detail: str = "", connect: bool = False
    ):
        super().__init__(message)
        self.status = status
        self.detail = detail or message
        self.connect = connect


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:500] or f"HTTP {resp.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err or body.get("detail"):
            return str(err or body["detail"])[:500]
    return str(body)[:500]


class Gateway:
    def __init__(
        self,
        url: str = "http://localhost:8000",
        *,
        timeout: float = 30.0,
        api_key: str | None = None,
    ):
        self.api_key = api_key
        self.url = check_url(url).rstrip("/")
        self.timeout = timeout

    def send(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        internal: bool = False,
        **kw: Any,
    ) -> httpx.Response:
        """The raw response of a 2xx answer; GatewayError for an unreachable gateway or any status >= 300.

        ``kw`` is what httpx takes for that verb (``json``, ``files``, ``data``)."""
        import httpx

        verbs: dict[str, Any] = {
            "GET": httpx.get,
            "POST": httpx.post,
            "DELETE": httpx.delete,
        }
        verb = verbs[method]
        try:
            resp: httpx.Response = verb(
                f"{self.url}{path}",
                headers={
                    **auth_headers(self.url, self.api_key),
                    **({"X-Yunshu-Internal": "1"} if internal else {}),
                },
                timeout=timeout or self.timeout,
                **http_kwargs(self.url),
                **kw,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise GatewayError(
                f"cannot connect to {self.url}", detail=str(exc), connect=True
            ) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(f"request failed: {exc}", detail=str(exc)) from exc
        if resp.status_code >= 300:
            detail = _detail(resp)
            if resp.status_code == 401:
                detail = refused_key(self.url, self.api_key)
            raise GatewayError(
                f"{method} {path}: {detail}", resp.status_code, detail=detail
            )
        return resp

    def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        timeout: float | None = None,
        internal: bool = False,
    ) -> Any:
        kw = {"json": json} if method == "POST" else {}
        resp = self.send(method, path, timeout=timeout, internal=internal, **kw)
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError as exc:  # a proxy or captive-portal page answered 200
            raise GatewayError(
                f"{method} {path}: the answer is not JSON",
                resp.status_code,
                detail=resp.text[:200],
            ) from exc

    def get(self, path: str, **kw: Any) -> Any:
        return self.request("GET", path, **kw)

    def post(self, path: str, json: Any = None, **kw: Any) -> Any:
        return self.request("POST", path, json=json, **kw)

    def delete(self, path: str, **kw: Any) -> Any:
        return self.request("DELETE", path, **kw)

    def health(self) -> dict | None:
        """The ``/health`` body of a healthy gateway, None for one that answers but is not healthy;
        GatewayError (``connect`` set) when it cannot be reached."""
        try:
            return dict(self.get("/health", timeout=5, internal=True))
        except GatewayError as exc:
            if exc.status:
                return None
            raise

    def models(self, *, internal: bool = False) -> list[dict]:
        """The ``/v1/models`` entries (raises GatewayError when the gateway cannot be reached)."""
        return list(
            self.get("/v1/models", timeout=5, internal=internal).get("data", [])
        )

    def resolve_model(self, *kinds: str, internal: bool = False) -> str | None:
        """The model to use when none is named: a loaded model of ``kinds`` (chat models when none are
        given), else a listed one (GatewayError when the list cannot be read)."""
        models = self.models(internal=internal)
        try:  # /v1/models says what is loaded only to the owner; the status route to any key
            rows = (
                self.get("/v1/yunshu/status", timeout=5, internal=internal).get(
                    "models"
                )
                or []
            )
        except GatewayError:
            logger.debug("no status from the server", exc_info=True)
            rows = []
        loaded = [r.get("id") for r in rows if r.get("loaded")]
        return pick_model(models, loaded, kinds)

    def default_model(self) -> str | None:
        """``resolve_model``, or None when the server cannot be asked."""
        try:
            return self.resolve_model()
        except GatewayError:
            logger.debug("failed to resolve model", exc_info=True)
            return None


def pick_model(
    models: list[dict], loaded: list | None = None, kinds: tuple[str, ...] = ()
) -> str | None:
    """A model of ``kinds`` (most wanted first; default: the chat kinds) from ``/v1/models`` entries:
    one of ``loaded`` first, so that asking does not load a second model, then, for chat, a well-known
    family, then the first. A model of another kind is never picked, except when it is the only one
    the server has (single-model mode answers every request with it)."""
    wanted = kinds or ("chat", "llm", "vlm", "omni")
    ranked = []
    for m in models:
        kind = (m.get("yunshu") or {}).get(
            "kind"
        )  # absent: another server, assume it fits
        if m.get("id") and (kind is None or kind in wanted):
            # the chat kinds are equals; the kinds a caller names are in order of preference
            rank = wanted.index(kind) if kinds and kind else 0
            ranked.append((rank, str(m["id"])))
    ids = [mid for _, mid in sorted(ranked, key=lambda r: r[0])]
    for mid in ids:
        if mid in (loaded or ()):
            return mid
    if not kinds:
        for mid in ids:
            if any(k in mid.lower() for k in _PREFERRED):
                return mid
    if ids:
        return ids[0]
    only = models[0].get("id") if len(models) == 1 else None
    return str(only) if kinds and only else None
