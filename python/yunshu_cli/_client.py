"""The one HTTP client the CLI uses against a running gateway: URL option, auth, timeouts, error mapping."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import typer

from ._output import auth_headers

logger = logging.getLogger(__name__)

_PREFERRED = ("qwen", "llama", "gemma", "mistral", "phi", "deepseek")


def url_option(help: str = "Server URL.") -> Any:
    """The ``--url`` option every server-facing command takes (``YUNSHU_GATEWAY_URL`` overrides the default)."""
    return typer.Option(
        "http://localhost:8000", "--url", "-u", envvar="YUNSHU_GATEWAY_URL", help=help
    )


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
    def __init__(self, url: str = "http://localhost:8000", *, timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def send(
        self, method: str, path: str, *, timeout: float | None = None, **kw: Any
    ) -> httpx.Response:
        """The raw response of a 2xx answer; GatewayError for an unreachable gateway or any status >= 300.

        ``kw`` is what httpx takes for that verb (``json``, ``files``, ``data``)."""
        verb = {"GET": httpx.get, "POST": httpx.post, "DELETE": httpx.delete}[method]
        try:
            resp = verb(
                f"{self.url}{path}",
                headers=auth_headers(),
                timeout=timeout or self.timeout,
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
            raise GatewayError(
                f"{method} {path}: {detail}", resp.status_code, detail=detail
            )
        return resp

    def request(
        self, method: str, path: str, *, json: Any = None, timeout: float | None = None
    ) -> Any:
        kw = {"json": json} if method == "POST" else {}
        resp = self.send(method, path, timeout=timeout, **kw)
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
            return dict(self.get("/health", timeout=5))
        except GatewayError as exc:
            if exc.status:
                return None
            raise

    def models(self) -> list[dict]:
        """The ``/v1/models`` entries (raises GatewayError when the gateway cannot be reached)."""
        return list(self.get("/v1/models", timeout=5).get("data", []))

    def default_model(self) -> str | None:
        """A model id served by the gateway: a well-known chat family first, else the first listed."""
        try:
            return pick_model(self.models())
        except GatewayError:
            logger.debug("failed to resolve model", exc_info=True)
            return None


def pick_model(models: list[dict]) -> str | None:
    for m in models:
        mid = m.get("id", "")
        if any(k in mid.lower() for k in _PREFERRED):
            return str(mid)
    return str(models[0].get("id")) if models else None
