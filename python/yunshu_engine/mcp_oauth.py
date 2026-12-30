"""Signing in to an MCP server with OAuth, for any server that follows the MCP authorization specification.

Nothing here knows a particular server. What a server needs is found out from the server (RFC 9728 protected resource
metadata, then RFC 8414 / OpenID metadata of its authorization server); what the operator wants differently is in the
``auth`` object of the server's configuration (:class:`AuthSettings`).

- :class:`SignIn` is one sign-in: it finds the endpoints, gets a client id, listens on this machine for the browser's
  answer and exchanges it. It never opens a browser; whoever started it shows the address.
  A sign-in may also be begun by one process and finished by another (:meth:`SignIn.put_aside`, :meth:`SignIn.resume`),
  for a browser on another machine.
- :class:`TokenStore` keeps one private file per server under ``~/.yunshu/mcp``.
- :class:`OAuthProvider` gives a connection its token and renews it, once at a time, also between processes.

Addresses named by a remote document go through :func:`_allowed`: HTTPS on a public address, or the very origin the
operator configured. Tokens, codes, ``state`` and callback addresses appear in no log and in no message.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fcntl
import hashlib
import hmac
import html
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import httpx

from .mcp_connection import McpConnection, McpError
from .netguard import (
    Target,
    UrlNotAllowedError,
    is_forbidden_ip,
    join_url,
    origin_of,
    pin_request,
    resolve_target,
    same_origin,
)
from .private_files import atomic_write_json
from .private_http import private_http

logger = logging.getLogger(__name__)

_TIMEOUT_S = 15.0
_MAX_BYTES = 1 << 20
_RENEW_BEFORE_S = 60.0
_CLOCK_SLACK_S = 60.0  # what setting the clock may move it back
_SIGN_IN_S = 600.0  # how long the browser may take
_CLIENT_NAME = "Yunshu"


class SignInError(Exception):
    """Why a sign-in or a renewal failed, in words that hold no secret. ``code`` is the OAuth error, if there is one."""

    def __init__(self, message: str, code: str = ""):
        super().__init__(message)
        self.code = code


# ── what the operator may set ──

_AUTH_FIELDS = (
    "type",
    "scopes",
    "client_id",
    "client_metadata_url",
    "client_secret",
    "issuer",
    "redirect_port",
)


@dataclass(frozen=True)
class AuthSettings:
    scopes: tuple[str, ...] | None = None  # None: what the server asks for
    client_id: str = ""  # registered by hand; else metadata or dynamic registration
    client_secret: str = ""
    issuer: str = ""  # which authorization server, when a server names several
    redirect_port: int = 0  # 0: any free one; a client registered by hand may need one
    client_metadata_url: str = ""  # operator-hosted HTTPS Client ID Metadata Document

    @classmethod
    def read(cls, auth: dict | None) -> AuthSettings:
        """``ValueError`` names a wrong key, never its value."""
        auth = auth or {}
        unknown = sorted(str(k) for k in auth.keys() - set(_AUTH_FIELDS))
        if unknown:
            raise ValueError(f"auth has no setting {', '.join(unknown)}")
        scopes = auth.get("scopes")
        if isinstance(scopes, str):
            scopes = scopes.split()
        if scopes is not None and not (
            isinstance(scopes, list) and all(isinstance(s, str) and s for s in scopes)
        ):
            raise ValueError("auth.scopes must be a list of strings")
        for key in ("client_id", "client_secret", "issuer", "client_metadata_url"):
            if not isinstance(auth.get(key, ""), str):
                raise ValueError(f"auth.{key} must be a string")
        port = auth.get("redirect_port", 0)
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("auth.redirect_port must be a port number")
        metadata_url = auth.get("client_metadata_url", "")
        if metadata_url:
            u = urlsplit(metadata_url)
            if (
                u.scheme != "https"
                or not u.hostname
                or not u.path
                or u.username is not None
                or u.password is not None
                or u.fragment
            ):
                raise ValueError(
                    "auth.client_metadata_url must be an HTTPS document URL with a path"
                )
            if not port:
                raise ValueError(
                    "auth.client_metadata_url needs a fixed auth.redirect_port"
                )
        return cls(
            scopes=tuple(scopes) if scopes is not None else None,
            client_id=auth.get("client_id", ""),
            client_secret=auth.get("client_secret", ""),
            issuer=auth.get("issuer", ""),
            redirect_port=port,
            client_metadata_url=metadata_url,
        )


# ── what is kept ──


@dataclass
class Credentials:
    """One server's file. The client belongs to ``issuer`` and the tokens to ``resource``: neither is used elsewhere."""

    server: str
    url: str
    resource: str = ""
    issuer: str = ""
    client_id: str = ""
    client_secret: str = ""
    auth_method: str = "none"
    redirect_uri: str = ""
    token_endpoint: str = ""
    revocation_endpoint: str = ""
    scopes: list[str] = field(default_factory=list)
    access_token: str = ""
    refresh_token: str = ""
    expires_at: float | None = None  # wall clock; None: the server did not say
    sign_in_id: str = ""
    private_origin: bool | None = (
        None  # established at sign-in, never widened by a remote document
    )

    issued_at: float | None = None
    issued_steady: float | None = None
    lifetime_s: float | None = None

    def usable(self, now: float, before: float = 0) -> bool:
        if not self.access_token or (
            self.issued_at is not None and now < self.issued_at - _CLOCK_SLACK_S
        ):
            return False
        if self.expires_at is not None and now + before >= self.expires_at:
            return False
        if self.issued_steady is not None:
            # below zero after a restart of the Mac: only the wall clock knows then, and a token without a refresh
            # token must not be lost by a restart
            elapsed = time.monotonic() - self.issued_steady
            if self.lifetime_s is not None and elapsed + before >= self.lifetime_s:
                return False
        return True


class TokenStore:
    """``~/.yunshu/mcp/<server>-<hash>.json`` (0600 in a 0700 directory), written whole."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            from .paths import home

            root = home() / "mcp"
        self.root = root

    def path(self, server: str, url: str) -> Path:
        readable = re.sub(r"[^A-Za-z0-9_-]+", "_", server)[:40]
        digest = hashlib.sha256(f"{server}\0{url}".encode()).hexdigest()[:16]
        return self.root / f"{readable}-{digest}.json"

    def load(self, server: str, url: str) -> Credentials | None:
        try:
            raw = json.loads(self.path(server, url).read_text("utf-8"))
            made = Credentials(**raw)
        except (OSError, ValueError, TypeError):
            return None
        return made if (made.server, made.url) == (server, url) else None

    def save(self, made: Credentials) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        atomic_write_json(
            self.path(made.server, made.url), asdict(made), private=True, indent=1
        )

    def waiting(self, server: str, url: str) -> Path:
        """Where a sign-in that was begun and not finished lies."""
        return self.path(server, url).with_suffix(".waiting")

    def delete(self, server: str, url: str) -> bool:
        self.waiting(server, url).unlink(missing_ok=True)
        try:
            self.path(server, url).unlink()
        except FileNotFoundError:
            return False
        return True

    def save_waiting(self, server: str, url: str, kept: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        atomic_write_json(self.waiting(server, url), kept, private=True, indent=1)

    def stamp(self, server: str, url: str) -> int:
        """Changes when the file does; 0 without one."""
        try:
            return self.path(server, url).stat().st_mtime_ns
        except OSError:
            return 0

    @contextlib.asynccontextmanager
    async def lock(self, server: str, url: str):
        """One at a time, in every process that uses this directory."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(
            self.path(server, url).with_suffix(".lock"),
            os.O_CREAT | os.O_RDWR,
            0o600,
        )
        try:
            # waited for without a thread: a cancelled wait must not leave the lock taken
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
            yield
        finally:
            os.close(fd)


# ── requests ──


_origin_target: ContextVar[tuple[str, Target] | None] = ContextVar(
    "mcp_oauth_origin", default=None
)


def _literal_private(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host.lower() == "localhost":
        return True
    try:
        ipaddress.ip_address(host)
        return is_forbidden_ip(host)
    except ValueError:
        return False


@contextlib.asynccontextmanager
async def _network(url: str, *, allow_private: bool):
    """Pin the operator's origin for this operation. A public origin cannot become a private one on a later renewal."""
    try:
        async with asyncio.timeout(_TIMEOUT_S):
            target = await resolve_target(url, allow_private=allow_private)
    except (UrlNotAllowedError, TimeoutError):
        raise SignInError(
            "the configured sign-in origin is not allowed or cannot be reached"
        ) from None
    token = _origin_target.set((url, target))
    try:
        yield target
    finally:
        _origin_target.reset(token)


async def _allowed(url: str, server_url: str):
    """The checked address of ``url``. A document of a remote server may name any address, so: HTTPS on a public one,
    or the origin the operator configured himself (a server on this machine or network)."""
    try:
        if same_origin(url, server_url):
            trusted = _origin_target.get()
            target = (
                trusted[1]
                if trusted and same_origin(trusted[0], server_url)
                else await resolve_target(
                    url, allow_private=_literal_private(server_url)
                )
            )
            if target.scheme != "https" and not is_forbidden_ip(target.ip):
                raise SignInError("the server names an address that is not HTTPS")
            return target
        if origin_of(url)[0] != "https":
            raise SignInError("the server names an address that is not HTTPS")
        return await resolve_target(url, allow_private=False)
    except UrlNotAllowedError as e:
        raise SignInError("the server names an address that is not allowed") from e


@private_http()
async def _send(
    method: str,
    url: str,
    server_url: str,
    *,
    form: dict[str, str] | None = None,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    """(status, JSON object or {}). GETs follow a redirect on the same origin only, others none."""
    async with httpx.AsyncClient(
        timeout=_TIMEOUT_S, follow_redirects=False, trust_env=False
    ) as client:
        try:
            async with asyncio.timeout(_TIMEOUT_S):
                for _ in range(4):
                    pinned, extra, ext = pin_request(
                        await _allowed(url, server_url), url
                    )
                    async with client.stream(
                        method,
                        pinned,
                        data=form,
                        json=body,
                        headers={
                            "Accept": "application/json",
                            **(headers or {}),
                            **extra,
                        },
                        extensions=ext,
                    ) as r:
                        if 300 <= r.status_code < 400:
                            to = join_url(url, r.headers.get("location", ""))
                            if method != "GET" or not same_origin(url, to):
                                raise SignInError(
                                    f"{_place(url)} redirects elsewhere, which is not followed"
                                )
                            url = to
                            continue
                        raw = bytearray()
                        async for chunk in r.aiter_bytes():
                            raw += chunk
                            if len(raw) > _MAX_BYTES:
                                raise SignInError(f"{_place(url)} sent too much")
                    try:
                        found = json.loads(raw)
                    except ValueError:
                        found = {}
                    return r.status_code, found if isinstance(found, dict) else {}
                raise SignInError(f"{_place(url)} redirects without end")
        except (TimeoutError, httpx.HTTPError, UrlNotAllowedError) as e:
            raise SignInError(
                f"{_place(url)} cannot be reached ({type(e).__name__})", "unreachable"
            ) from e


def _place(url: str) -> str:
    """Remote paths and queries can hold credentials or text chosen by an attacker."""
    return "the sign-in endpoint"


_ERROR_CODES = frozenset(
    {
        "invalid_request",
        "unauthorized_client",
        "access_denied",
        "unsupported_response_type",
        "invalid_scope",
        "server_error",
        "temporarily_unavailable",
        "invalid_client",
        "invalid_grant",
        "unsupported_grant_type",
        "invalid_target",
        "invalid_redirect_uri",
        "invalid_client_metadata",
        "invalid_software_statement",
        "unapproved_software_statement",
        "interaction_required",
        "login_required",
        "consent_required",
        "request_not_supported",
    }
)


def _oauth_error(found: dict) -> str:
    code = found.get("error")
    return code if isinstance(code, str) and code in _ERROR_CODES else ""


# ── finding out how to sign in ──


def parse_challenge(header: str | None) -> dict[str, str]:
    """The parameters of the Bearer challenge in a ``WWW-Authenticate`` header."""
    m = re.search(r"(?:^|,\s*)Bearer(?:\s+|$)", header or "", re.I)
    if not m:
        return {}
    found: dict[str, str] = {}
    rest = (header or "")[m.end() :]
    part = re.compile(
        r'\s*([A-Za-z0-9_-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,"]+))\s*(?:,|$)'
    )
    at = 0
    while p := part.match(rest, at):
        quoted = p.group(2)
        value = p.group(3) if quoted is None else re.sub(r"\\(.)", r"\1", quoted)
        found.setdefault(p.group(1).lower(), value)
        at = p.end()
    return found


def _well_known(url: str, name: str, *, append: bool = False) -> str:
    p = urlsplit(url)
    path = p.path.rstrip("/")
    path = f"{path}/.well-known/{name}" if append else f"/.well-known/{name}{path}"
    return urlunsplit((p.scheme, p.netloc, path, "", ""))


def _covers(resource: str, url: str) -> bool:
    """Whether metadata for ``resource`` speaks about ``url``: the same address, or one above it on the same origin."""
    if not same_origin(resource, url) or urlsplit(resource).fragment:
        return False
    above = urlsplit(resource).path.rstrip("/") + "/"
    return (urlsplit(url).path.rstrip("/") + "/").startswith(above)


def _strings(v: Any) -> list[str]:
    return [x for x in v if isinstance(x, str) and x] if isinstance(v, list) else []


@dataclass
class Discovery:
    resource: str
    issuer: str
    metadata: dict
    scopes: list[str]  # what the server asks for, else all it has

    def endpoint(self, name: str) -> str:
        v = self.metadata.get(name)
        return v if isinstance(v, str) else ""


@private_http()
async def _challenge(url: str) -> dict[str, str]:
    """What the server answers to a caller without a token."""
    conn = McpConnection(url, allow_private=True, timeout=_TIMEOUT_S)
    try:
        await conn.connect()
        await conn.list_tools()
    except McpError as e:
        if e.status in (401, 403):
            return parse_challenge(e.www_authenticate)
    finally:
        await conn.close()
    return {}


async def discover(url: str, settings: AuthSettings) -> Discovery:
    challenge = await _challenge(url)
    named = challenge.get("resource_metadata")
    places = (
        [named]
        if named
        else list(
            dict.fromkeys(
                (
                    _well_known(url, "oauth-protected-resource"),
                    _well_known(
                        urlunsplit((*urlsplit(url)[:2], "", "", "")),
                        "oauth-protected-resource",
                    ),
                )
            )
        )
    )
    resource, issuers, supported = "", [], []
    for place in places:
        status, found = await _send("GET", place, url)
        if status != 200 or not found:
            continue
        resource = str(found.get("resource") or "")
        if not _covers(resource, url):
            raise SignInError(
                "the server's sign-in description is about another address than the configured one"
            )
        issuers = _strings(found.get("authorization_servers"))
        supported = _strings(found.get("scopes_supported"))
        break
    if not issuers:
        # servers of the first MCP versions are their own authorization server and publish no resource metadata
        resource = resource or url.split("#")[0]
        issuers = [urlunsplit((*urlsplit(url)[:2], "", "", ""))]
    if settings.issuer and settings.issuer not in issuers:
        raise SignInError(
            "the server does not name the authorization server of auth.issuer"
        )
    issuer = settings.issuer or issuers[0]
    asked = challenge.get("scope", "").split()
    return Discovery(
        resource, issuer, await _issuer_metadata(issuer, url), asked or supported
    )


async def _issuer_metadata(issuer: str, url: str) -> dict:
    oauth, openid = "oauth-authorization-server", "openid-configuration"
    places = [_well_known(issuer, oauth), _well_known(issuer, openid)]
    if urlsplit(issuer).path.strip("/"):
        places.append(_well_known(issuer, openid, append=True))
    for place in places:
        status, found = await _send("GET", place, url)
        if status != 200 or not found:
            continue
        if found.get("issuer") != issuer:
            raise SignInError(
                "the authorization server's description names another issuer, so it is not used"
            )
        if "S256" not in _strings(found.get("code_challenge_methods_supported")):
            raise SignInError(
                "the authorization server does not say that it supports PKCE (S256), so signing in is not safe"
            )
        for name in ("authorization_endpoint", "token_endpoint"):
            if not isinstance(found.get(name), str):
                raise SignInError(f"the authorization server names no {name}")
        return found
    raise SignInError(
        "the server does not say how to sign in (no authorization server metadata was found)"
    )


# ── a client id ──


def _auth_method(metadata: dict, secret: str) -> str:
    """How the client names itself at the token endpoint."""
    offered = _strings(metadata.get("token_endpoint_auth_methods_supported"))
    if not secret:
        return "none"
    # the default of RFC 8414 is client_secret_basic
    return (
        "client_secret_post"
        if "client_secret_post" in offered and "client_secret_basic" not in offered
        else "client_secret_basic"
    )


async def _register(
    found: Discovery, url: str, redirect_uri: str, scopes: list[str]
) -> tuple[str, str, str]:
    """(client id, secret, method) from dynamic client registration (RFC 7591)."""
    endpoint = found.endpoint("registration_endpoint")
    if not endpoint:
        raise SignInError(
            "the authorization server registers no clients by itself: register one there and set auth.client_id "
            "(with auth.redirect_port, if it wants a fixed address)"
        )
    offered = _strings(found.metadata.get("token_endpoint_auth_methods_supported"))
    method = "none"
    if offered and "none" not in offered:
        method = next(
            (m for m in ("client_secret_basic", "client_secret_post") if m in offered),
            "none",
        )
    grants = _strings(found.metadata.get("grant_types_supported"))
    status, made = await _send(
        "POST",
        endpoint,
        url,
        body={
            "client_name": _CLIENT_NAME,
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code"]
            + (["refresh_token"] if not grants or "refresh_token" in grants else []),
            "response_types": ["code"],
            "token_endpoint_auth_method": method,
            "application_type": "native",
            # some servers refuse a registration without it
            **({"scope": " ".join(scopes)} if scopes else {}),
        },
    )
    client_id = made.get("client_id")
    if status not in (200, 201) or not isinstance(client_id, str) or not client_id:
        code = _oauth_error(made)
        raise SignInError(
            f"the authorization server did not register Yunshu (HTTP {status}{', ' + code if code else ''})",
            code or "registration_failed",
        )
    secret = made.get("client_secret")
    secret = secret if isinstance(secret, str) else ""
    given = made.get("token_endpoint_auth_method")
    if given in ("none", "client_secret_basic", "client_secret_post"):
        method = given
    return client_id, secret, method if secret else "none"


def _client_auth(c: Credentials) -> tuple[dict[str, str], dict[str, str]]:
    """(form fields, headers) by which the client names itself."""
    if c.auth_method == "client_secret_basic":
        pair = f"{quote(c.client_id, safe='')}:{quote(c.client_secret, safe='')}"
        return {}, {
            "Authorization": "Basic " + base64.b64encode(pair.encode()).decode()
        }
    form = {"client_id": c.client_id}
    if c.auth_method == "client_secret_post":
        form["client_secret"] = c.client_secret
    return form, {}


async def _token_request(c: Credentials, form: dict[str, str]) -> None:
    """Ask the token endpoint and put its answer into ``c``."""
    fields, headers = _client_auth(c)
    private = (
        c.private_origin if c.private_origin is not None else _literal_private(c.url)
    )
    async with _network(c.url, allow_private=private):
        status, found = await _send(
            "POST",
            c.token_endpoint,
            c.url,
            form={**form, **fields, "resource": c.resource},
            headers=headers,
        )
    token = found.get("access_token")
    if status != 200 or not isinstance(token, str) or not token:
        code = _oauth_error(found)
        raise SignInError(
            f"the authorization server gave no token (HTTP {status}{', ' + code if code else ''})",
            code or ("unreachable" if status >= 500 else "no_token"),
        )
    if str(found.get("token_type", "bearer")).lower() != "bearer":
        raise SignInError(
            "the authorization server gave a token of another kind than Bearer"
        )
    c.access_token = token
    if isinstance(found.get("refresh_token"), str) and found["refresh_token"]:
        c.refresh_token = found["refresh_token"]
    lasts = found.get("expires_in")
    if isinstance(lasts, str) and lasts.isdigit():
        lasts = int(lasts)
    if "expires_in" in found and (
        not isinstance(lasts, (int, float))
        or isinstance(lasts, bool)
        or not math.isfinite(lasts)
        or lasts < 0
    ):
        raise SignInError("the authorization server gave an invalid token expiry")
    c.issued_at, c.issued_steady = time.time(), time.monotonic()
    c.lifetime_s = lasts
    c.expires_at = c.issued_at + lasts if lasts is not None else None
    if isinstance(found.get("scope"), str):
        c.scopes = found["scope"].split()


# ── one sign-in ──

_PAGE = (
    "<!doctype html><meta charset=utf-8><title>Yunshu</title>"
    "<body style='font:16px system-ui;margin:4rem auto;max-width:32rem'><p>{}</p>"
)


class SignIn:
    """``await start()`` gives the address to open; ``await wait()`` ends when the browser came back, when
    ``submit()`` got the address it ended on, or with a :class:`SignInError`."""

    def __init__(
        self,
        server: str,
        url: str,
        settings: AuthSettings | None = None,
        *,
        scopes: list[str] | None = None,
        store: TokenStore | None = None,
    ) -> None:
        self.server, self.url_of_server = server, url
        self.settings = settings or AuthSettings()
        self.scopes = scopes
        self.store = store or TokenStore()
        self.id = secrets.token_urlsafe(12)
        self.url = ""
        self._state = secrets.token_urlsafe(32)
        self._verifier = secrets.token_urlsafe(64)
        self._servers: list[asyncio.Server] = []
        self._answer: asyncio.Future[dict[str, str]] | None = None
        self._made: Credentials | None = None
        self._found: Discovery | None = None
        self._deadline = 0.0

    async def start(self) -> str:
        try:
            async with _network(self.url_of_server, allow_private=True):
                return await self._start()
        except BaseException:
            await self.close()
            raise

    async def _start(self) -> str:
        if self.settings.client_id and not self.settings.issuer:
            raise SignInError(
                "a pre-registered client needs auth.issuer to bind it to its authorization server"
            )
        found = self._found = await discover(self.url_of_server, self.settings)
        old = self.store.load(self.server, self.url_of_server)
        same = old if old and old.issuer == found.issuer else None
        scopes = list(
            self.scopes
            if self.scopes is not None
            else self.settings.scopes
            if self.settings.scopes is not None
            else found.scopes
        )
        if (
            self.scopes is None
            and self.settings.scopes is None
            and "offline_access" in _strings(found.metadata.get("scopes_supported"))
        ):
            scopes = list(dict.fromkeys((*scopes, "offline_access")))
        port = self.settings.redirect_port or (
            urlsplit(same.redirect_uri).port or 0 if same else 0
        )
        port = await self._listen(port)
        origin = _origin_target.get()
        made = Credentials(
            self.server,
            self.url_of_server,
            resource=found.resource,
            issuer=found.issuer,
            token_endpoint=found.endpoint("token_endpoint"),
            revocation_endpoint=found.endpoint("revocation_endpoint"),
            scopes=scopes,
            redirect_uri=f"http://127.0.0.1:{port}/callback",
            private_origin=is_forbidden_ip(origin[1].ip) if origin else False,
        )
        if self.settings.client_id:
            made.client_id = self.settings.client_id
            made.client_secret = self.settings.client_secret
            made.auth_method = _auth_method(found.metadata, made.client_secret)
        elif (
            same
            and same.client_id
            and same.client_id != self.settings.client_metadata_url
            and not (
                self.settings.client_metadata_url
                and found.metadata.get("client_id_metadata_document_supported") is True
            )
            and urlsplit(same.redirect_uri).port == port
            and set(scopes) <= set(same.scopes)
        ):
            made.redirect_uri = same.redirect_uri
            made.client_id, made.client_secret = same.client_id, same.client_secret
            made.auth_method = same.auth_method
        else:
            try:
                await self._get_client(made)
            except SignInError as e:
                if e.code not in ("invalid_redirect_uri", "invalid_client_metadata"):
                    raise
                # some servers take only the name, some only the number
                made.redirect_uri = f"http://localhost:{port}/callback"
                try:
                    await self._get_client(made)
                except SignInError:
                    raise e from None
        self._made = made
        self._answer = asyncio.get_running_loop().create_future()
        self._deadline = asyncio.get_running_loop().time() + _SIGN_IN_S
        digest = hashlib.sha256(self._verifier.encode()).digest()
        query = {
            "response_type": "code",
            "client_id": made.client_id,
            "redirect_uri": made.redirect_uri,
            "code_challenge": base64.urlsafe_b64encode(digest).decode().rstrip("="),
            "code_challenge_method": "S256",
            "state": self._state,
            "resource": made.resource,
            **({"scope": " ".join(scopes)} if scopes else {}),
        }
        at = found.endpoint("authorization_endpoint")
        await _allowed(at, self.url_of_server)  # the browser is sent there
        p = urlsplit(at)
        if p.fragment or any(
            k in query for k, _ in parse_qsl(p.query, keep_blank_values=True)
        ):
            raise SignInError("the authorization endpoint overrides sign-in parameters")
        joined = "&".join(q for q in (p.query, urlencode(query)) if q)
        self.url = urlunsplit((p.scheme, p.netloc, p.path, joined, ""))
        async with self.store.lock(self.server, self.url_of_server):
            self.store.save_waiting(
                self.server,
                self.url_of_server,
                {
                    "id": self.id,
                    "made": asdict(made),
                    "state": self._state,
                    "verifier": self._verifier,
                    "says_issuer": found.metadata.get(
                        "authorization_response_iss_parameter_supported"
                    )
                    is True,
                    "began": time.time(),
                    "until": time.time() + _SIGN_IN_S,
                    "steady": time.monotonic(),
                    "steady_until": time.monotonic() + _SIGN_IN_S,
                },
            )
        return self.url

    async def _get_client(self, made: Credentials) -> None:
        assert self._found is not None
        metadata_url = self.settings.client_metadata_url
        if (
            metadata_url
            and self._found.metadata.get("client_id_metadata_document_supported")
            is True
        ):
            status, doc = await _send("GET", metadata_url, self.url_of_server)
            redirects = doc.get("redirect_uris")
            if (
                status != 200
                or doc.get("client_id") != metadata_url
                or not isinstance(doc.get("client_name"), str)
                or not doc["client_name"].strip()
                or not isinstance(redirects, list)
                or made.redirect_uri not in redirects
                or not all(isinstance(u, str) for u in redirects)
                or doc.get("token_endpoint_auth_method", "none") != "none"
            ):
                raise SignInError(
                    "the Client ID Metadata Document must identify itself, name the client and allow this callback with public-client authentication",
                    "invalid_client_metadata",
                )
            made.client_id, made.client_secret, made.auth_method = (
                metadata_url,
                "",
                "none",
            )
            return
        made.client_id, made.client_secret, made.auth_method = await _register(
            self._found, self.url_of_server, made.redirect_uri, made.scopes
        )

    async def _listen(self, port: int) -> int:
        """Listen for the browser on this machine only; ``port`` when it is free, else any."""
        fixed = self.settings.redirect_port
        try:
            server = await asyncio.start_server(self._serve, "127.0.0.1", port)
        except OSError as e:
            if fixed or not port:
                raise SignInError(
                    f"port {port} of this machine (auth.redirect_port) is in use"
                ) from e
            server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self._servers.append(server)
        port = server.sockets[0].getsockname()[1]
        with contextlib.suppress(OSError):  # "localhost" may mean ::1
            self._servers.append(await asyncio.start_server(self._serve, "::1", port))
        return port

    async def _serve(self, reader, writer) -> None:
        status, text = "404 Not Found", "Nothing here."
        try:
            async with asyncio.timeout(10):
                line = (await reader.readline()).decode("latin-1").split(" ")
                headers = {}
                size = sum(len(part) for part in line)
                while raw := (await reader.readline()).strip():
                    size += len(raw)
                    if size > 16384:
                        raise ValueError("headers too large")
                    name, sep, value = raw.decode("latin-1").partition(":")
                    name = name.lower()
                    if not sep or name in headers:
                        raise ValueError("invalid headers")
                    headers[name] = value.strip()
            target = line[1] if len(line) > 1 and line[0] == "GET" else ""
            if urlsplit(target).path == "/callback":
                try:
                    assert self._made is not None
                    expected = urlsplit(self._made.redirect_uri)
                    if (
                        headers.get("host", "").lower() != expected.netloc.lower()
                        or (
                            headers.get("origin")
                            and not same_origin(
                                headers["origin"], self._made.redirect_uri
                            )
                        )
                        or not target.startswith("/")
                        or target.startswith("//")
                    ):
                        raise SignInError(
                            "This callback address is not the registered address."
                        )
                    self._take(urlsplit(target).query)
                    status = "200 OK"
                    text = "Yunshu has the answer. You can close this window."
                except SignInError as e:
                    status, text = "400 Bad Request", str(e)
            page = _PAGE.format(html.escape(text)).encode()
            writer.write(
                f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n"
                f"Content-Length: {len(page)}\r\nCache-Control: no-store\r\n"
                "Referrer-Policy: no-referrer\r\nConnection: close\r\n\r\n".encode()
                + page
            )
            await writer.drain()
        except (OSError, TimeoutError, ValueError):
            pass
        finally:
            writer.close()

    def _take(self, query: str) -> None:
        """One answer of the browser. Only one with our ``state`` counts, and only the first."""
        if asyncio.get_running_loop().time() >= self._deadline:
            raise SignInError("This sign-in has expired: begin a new one.", "expired")
        try:
            pairs = parse_qsl(query, keep_blank_values=True, max_num_fields=128)
        except ValueError:
            raise SignInError("This answer has too many parameters.") from None
        got = dict(pairs)
        if len(got) != len(pairs):
            raise SignInError("This answer has duplicate parameters.")
        if not hmac.compare_digest(got.get("state", "").encode(), self._state.encode()):
            raise SignInError(
                "This answer does not belong to the sign-in that is waiting."
            )
        if self._answer is None or self._answer.done():
            raise SignInError("This sign-in already has its answer.")
        self._answer.set_result(got)

    def submit(self, callback_url: str) -> None:
        """The address the browser ended on, when it could not reach this machine."""
        # a terminal or a mail may have broken the long address into lines
        address = re.sub(r"\s+", "", callback_url)
        try:
            parsed = urlsplit(address)
            query = parsed.query
        except ValueError:
            parsed, query = urlsplit(""), ""
        if self._made and (
            urlunsplit((*parsed[:3], "", "")) != self._made.redirect_uri
            or parsed.fragment
        ):
            raise SignInError("This is not the address registered for this callback.")
        got = dict(parse_qsl(query, keep_blank_values=True))
        if not got.get("state") or not ("code" in got or "error" in got):
            raise SignInError(
                "This is not the address the browser ended on: it begins with "
                f"{self._made.redirect_uri if self._made else 'http://127.0.0.1'} and holds a code."
            )
        self._take(query)

    async def put_aside(self) -> None:
        """Stop listening and keep what is needed to finish, for :meth:`resume`. The file is the owner's alone: with it
        and the browser's answer somebody could finish the sign-in."""
        await self.close()

    @classmethod
    async def resume(
        cls, server: str, url: str, store: TokenStore | None = None
    ) -> SignIn:
        """Restore an attempt under the same lock as its completion, cancellation and sign-out."""
        store = store or TokenStore()
        async with store.lock(server, url):
            return cls._restore(server, url, store)

    @classmethod
    def _restore(cls, server: str, url: str, store: TokenStore) -> SignIn:
        """The sign-in put aside for this server; then ``submit()`` and ``wait()``. It stays until it has its answer."""
        self = cls(server, url, store=store)
        path = self.store.waiting(server, url)
        try:
            kept = json.loads(path.read_text("utf-8"))
            made = Credentials(**kept["made"])
            self._state, self._verifier = str(kept["state"]), str(kept["verifier"])
            self.id = kept["id"]
            now, steady = time.time(), time.monotonic()
            left = min(
                float(kept["until"]) - now,
                float(kept["steady_until"]) - steady,
                _SIGN_IN_S,
            )
            if now < float(kept["began"]) or steady < float(kept["steady"]):
                left = 0
            says = kept["says_issuer"] is True
        except (OSError, ValueError, TypeError, KeyError):
            raise SignInError("no sign-in is waiting: begin a new one") from None
        if (made.server, made.url) != (server, url) or left <= 0:
            path.unlink(missing_ok=True)
            raise SignInError(
                "the sign-in was begun more than ten minutes ago: begin a new one",
                "expired",
            )
        self._made = made
        self._found = Discovery(
            made.resource,
            made.issuer,
            {"authorization_response_iss_parameter_supported": says},
            [],
        )
        loop = asyncio.get_running_loop()
        self._answer, self._deadline = loop.create_future(), loop.time() + left
        return self

    async def wait(self) -> Credentials:
        """The kept credentials."""
        assert self._answer is not None and self._made is not None
        assert self._found is not None
        try:
            left = self._deadline - asyncio.get_running_loop().time()
            try:
                got = await asyncio.wait_for(self._answer, max(left, 0))
            except TimeoutError:
                raise SignInError(
                    "nobody signed in within ten minutes", "expired"
                ) from None
            # whose answer this is, before anything in it is believed (RFC 9207)
            says = self._found.metadata.get(
                "authorization_response_iss_parameter_supported"
            )
            if (
                got.get("iss", "" if says is True else self._made.issuer)
                != self._made.issuer
            ):
                raise SignInError("the answer comes from another authorization server")
            if "error" in got:
                code = _oauth_error(got) or "refused"
                raise SignInError(f"the authorization server refused: {code}", code)
            if not got.get("code"):
                raise SignInError("the authorization server's answer holds no code")
            async with self.store.lock(self.server, self.url_of_server):
                try:
                    current = self._restore(self.server, self.url_of_server, self.store)
                except SignInError:
                    raise SignInError(
                        "This sign-in is no longer waiting: begin a new one."
                    ) from None
                if current.id != self.id:
                    raise SignInError(
                        "This sign-in is no longer waiting: begin a new one."
                    )
                # Claimed before exchange: a crash cannot cause a second process to replay the code.
                self.store.waiting(self.server, self.url_of_server).unlink()
                await _token_request(
                    self._made,
                    {
                        "grant_type": "authorization_code",
                        "code": got["code"],
                        "redirect_uri": self._made.redirect_uri,
                        "code_verifier": self._verifier,
                    },
                )
                self._made.sign_in_id = self.id
                self.store.save(self._made)
            return self._made
        finally:
            await self.close()
            await self.cancel()

    async def cancel(self) -> None:
        """Cancel only this attempt, including one begun by another process."""
        async with self.store.lock(self.server, self.url_of_server):
            try:
                kept = json.loads(
                    self.store.waiting(self.server, self.url_of_server).read_text(
                        "utf-8"
                    )
                )
            except (OSError, ValueError):
                return
            if kept.get("id") == self.id:
                self.store.waiting(self.server, self.url_of_server).unlink(
                    missing_ok=True
                )

    async def close(self) -> None:
        for server in self._servers:
            server.close()
        self._servers.clear()
        if self._answer is not None and not self._answer.done():
            self._answer.cancel()


async def sign_out(
    server: str, url: str, store: TokenStore | None = None
) -> bool | None:
    """Forget the server's tokens and client. True: the authorization server was told too, False: it could not be,
    None: there was nothing to forget."""
    store = store or TokenStore()
    async with store.lock(server, url):
        made = store.load(server, url)
        told = False
        try:
            if made and made.revocation_endpoint:
                fields, headers = _client_auth(made)
                private = (
                    made.private_origin
                    if made.private_origin is not None
                    else _literal_private(url)
                )
                async with _network(url, allow_private=private):
                    answers = [
                        (
                            await _send(
                                "POST",
                                made.revocation_endpoint,
                                url,
                                form={
                                    "token": token,
                                    "token_type_hint": kind,
                                    **fields,
                                },
                                headers=headers,
                            )
                        )[0]
                        for kind, token in (
                            ("refresh_token", made.refresh_token),
                            ("access_token", made.access_token),
                        )
                        if token
                    ]
                told = bool(answers) and all(a == 200 for a in answers)
        except SignInError:
            told = False
        finally:
            store.delete(server, url)
    return told if made else None


# ── using it ──


class OAuthProvider:
    """The :class:`~yunshu_engine.mcp_connection.McpAuth` of one configured server."""

    def __init__(
        self,
        server: str,
        url: str,
        store: TokenStore | None = None,
        *,
        issuer: str = "",
    ) -> None:
        self.server, self.url = server, url
        self.issuer = issuer
        self.store = store or TokenStore()
        self._made: Credentials | None = None
        self._stamp = -1
        self._renewing = asyncio.Lock()

    def _load(self) -> Credentials | None:
        stamp = self.store.stamp(self.server, self.url)
        if stamp != self._stamp:
            self._made = self.store.load(self.server, self.url)
            if (
                self._made is not None
                and self.issuer
                and self._made.issuer != self.issuer
            ):
                self._made = None
            self._stamp = stamp
        return self._made

    def changed(self) -> bool:
        """Somebody signed in or out (another process may have) since the token was last used."""
        return self.store.stamp(self.server, self.url) != self._stamp

    async def headers(self) -> dict[str, str]:
        made = self._load()
        if made is None or not made.access_token:
            return {}
        if made.refresh_token and not made.usable(time.time(), _RENEW_BEFORE_S):
            await self._renew(made.access_token)
            made = self._load()
        if made is None or not made.usable(time.time()):
            return {}
        return {"Authorization": f"Bearer {made.access_token}"}

    async def refused(self, error: McpError) -> bool:
        made = self._load()
        return bool(made and made.access_token) and await self._renew(
            made.access_token if made else ""
        )

    async def _renew(self, stale: str) -> bool:
        """Whether there is another token than ``stale`` now. One caller asks for it, the others get the same."""
        async with self._renewing, self.store.lock(self.server, self.url):
            self._stamp = -1  # another process may have been faster
            made = self._load()
            if made is None:
                return False
            if made.access_token != stale and made.usable(time.time()):
                return True
            if not made.refresh_token:
                return False
            # Do not mutate the cached credentials before the new file is durable.
            made = replace(made)
            self._stamp = -1
            try:
                await _token_request(
                    made,
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": made.refresh_token,
                    },
                )
            except SignInError as e:
                self._stamp = -1
                logger.warning(
                    "MCP server %s: the sign-in could not be renewed: %s",
                    self.server,
                    e,
                )
                if e.code == "invalid_grant":
                    made.access_token = made.refresh_token = ""
                    self.store.save(made)
                return False
            # kept before it is used: with rotation the old refresh token is dead already
            self.store.save(made)
            self._stamp = -1
            return True


def missing_scopes(
    error: McpError, store: TokenStore, server: str, url: str
) -> list[str]:
    """What a sign-in would have to ask for after a 403 ``insufficient_scope``: what it had and what is missing."""
    asked = parse_challenge(error.www_authenticate)
    if error.status != 403 or asked.get("error") != "insufficient_scope":
        return []
    made = store.load(server, url)
    # RFC 6749 scope-token excludes controls, spaces, quotes, backslashes and non-ASCII. In particular a challenge
    # must not become terminal escape sequences in the command shown by status or in the log.
    valid = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")
    return list(
        dict.fromkeys(
            scope
            for scope in (
                *(made.scopes if made else ()),
                *asked.get("scope", "").split(),
            )
            if valid.fullmatch(scope)
        )
    )
