"""An MCP server on loopback with its own OAuth authorization server. Everything it does differently from another is an
argument, so a test can stand two unlike servers side by side."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx


class OAuthMcp:
    def __init__(
        self,
        *,
        scopes=("read", "write"),
        needs: tuple[str, ...] = (),
        tools=("who",),
        header=True,
        described_at="path",  # path, root or nowhere
        metadata_at="oauth",  # oauth, openid or appended
        issuer_path="/auth",
        methods=("none",),
        takes_host="127.0.0.1",
        sends_iss=False,
        lifetime: float | None = 3600,
        rotates=True,
        overrides: dict[str, Any] | None = None,
        resource: str | None = None,
    ):
        self.scopes, self.needs, self.tools = scopes, needs, tools
        self.header, self.described_at, self.metadata_at = (
            header,
            described_at,
            metadata_at,
        )
        self.issuer_path, self.methods, self.takes_host = (
            issuer_path,
            methods,
            takes_host,
        )
        self.sends_iss, self.lifetime, self.rotates = sends_iss, lifetime, rotates
        self.overrides = overrides or {}
        self.clients: dict[str, dict] = {}
        self.codes: dict[str, dict] = {}
        self.access: dict[str, list[str]] = {}
        self.refresh: dict[str, dict] = {}
        self.revoked: list[str] = []
        self.requests: list[tuple[str, str, dict, dict]] = []
        self.token_answer: tuple[int, dict] | None = None  # instead of the real one
        self.token_delay = 0.0
        self._n = 0
        self._lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _serve(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                heads = {k.lower(): v for k, v in self.headers.items()}
                path = urlsplit(self.path).path
                if "json" in heads.get("content-type", ""):
                    body = json.loads(raw)
                else:
                    body = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
                outer.requests.append((self.command, path, heads, body))
                status, extra, answer = outer.answer(
                    self.command, self.path, heads, body
                )
                data = json.dumps(answer).encode() if answer is not None else b""
                self.send_response(status)
                for k, v in extra.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve()

            def do_POST(self):
                self._serve()

            def do_DELETE(self):
                self._serve()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.origin = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.url = f"{self.origin}/mcp/plugin"
        self.issuer = self.origin + issuer_path
        self.resource = resource or self.url
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def mint(self, kind: str) -> str:
        with self._lock:
            self._n += 1
            return f"{kind}-{self._n}"

    def paths(self) -> list[str]:
        return [p for _, p, _, _ in self.requests]

    def bodies(self, path: str) -> list[dict]:
        return [b for _, p, _, b in self.requests if p == path]

    # ── answers ──

    def answer(self, method: str, target: str, heads: dict, body: dict):
        path = urlsplit(target).path
        prm = "/.well-known/oauth-protected-resource"
        described = {"path": prm + "/mcp/plugin", "root": prm}.get(self.described_at)
        if path == "/mcp/plugin":
            return self.mcp(method, heads, body, described)
        if path == described:
            return (
                200,
                {},
                {
                    "resource": self.resource,
                    "authorization_servers": [self.issuer],
                    "scopes_supported": list(self.scopes),
                },
            )
        well = {
            "oauth": "/.well-known/oauth-authorization-server" + self.issuer_path,
            "openid": "/.well-known/openid-configuration" + self.issuer_path,
            "appended": self.issuer_path + "/.well-known/openid-configuration",
        }[self.metadata_at]
        if path == well:
            found = {
                "issuer": self.issuer,
                "authorization_endpoint": self.issuer + "/authorize",
                "token_endpoint": self.issuer + "/token",
                "registration_endpoint": self.issuer + "/register",
                "revocation_endpoint": self.issuer + "/revoke",
                "scopes_supported": list(self.scopes),
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": list(self.methods),
                "authorization_response_iss_parameter_supported": self.sends_iss,
                **self.overrides,
            }
            return 200, {}, {k: v for k, v in found.items() if v is not None}
        if path == self.issuer_path + "/register":
            return self.register(body)
        if path == self.issuer_path + "/token":
            if self.token_delay:
                time.sleep(self.token_delay)
            return (
                self.token_answer
                and (self.token_answer[0], {}, self.token_answer[1])
                or self.token(heads, body)
            )
        if path == self.issuer_path + "/revoke":
            self.revoked.append(body["token"])
            self.access.pop(body["token"], None)
            self.refresh.pop(body["token"], None)
            return 200, {}, None
        return 404, {}, None

    def mcp(self, method, heads, msg, described):
        token = heads.get("authorization", "").removeprefix("Bearer ")
        if token not in self.access:
            www = 'Basic realm="x", Bearer error="invalid_token"'
            if self.header and described:
                www += f', resource_metadata="{self.origin}{described}"'
            return 401, {"WWW-Authenticate": www}, None
        missing = [s for s in self.needs if s not in self.access[token]]
        if msg.get("method") == "tools/call" and missing:
            www = f'Bearer error="insufficient_scope", scope="{" ".join(missing)}"'
            return 403, {"WWW-Authenticate": www}, None
        if "id" not in msg:
            return 202, {}, None
        result: dict = {
            "initialize": {"protocolVersion": "2025-06-18"},
            "tools/list": {"tools": [{"name": t} for t in self.tools]},
            "tools/call": {"content": [{"type": "text", "text": "done"}]},
        }[msg["method"]]
        return 200, {}, {"jsonrpc": "2.0", "id": msg["id"], "result": result}

    def register(self, body):
        [uri] = body["redirect_uris"]
        if urlsplit(uri).hostname != self.takes_host:
            return 400, {}, {"error": "invalid_redirect_uri"}
        if not body.get("scope"):
            return 400, {}, {"error": "invalid_client_metadata"}
        cid = self.mint("client")
        made = {**body, "client_id": cid}
        if body["token_endpoint_auth_method"] != "none":
            made["client_secret"] = self.mint("secret")
        self.clients[cid] = made
        return 201, {}, made

    def token(self, heads, body):
        cid, secret = body.get("client_id"), body.get("client_secret")
        if heads.get("authorization", "").startswith("Basic "):
            cid, _, secret = (
                base64.b64decode(heads["authorization"][6:]).decode().partition(":")
            )
        client = self.clients.get(cid or "")
        if client is None or client.get("client_secret") != secret:
            return 401, {}, {"error": "invalid_client"}
        if body.get("resource") != self.resource:
            return 400, {}, {"error": "invalid_target"}
        if body["grant_type"] == "authorization_code":
            code = self.codes.pop(body["code"], None)
            digest = hashlib.sha256(body["code_verifier"].encode()).digest()
            challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if (
                code is None
                or code["client_id"] != cid
                or code["redirect_uri"] != body["redirect_uri"]
                or code["code_challenge"] != challenge
            ):
                return 400, {}, {"error": "invalid_grant"}
            scopes = code["scope"].split()
        else:
            with self._lock:
                known = self.refresh.get(body["refresh_token"])
                if known is None or known["client_id"] != cid:
                    return 400, {}, {"error": "invalid_grant"}
                if self.rotates:
                    del self.refresh[body["refresh_token"]]
            scopes = known["scopes"]
        access = self.mint("access")
        self.access[access] = scopes
        answer = {
            "access_token": access,
            "token_type": "Bearer",
            "scope": " ".join(scopes),
        }
        if self.lifetime is not None:
            answer["expires_in"] = self.lifetime
        if self.rotates or body["grant_type"] == "authorization_code":
            answer["refresh_token"] = self.mint("refresh")
            self.refresh[answer["refresh_token"]] = {"client_id": cid, "scopes": scopes}
        return 200, {}, answer

    # ── the person at the browser ──

    def approve(self, url: str, **change) -> str:
        """The address the browser is sent to after the person agreed."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        client = self.clients[q["client_id"]]
        assert q["redirect_uri"] in client["redirect_uris"]
        assert q["code_challenge_method"] == "S256" and q["response_type"] == "code"
        assert q["resource"] == self.resource
        code = self.mint("code")
        self.codes[code] = {"scope": "", **q}
        back = {"code": code, "state": q["state"]}
        if self.sends_iss:
            back["iss"] = self.issuer
        back.update(change)
        return (
            q["redirect_uri"]
            + "?"
            + urlencode({k: v for k, v in back.items() if v is not None})
        )

    async def browse(self, url: str, **change) -> httpx.Response:
        async with httpx.AsyncClient(trust_env=False) as c:
            return await c.get(self.approve(url, **change))
