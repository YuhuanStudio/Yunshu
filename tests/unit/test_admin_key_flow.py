"""Getting an admin key and having it accepted: the console checks a key against the engine it follows, the
server says which command makes one, and the command's output can be pasted."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from typer.testing import CliRunner

from yunshu_console import app as console_module
from yunshu_engine import settings
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_keys
from yunshu_gateway.security import key_store

LAN = "192.168.1.9"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_config_path", lambda: tmp_path / "config.toml")
    for name in settings.REGISTRY:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    # the console has a state directory of its own with no key in it (another HOME than the engine)
    monkeypatch.setattr(console_module, "_KEYS", None)
    monkeypatch.setattr(
        "yunshu_common.keys.default_path", lambda: tmp_path / "console" / "keys.json"
    )
    key_store.configure(tmp_path / "engine" / "keys.json")
    yield
    key_store._store = None
    settings.clear_overrides()


class Engine:
    """A stand-in engine: its own keys, and it says why it refuses."""

    def __init__(self, admin: tuple[str, ...] = (), infer: tuple[str, ...] = ()):
        self.admin, self.infer = admin, infer
        self.down = False
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("down", request=request)
        self.seen.append(request)
        secret = request.headers.get("authorization", "").removeprefix("Bearer ")
        keyed = bool(self.admin or self.infer)

        def refuse(status, why):
            return httpx.Response(status, json={"error": {"message": why}})

        if not keyed:
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": []})
            return refuse(401, "No authentication configured")
        if secret in self.admin:
            return httpx.Response(200, json={"data": []})
        if secret in self.infer:
            return refuse(403, "This API key lacks the 'admin' scope")
        return refuse(401, "Invalid or missing API key")


def _console(engine: Engine, url: str = "http://127.0.0.1:8000", peer: str = LAN):
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(engine), base_url=url)
    app = console_module.create_app(url, client=upstream, poll=False)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 5555)),
        base_url="http://192.168.1.2:18999",
    )
    client.app = app  # type: ignore[attr-defined]
    return client


def _h(secret):
    return {"Authorization": f"Bearer {secret}"}


PATHS = (
    "/v1/yunshu/metrics/history",
    "/v1/yunshu/requests/history",
    "/v1/yunshu/console/engines",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", PATHS)
async def test_an_admin_key_of_the_followed_engine_reads_the_console(path):
    engine = Engine(admin=("ysk-a",), infer=("ysk-i",))
    async with _console(engine) as c:
        assert (await c.get(path)).status_code == 401
        wrong = await c.get(path, headers=_h("ysk-nope"))
        assert wrong.status_code == 401 and "Invalid or missing API key" in wrong.text
        scope = await c.get(path, headers=_h("ysk-i"))
        assert scope.status_code == 403 and "scope" in scope.text
        assert (await c.get(path, headers=_h("ysk-a"))).status_code == 200
    # the engine saw the browser's address, so its lockout counts the right client
    assert engine.seen[-1].headers["x-forwarded-for"].endswith(LAN)


@pytest.mark.asyncio
async def test_a_key_of_one_engine_gives_no_rights_on_another():
    a, b = Engine(admin=("ysk-a",)), Engine(admin=("ysk-b",))
    path = "/v1/yunshu/metrics/history"
    async with _console(a) as c:
        assert (await c.get(path, headers=_h("ysk-a"))).status_code == 200
        # the console now follows another engine: what A said is not reused
        c.app.state.engine_url = "http://127.0.0.1:18990"
        c.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(b))
        assert (await c.get(path, headers=_h("ysk-a"))).status_code == 401


@pytest.mark.asyncio
async def test_no_key_on_a_keyed_engine_reads_nothing_although_the_console_knows_none():
    async with _console(Engine(admin=("ysk-a",))) as c:
        assert (await c.get("/v1/yunshu/metrics/history")).status_code == 401


@pytest.mark.asyncio
async def test_an_open_engine_stays_readable_and_an_unreachable_one_fails_closed():
    path = "/v1/yunshu/metrics/history"
    async with _console(Engine()) as c:
        assert (await c.get(path)).status_code == 200
        assert (await c.get(path, headers=_h("ysk-any"))).status_code == 401
    down = Engine()
    down.down = True
    async with _console(down) as c:
        assert (await c.get(path)).status_code == 401
        assert (await c.get(path, headers=_h("ysk-a"))).status_code == 401


@pytest.mark.asyncio
async def test_this_mac_asks_nothing():
    engine = Engine(admin=("ysk-a",))
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(engine))
    app = console_module.create_app(
        "http://127.0.0.1:8000", client=upstream, poll=False
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 5555)),
        base_url="http://127.0.0.1:8100",
    ) as c:
        assert (await c.get("/v1/yunshu/metrics/history")).status_code == 200
    assert not engine.seen


@pytest.mark.asyncio
async def test_key_help_is_public_and_the_console_adds_the_engine_address():
    key_store.get_store().create("a", ["admin"])
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_keys.router, prefix="/v1")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(LAN, 1)),
        base_url="http://192.168.1.2:8000",
    ) as c:
        r = await c.get("/v1/yunshu/key-help")
        assert r.status_code == 200
        body = r.json()
        assert body["command"].endswith("keys create console --scope admin --copy")
        assert body["same_machine"] is False
        assert (await c.get("/v1/yunshu/keys")).status_code == 401

    def engine(request):
        return httpx.Response(200, json=body)

    async with _console(engine) as c:
        r = await c.get("/v1/yunshu/key-help")
        assert r.json()["engine"] == "http://127.0.0.1:8000"
        assert r.json()["command"] == body["command"]


def test_the_command_names_this_install_and_a_state_directory_of_its_own(
    tmp_path, monkeypatch
):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("")
    # a temporary directory under the account's home would be written with ``~``
    monkeypatch.setattr(admin_keys, "_account_home", lambda: tmp_path / "home")
    monkeypatch.setattr(admin_keys.sys, "executable", str(venv / "python"))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state dir"))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    cmd = admin_keys.create_key_command()
    assert f"{venv / 'python'} -m yunshu_cli keys create" in cmd
    assert f"YUNSHU_HOME='{tmp_path / 'state dir'}'" in cmd
    # a healthy script is used; one whose interpreter is gone (a renamed venv) is not
    script = venv / "yunshu"
    script.write_text(f"#!{venv / 'python'}\n")
    assert f"{script} keys create" in admin_keys.create_key_command()
    script.write_text(f"#!{tmp_path / 'venv-new/bin/python'}\n")
    assert "-m yunshu_cli" in admin_keys.create_key_command()


def test_create_prints_only_the_secret_on_stdout_and_can_copy_it(tmp_path, monkeypatch):
    from yunshu_cli import keys as cli_keys

    monkeypatch.setattr(
        cli_keys, "_store", lambda: key_store.KeyStore(tmp_path / "cli-keys.json")
    )
    copied = []
    monkeypatch.setattr(
        cli_keys, "_to_clipboard", lambda text: bool(copied.append(text) or True)
    )
    r = CliRunner().invoke(
        cli_keys.keys_app, ["create", "console", "--scope", "admin", "--copy"]
    )
    assert r.exit_code == 0, r.output
    assert r.stdout.strip().startswith("ysk-") and len(r.stdout.split()) == 1
    assert "shown once" in r.stderr
    assert copied == [r.stdout.strip()]


def test_the_console_names_the_reasons_in_the_words_the_server_uses():
    """refusal-kind.ts matches sentences of the gateway: each pattern must still be one."""
    root = Path(__file__).resolve().parents[2]
    patterns = re.findall(
        r'\[/(.+?)/, "\w+"\]',
        (root / "frontend/src/refusal-kind.ts").read_text(),
    )
    assert len(patterns) == 8
    source = "".join(
        p.read_text()
        for base in ("python/yunshu_gateway", "python/yunshu_common")
        for p in (root / base).rglob("*.py")
    )
    said = " ".join(re.findall(r'"([^"\n]*)"', source))
    for pattern in patterns:
        assert re.search(pattern, said), pattern
