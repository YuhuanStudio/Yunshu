"""The agent's HTTP surface: access rule, workspace roots, and a whole opencode session against the scripted fake engine."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from yunshu_console.app import create_app

sys.path.insert(0, str(Path(__file__).parent.parent / "fixtures" / "agent"))
import fake_engine  # noqa: E402

TOKEN = "agent-test-token-0123456789abcdef"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def engine():
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            fake_engine.make_app(), host="127.0.0.1", port=port, log_level="error"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


@pytest.fixture()
def roots(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    (root / "demo").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(root))
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    return root


def serve(app):
    """The console app on a real loopback socket (an SSE stream is not incremental through ASGITransport)."""
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server, thread


def client(app, host="127.0.0.1", peer="127.0.0.1"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 5000)),
        base_url=f"http://{host}",
    )


async def test_no_credential_from_the_lan_is_forbidden_and_the_token_is_allowed(
    engine, roots, monkeypatch
):
    monkeypatch.setenv("YUNSHU_AGENT_FROM_LAN", "1")
    app = create_app(engine, poll=False, engine_token=TOKEN)
    async with client(app, host="192.168.1.20", peer="192.168.1.21") as c:
        assert (await c.get("/v1/yunshu/agent/harnesses")).status_code == 403
        assert (
            await c.get(
                "/v1/yunshu/agent/harnesses", headers={"authorization": "Bearer wrong"}
            )
        ).status_code == 403
        ok = await c.get(
            "/v1/yunshu/agent/harnesses", headers={"authorization": f"Bearer {TOKEN}"}
        )
        assert ok.status_code == 200
        names = [h["harness"] for h in ok.json()["data"]]
        assert "opencode" in names


async def test_projects_come_only_from_the_configured_roots(engine, roots):
    app = create_app(engine, poll=False, engine_token=TOKEN)
    async with client(app) as c:
        listed = (await c.get("/v1/yunshu/agent/projects")).json()
        assert listed["roots"] == [str(roots.resolve())]
        assert [p["name"] for p in listed["projects"]] == ["projects", "demo"]
        outside = roots.parent / "outside"
        r = await c.post(
            "/v1/yunshu/agent/sessions",
            json={"harness": "opencode", "project": str(outside)},
        )
        assert (
            r.status_code == 403 and "outside the workspace roots" in r.json()["detail"]
        )
        escape = roots / "demo" / ".." / ".." / "outside"
        assert (
            await c.post(
                "/v1/yunshu/agent/sessions",
                json={"harness": "opencode", "project": str(escape)},
            )
        ).status_code == 403
        link = roots / "link"
        link.symlink_to(outside)
        assert (
            await c.post(
                "/v1/yunshu/agent/sessions",
                json={"harness": "opencode", "project": str(link)},
            )
        ).status_code == 403


# a real opencode session end to end; the adapter logic is covered by the recorded-fixture tests, this one needs the
# binary (installed on the M5 where agentcompat runs, not on the M3 or the CI sandbox: counted in the skip budgets)
@pytest.mark.skipif(
    shutil.which("opencode") is None, reason="opencode is not installed"
)
async def test_a_whole_session_edits_a_file_after_the_approval(engine, roots):
    app = create_app(engine, poll=False, engine_token=TOKEN)
    project = roots / "demo"
    url, server, thread = serve(app)
    async with httpx.AsyncClient(base_url=url, timeout=None) as c:
        # the model comes from the engine's own /v1/models; the harness gets the console's engine credential
        created = await c.post(
            "/v1/yunshu/agent/sessions",
            json={"harness": "opencode", "project": str(project)},
        )
        assert created.status_code == 200, created.text
        sid = created.json()["id"]
        sent = await c.post(
            f"/v1/yunshu/agent/sessions/{sid}/messages",
            json={"text": "create hello.txt then show it"},
        )
        assert sent.status_code == 202

        seen: list[dict] = []
        asked: list[str] = []

        async def follow() -> None:
            async with c.stream("GET", f"/v1/yunshu/agent/sessions/{sid}/events") as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    ev = json.loads(line[5:])
                    seen.append(ev)
                    if ev["type"] == "approval":
                        assert (
                            not (project / "hello.txt").exists() or ev["kind"] != "edit"
                        )  # asked before writing
                        asked.append(ev["id"])
                        a = await c.post(
                            f"/v1/yunshu/agent/sessions/{sid}/approvals/{ev['id']}",
                            json={"decision": "once"},
                        )
                        assert a.status_code == 200, a.text
                    if (
                        ev["type"] == "status"
                        and ev["state"] == "idle"
                        and any(e["type"] == "text" for e in seen)
                        and len(asked) >= 2
                    ):
                        return

        await asyncio.wait_for(follow(), 120)
        assert (project / "hello.txt").read_text() == "hello from the fake model\n"
        kinds = {e["kind"] for e in seen if e["type"] == "approval"}
        assert kinds == {"edit", "shell"}  # the edit and the shell command each asked
        text = "".join(e["delta"] for e in seen if e["type"] == "text")
        assert "Done" in text
        # a second device replays the whole log from the start
        replay = [json.loads(line[5:]) async for line in _replay(c, sid)]
        assert [e["seq"] for e in replay][:3] == [1, 2, 3]
        assert (await c.delete(f"/v1/yunshu/agent/sessions/{sid}")).status_code == 200
    server.should_exit = True
    thread.join(10)


async def _replay(c, sid):
    async with c.stream("GET", f"/v1/yunshu/agent/sessions/{sid}/events?after=0") as r:
        count = 0
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                yield line
                count += 1
                if count >= 10:
                    return


def test_the_workspace_roots_setting_is_marked_sensitive_in_the_effective_config():
    from yunshu_engine import settings

    row = next(
        r for r in settings.effective(("stable",)) if r["name"] == "YUNSHU_AGENT_ROOTS"
    )
    assert row["sensitive"] is True
    assert not any(
        r["sensitive"]
        for r in settings.effective(("stable",))
        if r["name"] == "YUNSHU_PORT"
    )
