"""Who may say yes to an agent: the page that started the session, or a key from another machine. A caller on this Mac
without the session's secret (an agent's own command is one) may watch and stop."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tests.unit.test_agent_routes import TOKEN, engine, roots  # noqa: F401
from yunshu_console.agent.adapters.acp import AcpAdapter, AcpAgent
from yunshu_console.agent.manager import AgentManager
from yunshu_console.agent.routes import build_router

FAKE = Path(__file__).parent.parent / "fixtures" / "agent" / "fake_acp_agent.py"
BASE = "/v1/yunshu/agent/sessions"


@pytest.fixture()
def console(engine, roots, tmp_path):  # noqa: F811
    wire = tmp_path / "wire.jsonl"
    managers: list[AgentManager] = []
    given: list[dict[str, str]] = []

    def setup(spec, home):
        env = {"FAKE_ACP_LOG": str(wire), "FAKE_ACP_MODES": "default,plan"}
        given.append({**env, **{k: str(v) for k, v in vars(spec).items()}})
        return env

    def make() -> FastAPI:
        agent = AcpAgent(
            "fake",
            "Fake",
            sys.executable,
            "install fake",
            "MIT",
            setup,
            args=(str(FAKE),),
            ask_mode="default",
            plan_mode="plan",
        )
        managers.append(AgentManager({"fake": AcpAdapter(agent)}))
        app = FastAPI()
        app.include_router(build_router(engine, TOKEN, managers[-1]))
        return app

    make.wire, make.given, make.managers = wire, given, managers  # type: ignore[attr-defined]
    make.project = str(roots / "demo")  # type: ignore[attr-defined]
    return make


def caller(app, peer="127.0.0.1", host="127.0.0.1", **headers):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 5000)),
        base_url=f"http://{host}",
        headers=headers,
    )


async def start(c, console, text="shell", **extra) -> tuple[str, str]:
    made = await c.post(
        BASE, json={"harness": "fake", "project": console.project, **extra}
    )
    assert made.status_code == 200, made.text
    sid, secret = made.json()["id"], made.json()["approval_secret"]
    if text:
        assert (
            await c.post(f"{BASE}/{sid}/messages", json={"text": text})
        ).status_code == 202
    return sid, secret


async def pending(c, sid) -> str:
    for _ in range(500):
        waiting = (await c.get(f"{BASE}/{sid}")).json()["pending"]
        if waiting:
            return str(waiting[0]["id"])
        await asyncio.sleep(0.02)
    raise AssertionError("nothing was asked")


def answer(c, sid, ask, secret=None, decision="once"):
    headers = {"x-yunshu-approval-secret": secret} if secret else {}
    return c.post(
        f"{BASE}/{sid}/approvals/{ask}", json={"decision": decision}, headers=headers
    )


async def test_this_mac_approves_only_with_the_sessions_own_secret(console):
    app = console()
    async with caller(app) as page, caller(app) as other:
        sid, secret = await start(page, console)
        _other_sid, other_secret = await start(other, console, text="")
        ask = await pending(page, sid)
        for given in (None, other_secret, "x" * 43):
            for decision in ("once", "always", "reject"):
                r = await answer(other, sid, ask, given, decision)
                assert r.status_code == 403 and "start a new session" in r.text
        # the engine's own token on this Mac is not enough: the agent may hold it
        async with caller(app, authorization=f"Bearer {TOKEN}") as keyed:
            assert (await answer(keyed, sid, ask)).status_code == 403
        # watching and stopping are anyone's who may use the agent
        assert (await other.get(f"{BASE}/{sid}")).json()["approval_needs_secret"]
        # a second tab of the same browser reads the same stored secret
        async with caller(app) as tab:
            assert (await answer(tab, sid, ask, secret)).status_code == 200
        assert (await other.post(f"{BASE}/{sid}/cancel")).status_code == 200
    await console.managers[0].shutdown()


async def test_from_another_machine_a_key_approves_and_a_forged_address_does_not(
    console, monkeypatch
):
    monkeypatch.setenv("YUNSHU_AGENT_FROM_LAN", "1")
    app = console()
    bearer = {"authorization": f"Bearer {TOKEN}"}
    async with caller(app) as page:
        sid, _secret = await start(page, console)
        ask = await pending(page, sid)
    # a local program cannot pass for another machine by saying so
    async with caller(app, **bearer, **{"x-forwarded-for": "192.0.2.8"}) as forged:
        assert (await answer(forged, sid, ask)).status_code == 403
    async with caller(app, peer="192.0.2.8", host="192.0.2.7") as keyless:
        assert (await answer(keyless, sid, ask)).status_code == 403
    async with caller(app, peer="192.0.2.8", host="192.0.2.7", **bearer) as away:
        assert not (await away.get(f"{BASE}/{sid}")).json()["approval_needs_secret"]
        assert (await answer(away, sid, ask)).status_code == 200
    await console.managers[0].shutdown()


async def test_leaving_plan_mode_needs_the_secret_and_entering_it_does_not(console):
    app = console()
    async with caller(app) as c:
        sid, secret = await start(c, console, text="", mode="plan")
        body = {"text": "hello", "mode": "build"}
        assert (await c.post(f"{BASE}/{sid}/messages", json=body)).status_code == 403
        r = await c.post(
            f"{BASE}/{sid}/messages",
            json=body,
            headers={"x-yunshu-approval-secret": secret},
        )
        assert r.status_code == 202
        for _ in range(500):
            if (await c.get(f"{BASE}/{sid}")).json()["state"] == "idle":
                break
            await asyncio.sleep(0.02)
        back = {"text": "hello", "mode": "plan"}
        assert (await c.post(f"{BASE}/{sid}/messages", json=back)).status_code == 202
    await console.managers[0].shutdown()


async def test_a_restarted_console_knows_neither_the_session_nor_its_secret(console):
    first = console()
    async with caller(first) as c:
        sid, secret = await start(c, console, text="")
    await console.managers[0].shutdown()
    again = console()
    async with caller(again) as c:
        assert (await answer(c, sid, "any", secret)).status_code == 404
        new_sid, _new = await start(c, console)
        ask = await pending(c, new_sid)
        assert (await answer(c, new_sid, ask, secret)).status_code == 403
    await console.managers[1].shutdown()


async def test_the_secret_is_told_once_and_never_reaches_the_agent(
    console, tmp_path, monkeypatch, caplog
):
    spawned: list[str] = []
    real = asyncio.create_subprocess_exec

    async def watch(*argv, **kwargs):
        spawned.append(json.dumps([argv, kwargs["env"]]))
        return await real(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", watch)
    caplog.set_level("DEBUG")
    app = console()
    async with caller(app) as c:
        sid, secret = await start(c, console)
        await pending(c, sid)
        assert (await answer(c, sid, "nope", "wrong")).status_code == 403
        shown = [
            (await c.get(BASE)).text,
            (await c.get(f"{BASE}/{sid}")).text,
            json.dumps(console.managers[0].sessions[sid].log),
        ]
    kept = [
        p.read_text(errors="replace")
        for p in tmp_path.rglob("*")
        if p.is_file() and not p.is_symlink()
    ]
    for text in (*spawned, *shown, *kept, caplog.text, json.dumps(console.given)):
        assert secret not in text
    assert spawned and kept
    await console.managers[0].shutdown()
