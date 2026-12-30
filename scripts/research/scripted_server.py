"""Real HTTP server (uvicorn, real lifespan) in front of the scripted engine: CPU-only, no model.
Used by tests/unit/test_graceful_shutdown_real_server.py. Usage: scripted_server.py PORT DELAY_S PIECES [BOUND_FD].
YUNSHU_SCRIPTED_COLD_S stalls the first chat request that long (stands in for the lazy imports a loaded machine makes slow)."""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)
if __name__ == "__main__":
    _hermetic.scrub(in_place=True)

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from tests.support.cpu_only import activate  # noqa: E402

activate()  # This child is not started by pytest, so conftest cannot select the CPU for it.

import uvicorn  # noqa: E402
from tests.support.wire_harness import Script, ScriptedEngine  # noqa: E402

from yunshu_cli.serve import graceful_shutdown_timeout  # noqa: E402
from yunshu_engine import settings  # noqa: E402
from yunshu_gateway.main import create_app  # noqa: E402

COLD_S = float(os.environ.get("YUNSHU_SCRIPTED_COLD_S", "0"))
port, delay, n = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])


class ColdFirstRequest:
    """The first /v1/chat/completions request waits COLD_S before the route runs."""

    def __init__(self, app):
        self.app = app
        self.cold = COLD_S > 0

    async def __call__(self, scope, receive, send):
        if (
            self.cold
            and scope["type"] == "http"
            and scope["path"].endswith("/chat/completions")
        ):
            self.cold = False
            await asyncio.sleep(COLD_S)
        await self.app(scope, receive, send)


class ScriptedIdentity:
    """Let CPU tests prove readiness belongs to the process they started."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def identified(message):
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"x-yunshu-scripted-pid", str(os.getpid()).encode()),
                    ],
                }
            await send(message)

        await self.app(scope, receive, identified)


app = create_app()
app.state.registry.set_engine(
    ScriptedEngine(Script(pieces=[f"w{i} " for i in range(n)], delay=delay))
)
app.add_middleware(ScriptedIdentity)
app.add_middleware(ColdFirstRequest)
uvicorn.run(
    app,
    host="127.0.0.1",
    port=port,
    fd=int(sys.argv[4]) if len(sys.argv) > 4 else None,
    log_level="warning",
    timeout_graceful_shutdown=graceful_shutdown_timeout(
        settings.get("YUNSHU_DRAIN_TIMEOUT")
    ),
)
