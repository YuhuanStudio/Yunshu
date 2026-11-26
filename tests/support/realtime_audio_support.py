"""Shared helpers of test_realtime_audio.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime.session import RealtimeSession


class MockWebSocket:
    """Minimal async mock for WebSocket used by RealtimeSession."""

    def __init__(self):
        self.sent: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def receive_text(self) -> str:
        raise Exception("test end")


def _make_session() -> RealtimeSession:
    """Create a RealtimeSession backed by a MockWebSocket."""
    ws = MockWebSocket()
    return RealtimeSession(ws, registry())
