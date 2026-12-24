"""An interrupt drops the audio the server still holds and notices a gone client quickly (B-156)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import session as realtime
from yunshu_gateway.routers import audio


class _Output:
    """A paced transport: what is appended stays until played or cleared."""

    def __init__(self):
        self.buffer = bytearray()

    def clear(self):
        self.buffer.clear()


def test_a_cancel_empties_the_transport_before_the_reply_has_unwound():
    async def run():
        ws = MagicMock()
        ws.send_json = AsyncMock()
        ws.output = output = _Output()
        session = realtime.RealtimeSession(ws, registry())
        held_at_unwind = []

        async def speaking():
            try:
                output.buffer.extend(b"\x01\x00" * 48000)
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                held_at_unwind.append(len(output.buffer))
                await asyncio.sleep(0.05)  # a slow teardown must not keep audio playing
                raise

        task = asyncio.create_task(speaking())
        task._response_id, task._item_id = "r", "i"
        session._active_response = task
        session._active_modalities = ["audio"]
        await asyncio.sleep(0)
        await session._handle_response_cancel({})
        return held_at_unwind, len(output.buffer)

    held, left = asyncio.run(run())
    assert held == [0] and left == 0


def test_a_socket_without_a_server_buffer_is_left_alone():
    session = realtime.RealtimeSession(MagicMock(spec=["send_json"]), registry())
    session._drop_queued_audio()


def test_a_gone_client_stops_a_speech_call_within_a_fraction_of_a_second():
    async def run():
        request = MagicMock()
        stopped = {}

        async def call(cancel):
            loop = asyncio.get_running_loop()
            start = loop.time()
            try:
                await asyncio.sleep(30)
            finally:
                stopped["after"] = loop.time() - start
                stopped["flag"] = cancel.is_set()

        async def gone(_request):
            return True

        import yunshu_gateway.streaming as streaming

        original = streaming.client_disconnected
        streaming.client_disconnected = gone
        try:
            try:
                await audio._cancellable_engine_call(request, call)
            except Exception as e:  # noqa: BLE001 - the route's 499
                stopped["status"] = getattr(e, "status_code", None)
        finally:
            streaming.client_disconnected = original
        return stopped

    got = asyncio.run(run())
    assert got["flag"] and got["status"] == 499 and got["after"] < 0.5
