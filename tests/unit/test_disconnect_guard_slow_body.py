"""abandon_on_disconnect must not swallow body chunks of a slow upload the handler reads itself."""

import asyncio

from starlette.requests import Request

from yunshu_gateway.streaming import abandon_on_disconnect


def test_slow_body_survives_the_disconnect_poll():
    async def run():
        msgs = [
            {"type": "http.request", "body": b'{"model": "m",', "more_body": True},
            {"type": "http.request", "body": b' "input": "x"}', "more_body": False},
        ]

        async def receive():
            # like a server queue: the message is taken at once, delivery is slow; a receive cancelled
            # meanwhile (Request.is_disconnected polls under a cancelled scope) loses what it took
            if msgs:
                m = msgs.pop(0)
                await asyncio.sleep(0.35)  # slower than the 0.2 s poll
                return m
            await asyncio.sleep(3600)

        request = Request(
            {"type": "http", "method": "POST", "headers": [], "query_string": b""},
            receive,
        )

        @abandon_on_disconnect
        async def handler(request: Request):
            return await request.json()

        return await asyncio.wait_for(handler(request=request), 5)

    assert asyncio.run(run()) == {"model": "m", "input": "x"}
