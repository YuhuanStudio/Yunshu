import os

import httpx
import pytest

from yunshu_console.app import create_app


@pytest.mark.asyncio
async def test_a_build_copied_in_while_it_runs_is_the_one_it_reports(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    static = tmp_path / "static"
    static.mkdir()
    index = static / "index.html"
    index.write_text('<meta name="yunshu-build" content="first">')
    app = create_app("http://127.0.0.1:1", poll=False, static_dir=static)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:

        async def build_id():
            return (await client.get("/v1/yunshu/console")).json()["build_id"]

        assert await build_id() == "first"
        # the pages come from the disk: a page of the second build must not be told that it is old, and one of the first must
        index.write_text('<meta name="yunshu-build" content="second">')
        os.utime(index, ns=(1, 1))
        assert await build_id() == "second"
        index.unlink()
        assert await build_id() is None
