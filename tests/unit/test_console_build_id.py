import httpx
import pytest

from yunshu_console.app import create_app


@pytest.mark.asyncio
async def test_console_reports_build_served_at_start(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    static = tmp_path / "static"
    static.mkdir()
    index = static / "index.html"
    index.write_text('<meta name="yunshu-build" content="first">')
    app = create_app("http://127.0.0.1:1", poll=False, static_dir=static)
    index.write_text('<meta name="yunshu-build" content="second">')
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        result = await client.get("/v1/yunshu/console")
    assert result.json()["build_id"] == "first"
