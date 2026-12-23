"""B-135: the console says when the served page was built from older source than the checkout holds."""

import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from yunshu_console.app import create_app
from yunshu_console.source_hash import source_hash

REPO = Path(__file__).resolve().parents[2]


def _checkout(tmp_path: Path) -> tuple[Path, Path]:
    front = tmp_path / "frontend"
    (front / "src" / "deep").mkdir(parents=True)
    (front / "docs").mkdir()
    (front / "index.html").write_text("<html>")
    (front / "src" / "a.ts").write_text("1")
    (front / "src" / "deep" / "b.ts").write_text("2")
    (front / "src" / ".DS_Store").write_text("junk")
    static = tmp_path / "python" / "yunshu_gateway" / "console_static"
    static.mkdir(parents=True)
    return front, static


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_python_and_the_build_hash_alike(tmp_path):
    front, _ = _checkout(tmp_path)
    script = REPO / "frontend" / "scripts" / "source-hash.mjs"
    built = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            f"import {{sourceHash}} from '{script}'; console.log(sourceHash('{front}'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert built == source_hash(front)


@pytest.mark.asyncio
async def test_console_says_when_the_build_is_behind_the_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    front, static = _checkout(tmp_path)
    (static / "index.html").write_text(
        f'<meta name="yunshu-source" content="{source_hash(front)}">'
    )

    async def stale() -> bool:
        app = create_app("http://127.0.0.1:1", poll=False, static_dir=static)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            return (await client.get("/v1/yunshu/console")).json()["build_stale"]

    assert await stale() is False
    (front / "src" / "a.ts").write_text("changed")
    assert await stale() is True
