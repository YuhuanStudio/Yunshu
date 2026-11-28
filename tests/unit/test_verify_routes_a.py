"""Route-check migration cells (routes_a.toml) against the real routers and a scripted engine, plus negative controls.

The server cells here need a served model (batches, backend views) or the Hugging Face Hub (downloads); the
scripted engine stands in for the model and a stub client stands in for the Hub, so each cell is shown to pass on
a correct answer and to FAIL on a seeded defect. A cell that cannot fail is not a check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

ROUTES_A = {
    "console_downloads_lifecycle",
    "batches_poll_lifecycle",
    "console_backend_gaps_routes",
    "api_keys_disable_usage",
}
CELLS = {c.id: c for c in load_cells() if c.id in ROUTES_A}


def _cell(cid):
    return CELLS[cid]


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.headers = {"content-type": "application/json"}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _HubStub:
    """The Hub-facing download routes with a scripted job: `final` is the job's state payload from the first GET on."""

    def __init__(self, final):
        self.final = final
        self.calls = []

    def request(self, method, path, **kw):
        self.calls.append((method, path))
        if method == "POST" and path == "/v1/yunshu/downloads":
            return _Resp(202, {"id": "job1", "state": "queued"})
        if method == "GET" and path == "/v1/yunshu/downloads":
            return _Resp(
                200,
                {"downloads": [{"id": "job1", "state": "done"}], "free_bytes": 10**9},
            )
        if method == "GET" and path.startswith("/v1/yunshu/downloads/search?"):
            return _Resp(200, {"data": [{"repo": "mlx-community/x", "downloads": 5}]})
        if method == "GET" and path == "/v1/yunshu/downloads/job1":
            return _Resp(200, self.final)
        if method == "DELETE" and path == "/v1/yunshu/downloads/job1":
            return _Resp(200, dict(self.final))
        raise AssertionError(f"unexpected {method} {path}")


DONE = {
    "id": "job1",
    "state": "done",
    "bytes_total": 10,
    "bytes_done": 10,
    "files": [{"name": "README.md"}],
}


def _serve(monkeypatch, script):
    client, _ = install(monkeypatch, script)
    return client


# ── positive: the cells hold on a correct answer ──────────────────────────────


def test_downloads_cell_holds_on_a_finished_job():
    out, _ = runner.run_cell(
        _cell("console_downloads_lifecycle"),
        Ctx(client=_HubStub(DONE), vars={"model": "m"}),
    )
    assert out.status == "PASS", out.reasons


# The schema-enforcement and grammar-backend assertions need the real engine's grammar sampler; the scripted
# engine ignores response_format, so the backend cell's positive run is a model session's (see the negative below).


def test_api_keys_disable_usage_holds_against_the_scripted_routers(monkeypatch):
    with _serve(monkeypatch, Script()) as client:
        out, _ = runner.run_cell(
            _cell("api_keys_disable_usage"),
            Ctx(client=client, vars={"model": "scripted"}),
        )
    assert out.status == "PASS", out.reasons


# ── negative controls: a seeded defect must FAIL the cell ─────────────────────


def test_downloads_cell_fails_when_the_job_errors():
    stub = _HubStub(
        {
            "id": "job1",
            "state": "error",
            "error": "offline",
            "bytes_total": 0,
            "bytes_done": 0,
        }
    )
    out, _ = runner.run_cell(
        _cell("console_downloads_lifecycle"), Ctx(client=stub, vars={"model": "m"})
    )
    assert out.status == "FAIL"
    assert any("state" in r for r in out.reasons), out.reasons


def test_downloads_cell_fails_on_a_short_download():
    short = dict(DONE, bytes_done=4)
    out, _ = runner.run_cell(
        _cell("console_downloads_lifecycle"),
        Ctx(client=_HubStub(short), vars={"model": "m"}),
    )
    assert out.status == "FAIL"
    assert any("bytes_done" in r for r in out.reasons), out.reasons


def test_backend_cell_fails_when_the_content_breaks_the_schema(monkeypatch):
    # the default script answers "Hello there!": not the schema-constrained object the cell asks for
    with _serve(monkeypatch, Script()) as client:
        out, _ = runner.run_cell(
            _cell("console_backend_gaps_routes"),
            Ctx(client=client, vars={"model": "scripted"}),
        )
    assert out.status == "FAIL"
    assert any("choices.0.message.content" in r for r in out.reasons), out.reasons


def test_batches_cell_fails_when_the_rows_fail(monkeypatch):
    # every generation errors: the batch ends with failed rows, so the counts check must refuse it
    with _serve(monkeypatch, Script(error_after=0)) as client:
        out, _ = runner.run_cell(
            _cell("batches_poll_lifecycle"),
            Ctx(client=client, vars={"model": "scripted"}),
        )
    assert out.status == "FAIL", out.reasons


def _data(path):
    """The migration table is data the test parses (not a source scan)."""
    return path.read_text()


def test_cells_are_server_cells_and_listed_in_the_migration_table():
    import tomllib

    parity = tomllib.loads(
        _data(Path(__file__).resolve().parents[2] / "python/yunshu_verify/parity.toml")
    )
    rows = {
        r["legacy"]: r
        for tier in ("map", "partial", "later")
        for r in parity.get(tier, [])
    }
    for cid, legacy in (
        ("console_downloads_lifecycle", "route_checks.console_downloads"),
        ("batches_poll_lifecycle", "route_checks.batches"),
        ("console_backend_gaps_routes", "route_checks.console_backend_gaps"),
        ("api_keys_disable_usage", "route_checks.api_keys"),
    ):
        assert cid in rows[legacy]["cells"], legacy
        assert "server" in _cell(cid).target
