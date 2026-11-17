"""memory_ladder against a fake server: a rung is a reply or the engine's memory refusal; each seeded defect is caught."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import memory_ladder as ml  # noqa: E402
from yunshu_verify.spec import load_cells, parse_cell  # noqa: E402

GIB = 1 << 30
CARD = {"yunshu": {"reasoning": {"supported": False}}}


class Fake:
    def __init__(self, tmp, **bugs):
        self.served = 0
        self.bugs, self.active, self.peak, self.log = bugs, 20 * GIB, 20 * GIB, tmp / "server.log"
        self.log.write_text("")

    def ledger(self):
        other = 0 if not self.bugs.get("unowned") else 3 * GIB
        retained = 0 if not self.bugs.get("leak") else 0
        active = self.active + (3 * GIB if self.bugs.get("leak") and self.served else 0) + other
        return {
            "total_gb": 128,
            "mlx": {"active_bytes": active, "peak_bytes": self.peak, "cache_bytes": 0},
            "process": {"footprint_bytes": active},
            "owners": [
                {"kind": "apc_ram", "bytes": retained},
                {"kind": "other", "bytes": other},
            ],
        }

    def handle(self, req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        if p == "/v1/yunshu/memory":
            return httpx.Response(200, json=self.ledger())
        if p == "/debug/memory-census":
            h = [{"holder": "(no python holder)" if self.bugs.get("unowned") else "Engine.weights", "mib": 3072.0}]
            return httpx.Response(200, json={"holders": h})
        body = json.loads(req.content)
        n = len(body["messages"][0]["content"]) // 4
        if self.bugs.get("crash") and n > 5000:
            raise httpx.ConnectError("dropped")
        if self.bugs.get("http500") and n > 5000:
            return httpx.Response(500, json={"error": {"message": "Out of GPU memory"}})
        if self.bugs.get("refuse") and n > 5000:
            return httpx.Response(400, json={"error": {"message": "Request refused, it cannot fit in memory", "code": "memory_limit"}})
        self.served += 1
        rise = self.bugs.get("peak_rise", 1) * n / 8192
        self.peak = max(self.peak, int(self.active + rise * GIB))
        if n > 5000:
            self.log.write_text(self.log.read_text() + f"Memory admission: {n}-token prompt (+32 max) estimated {self.bugs.get('est', rise * 1.1):.2f} GiB, free under the working set n/a\n")
        text = "" if self.bugs.get("empty") else "ok"
        if body.get("stream"):
            ev = {"choices": [{"delta": {"content": text}}]}
            return httpx.Response(200, text=f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": {}})


def cell(**kw):
    return parse_cell("m", {"covers": ["x"], "level": "L1", "kind": "memory_ladder", "target": ["server"], "est_s": 1, "rungs": [1024, 8192, 32768], "idle_s": 0, **kw}, "t.toml")


def go(tmp_path, bugs=None, **kw):
    f = Fake(tmp_path, **(bugs or {}))
    client = httpx.Client(transport=httpx.MockTransport(f.handle), base_url="http://t")
    ctx = Ctx(client=client, model={"id": "m"}, vars={"model": "m", "server_log": str(f.log), "nonce": "n"})
    return executors.executor("memory_ladder")(cell(**kw), ctx)


def test_clean_ladder_passes_and_reports_estimate_error(tmp_path):
    out = go(tmp_path, {})
    assert out.status == "PASS"
    assert any(m["name"] == "mem_estimate_error_pct" for m in out.metrics)
    assert set(out.evidence["rungs"]) == {1024, 8192, 32768}


def test_a_memory_refusal_is_a_valid_rung(tmp_path):
    assert go(tmp_path, {"refuse": 1}).status == "PASS"


def expect_fail(tmp_path, bugs, text, **kw):
    out = go(tmp_path, bugs, **kw)
    assert out.status == "FAIL", f"{bugs} did not fail"
    assert any(text in r for r in out.reasons), out.reasons
    return out


def test_an_undercounting_fail_keeps_its_rungs_and_idle_evidence(tmp_path):  # the 11-16 27B lost-evidence case
    out = expect_fail(tmp_path, {"est": 0.2, "peak_rise": 4}, "admission estimate")
    row = out.evidence["rungs"][8192]
    assert {"peak_gib", "estimate_gib", "error_pct", "measured_gib"} <= set(row)
    assert row["estimate_gib"] < row["measured_gib"]
    assert {"baseline_active_gib", "idle_active_gib", "idle_excess_gib", "unowned_census_gib", "followup_footprint_growth_gib"} <= set(out.evidence)


def test_500_at_a_rung_fails(tmp_path):  # the GLM 32K OOM -> 500
    expect_fail(tmp_path, {"http500": 1}, "HTTP 500")


def test_empty_reply_fails(tmp_path):
    expect_fail(tmp_path, {"empty": 1}, "empty reply")


def test_dropped_connection_fails_as_a_crash(tmp_path):
    expect_fail(tmp_path, {"crash": 1}, "crash")


def test_unowned_memory_fails(tmp_path):
    expect_fail(tmp_path, {"unowned": 1}, "no Python owner")


def test_undercounting_estimate_fails(tmp_path):
    expect_fail(tmp_path, {"est": 0.2, "peak_rise": 4}, "admission estimate")


def test_ten_percent_undercount_of_a_large_rung_fails(tmp_path):
    # the 32K rung rises 32 GiB; an estimate 10% short (the old 25% bar passed it) is an admission bug
    expect_fail(tmp_path, {"est": 28.8, "peak_rise": 8}, "admission estimate")


def test_small_absolute_undercount_passes(tmp_path):
    # 9B 8K measured 1.84 vs estimated 1.52 GiB: 17% but 0.3 GiB, under the floor
    go(tmp_path, {"est": 0.7, "peak_rise": 1}, rungs=[1024, 8192])


def test_retained_memory_after_idle_fails(tmp_path):
    expect_fail(tmp_path, {"leak": 1}, "above the post-load baseline")


def test_rungs_above_the_window_are_skipped_not_run():
    run, skipped = ml.plan_rungs([1024, 65536], 32768, 128, 32)
    assert run == [1024] and skipped[0][0] == 65536
    assert ml.plan_rungs([1024, 65536], None, 32, 32)[0] == [1024]


def test_error_classification():
    assert ml.classify(200, "ok", None) == "ok"
    assert ml.classify(None, "", None).startswith("no answer")
    assert ml.classify(500, "boom", None).startswith("HTTP 500")
    assert ml.classify(400, "bad", {"error": {"message": "bad"}}).startswith("HTTP 400")
    assert ml.classify(200, "", {"error": {"message": "Out of GPU memory"}}) == "refusal"


def test_the_shipped_cell_lints_clean():
    cells = [c for c in load_cells() if c.kind == "memory_ladder"]
    assert cells and not [p for c in cells for p in executors.lint(c)]


def test_a_long_request_prints_progress_while_it_waits(tmp_path):
    """A streamed 128K prefill answers nothing for ~18 minutes; gpuq stops a job whose log is silent for STALL_MIN. The
    waiting side prints a line every interval, with the server log's growth, so a slow rung is not read as a hang."""
    import threading
    import time

    log = tmp_path / "server.log"
    log.write_text("")
    ctx = type("C", (), {"vars": {"server_log": str(log)}})()
    lines: list[str] = []
    with ml.heartbeat(ctx, "rung 131072", every_s=0.05, out=lines.append):
        with log.open("a") as f:
            f.write("INFO streamed prefill step: 8 spans, 16384 tokens\nINFO layer-major prefill: 8 spans, 42 layer stacks read once\n")
        time.sleep(0.3)
    assert len(lines) >= 3, lines
    assert all(x.startswith("[memory_ladder] rung 131072: waiting") for x in lines)
    assert "2 prefill lines" in lines[-1] and "server log +" in lines[-1]
    n = len(lines)
    time.sleep(0.2)
    assert len(lines) == n  # stopped with the request
    assert threading.active_count() >= 1
    assert ml.HEARTBEAT_S * 10 < 15 * 60  # many beats inside the queue's stall window
