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
        self.idled = False
        self.pool = 0  # the allocator pool a request leaves, until the next idle trim
        self.status_calls = 0
        self.bugs, self.active, self.peak, self.log = (
            bugs,
            20 * GIB,
            20 * GIB,
            tmp / "server.log",
        )
        self.log.write_text("")

    def ledger(self):
        other = 0 if not self.bugs.get("unowned") else 3 * GIB
        retained = 0 if not self.bugs.get("leak") else 0
        active = (
            self.active
            + (3 * GIB if self.bugs.get("leak") and self.served > 1 else 0)
            + other
        )
        active += (
            int(0.2 * GIB) if self.bugs.get("lazy_alloc") and self.served else 0
        )  # built by the first request, kept
        active += (
            2 * GIB if self.bugs.get("transient_baseline") and not self.idled else 0
        )  # transient bytes: released by an idle wait
        active += (
            int(self.bugs.get("held_gib", 0) * GIB)
            if self.idled and self.served > 1
            else 0
            # a real retention, only after the ladder's requests (the baseline warm-up is the first)
        )
        return {
            "total_gb": 128,
            "mlx": {
                "active_bytes": active,
                "peak_bytes": self.peak,
                "cache_bytes": self.pool,
            },
            "process": {"footprint_bytes": active + self.pool},
            "owners": [
                {"kind": "apc_ram", "bytes": retained},
                {
                    "kind": "other",
                    "bytes": active - self.active,
                },  # the unattributed remainder, as the real ledger computes it
            ],
        }

    def handle(self, req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        if p == "/v1/yunshu/memory":
            return httpx.Response(200, json=self.ledger())
        if p == "/v1/yunshu/status":
            # the engine's idle-trim counter: the first look is before the trim, the trim has run by
            # look number ``trim_after_polls`` + 1 (a drain delayed by an SSD write-behind: later)
            self.status_calls += 1
            ran = self.status_calls > self.bugs.get("trim_after_polls", 1)
            return httpx.Response(
                200,
                json={"optimizations": {"idle_memory_return": {"count": int(ran)}}},
            )
        if p == "/debug/memory-census":
            h = [
                {
                    "holder": "(no python holder)"
                    if self.bugs.get("unowned")
                    else "Engine.weights",
                    "mib": 3072.0,
                }
            ]
            return httpx.Response(200, json={"holders": h})
        body = json.loads(req.content)
        n = len(body["messages"][0]["content"]) // 4
        if self.bugs.get("crash") and n > 5000:
            raise httpx.ConnectError("dropped")
        if self.bugs.get("http500") and n > 5000:
            return httpx.Response(500, json={"error": {"message": "Out of GPU memory"}})
        if self.bugs.get("refuse") and n > 5000:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Request refused, it cannot fit in memory",
                        "code": "memory_limit",
                    }
                },
            )
        self.served += 1
        self.pool = int(self.bugs.get("pool_gib", 0) * GIB)
        rise = self.bugs.get("peak_rise", 1) * n / 8192
        self.peak = max(self.peak, int(self.active + rise * GIB))
        if n > 5000:
            self.log.write_text(
                self.log.read_text()
                + f"Memory admission: {n}-token prompt (+32 max) estimated {self.bugs.get('est', rise * 1.1):.2f} GiB, free under the working set n/a\n"
            )
        text = "" if self.bugs.get("empty") else "ok"
        if body.get("stream"):
            ev = {"choices": [{"delta": {"content": text}}]}
            return httpx.Response(
                200, text=f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n"
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": text}}], "usage": {}}
        )


def cell(**kw):
    return parse_cell(
        "m",
        {
            "covers": ["x"],
            "level": "L1",
            "kind": "memory_ladder",
            "target": ["server"],
            "est_s": 1,
            "rungs": [1024, 8192, 32768],
            "idle_s": 0,
            **kw,
        },
        "t.toml",
    )


def go(tmp_path, bugs=None, **kw):
    f = Fake(tmp_path, **(bugs or {}))
    client = httpx.Client(transport=httpx.MockTransport(f.handle), base_url="http://t")
    ctx = Ctx(
        client=client,
        model={"id": "m"},
        vars={"model": "m", "server_log": str(f.log), "nonce": "n"},
    )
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


def test_an_undercounting_fail_keeps_its_rungs_and_idle_evidence(
    tmp_path,
):  # the 11-16 27B lost-evidence case
    out = expect_fail(tmp_path, {"est": 0.2, "peak_rise": 4}, "admission estimate")
    row = out.evidence["rungs"][8192]
    assert {"peak_gib", "estimate_gib", "error_pct", "measured_gib"} <= set(row)
    assert row["estimate_gib"] < row["measured_gib"]
    assert {
        "baseline_active_gib",
        "idle_active_gib",
        "idle_excess_gib",
        "unowned_census_gib",
        "followup_footprint_growth_gib",
    } <= set(out.evidence)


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


def test_the_idle_wait_outlasts_a_drain_that_the_response_did_not_end(
    tmp_path, monkeypatch
):
    """11-26: the runner drained 11 s after the last reply (SSD write-behind), so a fixed 35 s sleep ended before the
    30 s trim was due. The cell waits for the engine's trim counter, not for the clock alone."""
    f = Fake(tmp_path, trim_after_polls=4, pool_gib=5)
    slept = []

    def sleep(sec):
        slept.append(sec)
        if f.status_calls > 4:  # the trim ran: the pool goes back
            f.pool = 0

    monkeypatch.setattr(ml.time, "sleep", sleep)
    client = httpx.Client(transport=httpx.MockTransport(f.handle), base_url="http://t")
    ctx = Ctx(
        client=client,
        model={"id": "m"},
        vars={"model": "m", "server_log": str(f.log), "nonce": "n"},
    )
    out = executors.executor("memory_ladder")(cell(), ctx)
    assert f.status_calls >= 5
    assert out.status == "PASS", out
    assert slept.count(1.0) >= 3  # polled while the trim was not yet due


def test_retained_memory_after_idle_fails(tmp_path):
    expect_fail(tmp_path, {"leak": 1}, "above the post-load baseline")


def _go_with_idle(tmp_path, monkeypatch, bugs):
    f = Fake(tmp_path, **bugs)

    # the engine's idle trim ran: the allocator pool goes back unless it is stuck
    def trim(_s):
        f.idled = True
        # stuck: only after the follow-up (request 5)
        f.pool = f.pool if bugs.get("pool_stuck") and f.served > 4 else 0

    monkeypatch.setattr(ml.time, "sleep", trim)
    client = httpx.Client(transport=httpx.MockTransport(f.handle), base_url="http://t")
    ctx = Ctx(
        client=client,
        model={"id": "m"},
        vars={"model": "m", "server_log": str(f.log), "nonce": "n"},
    )
    return executors.executor("memory_ladder")(cell(), ctx)


def test_a_baseline_with_releasable_bytes_reads_zero_excess_after_settling(
    tmp_path, monkeypatch
):
    """11-18 27B health gate: the cells before memory_long left transient bytes that the idle trim releases. The baseline is
    taken after the same settle as the idle snapshot, so both ends are measured alike and the excess is about 0."""
    out = _go_with_idle(tmp_path, monkeypatch, {"transient_baseline": 1})
    assert out.status == "PASS"
    metric = next(m for m in out.metrics if m["name"] == "mem_idle_excess_gib")
    assert abs(metric["value"]) < 0.05


def test_a_one_time_lazy_allocation_of_the_first_request_is_in_the_baseline(
    tmp_path, monkeypatch
):
    out = _go_with_idle(tmp_path, monkeypatch, {"lazy_alloc": 1})
    assert out.status == "PASS"
    metric = next(m for m in out.metrics if m["name"] == "mem_idle_excess_gib")
    assert (
        abs(metric["value"]) < 0.05
    )  # the warm-up request builds it before the baseline, as in the idle snapshot


def test_a_retained_half_gib_fails_the_idle_state_gate_but_a_baseline_transient_does_not(
    tmp_path, monkeypatch
):
    from yunshu_verify import ab

    def idle_state(bugs):
        out = _go_with_idle(tmp_path, monkeypatch, bugs)
        return {
            m["name"]: m["value"]
            for m in out.metrics
            if m["name"].startswith("mem_idle_")
        }

    clean = idle_state({})
    transient = idle_state(
        {"transient_baseline": 1, "lazy_alloc": 1}
    )  # a transient at the baseline, a lazy buffer of the first request
    held = idle_state({"held_gib": 0.5})
    assert (
        held["mem_idle_other_gib"] - clean["mem_idle_other_gib"] > 0.45
    )  # nothing masks it: the end state is compared directly
    assert ab.memory_compare(clean, held)["regressions"], (
        "a retained 0.5 GiB must fail the A/B comparison"
    )
    gated = {k: v for k, v in transient.items() if k != "mem_idle_excess_gib"}
    assert not ab.memory_compare({k: clean[k] for k in gated}, gated)[
        "regressions"
    ]  # excess is evidence only, the end state equal-ish
    assert "mem_idle_excess_gib" not in ab.MEM_GATED


def test_the_default_settle_is_longer_than_the_engines_idle_trim_in_every_idle_measuring_executor():
    from yunshu_engine.idle_memory import IDLE_TRIM_S
    from yunshu_verify.executors import long_ladder, soak

    for knobs in (ml.KNOBS, long_ladder.KNOBS, soak.KNOBS):
        assert knobs["idle_s"] is None  # derived, not hard-coded
        assert ml.idle_wait(knobs) >= IDLE_TRIM_S + 5.0
    assert (
        ml.idle_wait({"idle_s": 0}) == 0.0
    )  # an explicit knob still wins (the unit cells use 0)


def test_rungs_above_the_window_are_skipped_not_run():
    run, skipped = ml.plan_rungs([1024, 65536], 32768, 128, 32)
    assert run == [1024] and skipped[0][0] == 65536
    assert ml.plan_rungs([1024, 65536], None, 32, 32)[0] == [1024]


def test_error_classification():
    assert ml.classify(200, "ok", None) == "ok"
    assert ml.classify(None, "", None).startswith("no answer")
    assert ml.classify(500, "boom", None).startswith("HTTP 500")
    assert ml.classify(400, "bad", {"error": {"message": "bad"}}).startswith("HTTP 400")
    assert (
        ml.classify(200, "", {"error": {"message": "Out of GPU memory"}}) == "refusal"
    )


def test_the_shipped_cell_lints_clean():
    cells = [c for c in load_cells() if c.kind == "memory_ladder"]
    assert cells and not [p for c in cells for p in executors.lint(c)]


def test_a_follow_up_may_leave_the_allocator_pool_the_next_trim_returns(
    tmp_path, monkeypatch
):
    """MS-136 (2B): a one-word follow-up after idle raised the footprint 2.15 GiB, all of it the freed-buffer pool the
    engine keeps until its idle trim (an accounted mlx_cache owner, back to 0 at the next trim, identical on the second
    follow-up): that is not a retained footprint."""
    out = _go_with_idle(tmp_path, monkeypatch, {"pool_gib": 2.15})
    assert out.status == "PASS", out.reasons
    d = out.evidence["followup_diagnosis"]
    assert d["cache_growth_gib"] == 2.15 and d["after_trim"]["cache_gib"] == 0
    # where the refill happens
    assert set(d["variants"]) == {"max_tokens_1", "max_tokens_8", "max_tokens_8_repeat"}
    assert d["variants"]["max_tokens_1"]["cache_growth_gib"] == 2.15


def test_a_pool_the_idle_trim_does_not_return_fails(tmp_path, monkeypatch):
    out = _go_with_idle(tmp_path, monkeypatch, {"pool_gib": 2.15, "pool_stuck": 1})
    assert out.status == "FAIL"
    assert any("not returned by the next idle trim" in r for r in out.reasons)


def run_with_handover(tmp_path, monkeypatch, **kw):
    """A server whose finished reply stores its cache after the response (a second rise of the peak), as the engine does."""
    f = Fake(tmp_path, est=9.0)
    client = httpx.Client(transport=httpx.MockTransport(f.handle), base_url="http://t")
    ctx = Ctx(
        client=client,
        model={"id": "m"},
        vars={"model": "m", "server_log": str(f.log), "nonce": "n"},
    )
    real = ml.time.sleep

    def sleep(sec):
        if sec == 7.0:  # the handover wait: the store's clone raises the peak
            f.peak += 6 * GIB
        else:
            real(min(sec, 0.01))

    monkeypatch.setattr(ml.time, "sleep", sleep)
    return executors.executor("memory_ladder")(cell(rungs=[32768], **kw), ctx)


def test_the_peak_is_read_after_the_handover_so_the_store_clone_counts_against_the_estimate(
    tmp_path, monkeypatch
):
    # read at the reply: no clone yet
    assert run_with_handover(tmp_path, monkeypatch).status == "PASS"
    out = run_with_handover(tmp_path, monkeypatch, handover_s=7.0)
    assert out.status == "FAIL"
    assert any("short of the measured" in r for r in out.reasons), out.reasons


def test_trace_rows_and_the_real_prompt_tokens_are_evidence(tmp_path):
    out = go(tmp_path, {}, trace_hz=200)
    row = out.evidence["rungs"][32768]
    assert row["prompt_tokens"] and row["prompt_tokens"] > 5000
    assert row["trace"] and {"t", "active", "peak", "apc_ram"} <= set(row["trace"][0])
    assert row["stages"]["peak_over_base"] >= 0


def test_a_rung_is_sized_in_tokens_by_the_served_models_tokenizer(tmp_path):
    """11-26: 14 tokens per fact made the 131072 rung a 230297-token prompt on the Qwen tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = {"[UNK]": 0}
    vocab = ml.facts(400) + " Session n-1. Reply with one word: ok."
    for w in vocab.split():
        words.setdefault(w, len(words))
    tok = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    ctx = Ctx(vars={"model_dir": str(tmp_path), "nonce": "n"})
    for rung in (1024, 4096):
        n = len(tok.encode(ml.sized_prompt(ctx, rung)).ids)
        # the smallest fact count that reaches the rung
        assert rung <= n < rung + 20, (rung, n)
    assert (
        ml.sized_prompt(Ctx(vars={"nonce": "n"}), 1400).count("Fact ")
        == 1400 // ml.TOKENS_PER_FACT
    )
