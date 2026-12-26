"""Stage timers of a cold Flash-Next request: line format, accumulation, one line per request."""

import logging
import re

from yunshu_engine import fn_ttft

LINE = re.compile(
    r"fn_ttft path=(driver|lane) ids=\d+ hit=\d+ segs=\d+ \| submit=[\d.]+ "
    r"\w+=[\d.]+(?: \w+=[\d.]+)* \(submit: \w+=[\d.]+(?: \w+=[\d.]+)*\) "
    r"other=-?[\d.]+ total=[\d.]+ ms$"
)


def test_timer_charges_stage_and_formats_one_line():
    t = fn_ttft.Timer()
    t.segs = 2
    t.mark_part("pre")
    t.mark_part("rest")
    t.mark("wait")
    line = t.line("driver", 100, 0)
    assert LINE.match(line), line
    for k in (*fn_ttft.STAGES, "submit", *fn_ttft.SUBMIT_PARTS):
        assert f"{k}=" in line


def test_merge_sums_stages_and_spans_steps():
    a, b = fn_ttft.Timer(), fn_ttft.Timer()
    a.stage["wait"], b.stage["wait"] = 0.5, 0.25
    a.segs = b.segs = 1
    a.merge(b)
    assert a.stage["wait"] == 0.75 and a.segs == 2
    assert LINE.match(a.line("lane", 1, 0, total_s=1.0))


def test_driver_logs_one_line_per_cold_request(caplog):
    from tests.support.round_driver_flashnext_support import PROMPTS, make_tiny, run

    lm, head = make_tiny()
    with caplog.at_level(logging.INFO, logger="yunshu_engine.fn_ttft"):
        run(lm, [PROMPTS[0]], head=head)
    lines = [r.message for r in caplog.records if r.message.startswith("fn_ttft")]
    assert len(lines) == 1 and LINE.match(lines[0]), lines


def test_driver_logs_every_flash_next_span_with_its_cut_reason(caplog):
    import re

    from tests.support.round_driver_flashnext_support import PROMPTS, make_tiny, run

    lm, head = make_tiny()
    with caplog.at_level(logging.INFO, logger="yunshu_engine.round_driver.driver"):
        run(lm, [PROMPTS[0]], head=head)
    spans = [r.message for r in caplog.records if r.message.startswith("fn_span")]
    assert spans, "no fn_span line"
    pat = re.compile(
        r"fn_span path=driver ids=(\d+) span=(\d+):(\d+) len=(\d+) cut=([\w+-]+) submit=[\d.]+ wait=[\d.]+ ms"
    )
    got = [pat.match(m) for m in spans]
    assert all(got), spans
    edges = [(int(m[2]), int(m[3])) for m in got]
    assert edges[0][0] == 0 and edges[-1][1] == int(got[0][1])  # spans tile the prompt
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))  # noqa: B905
    assert got[-1][5].startswith("tail") and all(
        m[5] in ("grid", "grid+checkpoint", "checkpoint-cut", "other") for m in got[:-1]
    )
