"""The verification runner core: spec parsing, the expectation language, the http_case executor, selection and verdicts.

Every executor rule has a negative control here: a known-bad input that must FAIL, so a check that cannot fail is
caught. No model, no GPU, no network: the HTTP side is a scripted client.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import executors, m3, runner, session  # noqa: E402
from yunshu_verify import expect as ex  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.items import Item  # noqa: E402
from yunshu_verify.spec import Cell, parse_cell  # noqa: E402

# ── the expectation language ─────────────────────────────────────────────────────────────────────

BODY = {
    "object": "list",
    "data": [{"id": "a", "n": 3}, {"id": "b"}],
    "name": "yunshu",
    "empty": [],
}


def chk(exp, status=200, headers=None, body=BODY, text="hello", raw=None):
    return ex.check(
        exp, status, headers or {"Content-Type": "application/json"}, body, text, raw
    )


from tests.support.verify_runner_support import Resp  # noqa: E402, F401, F811
from yunshu_verify.executors import binary as _binary  # noqa: E402

_TONE = _binary.build(
    {"kind": "wav", "seconds": 2, "rate": 16000, "freq": 440, "amp": 0.3}
)

GOOD_BAD = [  # (expectation, holds, fails)
    ({"json": "object", "eq": "list"}, {}, {"body": {"object": "x"}}),
    ({"bytes": True, "len_gt": 2}, {"raw": b"abc"}, {"raw": b"a"}),
    ({"bytes": True, "starts_with": "RI"}, {"raw": b"RIFF"}, {"raw": b"WAVE"}),
    (
        {
            "bytes": True,
            "wav": {"rate_gte": 16000, "seconds_between": [1, 3], "peak_gte": 0.01},
        },
        {"raw": _TONE},
        {"raw": b"not a wav"},
    ),
    ({"json": "name", "ne": "other"}, {}, {"body": {"name": "other"}}),
    ({"json": "data", "type": "list"}, {}, {"body": {"data": "no"}}),
    (
        {"json": "data.0.n", "type": "int"},
        {},
        {"body": {"data": [{"n": True}]}},
    ),  # a bool is not an int
    ({"json": "data", "nonempty": True}, {}, {"body": {"data": []}}),
    ({"json": "empty", "nonempty": False}, {}, {"body": {"empty": [1]}}),
    ({"json": "name", "contains": "shu"}, {}, {"body": {"name": "abc"}}),
    ({"json": "name", "not_contains": "zzz"}, {}, {"body": {"name": "zzz"}}),
    ({"json": "name", "matches": "^yun"}, {}, {"body": {"name": "nope"}}),
    (
        {
            "json": "data.0",
            "json_valid": {
                "type": "object",
                "required": ["n"],
                "properties": {"n": {"type": "integer"}},
            },
        },
        {},
        {"body": {"data": [{"n": "three"}]}},
    ),
    ({"json": "name", "in": ["yunshu", "x"]}, {}, {"body": {"name": "y"}}),
    ({"json": "data.0.n", "gte": 3}, {}, {"body": {"data": [{"n": 2}]}}),
    ({"json": "data.0.n", "lte": 3}, {}, {"body": {"data": [{"n": 4}]}}),
    ({"json": "data", "len_gte": 2}, {}, {"body": {"data": [1]}}),
    ({"json": "data", "len_eq": 2}, {}, {"body": {"data": [1, 2, 3]}}),
    ({"json": "data.*.id", "contains": "b"}, {}, {"body": {"data": [{"id": "a"}]}}),
    (
        {"json": "data.*.id", "joined_contains": "ab"},
        {},
        {"body": {"data": [{"id": "a"}, {"id": "c"}]}},
    ),
    (
        {"json": "data.*.id", "joined_matches": "^a.?b$"},
        {},
        {"body": {"data": [{"id": "a"}, {"id": "xxb"}]}},
    ),
    (
        {"json": "data.*.id", "joined_nonempty": True},
        {},
        {"body": {"data": [{"x": 1}]}},
    ),
    (
        {"json": "e.*.n", "all_gt": 0},
        {"body": {"e": [{"n": 1}, {"n": 5}]}},
        {"body": {"e": [{"n": 1}, {"n": 0}]}},
    ),
    (
        {"json": "e.*.ok", "all_eq": True},
        {"body": {"e": [{"ok": True}, {"ok": True}]}},
        {"body": {"e": [{"ok": True}, {"ok": False}]}},
    ),
    (
        {"json": "e.*.t", "joined_eq": "abc"},
        {"body": {"e": [{"t": "a"}, {"t": "bc"}]}},
        {"body": {"e": [{"t": "a"}, {"t": "bd"}]}},
    ),
    (
        {"json": "e.*.n", "all_lte": 0},
        {"body": {"e": [{"n": -1.5}, {"n": 0}]}},
        {"body": {"e": [{"n": -1.5}, {"n": 0.1}]}},
    ),
    (
        {"json": "e.*.delta", "joined_len_gte": 4},
        {"body": {"e": [{"delta": "ab"}, {"delta": "cd"}]}},
        {"body": {"e": [{"delta": "ab"}]}},
    ),
    (
        {"json": "e.*.usage", "all_null": True},
        {"body": {"e": [{"usage": None}, {"usage": None}]}},
        {"body": {"e": [{"usage": None}, {"usage": {"n": 1}}]}},
    ),
    (
        {"json": "e.*.usage", "null_except_last": True},
        {"body": {"e": [{"usage": None}, {"usage": {"n": 1}}]}},
        {"body": {"e": [{"usage": {"n": 1}}, {"usage": {"n": 1}}]}},
    ),
    (
        {"json": "d", "each_has": ["a", "b"]},
        {"body": {"d": [{"a": 1, "b": 2}]}},
        {"body": {"d": [{"a": 1, "b": 2}, {"a": 1}]}},
    ),
    (
        {"json": "n", "increasing": True},
        {"body": {"n": [1, 2, 3]}},
        {"body": {"n": [1, 2, 2]}},
    ),
    (
        {"json": "n", "nondecreasing": True},
        {"body": {"n": [1, 2, 2]}},
        {"body": {"n": [1, 3, 2]}},
    ),
    ({"json": "data.0.n", "gt": 2}, {}, {"body": {"data": [{"n": 2}]}}),
    ({"json": "missing", "absent": True}, {}, {"body": {"missing": 1}}),
    ({"json": "name"}, {}, {"body": {}}),  # a path with no operator must exist
    (
        {"header": "content-type", "contains": "json"},
        {},
        {"headers": {"Content-Type": "text/html"}},
    ),
    ({"text": True, "contains": "ell"}, {}, {"text": "xyz"}),
    (
        {"text": True, "distinct_words_gte": 3},
        {"text": "one two three"},
        {"text": "one one one two"},
    ),
    (
        {"jsonl": "*.id", "unique": True},
        {"text": '{"id": "a"}\n{"id": "b"}\n'},
        {"text": '{"id": "a"}\n{"id": "a"}\n'},
    ),
    (
        {"jsonl": "*.out", "all_nonempty": True},
        {"text": '{"out": "x"}\n{"out": "y"}\n'},
        {"text": '{"out": "x"}\n{"out": ""}\n'},
    ),
    (
        {"json": "v", "same_len": True},
        {"body": {"v": [[1, 2], [3, 4]]}},
        {"body": {"v": [[1, 2], [3]]}},
    ),
    (
        {"json": "d", "keys_eq": ["a", "b"]},
        {"body": {"d": {"b": 1, "a": 2}}},
        {"body": {"d": {"a": 1}}},
    ),
    (
        {"jsonl": "", "len_eq": 2},
        {"text": '{"a": 1}\n{"a": 2}\n'},
        {"text": "not json\n"},
    ),
    (
        {"text": True, "distinct_ratio_gte": 0.12},
        {"text": "the sea is wide and the sky is blue"},
        {"text": "go " * 30},
    ),
    (
        {"text": True, "distinct_ratio_gte": 0.12},
        {"text": "too short"},
        {"body": {}, "text": "x " * 3 + "y " * 40},
    ),
    ({"status": 200}, {}, {"status": 500}),
    ({"status": [200, 201]}, {}, {"status": 404}),
]


@pytest.mark.parametrize(
    ("exp", "good", "bad"), GOOD_BAD, ids=[json.dumps(g[0]) for g in GOOD_BAD]
)
def test_every_operator_holds_on_good_data_and_fails_on_bad(exp, good, bad):
    assert chk(exp, **good) is None
    assert chk(exp, **bad) is not None


def test_eq_sum_compares_with_the_sum_of_other_paths():
    exp = {"json": "u.total", "eq_sum": ["u.a", "u.b"]}
    assert chk(exp, body={"u": {"total": 5, "a": 2, "b": 3}}) is None
    assert "not the sum" in chk(exp, body={"u": {"total": 6, "a": 2, "b": 3}})
    assert "not the sum" in chk(
        exp, body={"u": {"total": 5, "a": 2}}
    )  # an absent part is not a zero


def test_when_makes_an_expectation_conditional():
    exp = {
        "json": "reason",
        "nonempty": True,
        "when": {"json": "state", "eq": "unknown"},
    }
    assert (
        chk(exp, body={"state": "ok"}) is None
    )  # the condition does not hold: nothing is asked
    assert chk(exp, body={"state": "unknown", "reason": "no sensor"}) is None
    assert chk(exp, body={"state": "unknown"}) is not None
    assert (
        chk(
            {"json": "e", "type": "str", "when": {"status": [400]}}, status=200, body={}
        )
        is None
    )
    assert (
        chk(
            {"json": "e", "type": "str", "when": {"status": [400]}}, status=400, body={}
        )
        is not None
    )


def test_joined_eq_path_compares_two_pieces_of_one_body():
    exp = {"json": "e.*.text", "joined_eq_path": "e.*.delta"}
    assert (
        chk(exp, body={"e": [{"delta": "a"}, {"delta": "b"}, {"text": "ab"}]}) is None
    )
    assert (
        chk(exp, body={"e": [{"delta": "a"}, {"delta": "b"}, {"text": "ax"}]})
        is not None
    )
    assert (
        chk(exp, body={"e": [{"delta": "a"}]}) is not None
    )  # no text at all is not equal


def test_every_operator_has_a_case():
    used = {k for e, _, _ in GOOD_BAD for k in e if k in ex.OPS}
    assert used == set(ex.OPS), (
        f"operators without a negative control: {set(ex.OPS) - used}"
    )


def test_non_json_body_fails_a_json_expectation():
    assert chk({"json": "a", "eq": 1}, body=ex.MISSING, text="<html>") is not None


@pytest.mark.parametrize(
    "bad",
    [
        {"json": "a", "status": 1},
        {"json": "a", "typo": 1},
        {"status": 200, "eq": 1},
        {"json": "a", "type": "strr"},
        {"json": "a", "matches": "("},
        {},
    ],
)
def test_malformed_expectations_are_rejected_when_loaded(bad):
    with pytest.raises(ValueError):
        ex.validate(bad, "t")


# ── specs ────────────────────────────────────────────────────────────────────────────────────────

CELL = {
    "covers": ["route:GET /x"],
    "level": "L1",
    "kind": "http_case",
    "step": [{"method": "GET", "path": "/x", "expect": [{"status": 200}]}],
}


def cell(**over):
    return parse_cell("c", {**CELL, **over}, "t.toml")


def test_cell_parses_and_keeps_executor_parameters():
    c = cell(
        requires=["chat"],
        env={"YUNSHU_B": 1, "YUNSHU_A": "x"},
        target=["server"],
        est_s=3,
    )
    assert c.requires == ("chat",) and c.env == (("YUNSHU_A", "x"), ("YUNSHU_B", "1"))
    assert c.params["step"][0]["path"] == "/x"


@pytest.mark.parametrize(
    "over",
    [
        {"covers": []},
        {"level": "L9"},
        {"kind": ""},
        {"target": ["moon"]},
        {"tiers": ["never"]},
        {"target": ["server"]},
    ],  # a server cell needs est_s
)
def test_malformed_cells_are_rejected(over):
    with pytest.raises(ValueError):
        cell(**over)


@pytest.mark.parametrize(
    "step",
    [
        [],
        [{"method": "FETCH", "path": "/x", "expect": [{"status": 200}]}],
        [{"method": "GET", "path": "x", "expect": [{"status": 200}]}],
        [{"method": "GET", "path": "/x"}],  # no expectation proves nothing
        [{"method": "GET", "path": "/x", "expect": [{"status": 200}], "bogus": 1}],
        [
            {
                "method": "POST",
                "path": "/x",
                "json": {},
                "files": {},
                "expect": [{"status": 200}],
            }
        ],
    ],
)
def test_http_case_lint_catches_a_malformed_step(step):
    assert executors.lint(cell(step=step))


def test_lint_flags_an_unknown_executor():
    assert "unknown executor" in executors.lint(cell(kind="nonesuch"))[0]


def test_every_shipped_cell_lints_clean():
    problems = [p for c in cov.load_specs() for p in executors.lint(c)]
    assert not problems, problems


def test_where_filters_narrow_what_a_spec_covers():
    a = Item("setting:A=default", "setting", "s", facets=(("category", "server"),))
    b = Item("setting:B=default", "setting", "s", facets=(("category", "cache"),))
    only = Cell(
        "c",
        ("setting:*",),
        "L0",
        "settings_contract",
        where_not=(("category", ("cache",)),),
    )
    assert cov.items_of(only, {a.id: a, b.id: b}) == [a]
    inc = Cell(
        "c",
        ("setting:*",),
        "L0",
        "settings_contract",
        where=(("category", ("cache",)),),
    )
    assert cov.items_of(inc, {a.id: a, b.id: b}) == [b]


# ── http_case ────────────────────────────────────────────────────────────────────────────────────


class Scripted:
    """A client answering by (method, path) from a table; records what it was asked."""

    def __init__(self, table):
        self.table, self.calls = table, []

    def request(self, method, path, **kw):
        self.calls.append((method, path, kw))
        return self.table[(method, path)]

    def stream(self, method, path, **kw):
        return self.request(method, path, **kw)


def run_http(steps, table):
    client = Scripted(table)
    out = executors.executor("http_case")(cell(step=steps), Ctx(client=client))
    return out, client


def test_http_case_passes_and_records_the_requests():
    out, _ = run_http(
        [
            {
                "method": "GET",
                "path": "/x",
                "expect": [{"status": 200}, {"json": "a", "eq": 1}],
            }
        ],
        {("GET", "/x"): Resp(body={"a": 1})},
    )
    assert out.evidence["requests"] == [["GET", "/x", 200]]


def test_http_case_fails_with_the_step_and_what_was_found():  # negative control
    with pytest.raises(Fail, match=r"step 0 GET /x: json a = '2' fails eq 1"):
        run_http(
            [{"method": "GET", "path": "/x", "expect": [{"json": "a", "eq": 1}]}],
            {("GET", "/x"): Resp(body={"a": 2})},
        )


def test_http_case_threads_saved_values_into_later_steps():
    steps = [
        {
            "method": "POST",
            "path": "/c",
            "json": {},
            "expect": [{"status": 200}],
            "save": {"cid": "id"},
        },
        {
            "method": "GET",
            "path": "/c/${cid}",
            "expect": [{"json": "id", "eq": "${cid}"}],
        },
    ]
    out, client = run_http(
        steps,
        {
            ("POST", "/c"): Resp(body={"id": "k1"}),
            ("GET", "/c/k1"): Resp(body={"id": "k1"}),
        },
    )
    assert [c[1] for c in client.calls] == ["/c", "/c/k1"] and out.status == "PASS"


def test_a_saved_value_can_be_derived_by_a_regex_substitution():
    steps = [
        {
            "method": "POST",
            "path": "/v",
            "json": {},
            "expect": [{"status": 200}],
            "save": {"fid": {"path": "id", "sub": ["^voice_", "file_"]}},
        },
        {"method": "GET", "path": "/files/${fid}", "expect": [{"status": 200}]},
    ]
    out, client = run_http(
        steps,
        {
            ("POST", "/v"): Resp(body={"id": "voice_ab12"}),
            ("GET", "/files/file_ab12"): Resp(body={}),
        },
    )
    assert [c[1] for c in client.calls] == [
        "/v",
        "/files/file_ab12",
    ] and out.status == "PASS"
    with pytest.raises(ValueError, match="save fid"):
        from yunshu_verify.executors import http_case

        http_case.validate(
            cell(
                step=[
                    {
                        "method": "GET",
                        "path": "/x",
                        "expect": [{"status": 200}],
                        "save": {"fid": {"path": "id"}},
                    }
                ]
            )
        )


def test_a_step_log_expectation_judges_only_what_this_step_logged(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("old: without drafting (plain row #1)\n")

    class Logging(Scripted):
        def request(self, method, path, **kw):
            with log.open("a") as f:
                f.write(self.line)
            return super().request(method, path, **kw)

    def run(line, exp):
        c = Logging({("GET", "/x"): Resp(body={})})
        c.line = line
        return executors.executor("http_case")(
            cell(
                step=[{"method": "GET", "path": "/x", "expect": [{"status": 200}, exp]}]
            ),
            Ctx(client=c, vars={"server_log": str(log)}),
        )

    run(
        "drafted\n", {"log": "step", "not_contains": "without drafting"}
    )  # the older line is not this step's
    with pytest.raises(Fail, match="server log"):
        run(
            "Round driver engaged without drafting (plain row #2)\n",
            {"log": "step", "not_contains": "without drafting"},
        )
    with pytest.raises(Fail, match="server log"):
        run(
            "fine\n", {"log": True, "not_contains": "without drafting"}
        )  # the whole log still holds the old line


class Chunked:
    """A streaming client whose body arrives in the given chunks."""

    def __init__(self, chunks):
        self.chunks = chunks

    def stream(self, method, path, **kw):
        chunks = self.chunks

        class R:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_raw(self):
                yield from chunks

        return R()


def test_a_named_event_stream_is_read_until_n_complete_frames():
    chunks = [
        b'event: hello\nid: 1\ndata: {"boot_id":"b"}\n\n',
        b'event: status\nid: 2\ndata: {"v":1,',
        b'"d":{}}\n\nevent: host\nid: 3\ndata: {"v":1}\n\n',
    ]
    step = {
        "method": "GET",
        "path": "/e",
        "stream": {"events": 2, "within": 5},
        "expect": [
            {"status": 200},
            {"json": "names.0", "eq": "hello"},
            {"json": "names", "contains": "status"},
            {"json": "events.1.data.v", "eq": 1},
            {"json": "events.0.data.boot_id", "eq": "b"},
        ],
    }
    assert (
        executors.executor("http_case")(
            cell(step=[step]), Ctx(client=Chunked(chunks))
        ).status
        == "PASS"
    )
    short = {
        **step,
        "stream": {"events": 4, "within": 5},
        "expect": [{"json": "count", "gte": 4}],
    }
    with pytest.raises(Fail, match="count"):
        executors.executor("http_case")(
            cell(step=[short]), Ctx(client=Chunked(chunks))
        )  # the stream ended with three frames
    with pytest.raises(ValueError, match="events"):
        from yunshu_verify.executors import http_case

        http_case.validate(cell(step=[{**step, "stream": {"events": 0}}]))


def test_sse_progress_comments_are_collected_apart_from_the_events():
    from yunshu_verify.executors.http_case import _sse

    body = _sse(
        [
            ': yunshu-progress {"phase":"prefill","elapsed_s":1.0}',
            'data: {"a": 1}',
            ": keepalive",
            "data: [DONE]",
        ]
    )
    assert body == {
        "events": [{"a": 1}],
        "done": True,
        "progress": [{"phase": "prefill", "elapsed_s": 1.0}],
    }


def test_over_context_words_sizes_an_absolute_prompt():
    from yunshu_verify.executors import http_case

    http_case.validate(
        cell(
            step=[
                {
                    "method": "GET",
                    "path": "/x",
                    "over_context": {"var": "p", "words": 500},
                    "expect": [{"status": 200}],
                }
            ]
        )
    )
    with pytest.raises(ValueError, match="words"):
        http_case.validate(
            cell(
                step=[
                    {
                        "method": "GET",
                        "path": "/x",
                        "over_context": {"var": "p", "words": 5, "ratio": 2},
                        "expect": [{"status": 200}],
                    }
                ]
            )
        )


def test_http_case_stops_at_the_first_failing_step():
    steps = [
        {"method": "GET", "path": "/a", "expect": [{"status": 200}]},
        {"method": "GET", "path": "/b", "expect": [{"status": 200}]},
    ]
    with pytest.raises(Fail):
        run_http(steps, {("GET", "/a"): Resp(500, {}), ("GET", "/b"): Resp(body={})})


def test_a_missing_variable_or_unsavable_path_fails():
    with pytest.raises(Fail, match="never saved"):
        run_http(
            [{"method": "GET", "path": "/c/${nope}", "expect": [{"status": 200}]}], {}
        )
    with pytest.raises(Fail, match="cannot save"):
        run_http(
            [
                {
                    "method": "GET",
                    "path": "/x",
                    "expect": [{"status": 200}],
                    "save": {"v": "nope"},
                }
            ],
            {("GET", "/x"): Resp(body={})},
        )


def test_streamed_steps_parse_server_sent_events():
    sse = 'data: {"a": 1}\n\ndata: {"a": 2}\n\ndata: [DONE]\n\n'
    steps = [
        {
            "method": "POST",
            "path": "/s",
            "json": {},
            "stream": True,
            "expect": [
                {"json": "done", "eq": True},
                {"json": "events.*.a", "joined_contains": "12"},
            ],
        }
    ]
    run_http(steps, {("POST", "/s"): Resp(text=sse)})
    with pytest.raises(Fail):  # negative control: no [DONE]
        run_http(steps, {("POST", "/s"): Resp(text='data: {"a": 1}\n\n')})


# ── runner: selection, verdicts, fail-closed statuses ───────────────────────────────────────────


def test_select_by_target_tier_glob_and_trait():
    cells = [
        cell(),
        Cell(
            "srv",
            ("route:GET /x",),
            "L1",
            "http_case",
            target=("server",),
            requires=("vision",),
            est_s=1,
        ),
        Cell(
            "srv2",
            ("route:GET /x",),
            "L1",
            "http_case",
            target=("server",),
            est_s=1,
            tiers=("release",),
        ),
    ]
    p = runner.select(cells, target="server", traits={"chat"})
    assert [c.id for c in p.run] == ["srv2"] and [(c.id, t) for c, t in p.na] == [
        ("srv", "trait:vision")
    ]
    assert [
        c.id
        for c in runner.select(
            cells, target="server", tier="merge", traits={"vision"}
        ).run
    ] == ["srv"]
    assert [c.id for c in runner.select(cells, target="inproc").run] == ["c"]
    # an unmatched --only is an error, not an empty plan
    with pytest.raises(SystemExit, match="zz"):
        runner.select(cells, target="inproc", only=["zz*"])


def test_verdict_is_green_only_when_every_cell_is():
    assert runner.verdict(["PASS", "N/A"]) == "PASS"
    assert runner.verdict([]) == "NOT_RUN"  # nothing ran is not a pass
    assert runner.verdict(["PASS", "FAIL", "INFRA"]) == "FAIL"
    assert runner.verdict(["PASS", "INFRA"]) == "INFRA"
    assert runner.verdict(["PASS", "NOT_RUN"]) == "NOT_RUN"
    assert (
        runner.verdict(["PASS"], ["INFRA"]) == "INFRA"
    )  # a session that did not finish is never green
    assert runner.verdict(["PASS"], ["running"]) == "INFRA"
    assert runner.verdict(["PASS"], ["done"]) == "PASS"


def test_run_cell_maps_exceptions_to_statuses(monkeypatch):
    def boom(kind):
        def fn(c, ctx):
            raise kind("x")

        return fn

    monkeypatch.setattr(executors, "executor", lambda kind: boom(Fail))
    assert runner.run_cell(cell(), Ctx())[0].status == "FAIL"
    monkeypatch.setattr(executors, "executor", lambda kind: boom(ConnectionError))
    out, _ = runner.run_cell(cell(), Ctx())
    assert out.status == "INFRA" and "ConnectionError" in out.reasons[0]
    monkeypatch.setattr(executors, "executor", lambda kind: lambda c, ctx: None)
    assert runner.run_cell(cell(), Ctx())[0].status == "PASS"


def test_execute_emits_events_and_marks_trait_mismatches_na():
    ev = []
    plan = runner.Plan([], [(cell(), "trait:vision")])
    assert runner.execute(
        plan, Ctx(), ev.append, run_id="r", session_id="s", model="m"
    ) == ["N/A"]
    assert ev[0]["status"] == "N/A" and ev[0]["reasons"] == ["trait:vision"]


def test_a_slow_cell_is_reported_as_budget_drift(monkeypatch):
    import time as _t

    monkeypatch.setattr(
        executors, "executor", lambda kind: lambda c, ctx: _t.sleep(0.05)
    )
    c = Cell("c", ("x",), "L1", "http_case", est_s=0.0)
    monkeypatch.setattr(runner, "SLACK_S", 0.0)  # est_s 0: any wall time is drift
    out, _ = runner.run_cell(c, Ctx())
    assert out.status == "PASS" and out.metrics[0]["name"] == "budget_drift_s"


# ── sessions and the helper Mac ─────────────────────────────────────────────────────────────────


def test_cells_with_the_same_settings_share_one_server():
    a = Cell("a", ("x",), "L1", "http_case")
    b = Cell("b", ("x",), "L1", "http_case")
    c = Cell("c", ("x",), "L1", "http_case", env=(("YUNSHU_X", "1"),))
    groups = session.group_by_env([a, b, c])
    assert len(groups) == 2 and groups[()] == [a, b]


def test_session_that_cannot_start_marks_cells_not_run_not_pass(tmp_path):
    entry = {"id": "m", "traits": ["chat"], "dir": "nowhere"}
    plan = runner.Plan(
        [Cell("a", ("x",), "L1", "http_case", target=("server",), est_s=1)], []
    )
    ev: list[dict] = []
    st = session.run_model(
        entry, plan, lambda c: [], ev.append, run_id="r", models_dir=str(tmp_path)
    )
    assert st == ["NOT_RUN"]
    assert [e["status"] for e in ev if e["t"] == "session"][-1] == "INFRA"
    assert runner.verdict(st, ["INFRA"]) == "INFRA"


def test_model_dir_resolution_needs_a_checkpoint(tmp_path):
    (tmp_path / "M").mkdir()
    with pytest.raises(FileNotFoundError):
        session.resolve_model_dir({"id": "x", "dir": "M"}, [tmp_path])  # no config.json
    (tmp_path / "M" / "config.json").write_text("{}")
    assert (
        session.resolve_model_dir({"id": "x", "dir": "M"}, [tmp_path]) == tmp_path / "M"
    )
    with pytest.raises(FileNotFoundError, match="no local checkpoint"):
        session.resolve_model_dir({"id": "x"}, [tmp_path])


def test_m3_event_lines_round_trip_and_noise_is_ignored():
    ev = {"t": "cell", "cell_id": "c", "status": "PASS"}
    assert m3.parse_line(m3.PREFIX + json.dumps(ev) + "\n") == ev
    assert m3.parse_line("warning: something") is None
    assert m3.parse_line(m3.PREFIX + "{broken") is None
    assert m3.parse_line(m3.PREFIX + "[1]") is None


def test_m3_command_syncs_the_model_and_runs_the_session_from_this_tree(tmp_path):
    (tmp_path / "M").mkdir()
    (tmp_path / "M" / "config.json").write_text("{}")
    cmd = m3.session_command(
        {"id": "mid", "dir": "M"}, "rid", "merge", ["a*"], str(tmp_path)
    )
    assert "--no-lock" not in cmd
    assert "--no-lock" in m3.session_command(
        {"id": "mid", "dir": "M"}, "rid", None, [], str(tmp_path), no_lock=True
    )
    assert cmd[0].endswith("scripts/dev/m3run") and cmd[1:4] == [
        "--model-at",
        "M",
        str(tmp_path / "M"),
    ]
    assert cmd[cmd.index("--") + 1 :][:4] == [
        "python",
        "-m",
        "yunshu_verify",
        "session",
    ]
    assert cmd[-8:] == [
        "--model",
        "mid",
        "--run-id",
        "rid",
        "--tier",
        "merge",
        "--only",
        "a*",
    ]


def test_several_operators_on_one_subject_must_all_hold():
    exp = {"json": "data", "type": "list", "nonempty": True}
    assert chk(exp) is None
    assert chk(exp, body={"data": []}) is not None  # the second operator fails
    assert chk(exp, body={"data": "x"}) is not None  # the first operator fails


def test_a_negated_trait_requires_its_absence():
    from yunshu_verify import runner
    from yunshu_verify.spec import parse_cell

    c = parse_cell(
        "c",
        {
            "covers": ["route:x"],
            "level": "L1",
            "kind": "http_case",
            "target": ["server"],
            "est_s": 1,
            "requires": ["chat", "!speech"],
        },
        "t.toml",
    )
    assert runner.select([c], target="server", traits={"chat"}).run == [c]
    plan = runner.select([c], target="server", traits={"chat", "speech"})
    assert plan.run == [] and plan.na == [(c, "trait:!speech")]


def test_sdk_event_validation_is_strict():
    import pytest

    from yunshu_verify.executors import Fail, sdk_case

    good = {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "i",
        "output_index": 0,
        "content_index": 0,
        "delta": "x",
        "logprobs": [],
    }
    sdk_case._validate_events(
        "openai.types.responses:ResponseStreamEvent", [good], "step 0"
    )
    with pytest.raises(Fail, match="not a valid ResponseStreamEvent"):
        sdk_case._validate_events(
            "openai.types.responses:ResponseStreamEvent",
            [{**good, "delta": 5}],
            "step 0",
        )


def test_an_absent_field_fails_its_expectation_instead_of_crashing_the_report():
    """`eq` / `eq_sum` / `matches` on a field the answer lacks used to raise TypeError from the failure message (cell INFRA, not FAIL)."""
    from yunshu_verify import expect

    for exp in (
        {"json": "usage.total_tokens", "eq": 7},
        {"json": "usage.total_tokens", "eq_sum": ["usage.a", "usage.b"]},
        {"json": "usage.x", "matches": "^a"},
    ):
        msg = expect.check(
            exp, status=200, body={"usage": {"a": 1}}, headers={}, text=""
        )
        assert msg is not None, exp  # a FAIL sentence, never an exception


def test_known_gap_cell_is_a_strict_expected_failure(monkeypatch):
    """The model lists cell:<id> in known_gaps: FAIL -> INCONCLUSIVE (named, never green); PASS -> FAIL (the gap closed: make the cell required)."""
    gap = Ctx(model={"known_gaps": ["cell:c"]})

    def run(ctx, outcome):
        def fn(c, cx):
            if outcome == "fail":
                raise Fail("hit differs from cold")
            if outcome == "infra":
                raise ConnectionError("x")

        monkeypatch.setattr(executors, "executor", lambda kind: fn)
        return runner.run_cell(cell(), ctx)[0]

    failed = run(gap, "fail")
    assert (
        failed.status == "INCONCLUSIVE"
        and "known gap" in failed.reasons[0]
        and "hit differs" in failed.reasons[0]
    )
    passed = run(gap, "pass")
    assert (
        passed.status == "FAIL"
        and "XPASS" in passed.reasons[0]
        and "remove it" in passed.reasons[0]
    )
    assert run(gap, "infra").status == "INFRA"
    other = Ctx(model={"known_gaps": ["cell:other"]})
    assert run(other, "fail").status == "FAIL" and run(other, "pass").status == "PASS"
    assert run(Ctx(), "fail").status == "FAIL"


# ── M27: host swap guard ─────────────────────────────────────────────────────────────────────────


@pytest.mark.real_hostmem
def test_hostmem_parses_the_real_formats():
    from yunshu_verify import hostmem

    assert hostmem.parse_swap_gb(
        "vm.swapusage: total = 8192.00M  used = 12288.50M  free = 1.00M  (encrypted)"
    ) == pytest.approx(12.2885)
    assert (
        hostmem.parse_swap_gb("vm.swapusage: total = 1.00G  used = 0.00M  free = 1.00G")
        == 0.0
    )
    vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:   1000.\nPages inactive: 1000.\nPages speculative: 0.\nPages purgeable: 0.\n"
    assert hostmem.parse_available_gb(vm) == pytest.approx(2000 * 16384 / 1e9)
    live = hostmem.sample()  # the real sysctl and vm_stat on this host
    assert live["swap_gb"] is not None and live["avail_gb"] is not None


def test_swapping_host_makes_every_cell_infra_not_a_measurement(monkeypatch):
    from yunshu_verify import hostmem

    calls = []
    monkeypatch.setattr(
        executors, "executor", lambda kind: lambda c, ctx: calls.append(c.id)
    )
    monkeypatch.setattr(
        hostmem,
        "sample",
        lambda it=iter([1.0, 12.0, 12.0]): {
            "t": 0.0,
            "swap_gb": next(it),
            "avail_gb": 3.0,
            "swapouts": 1,
        },
    )
    ev, ctx = [], Ctx()
    plan = runner.Plan(
        [Cell("a", ("x",), "L1", "http_case"), Cell("b", ("x",), "L1", "http_case")], []
    )
    st = runner.execute(plan, ctx, ev.append, run_id="r", session_id="s", model="m")
    assert st == ["PASS", "INFRA"] and calls == [
        "a"
    ]  # the first cell was clean, swap then grew 11 GB
    assert "host swap grew 11.0 GB" in ev[1]["reasons"][0]
    assert [h["swap_gb"] for h in ctx.notes["hostmem"]] == [1.0, 12.0]


def test_swap_another_job_already_holds_does_not_stop_this_run(monkeypatch):
    """A shared M3: 12 GB of swap and little free memory from another job's run, constant through ours: not ours to refuse."""
    from yunshu_verify import hostmem

    calls = []
    monkeypatch.setattr(
        executors, "executor", lambda kind: lambda c, ctx: calls.append(c.id)
    )
    n = iter(range(10))
    monkeypatch.setattr(
        hostmem,
        "sample",
        lambda: {"t": 0.0, "swap_gb": 12.0, "avail_gb": 3.0, "swapouts": next(n)},
    )
    plan = runner.Plan(
        [Cell("a", ("x",), "L1", "http_case"), Cell("b", ("x",), "L1", "http_case")], []
    )
    st = runner.execute(
        plan, Ctx(), lambda e: None, run_id="r", session_id="s", model="m"
    )
    assert st == ["PASS", "PASS"] and calls == ["a", "b"]


def test_a_quiet_host_runs_the_cells(monkeypatch):
    from yunshu_verify import hostmem

    calls = []
    monkeypatch.setattr(
        executors, "executor", lambda kind: lambda c, ctx: calls.append(c.id)
    )
    monkeypatch.setattr(
        hostmem, "sample", lambda: {"t": 0.0, "swap_gb": 1.0, "avail_gb": 30.0}
    )
    plan = runner.Plan([Cell("a", ("x",), "L1", "http_case")], [])
    assert runner.execute(
        plan, Ctx(), lambda e: None, run_id="r", session_id="s", model="m"
    ) == ["PASS"] and calls == ["a"]


# ── M32: decode logprob == prefill logprob ───────────────────────────────────────────────────────


def test_declp_compare_positions_localizes_and_fails_closed():
    from yunshu_verify.executors import declp

    ok = declp.compare_positions([-0.1, -2.0, -0.5], [-0.1, -2.0, -0.5], 0.0)
    assert ok["ok"] and ok["max_delta"] == 0.0
    bad = declp.compare_positions(
        [-0.1, -2.0, -0.5], [-0.1, -2.5, -0.5], 0.1
    )  # negative control: a decode that drifts at position 1
    assert not bad["ok"] and bad["first_over"] == 1 and bad["max_at"] == 1
    with pytest.raises(ValueError):
        declp.compare_positions([-0.1], [-0.1, -0.2])
    with pytest.raises(ValueError):
        declp.compare_positions([-0.1], [None])


class _DeclpClient:
    def __init__(self, drift=0.0, retok=0, produced=None, tokens=None):
        self.drift, self.retok, self.produced, self.tokens = (
            drift,
            retok,
            produced,
            tokens,
        )

    def post(self, path, json=None, **k):
        from types import SimpleNamespace

        def r(j):
            return SimpleNamespace(status_code=200, text="", json=lambda: j)

        if path == "/v1/tokenize":
            return r({"tokens": [1, 2, 3]})
        self.bodies = [*getattr(self, "bodies", []), json]
        if "prompt_logprobs" in json:
            rows = [
                None,
                *({"token_id": 1, "logprob": -9.0} for _ in range(2)),
                *(
                    {"token_id": 5, "logprob": -0.5 - self.drift * i}
                    for i in range(4 - self.retok)
                ),
            ]
            return r({"choices": [{"prompt_logprobs": rows}]})
        usage = (
            {}
            if self.produced is None
            else {"usage": {"completion_tokens": self.produced}}
        )
        return r(
            {
                "choices": [
                    {
                        "text": "abcd",
                        "logprobs": {
                            "token_logprobs": [-0.5] * 4,
                            **({} if self.tokens is None else {"tokens": self.tokens}),
                        },
                    }
                ],
                **usage,
            }
        )


def _declp(client):
    from yunshu_verify.executors import declp

    c = Cell(
        "ab_declp",
        ("x",),
        "L2",
        "declp",
        params={"prompt": "p", "tol": 0.1, "lengths": [4]},
    )
    return declp.run(c, Ctx(client=client, vars={"model": "m"}))


def test_declp_run_passes_on_equal_fails_on_drift_and_on_retokenization():
    assert executors.executor("declp")  # the registered kind
    assert _declp(_DeclpClient()).status == "PASS"
    c = Cell(
        "ab_declp", ("x",), "L2", "declp", params={"prompt": "p", "lengths": [4]}
    )  # no bound: the gap is recorded, never a verdict
    from yunshu_verify.executors import declp as _d

    assert (
        _d.run(c, Ctx(client=_DeclpClient(drift=0.3), vars={"model": "m"})).status
        == "PASS"
    )
    out = _declp(
        _DeclpClient(drift=0.3)
    )  # the optional sanity bound still names the drift
    assert out.status == "FAIL" and out.evidence["4"]["max_at"] == 3
    with pytest.raises(Fail):
        _declp(_DeclpClient(retok=1))


def test_declp_ab_judges_the_profile_change_not_the_absolute_gap():
    from yunshu_verify.executors import declp

    d = [0.0, 0.01, 0.02, 0.03] * 4
    base = {"16": {"n": 16, "max_delta": 0.03, "profile": declp.profile(d, 4)}}
    same = {"16": {"n": 16, "max_delta": 0.03, "profile": declp.profile(d, 4)}}
    assert declp.compare_profiles(base, same)[
        "ok"
    ]  # a large absolute gap that did not change passes
    big = {
        "16": {
            "n": 16,
            "max_delta": 0.9,
            "profile": declp.profile([x + 0.9 for x in d], 4),
        }
    }
    assert declp.compare_profiles(big, big)["ok"]
    r = declp.compare_profiles(base, big)  # negative control: the gap moved
    assert not r["ok"] and r["moved"]
    assert not declp.compare_profiles(base, {})["ok"]


def test_declp_point_short_of_its_length_is_not_run_never_a_pass():
    from yunshu_verify.executors import declp

    cl = _DeclpClient()  # the stand-in stops after 4 tokens whatever was asked
    c = Cell(
        "ab_declp", ("x",), "L2", "declp", params={"prompt": "p", "lengths": [4, 8]}
    )
    out = declp.run(c, Ctx(client=cl, vars={"model": "m"}))
    assert out.status == "NOT_RUN" and "4 logprobs for 8 requested" in out.reasons[0]
    assert "not_run" in out.evidence["8"] and "profile" in out.evidence["4"]
    assert all(
        b.get("min_tokens") == b.get("max_tokens")
        for b in cl.bodies
        if "logprobs" in b and "prompt_logprobs" not in b
    )
    assert not declp.compare_profiles(out.evidence, out.evidence)[
        "ok"
    ]  # a point neither arm measured is not an agreement


@pytest.mark.real_hostmem
def test_stale_swap_on_an_idle_host_is_recorded_not_a_stop_but_active_swapping_is():
    from yunshu_verify import hostmem

    stale = {"swap_gb": 56.0, "avail_gb": 27.0, "swapouts": 100}
    assert (
        hostmem.check(stale) is None and hostmem.check(stale, {"swapouts": 100}) is None
    )  # 56 GB allocated, 27 GB free, nothing paged out
    assert "swapping now" in hostmem.check(
        stale, {"swapouts": 50}
    )  # negative control: pages went out since the last sample
    assert "swapping now" in hostmem.check(
        {"swap_gb": 12.0, "avail_gb": 3.0, "swapouts": 1}
    )  # no baseline: all of it counts
    assert (
        hostmem.check(
            {"swap_gb": 12.0, "avail_gb": 3.0, "swapouts": 5},
            {"swapouts": 1},
            baseline={"swap_gb": 11.0},
        )
        is None
    )  # 1 GB grown since the run began
    assert hostmem.check({"swap_gb": 1.0, "avail_gb": 1.0, "swapouts": 9}) is None
    assert hostmem.parse_swapouts("Swapins: 1.\nSwapouts: 42.\n") == 42
    assert hostmem.sample()["swapouts"] is not None  # the real vm_stat


def test_declp_fails_when_the_api_drops_a_token_report():
    """One logprobs entry per generated token (OpenAI): 4 entries for 5 completion tokens is a dropped report, not an early stop."""
    assert _declp(_DeclpClient(produced=4)).status == "PASS"
    with pytest.raises(Fail, match="dropped token reports"):
        _declp(_DeclpClient(produced=5))


def test_declp_prefill_text_is_what_the_tokens_spell_including_a_tag_with_no_text():
    """27B: <think> is a generated token with no text, so prompt + text re-tokenized one token short (47 for 48)."""
    cl = _DeclpClient(tokens=["<think>", "a", "b", "c"])  # the response text is "abcd"
    assert _declp(cl).status == "PASS"
    prefill = [b for b in cl.bodies if "prompt_logprobs" in b][0]
    assert prefill["prompt"] == "p<think>abc"


def test_declp_records_the_worst_positions_with_their_tokens():
    from yunshu_verify.executors import declp

    w = declp.worst_positions(
        [0.0, 1.8, 0.1, 0.5],
        [-1.0, -3.0, -0.2, -0.9],
        [-1.0, -1.2, -0.3, -0.4],
        ["a", "b", "c", "d"],
        k=2,
    )
    assert (
        [x["pos"] for x in w] == [1, 3]
        and w[0]["token"] == "b"
        and w[0]["decode"] == -3.0
        and w[0]["prefill"] == -1.2
    )
    cl = _DeclpClient(tokens=["w", "x", "y", "z"], drift=0.3)
    from yunshu_verify.executors import declp as _dd

    out = _dd.run(
        Cell("ab_declp", ("x",), "L2", "declp", params={"prompt": "p", "lengths": [4]}),
        Ctx(client=cl, vars={"model": "m"}),
    )
    assert out.evidence["4"]["worst"][0]["token"] in ("w", "x", "y", "z")


def test_declp_count_only_checks_the_entry_count_and_skips_the_alignment():
    """A random-weight tiny checkpoint's tokens re-tokenize differently (26 vs 24): count_only keeps the one-entry-per-token contract only."""
    from yunshu_verify.executors import declp

    c = Cell(
        "t",
        ("x",),
        "L1",
        "declp",
        params={"prompt": "p", "lengths": [4], "count_only": True},
    )
    assert (
        declp.run(
            c, Ctx(client=_DeclpClient(retok=2, produced=4), vars={"model": "m"})
        ).status
        == "PASS"
    )  # misaligned prefill: not looked at
    with pytest.raises(Fail, match="dropped token reports"):
        declp.run(c, Ctx(client=_DeclpClient(produced=5), vars={"model": "m"}))


def test_an_only_glob_that_matches_no_cell_is_an_error_not_a_smaller_run():
    import pytest

    from yunshu_verify import coverage as cov
    from yunshu_verify import runner

    cells = cov.load_specs()
    assert runner.select(
        cells, target="server", traits={"chat"}, only=["speed_concurrent4"]
    ).run
    with pytest.raises(SystemExit, match="speed_concurrent2"):
        runner.select(
            cells, target="server", only=["speed_concurrent4", "speed_concurrent2"]
        )
