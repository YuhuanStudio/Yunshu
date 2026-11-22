"""The http_case features the batch and over-context checks needed: ``poll`` (repeat a GET until a terminal state),
``over_context`` (a prompt sized from the served card's context length) and ``${name}`` in multipart file content.

Each feature has a negative control: the same step without the feature must fail on the fake's behaviour. No model, no
network: the server is a scripted fake.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify import expect as ex  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None, text=None):
        self.status_code = status
        self._body = body
        self.text = (
            text if text is not None else ("" if body is None else json.dumps(body))
        )
        self.headers = {"content-type": "application/json"}

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class Seq:
    """Answers GET /v1/batches/b1 with a scripted sequence of statuses (the last one repeats)."""

    def __init__(self, states):
        self.states, self.calls = list(states), []

    def request(self, method, path, **kw):
        self.calls.append((method, path, kw))
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return Resp(
            body={
                "id": "b1",
                "object": "batch",
                "status": state,
                "output_file_id": "f-out",
            }
        )


def cell(steps, **over):
    return parse_cell(
        "c",
        {
            "covers": ["route:GET /v1/batches/{batch_id}"],
            "level": "L1",
            "kind": "http_case",
            "step": steps,
            **over,
        },
        "t.toml",
    )


POLL = {
    "method": "GET",
    "path": "/v1/batches/b1",
    "poll": {"until": ["completed", "failed"], "within": 5, "every": 0},
}
EXPECT_DONE = [{"status": 200}, {"json": "status", "eq": "completed"}]


# ── poll ─────────────────────────────────────────────────────────────────────────────────────────


def test_poll_repeats_until_the_terminal_state_then_judges_the_last_response():
    client = Seq(["validating", "in_progress", "completed"])
    out = executors.executor("http_case")(
        cell([{**POLL, "expect": EXPECT_DONE, "save": {"out": "output_file_id"}}]),
        Ctx(client=client),
    )
    assert out.status == "PASS"
    assert len(client.calls) == 3  # three GETs until the terminal state
    assert out.evidence["polls"] == {0: 3}


def test_without_poll_the_same_step_judges_the_first_in_progress_answer():  # negative control
    client = Seq(["validating", "in_progress", "completed"])
    with pytest.raises(
        executors.Fail, match="json status = 'validating' fails eq 'completed'"
    ):
        executors.executor("http_case")(
            cell([{"method": "GET", "path": "/v1/batches/b1", "expect": EXPECT_DONE}]),
            Ctx(client=client),
        )


def test_a_job_that_never_finishes_fails_at_the_deadline():  # negative control
    client = Seq(["in_progress"])
    with pytest.raises(executors.Fail, match="still 'in_progress' after 0.05s"):
        executors.executor("http_case")(
            cell(
                [
                    {
                        **POLL,
                        "poll": {"until": ["completed"], "within": 0.05, "every": 0},
                        "expect": EXPECT_DONE,
                    }
                ]
            ),
            Ctx(client=client),
        )


def test_a_failed_poll_response_fails_at_once():
    class Gone:
        calls = 0

        def request(self, method, path, **kw):
            self.calls += 1
            return Resp(404, {"error": {"message": "no such batch"}})

    client = Gone()
    with pytest.raises(executors.Fail, match="poll 1 answered 404"):
        executors.executor("http_case")(
            cell([{**POLL, "expect": EXPECT_DONE}]), Ctx(client=client)
        )
    assert client.calls == 1


def test_poll_needs_a_terminal_list_and_a_deadline():
    base = {"method": "GET", "path": "/x", "expect": [{"status": 200}]}
    for bad in (
        {"until": [], "within": 5},
        {"until": ["done"]},  # no within
        {"until": ["done"], "within": 0},
        {"until": ["done"], "within": 5, "bogus": 1},
        {"until": "done", "within": 5},
    ):
        assert executors.lint(cell([{**base, "poll": bad}])), bad
    assert any(
        "poll and stream" in p
        for p in executors.lint(
            cell([{**base, "poll": {"until": ["done"], "within": 5}, "stream": True}])
        )
    )
    assert (
        executors.lint(cell([{**base, "poll": {"until": ["done"], "within": 5}}])) == []
    )


# ── over_context ─────────────────────────────────────────────────────────────────────────────────


class Window:
    """A served model with a context window of ``window`` tokens (one per word). Longer prompts are refused with 400."""

    def __init__(self, window=1000, card=None, guard=True):
        self.window, self.guard, self.card = window, guard, card
        self.sent = []

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def request(self, method, path, **kw):
        if method == "GET" and path.startswith("/v1/models/"):
            return Resp(
                body=self.card
                if self.card is not None
                else {"id": "m", "yunshu": {"context": {"length": self.window}}}
            )
        body = kw["json"]
        content = body["messages"][0]["content"]
        self.sent.append(len(content.split()))
        if self.guard and len(content.split()) > self.window:
            return Resp(
                400,
                {
                    "error": {
                        "message": "This prompt is too long for the context window",
                        "type": "invalid_request_error",
                    }
                },
            )
        return Resp(200, {"choices": [{"message": {"content": "ok"}}]})


OVER = {
    "method": "POST",
    "path": "/v1/chat/completions",
    "json": {"model": "m", "messages": [{"role": "user", "content": "${over}"}]},
    "expect": [
        {"status": 400},
        {"json": "error.message", "matches": "(?i)too long|context"},
    ],
    "over_context": {"var": "over", "ratio": 1.2},
}


def test_over_context_sizes_the_prompt_from_the_card_and_the_refusal_is_checked():
    client = Window(window=1000)
    out = executors.executor("http_case")(
        cell([OVER]), Ctx(client=client, vars={"model": "m"})
    )
    assert out.status == "PASS"
    assert client.sent == [1200]  # 1000-token window x 1.2 words
    assert out.evidence["over_context"] == {"over": {"window": 1000, "words": 1200}}


def test_a_server_without_the_context_guard_fails_the_refusal():  # negative control
    with pytest.raises(executors.Fail, match="status 200, expected \\[400\\]"):
        executors.executor("http_case")(
            cell([OVER]),
            Ctx(client=Window(window=1000, guard=False), vars={"model": "m"}),
        )


def test_a_prompt_that_does_not_exceed_the_window_is_not_an_overflow():  # negative control on the sizing
    step = {**OVER, "over_context": {"var": "over", "ratio": 0.5}}
    with pytest.raises(executors.Fail, match="status 200, expected \\[400\\]"):
        executors.executor("http_case")(
            cell([step]), Ctx(client=Window(window=1000), vars={"model": "m"})
        )


def test_a_card_without_a_context_length_fails():
    with pytest.raises(executors.Fail, match="declares no context length"):
        executors.executor("http_case")(
            cell([OVER]), Ctx(client=Window(card={"id": "m"}), vars={"model": "m"})
        )


def test_over_context_validation():
    for bad in (
        {"var": "x", "ratio": 1.0},
        {"ratio": 1.2},
        {"var": "x", "ratio": 2, "extra": 1},
    ):
        assert executors.lint(cell([{**OVER, "over_context": bad}])), bad
    assert executors.lint(cell([OVER])) == []


# ── multipart file content is substituted ────────────────────────────────────────────────────────


def test_file_content_takes_saved_values():
    seen = {}

    class Upload:
        def request(self, method, path, **kw):
            seen.update(kw["files"])
            return Resp(body={"id": "f1"})

    step = {
        "method": "POST",
        "path": "/v1/files",
        "data": {"purpose": "batch"},
        "files": {
            "file": {"filename": "${name}.jsonl", "content": '{"model": "${model}"}\n'}
        },
        "expect": [{"status": 200}],
    }
    executors.executor("http_case")(
        cell([step]), Ctx(client=Upload(), vars={"model": "m", "name": "batch"})
    )
    fname, content, _ = seen["file"]
    assert fname == "batch.jsonl" and content == b'{"model": "m"}\n'


# ── expect operator: at least N distinct words ───────────────────────────────────────────────────


def test_distinct_words_counts_case_folded_words():
    assert (
        ex.check(
            {"text": True, "distinct_words_gte": 3}, 200, {}, None, "One two THREE"
        )
        is None
    )
    assert (
        ex.check(
            {"text": True, "distinct_words_gte": 3}, 200, {}, None, "the the The cat"
        )
        is not None
    )


def test_distinct_words_validation():
    for bad in (0, -1, 2.5, True, "3"):
        with pytest.raises(ValueError):
            ex.validate({"text": True, "distinct_words_gte": bad}, "t")


def test_distinct_words_in_an_http_step_fails_a_repeating_answer():  # negative control
    client = Window(window=10**6)
    client.request = lambda method, path, **kw: Resp(
        body={"choices": [{"message": {"content": "no no no no no no no no"}}]}
    )
    step = {
        "method": "POST",
        "path": "/v1/chat/completions",
        "json": {"messages": []},
        "expect": [
            {"status": 200},
            {"json": "choices.0.message.content", "distinct_words_gte": 4},
        ],
    }
    with pytest.raises(executors.Fail, match="distinct_words_gte 4"):
        executors.executor("http_case")(cell([step]), Ctx(client=client))


def test_lookup_filters_a_list_by_key_and_joined_len_gte_measures_the_join():
    from yunshu_verify import expect as ex

    body = {
        "events": [
            {"type": "text", "delta": "pine"},
            {"type": "audio", "delta": "AAAA"},
            {"type": "text", "delta": "apple"},
            {"type": "done"},
        ]
    }
    assert ex.lookup(body, "events.?type=text.delta") == ["pine", "apple"]
    assert ex.lookup(body, "events.?type=audio.delta") == ["AAAA"]
    assert ex.OPS["joined_len_gte"](["AAAA", "BB"], 6) and not ex.OPS["joined_len_gte"](
        ["AAAA"], 6
    )


def test_png_fixture_takes_an_optional_size():
    import base64

    from yunshu_verify.executors import http_case as hc

    small = hc._sub("${png_b64:1,2,3}", {})
    big = hc._sub("${png_b64:1,2,3,64}", {})
    assert len(base64.b64decode(big)) > len(base64.b64decode(small))
    assert hc._sub("${png_uri:1,2,3,32}", {}).startswith("data:image/png;base64,")


# ── model_exceptions: a sourced per-model exception on one step ─────────────────────────────────────


class Fixed:
    def __init__(self, bodies):
        self.bodies = list(bodies)

    def request(self, method, path, **kw):
        return Resp(body=self.bodies.pop(0))


def _exception_cell(model_exceptions):
    cited = {
        "method": "POST",
        "path": "/x",
        "expect": [{"status": 200}, {"json": "cite", "eq": "yes"}],
        "save": {"cits": "cits"},
    }
    if model_exceptions is not None:
        cited["model_exceptions"] = model_exceptions
    follow = {
        "method": "POST",
        "path": "/y",
        "json": {"c": "${cits}"},
        "expect": [{"status": 200}],
    }
    return cell([cited, follow])


def test_a_step_that_misses_for_a_model_with_a_sourced_exception_is_noted_not_failed():
    out = executors.executor("http_case")(
        _exception_cell({"fn": "job rel10-doccite-fn: the reply has no cite marker"}),
        Ctx(
            client=Fixed([{"cite": "no"}, {}]),
            vars={"model": "served"},
            model={"id": "fn"},
        ),
    )
    assert out.status == "PASS"
    (note,) = out.evidence["model_exceptions"]
    assert note["model"] == "fn" and "rel10-doccite-fn" in note["source"]
    assert "cite" in " ".join(note["failed"])


def test_the_same_miss_for_another_model_still_fails():  # negative control
    with pytest.raises(executors.Fail, match="step 0"):
        executors.executor("http_case")(
            _exception_cell({"fn": "job rel10-doccite-fn"}),
            Ctx(
                client=Fixed([{"cite": "no"}, {}]),
                vars={"model": "s"},
                model={"id": "27b"},
            ),
        )


def test_an_exception_without_a_source_is_refused():
    with pytest.raises(ValueError, match="source"):
        __import__("yunshu_verify.executors.http_case", fromlist=["x"]).validate(
            _exception_cell({"fn": ""})
        )
