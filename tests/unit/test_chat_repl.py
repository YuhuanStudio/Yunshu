"""``yunshu chat``: streaming render, reasoning split, slash commands, Ctrl-C cancel, server-down handling,
history on disk. A fake streaming endpoint stands in for the server (tests/support/chat_repl_support.py)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from tests.support.chat_repl_support import FakeServer, answer, chunk
from yunshu_cli import app, chat_render, chat_repl
from yunshu_cli.chat_session import Session
from yunshu_cli.chat_stream import ChatError, Turn, stream_turn


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    return tmp_path / "home"


@pytest.fixture
def server():
    with FakeServer() as srv:
        yield srv


def make_console(width: int = 80, height: int = 40, terminal: bool = False) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=height,
        force_terminal=terminal,
        color_system=None,
    )


def out(console: Console) -> str:
    return console.file.getvalue()  # type: ignore[attr-defined]


def run(session: Session, console: Console, lines: list[str]) -> None:
    it = iter(lines)
    chat_repl.repl(session, console, lambda default="": next(it, None))


# ── wire ──────────────────────────────────────────────────────────────────────────────────────────


def test_stream_events_split_reasoning_content_tools_and_stats(server):
    server.default = [
        chunk({"reasoning_content": "hmm "}),
        chunk({"content": "Hello"}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "c1",
                        "function": {"name": "get_weather", "arguments": '{"ci'},
                    }
                ]
            }
        ),
        chunk(
            {"tool_calls": [{"index": 0, "function": {"arguments": 'ty":"Taipei"}'}}]},
            finish="tool_calls",
        ),
        *answer("", stats=True)[-1:],
    ]
    turn = Turn()
    events = list(
        stream_turn(
            server.url,
            {"model": "m", "messages": [{"role": "user", "content": "x"}]},
            turn,
        )
    )
    assert [k for k, _ in events if k != "tool"] == ["reasoning", "content"]
    assert turn.reasoning == "hmm " and turn.content == "Hello"
    assert (
        turn.tool_calls[0].name == "get_weather"
        and turn.tool_calls[0].arguments == '{"city":"Taipei"}'
    )
    assert turn.stats["decode_tps"] == 55.5 and turn.finish_reason == "tool_calls"
    assert server.requests[0]["stream_options"] == {"include_usage": True}


def test_stream_without_done_is_an_error(monkeypatch):
    response = httpx.Response(200, content=b'data: {"choices": []}\n\n')

    @contextlib.contextmanager
    def stream(*args, **kwargs):
        yield response

    monkeypatch.setattr(httpx, "stream", stream)
    with pytest.raises(ChatError, match=r"without the \[DONE\] end mark"):
        list(stream_turn("http://example.test", {"model": "m", "messages": []}, Turn()))


def test_error_status_is_a_chat_error_with_the_server_message(server):
    server.fail_status = 503
    with pytest.raises(ChatError) as exc:
        list(stream_turn(server.url, {"model": "m", "messages": []}, Turn()))
    assert exc.value.status == 503 and "boom from server" in str(exc.value)


def test_requests_carry_the_auth_token(server, monkeypatch):
    seen = []
    import httpx

    real = httpx.stream

    def spy(method, url, **kw):
        seen.append(kw.get("headers"))
        return real(method, url, **kw)

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "tok")
    monkeypatch.setattr(httpx, "stream", spy)
    list(stream_turn(server.url, {"model": "m", "messages": []}, Turn()))
    assert seen == [{"Authorization": "Bearer tok"}]


# ── a conversation ────────────────────────────────────────────────────────────────────────────────


def test_turn_renders_answer_reasoning_summary_and_stats(server):
    server.default = answer(
        "Hello **world**, this is the answer.", reasoning="let me think about it"
    )
    console = make_console()
    session = Session(model="fake-small", url=server.url)
    run(session, console, ["hi", "/exit"])
    text = out(console)
    assert (
        "Hello world, this is the answer." in text
    )  # Markdown rendered (bold markers consumed)
    assert (
        "Thought for" in text and "(5 words)" in text and "let me think" not in text
    )  # collapsed
    assert "TTFT 0.12s" in text and "55.5 tok/s" in text and "40 in (32 cached)" in text
    # the reasoning is not part of the conversation sent back
    assert session.messages[-1] == {
        "role": "assistant",
        "content": "Hello **world**, this is the answer.",
    }


def test_reasoning_toggle_shows_it_in_full(server):
    server.default = answer("done", reasoning="step one step two")
    console = make_console()
    session = Session(model="m", url=server.url)
    run(session, console, ["/reasoning", "hi"])
    assert "step one step two" in out(console)


def test_system_clear_undo_retry(server):
    console = make_console()
    session = Session(model="m", url=server.url, system="Be brief.")
    run(session, console, ["one", "/clear", "two", "/retry", "/undo"])
    sent = [[(m["role"], m["content"]) for m in r["messages"]] for r in server.requests]
    assert sent[0] == [("system", "Be brief."), ("user", "one")]
    assert sent[1] == [
        ("system", "Be brief."),
        ("user", "two"),
    ]  # /clear kept the system prompt only
    assert sent[2] == sent[1]  # /retry asks again
    assert session.messages == [
        {"role": "system", "content": "Be brief."}
    ]  # /undo dropped the exchange
    run(session, console, ["/system Reply in French.", "x"])
    assert server.requests[-1]["messages"][0] == {
        "role": "system",
        "content": "Reply in French.",
    }


def test_model_list_and_switch(server):
    console = make_console()
    session = Session(model="fake-small", url=server.url)
    run(session, console, ["/model", "/model fake-vlm", "/model nope", "hi"])
    text = out(console)
    assert "* fake-small" in text and "does not serve 'nope'" in text
    assert server.requests[0]["model"] == "fake-vlm"


def test_set_and_thinking_reach_the_request(server):
    session = Session(model="m", url=server.url)
    run(
        session,
        make_console(),
        ["/set temperature 0.2", "/set max_tokens 64", "/thinking", "hi"],
    )
    req = server.requests[0]
    assert (
        req["temperature"] == 0.2
        and req["max_tokens"] == 64
        and req["enable_thinking"] is True
    )


def test_image_is_attached_to_the_next_message_once(server, tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG fake")
    session = Session(model="m", url=server.url)
    run(session, make_console(), [f"/image {img}", "what is this", "and now"])
    first = server.requests[0]["messages"][0]["content"]
    assert first[0] == {"type": "text", "text": "what is this"}
    assert first[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert server.requests[1]["messages"][-1]["content"] == "and now"
    console = make_console()
    run(session, console, ["/image " + str(tmp_path / "x.txt")])
    assert "no such file" in out(console)


def test_save_and_load_round_trip_under_the_isolated_home(
    server, isolated_home, tmp_path
):
    session = Session(model="m", url=server.url, system="S")
    run(session, make_console(), ["hello"])
    console = make_console()
    run(session, console, ["/save"])
    saved = list((isolated_home / ".yunshu" / "chat" / "saved").glob("*.json"))
    assert (
        len(saved) == 1
        and json.loads(saved[0].read_text())["messages"][1]["content"] == "hello"
    )
    fresh = Session(model="m", url=server.url)
    run(fresh, console, [f"/load {saved[0].name}"])
    assert [m["role"] for m in fresh.messages] == [
        "system",
        "user",
        "assistant",
    ] and fresh.system == "S"
    run(fresh, console, ["/load /nonexistent/file.json"])
    assert "cannot load" in out(console)
    run(fresh, console, [f"/save {tmp_path / 'mine'}"])
    assert (tmp_path / "mine.json").is_file()


def test_stats_command(server):
    console = make_console()
    session = Session(model="m", url=server.url)
    run(session, console, ["/stats", "hi", "/stats"])
    text = out(console)
    assert "No answer yet." in text
    assert (
        "prefix cache: ram, 32 tokens" in text
        and "session: 1 answers · 12 tokens out" in text
    )


def test_tool_call_is_displayed_and_result_continues(server):
    server.script["weather"] = [
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "c1",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"Taipei"}',
                        },
                    }
                ]
            },
            finish="tool_calls",
        )
    ]
    console = make_console()
    session = Session(model="m", url=server.url)
    run(session, console, ["weather?", "/result 25C sunny"])
    assert '⚙ get_weather {"city":"Taipei"}' in out(console)
    last = server.requests[1]["messages"]
    assert last[-1] == {"role": "tool", "tool_call_id": "c1", "content": "25C sunny"}
    assert last[-2]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_unknown_command_and_paths_are_not_commands(server):
    console = make_console()
    run(
        Session(model="m", url=server.url),
        console,
        ["/bogus", "/Users/me/file.txt is a path"],
    )
    assert "Unknown command /bogus" in out(console)
    assert len(server.requests) == 1  # the path went to the model as text


def test_no_stream_mode(server):
    console = make_console()
    session = Session(model="m", url=server.url, stream=False)
    run(session, console, ["hi"])
    assert "ok" in out(console) and server.requests[0]["stream"] is False


# ── Ctrl-C and failures ───────────────────────────────────────────────────────────────────────────


def test_ctrl_c_cancels_on_the_server_and_the_repl_goes_on(server, monkeypatch):
    server.slow = True
    server.default = answer(
        "a long answer that never finishes on its own", stats=False
    )[:-1]
    calls = {"n": 0}
    real = chat_render.StreamRenderer.content

    def interrupt_on_second(self, text):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        real(self, text)

    monkeypatch.setattr(chat_render.StreamRenderer, "content", interrupt_on_second)
    console = make_console()
    session = Session(model="m", url=server.url)
    session.add_user("go")
    chat_repl.run_turn(session, console)
    text = out(console)
    assert "cancelled" in text
    assert server.disconnected.wait(3), "closing the stream must stop the server side"
    assert server.cancels == [{"request_id": "chatcmpl-test"}]
    assert session.messages[-1]["role"] == "assistant"  # the partial answer is kept
    # the REPL is still usable
    server.slow = False
    monkeypatch.setattr(chat_render.StreamRenderer, "content", real)
    server.default = answer("fine")
    run(session, console, ["again"])
    assert "fine" in out(console)


def test_second_ctrl_c_while_cancelling_still_cancels_on_the_server(
    server, monkeypatch
):
    server.slow = True
    server.default = answer(
        "a long answer that never finishes on its own", stats=False
    )[:-1]
    calls = {"n": 0, "post": 0}
    real = chat_render.StreamRenderer.content
    real_post = chat_repl.cancel_request.__globals__["httpx"].post

    def interrupt_on_second(self, text):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        real(self, text)

    def post_interrupted_once(*a, **k):
        calls["post"] += 1
        if calls["post"] == 1:
            raise KeyboardInterrupt
        return real_post(*a, **k)

    monkeypatch.setattr(chat_render.StreamRenderer, "content", interrupt_on_second)
    monkeypatch.setattr(
        chat_repl.cancel_request.__globals__["httpx"], "post", post_interrupted_once
    )
    console = make_console()
    session = Session(model="m", url=server.url)
    session.add_user("go")
    chat_repl.run_turn(session, console)
    assert server.cancels == [{"request_id": "chatcmpl-test"}]
    assert "cancelled" in out(console)


def test_server_down_keeps_the_repl_and_the_question():
    console = make_console()
    import socket

    # a port just closed: nothing listens there (port 9 answered 503 once on the M3)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    session = Session(model="m", url=f"http://127.0.0.1:{port}")
    session.add_user("my long question")
    result = chat_repl.run_turn(session, console)
    assert result.refill == "my long question" and session.messages == []
    assert "Cannot reach the server" in out(console)
    seen = []
    it = iter(["my long question", None])
    chat_repl.repl(
        session, console, lambda default="": (seen.append(default), next(it))[1]
    )
    assert seen == ["", "my long question"]


def test_a_proxy_in_the_environment_never_carries_loopback_traffic(server, monkeypatch):
    # A dead proxy (a closed port) in every proxy variable: loopback requests must go direct, so a closed port is
    # "Cannot reach the server" (not a proxy error) and the live local server still answers.
    import socket

    from yunshu_cli._client import Gateway, http_kwargs

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    for var in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(var, dead)
        monkeypatch.setenv(var.lower(), dead)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    assert http_kwargs("http://localhost:1") == {"trust_env": False}
    assert http_kwargs("http://[::1]:1") == {"trust_env": False}
    assert http_kwargs("http://127.9.9.9:1") == {"trust_env": False}
    assert http_kwargs("http://example.com") == {}
    console = make_console()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    session = Session(model="m", url=f"http://127.0.0.1:{port}")
    session.add_user("q")
    chat_repl.run_turn(session, console)
    assert "Cannot reach the server" in out(console)
    assert Gateway(server.url).send("GET", "/v1/models").status_code == 200


def test_http_error_is_shown_not_raised(server):
    server.fail_status = 503
    console = make_console()
    run(Session(model="m", url=server.url), console, ["hi"])
    assert "answered 503" in out(console) and "boom from server" in out(console)


def test_cli_exits_cleanly_when_the_server_is_down():
    res = CliRunner().invoke(app, ["chat", "--url", "http://127.0.0.1:9"])
    flat = " ".join(res.output.split())
    assert (
        res.exit_code == 1
        and "Cannot connect to http://127.0.0.1:9" in flat
        and "--url" in flat
    )


def test_piped_input_answers_once_in_plain_text(server):
    res = CliRunner().invoke(
        app,
        ["chat", "--url", server.url, "-m", "fake-small", "-s", "S"],
        input="2+2?\n",
    )
    assert res.exit_code == 0, res.output
    assert res.output.strip() == "ok"
    assert server.requests[0]["messages"] == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "2+2?"},
    ]


def test_piped_input_without_done_exits_one(server, monkeypatch):
    response = httpx.Response(200, content=b'data: {"choices": []}\n\n')

    @contextlib.contextmanager
    def stream(*args, **kwargs):
        yield response

    monkeypatch.setattr(httpx, "stream", stream)
    res = CliRunner().invoke(
        app, ["chat", "--url", server.url, "-m", "fake-small"], input="hello\n"
    )
    assert res.exit_code == 1
    assert "without the [DONE] end mark" in " ".join(res.output.split())


# ── rendering ─────────────────────────────────────────────────────────────────────────────────────


def test_split_complete_blocks_respects_code_fences():
    assert chat_render.split_complete_blocks("one\n\ntwo") == len("one\n\n")
    assert chat_render.split_complete_blocks("```py\na\n\nb\n```\n\nrest") == len(
        "```py\na\n\nb\n```\n\n"
    )
    assert (
        chat_render.split_complete_blocks("```py\na\n\nb") == 0
    )  # still inside the fence
    assert chat_render.split_complete_blocks("no break") == 0


def test_a_long_answer_streams_without_loss_on_a_small_terminal(server):
    paras = [f"Paragraph {i}: " + "word " * 12 for i in range(30)]
    server.default = answer("\n\n".join(paras))
    console = make_console(width=60, height=12, terminal=True)
    run(Session(model="m", url=server.url), console, ["go"])
    text = out(console)
    for i in range(30):
        assert f"Paragraph {i}:" in text


def test_help_lists_every_command_and_completion_names_exist():
    console = make_console()
    chat_repl.handle_command(Session(model="m", url="http://x"), console, "/help")
    for name in (
        "/model",
        "/system",
        "/clear",
        "/save",
        "/load",
        "/image",
        "/stats",
        "/help",
    ):
        assert name in out(console)


def test_importing_the_command_does_not_load_prompt_toolkit():
    # -I ignores PYTHONPATH (and user site / cwd), so the parent's sys.path is handed over inside the code: the result no
    # longer depends on whether yunshu is installed into the interpreter (the M3 helper's venv does not install it).
    code = (
        f"import sys; sys.path[:0] = {list(sys.path)!r}; "
        "import yunshu_cli.chat; print('prompt_toolkit' in sys.modules)"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True
    )
    assert res.stdout.strip() == "False", res.stderr


# ── the line editor ───────────────────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def _reader(session):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from yunshu_cli.chat_input import make_reader

    with create_pipe_input() as pipe:
        yield pipe, make_reader(session, input=pipe, output=DummyOutput())


def test_line_editor_multiline_paste_history_and_eof(isolated_home):
    session = Session(model="m", url="http://x")
    with _reader(session) as (pipe, read):
        pipe.send_text("one line\r")
        assert read("") == "one line"
        pipe.send_text("first\x1b\rsecond\r")  # Esc+Enter inserts a line break
        assert read("") == "first\nsecond"
        pipe.send_text(
            "\x1b[200~pasted 1\npasted 2\x1b[201~\r"
        )  # bracketed paste keeps its line breaks
        assert read("") == "pasted 1\npasted 2"
        pipe.send_text("\x1b[A\r")  # up arrow recalls the previous entry
        assert read("") == "pasted 1\npasted 2"
        pipe.send_text("typed\r")
        assert (
            read("kept: ") == "kept: typed"
        )  # a refilled question comes back editable
        pipe.send_text("\x04")
        assert read("") is None
    hist = (isolated_home / ".yunshu" / "chat" / "history").read_text()
    assert "+one line" in hist and "+pasted 1" in hist


def test_line_editor_history_survives_a_new_session(isolated_home):
    s = Session(model="m", url="http://x")
    with _reader(s) as (pipe, read):
        pipe.send_text("remember me\r")
        read("")
    with _reader(s) as (pipe2, read2):
        pipe2.send_text("\x1b[A\r")
        assert read2("") == "remember me"


def test_slash_completion_lists_commands_and_models():
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from yunshu_cli.chat_input import SlashCompleter

    comp = SlashCompleter(
        Session(model="m", url="http://x", models_cache=["fake-small", "fake-vlm"])
    )

    def texts(s):
        return [c.text for c in comp.get_completions(Document(s), CompleteEvent())]

    assert texts("/mo") == ["/model"] and "/save" in texts("/s")
    assert texts("/model fake-v") == ["fake-vlm"] and texts("hello") == []


@pytest.mark.parametrize("partial", ["half an answ", ""])
def test_a_lost_connection_keeps_the_conversation(monkeypatch, partial):  # B-088
    def stream(url, payload, turn):
        if partial:
            turn.content += partial
            yield "content", partial
        raise ChatError("the connection was lost")

    monkeypatch.setattr(chat_repl, "stream_turn", stream)
    session = Session(model="m", url="http://127.0.0.1:18999")
    session.add_user("question")
    out = chat_repl.run_turn(session, Console(file=io.StringIO()), plain=True)
    if partial:
        assert [m["content"] for m in session.messages] == ["question", partial]
        assert out.refill == ""
    else:
        assert session.messages == [] and out.refill == "question"


def test_a_reset_stream_is_a_chat_error(monkeypatch):
    def reset(*a, **kw):
        raise httpx.ReadError("reset")

    monkeypatch.setattr(httpx, "stream", reset)
    with pytest.raises(ChatError, match="connection was lost"):
        list(stream_turn("http://127.0.0.1:18999", {}, Turn()))


def test_a_cut_answer_and_a_bad_save_path_are_said(monkeypatch, tmp_path):
    def stream(url, payload, turn):
        turn.content, turn.finish_reason = "a", "length"
        yield "content", "a"

    monkeypatch.setattr(chat_repl, "stream_turn", stream)
    session = Session(model="m", url="http://127.0.0.1:18999")
    session.add_user("q")
    out = io.StringIO()
    console = Console(file=out, width=200)
    chat_repl.run_turn(session, console)
    assert "token limit" in out.getvalue()
    (tmp_path / "file").write_text("x")
    chat_repl.handle_command(session, console, f"/save {tmp_path}/file/chat")
    assert "Not saved" in out.getvalue() and len(session.messages) == 2


@pytest.mark.parametrize("thinking", [True, False])
def test_the_thinking_switch_is_always_sent(thinking):  # B-091
    session = Session(model="m", url="u", thinking=thinking)
    assert session.payload()["enable_thinking"] is thinking
