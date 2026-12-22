"""Every turn of a conversation renders as a prefix of the next, instruction notes included (P-01).

Conversations are generated (user + note, note + user, tool + note + user, several notes, notes among
parallel tool results, reasoning, images) and rendered through the served adapter and the chat
templates of the families we serve. A turn is what one request sends: the prompt without the
generation prompt must be where the next request's prompt starts.
"""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from yunshu_engine.arch.qwen4 import qwen4_chat
from yunshu_engine.message_adapter import adapt_messages, place_instructions
from yunshu_gateway.wire.anthropic_dialect import lift_system

FIXTURES = Path(__file__).parent.parent / "fixtures"
MODELS = Path("/Volumes/P5Plus/models")


def _jinja(path: Path):
    text = path.read_text()
    if path.suffix == ".json":
        text = json.loads(text)["chat_template"]
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )

    def refuse(message):
        raise ValueError(message)

    env.globals["raise_exception"] = refuse
    env.filters["tojson"] = lambda v, ensure_ascii=False, **kw: json.dumps(
        v, ensure_ascii=ensure_ascii, **kw
    )
    template = env.from_string(text)

    def render(messages, generate):
        return template.render(
            messages=messages, add_generation_prompt=generate, bos_token="<bos>"
        )

    return render


def _qwen4(messages, generate):
    return qwen4_chat.render(messages, add_generation_prompt=generate)


# family: (model name, renderer, tokenizer dir, images, keeps reasoning across user turns)
# Qwen3.5 and Gemma 4 templates rewrite earlier assistant turns at each new user query by design,
# so their conversations are one query followed by an agent loop: a note must not count as a query.
FAMILIES = {
    "qwen3.5": (
        "Qwen3.5-27B",
        _jinja(FIXTURES / "glmspark_templates/qwen35.jinja"),
        "Qwen3.5-0.8B-MLX-bf16",
        True,
        False,
    ),
    "qwen3.8": (
        "Qwen3.8-27B",
        _jinja(FIXTURES / "glmspark_templates/qwen38.jinja"),
        "Jundot/Qwen3.8-27B-oQ4e-mtp",
        True,
        True,
    ),
    "qwen4": (
        "Qwen4-35B-A3B",
        _qwen4,
        "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        True,
        True,
    ),
    "gemma4": (
        "gemma-4-e4b-it",
        _jinja(FIXTURES / "chat_templates/gemma4.json"),
        "gemma-4-e4b-it-bf16",
        True,
        False,
    ),
    "glm": (
        "GLM-5.3-Flash",
        _jinja(FIXTURES / "glmspark_templates/glm53.jinja"),
        None,
        False,
        True,
    ),
    "generic": (
        "some-model",
        _jinja(FIXTURES / "chat_templates/qwen2_5.json"),
        "Qwen2.5-3B-Instruct-4bit",
        False,
        True,
    ),
}


def _text(rng, label, images):
    text = f"{label} {rng.randrange(10**6)}"
    if images and rng.random() < 0.2:
        return [{"type": "image"}, {"type": "text", "text": text}]
    return text


def _notes(rng, chance=0.5):
    if rng.random() > chance:
        return []
    return [
        {
            "role": rng.choice(["system", "developer"]),
            "content": f"reminder {rng.randrange(10**6)}",
        }
        for _ in range(rng.choice([1, 1, 2]))
    ]


def conversation(rng, *, images, multi_query, tool_notes):
    """The message lists of consecutive requests of one conversation.

    Notes around tool calls are generated only where they keep their place: after the last result, with the reply
    next. The other places move the note to the system message (test_note_around_calls_moves_to_the_front_once).
    """
    head = [{"role": "system", "content": "You are an agent."}]
    messages = head + [{"role": "user", "content": _text(rng, "task", images)}]
    if rng.random() < 0.6:
        messages += _notes(rng, 1)
    requests = [list(messages)]
    calls = 0
    for _ in range(rng.randrange(2, 7)):
        reply = {"role": "assistant", "content": f"answer {rng.randrange(10**6)}"}
        if rng.random() < 0.7:
            reply["reasoning_content"] = f"thought {rng.randrange(10**6)}"
        tools = not multi_query or rng.random() < 0.7
        if tools:
            ids = [f"call_{calls + i}" for i in range(rng.choice([1, 1, 2, 3]))]
            calls += len(ids)
            reply["tool_calls"] = [
                {
                    "id": i,
                    "type": "function",
                    "function": {"name": "Read", "arguments": {"path": i}},
                }
                for i in ids
            ]
        messages.append(reply)
        noted = False
        if tools:
            for i in ids:
                messages.append(
                    {"role": "tool", "tool_call_id": i, "content": f"result {i}"}
                )
            if tool_notes:
                added = _notes(rng, 0.5)
                noted = bool(added)
                messages += added
        if multi_query and not noted and (not tools or rng.random() < 0.3):
            if not tools:  # after results, a note before a user turn is hoisted
                messages += _notes(rng, 0.4)
            messages.append({"role": "user", "content": _text(rng, "more", images)})
            messages += _notes(rng)
        requests.append(list(messages))
    return requests


def _prompt(route, model, messages):
    if route == "messages":
        req = SimpleNamespace(system=None)
        messages = lift_system(list(messages), req)
    return adapt_messages(list(messages), model)


def _ids(tokenizer_dir):
    path = MODELS / tokenizer_dir / "tokenizer.json" if tokenizer_dir else None
    if path is None or not path.is_file():
        return None
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


@pytest.mark.parametrize("route", ["chat", "messages"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_each_turn_is_a_prefix_of_the_next(family, route):
    model, render, tokenizer_dir, images, keeps = FAMILIES[family]
    encode = _ids(tokenizer_dir)
    for seed in range(150):
        rng = random.Random(seed)
        # Qwen3.5 and Gemma 4 drop earlier reasoning at any new user turn, so also at a note's own turn after
        # tool results; their conversations have no note there.
        requests = conversation(rng, images=images, multi_query=keeps, tool_notes=keeps)
        for turn, (before, after) in enumerate(
            zip(requests, requests[1:], strict=False)
        ):
            head = render(_prompt(route, model, before), False)
            full = render(_prompt(route, model, after), True)
            where = (
                f"seed {seed} turn {turn}: {[m['role'] for m in after[len(before) :]]}"
            )
            assert full.startswith(head), where
            if encode is not None and seed < 10:
                a, b = encode(head), encode(full)
                assert b[: len(a)] == a, where


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_note_reaches_the_prompt_once_and_in_place(family):
    model, render, *_ = FAMILIES[family]
    messages = [
        {"role": "system", "content": "BASEX"},
        {"role": "user", "content": "TASKX"},
        {"role": "system", "content": "note-one"},
        {"role": "assistant", "content": "done"},
        {"role": "developer", "content": "note-two"},
        {"role": "user", "content": "NEXTX"},
    ]
    text = render(adapt_messages(messages, model), True)
    order = [text.index(w) for w in ("BASEX", "TASKX", "note-one", "note-two", "NEXTX")]
    assert order == sorted(order)
    assert text.count("note-one") == text.count("note-two") == 1


def _calls(*ids):
    call = {"type": "function", "function": {"name": "R", "arguments": {}}}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [dict(call, id=i) for i in ids],
    }


def _result(i):
    return {"role": "tool", "tool_call_id": i, "content": i}


def _shape(messages):
    return [(m["role"], m["content"]) for m in place_instructions(messages)]


NOTE = {"role": "system", "content": "n"}
USER = {"role": "user", "content": "u"}
OWN_TURN = ("user", "[System note]\nn\n[/System note]")
REMINDER = "u\n\n<system-reminder>\nn\n</system-reminder>"


def test_placement_after_user_and_assistant_turns():
    reply = {"role": "assistant", "content": "ok"}
    assert _shape([USER, NOTE]) == [("user", REMINDER)]
    assert _shape([USER, NOTE, reply]) == [("user", REMINDER), ("assistant", "ok")]
    assert _shape([USER, reply, NOTE, USER]) == [
        ("user", "u"),
        ("assistant", "ok"),
        OWN_TURN,
        ("user", "u"),
    ]


def test_placement_around_tool_calls():
    head = [USER, _calls("x")]
    done = [("user", "u"), ("assistant", ""), ("tool", "x")]
    assert _shape(head + [_result("x"), NOTE]) == done + [OWN_TURN]
    reply = {"role": "assistant", "content": "ok"}
    assert _shape(head + [_result("x"), NOTE, reply])[3] == OWN_TURN
    # before a user turn, between a call and its result, between parallel results: the system message
    assert _shape(head + [_result("x"), NOTE, USER]) == [("system", "n")] + done + [
        ("user", "u")
    ]
    assert _shape(head + [NOTE, _result("x")]) == [("system", "n")] + done
    out = _shape([USER, _calls("x", "y"), _result("y"), NOTE, _result("x"), reply])
    assert [r for r, _ in out] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]


def test_note_around_calls_moves_to_the_front_once():
    """A hoisted note rewrites the start of the prompt at the turn it arrives, and stays there."""
    render = FAMILIES["qwen4"][1]
    turns = [USER, _calls("x", "y"), _result("x"), NOTE, _result("y")]
    later = turns + [_calls("z"), _result("z")]
    last = later + [_calls("w"), _result("w")]
    head = render(adapt_messages(list(later), "Qwen4"), False)
    assert render(adapt_messages(list(last), "Qwen4"), True).startswith(head)


def test_placing_twice_changes_nothing():
    messages = [
        {"role": "system", "content": "a"},
        {"role": "developer", "content": "b"},
        USER,
        NOTE,
        _calls("x"),
        NOTE,
        _result("x"),
        NOTE,
    ]
    out = place_instructions(messages)
    assert out[0]["content"] == "a\n\nb\n\nn"
    assert place_instructions(out) == out


def test_note_on_a_parts_message_renders_as_on_a_string_one():
    note = {"role": "system", "content": "n"}
    plain = place_instructions([{"role": "user", "content": "u"}, note])[0]
    parts = place_instructions(
        [{"role": "user", "content": [{"type": "text", "text": "u"}]}, note]
    )[0]
    assert parts["content"] == [{"type": "text", "text": plain["content"]}]
    media = place_instructions(
        [{"role": "user", "content": [{"type": "image"}]}, note]
    )[0]
    assert media["content"][0] == {"type": "image"}
    assert media["content"][1]["text"] == "<system-reminder>\nn\n</system-reminder>"


def test_tool_prompt_does_not_move_onto_a_later_note():
    from yunshu_gateway.wire.chat_dialect import inject_tool_system_prompt

    messages = [
        {"role": "user", "content": "u"},
        {"role": "system", "content": "note"},
    ]
    tool = SimpleNamespace(
        function=SimpleNamespace(name="R", description="", parameters=None)
    )
    out = inject_tool_system_prompt(messages, [tool], "auto", True)
    assert [m["role"] for m in out] == ["system", "user", "system"]
    assert out[2]["content"] == "note"


def test_response_chain_snapshot_keeps_input_developer_items():
    from yunshu_gateway.wire.responses_dialect import own_input_messages

    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "system", "content": "developer item"},
        {"role": "user", "content": "u"},
    ]
    assert own_input_messages(messages, "instructions") == messages[1:]
    assert own_input_messages(messages[1:], None) == messages[1:]


@pytest.mark.parametrize("own", [None, [{"role": "user", "content": "given"}]])
def test_stored_stream_payload_inputs(own):
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest
    from yunshu_gateway.wire.responses_dialect import stream_stored_payload

    req = ResponsesRequest(model="m", input="u", instructions="i")
    enc = SimpleNamespace(
        terminal_status="completed",
        final_output=[],
        prompt_tokens=1,
        completion_tokens=1,
        reasoning_tokens=0,
        cached_tokens=0,
    )
    messages = [
        {"role": "system", "content": "i"},
        {"role": "system", "content": "developer item"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]
    payload = stream_stored_payload(req, enc, "resp_1", own, messages, "owner")
    assert payload["_input_messages"] == (own if own is not None else messages[1:3])
