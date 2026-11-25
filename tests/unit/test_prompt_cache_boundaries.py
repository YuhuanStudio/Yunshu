"""Renderer boundaries must use full tokenization, never isolated block counts."""

import pytest

from yunshu_engine.prompt_caching import rendered_boundaries, tool_boundaries


class SeamTokenizer:
    def encode(self, text, **kw):
        # 'ab' is one token: the block seam lies inside that token.
        out = []
        i = 0
        while i < len(text):
            if text[i : i + 2] == "ab":
                out.append(999)
                i += 2
            else:
                out.append(ord(text[i]))
                i += 1
        return out


def test_marker_maps_full_template_and_bpe_seam():
    tok = SeamTokenizer()
    prompt = "<system>ab尾巴</system><user>x</user>"
    marked = "<system>aMARKb尾巴</system><user>x</user>"
    points = rendered_boundaries(prompt, marked, {"MARK": 300}, tok, tok.encode(prompt))
    assert points == [(len("<system>"), 300)]  # do not split the merged token


def test_duplicate_content_maps_source_marker_not_first_text_match():
    tok = SeamTokenizer()
    prompt = "<s>same</s><u>same</u>"
    marked = "<s>same</s><u>sameMARK</u>"
    assert rendered_boundaries(
        prompt, marked, {"MARK": 3600}, tok, tok.encode(prompt)
    ) == [(18, 3600)]


def test_probe_must_reproduce_exact_original_prompt():
    tok = SeamTokenizer()
    with pytest.raises(ValueError, match="render"):
        rendered_boundaries(
            "original", "changedMARK", {"MARK": 300}, tok, tok.encode("original")
        )


def test_tools_boundary_includes_whole_serialized_definition():
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object"}},
        }
    ]
    prompt = '<tools>\n{"name": "f", "parameters": {"type": "object"}}\n</tools>'
    assert tool_boundaries(prompt, tools, {0: 300}) == [
        (prompt.index("\n</tools>"), 300)
    ]


def test_prefill_resumes_at_absolute_chunk_end():
    from yunshu_engine.prompt_caching import canonical_step_end

    # A breakpoint split the first atom at 113. Warm and cold both finish it
    # at 2048, instead of warm forwarding through 2161.
    assert canonical_step_end(113, 8000, 2048, [113, 5001]) == 2048
    assert canonical_step_end(4096, 8000, 2048, [113, 5001]) == 5001
    assert canonical_step_end(5001, 8000, 2048, [113, 5001]) == 6144


def test_openai_block_marker_preserved_without_altering_input():
    from yunshu_engine.prompt_caching import openai_plan, strip_markers
    from yunshu_gateway.wire.parsers.responses_messages import extract_input_text

    source = [
        {
            "type": "input_text",
            "text": "stable",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        },
        {"type": "input_text", "text": "variable"},
    ]
    converted = extract_input_text(source)
    assert isinstance(converted, list)
    messages = [{"role": "user", "content": converted}]
    plan = openai_plan(messages, {"mode": "explicit"})
    assert strip_markers(plan["messages"], plan["markers"]) == messages
    assert len(plan["markers"]) == 2
    assert len(plan["write_markers"]) == 1


def test_anthropic_automatic_uses_final_block_and_rejects_conflicting_ttl():
    from yunshu_engine.prompt_caching import mark_anthropic
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

    req = AnthropicMessagesRequest(
        model="local",
        max_tokens=1,
        cache_control={"type": "ephemeral"},
        messages=[{"role": "user", "content": "hello"}],
    )
    plan = mark_anthropic(req)
    assert len(plan["markers"]) == 1
    req = AnthropicMessagesRequest(
        model="local",
        max_tokens=1,
        cache_control={"type": "ephemeral"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "hello",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="TTL"):
        mark_anthropic(req)


def test_processor_media_expansion_maps_only_complete_media_boundary():
    from yunshu_engine.prompt_caching import expanded_boundaries

    plain = [1, 2, 900, 3, 4, 5]
    expanded = [1, 2, 900, 900, 900, 900, 3, 4, 5]
    assert expanded_boundaries(
        plain, expanded, [(2, 300), (3, 300), (5, 300)], {900}
    ) == [(2, 300), (6, 300), (8, 300)]
    with pytest.raises(ValueError, match="processor"):
        expanded_boundaries(plain, [1, 2, 901, 3, 4, 5], [(5, 300)], {900})


def test_diagnostic_marker_preserves_template_trimming():
    from yunshu_engine.prompt_caching import trim_safe_shadow

    value = "hello  MARK"
    shadow = trim_safe_shadow(value, {"MARK": 300})

    def render(text):
        return "<s>" + text.strip() + "</s>"

    assert render(shadow).replace("MARK", "") == render("hello  ")


def test_moving_anthropic_breakpoint_has_twenty_block_lookback():
    from yunshu_engine.prompt_caching import mark_anthropic, strip_markers
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
    from yunshu_gateway.wire.parsers.anthropic_messages import (
        convert_messages as _convert_anthropic_messages,
    )

    messages = [{"role": "user", "content": f"block {i}"} for i in range(27)]
    messages[-1]["content"] = [
        {"type": "text", "text": "block 26", "cache_control": {"type": "ephemeral"}}
    ]
    req = AnthropicMessagesRequest(model="local", max_tokens=1, messages=messages)
    plan = mark_anthropic(req)
    assert len(plan["markers"]) == 27
    assert len(plan["write_markers"]) == 1
    converted, _ = _convert_anthropic_messages(
        req.messages, has_images=False, temp_files=[]
    )
    shadow = "".join("<u>" + m["content"] + "</u>" for m in converted)
    prompt = strip_markers(shadow, plan["markers"])
    tok = SeamTokenizer()
    resolved = rendered_boundaries(
        prompt, shadow, plan["markers"], tok, tok.encode(prompt), selection=plan
    )
    assert len(resolved["points"]) == 27
    assert len(resolved["writes"]) == 1
    assert resolved["lookup_points"] == [n for n, _ in resolved["points"]][-21:]


def test_openai_implicit_keeps_a_reusable_developer_head():
    from yunshu_engine.prompt_caching import openai_plan

    plan = openai_plan(
        [
            {"role": "developer", "content": "stable instructions"},
            {"role": "user", "content": "changing question"},
        ],
        {"mode": "implicit", "ttl": "30m"},
    )
    assert len(plan["write_markers"]) == 2


def test_chat_conversion_preserves_explicit_content_breakpoint():
    from yunshu_gateway.wire.parsers.openai_messages import (
        ChatMessage,
        extract_messages,
    )

    message = ChatMessage(
        role="user",
        content=[
            {
                "type": "text",
                "text": "stable",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            },
            {"type": "text", "text": "tail"},
        ],
    )
    converted = extract_messages([message])[0]["content"]
    assert isinstance(converted, list)
    assert converted[0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    from yunshu_engine.engine import Engine

    assert Engine._extract_text(converted) == "stable\ntail"


def test_processor_declared_image_delimiters_map_complete_endpoints():
    from yunshu_engine.prompt_caching import expanded_boundaries

    wrappers = {900: ((901,), (902,))}
    assert expanded_boundaries(
        [1, 900, 2], [1, 901, 900, 900, 902, 2], [(2, 300)], {900}, wrappers
    ) == [(5, 300)]
    # Two image placeholders have distinct full endpoints even when adjacent.
    assert expanded_boundaries(
        [900, 900, 2],
        [901, 900, 902, 901, 900, 900, 902, 2],
        [(1, 300), (2, 300)],
        {900},
        wrappers,
    ) == [(3, 300), (7, 300)]
    with pytest.raises(ValueError, match="end delimiter"):
        expanded_boundaries([900, 2], [901, 900, 903, 2], [(1, 300)], {900}, wrappers)
    with pytest.raises(ValueError, match="begin delimiter"):
        expanded_boundaries([900, 2], [903, 900, 902, 2], [(1, 300)], {900}, wrappers)


def test_cache_hints_align_without_changing_retention_or_failing_short_hints():
    from yunshu_engine.prompt_caching import align_prefill_plan

    plan = {
        "points": [(31, 300), (65, 300), (100, 3600), (199, 300)],
        "writes": [(65, 300), (100, 3600)],
        "lookup_points": [31, 65, 100, 199],
    }
    got = align_prefill_plan(plan, maximum=190)
    assert got["points"] == [(64, 3600), (128, 300)]
    assert got["writes"] == [(64, 3600)]
    assert got["lookup_points"] == [64, 128]
    assert plan["lookup_points"] == [31, 65, 100, 199]
    assert align_prefill_plan(plan, maximum=63)["writes"] == []
    assert align_prefill_plan(plan, maximum=190, minimum=70)["lookup_points"] == [128]


def test_anthropic_tool_list_end_is_always_a_write():
    # The tool list is the prefix different sessions of one client share (system text with a per-session
    # hash follows it), so it is a checkpoint even when the client marked nothing there.
    tools = [
        {"name": "a", "parameters": {"type": "object"}},
        {"name": "b", "parameters": {"type": "object"}},
    ]
    prompt = (
        '<tools>\n{"name": "a", "parameters": {"type": "object"}}\n'
        '{"name": "b", "parameters": {"type": "object"}}\n</tools><sys>hash-1</sys>'
    )
    marked = prompt + "MARK"
    tok = SeamTokenizer()
    plan = {"write_markers": {"MARK"}, "write_tools": set()}
    out = rendered_boundaries(
        prompt,
        marked,
        {"MARK": 300},
        tok,
        tok.encode(prompt),
        tools=tools,
        tool_controls={0: 300, 1: 300},
        selection=plan,
    )
    end_b = prompt.index("\n</tools>")
    assert (end_b, 300) in out["writes"]
    assert (prompt.index('\n{"name": "b"'), 300) not in out["writes"]


def test_anthropic_prompt_tail_is_a_write_for_text_requests():
    from types import SimpleNamespace

    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._tokenizer = SimpleNamespace(encode=lambda *a, **k: list(range(100)))
    eng._apply_vlm_template_with_cache = lambda *a, **k: "prompt"
    eng._format_prompt = lambda *a, **k: "prompt"
    eng._apc_backend = SimpleNamespace(prefill_alignment=0, exact_cache_guard_tokens=1)
    import yunshu_engine.prompt_caching as pc

    orig = pc.rendered_boundaries
    pc.rendered_boundaries = lambda *a, **k: {
        "points": [(40, 300)],
        "writes": [(40, 300)],
        "lookup_points": [40],
    }
    try:
        plan = dict(markers={"MARK": 300}, tools={}, messages=[], write_markers=set())
        out = eng._resolve_prompt_cache_plan(
            plan, [{"role": "user", "content": "x"}], list(range(100)), None, False, {}
        )
    finally:
        pc.rendered_boundaries = orig
    assert (99, 300) in out["writes"] and 99 in out["lookup_points"]
    assert (40, 300) in out["writes"]


def test_token_counter_messages_never_reach_the_prompt_when_cache_control_is_active():
    # Claude Code 2.1.285 appends a '<total_tokens>N tokens left</total_tokens>' system message per turn.
    # mark_anthropic put a cache marker on it, the counter filter then missed it, and the gateway hoisted
    # every counter into the system prompt: the prompt diverged at the system end on every turn.
    from yunshu_engine.prompt_caching import mark_anthropic
    from yunshu_gateway.wire.anthropic_dialect import (
        drop_token_counters as _drop_token_counters,
    )
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
    from yunshu_gateway.wire.parsers.anthropic_messages import (
        convert_messages as _convert_anthropic_messages,
    )

    req = AnthropicMessagesRequest(
        model="local",
        max_tokens=1,
        system=[{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "system",
                "content": "<total_tokens>100 tokens left</total_tokens>",
            },
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "<total_tokens>90 tokens left</total_tokens>",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    )
    _drop_token_counters(req)
    mark_anthropic(req)
    converted, _ = _convert_anthropic_messages(
        req.messages, has_images=False, temp_files=[]
    )
    assert [m["role"] for m in converted] == ["user"]


def test_breakpoint_on_an_image_only_tool_result_is_accepted():
    """Claude Code marks a screenshot tool result (content: one image) with cache_control. The
    Anthropic API accepts it; Yunshu answered 400 (agentcompat replay cc_image, 0.1.6 sweep)."""
    from yunshu_engine.prompt_caching import mark_anthropic
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    req = AnthropicMessagesRequest(
        model="local",
        max_tokens=1,
        messages=[
            {"role": "user", "content": "look"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "shot", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": png,
                                },
                            }
                        ],
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    )
    mark_anthropic(req)  # no ValueError
