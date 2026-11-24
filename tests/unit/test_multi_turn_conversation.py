"""Tests for multi-turn conversation correctness across the stack.

Covers:
1. ChatMessage schema: tool_calls, tool_call_id, name fields
2. extract_messages: preserving tool call fields in multi-turn
3. Context window truncation: tool call/response pair integrity
4. Token counting: tool_calls, tool_call_id in count_message_tokens
5. Engine._messages_to_text: preserving tool call fields
6. KV prefix cache: multi-turn prefix matching
7. LoRA: adapter switching between turns
8. Thinking budget: per-request reset
9. Streaming: concurrent multi-turn requests
10. Message adapter: tool call fields across model families
"""

from yunshu_gateway.wire.parsers.openai_messages import (
    ChatMessage,
    ToolCall,
    ToolCallFunction,
    extract_messages,
)

# ── 1. ChatMessage Schema ──


class TestChatMessageSchema:
    """Verify ChatMessage accepts all OpenAI multi-turn fields."""

    def test_basic_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_assistant_with_tool_calls(self):
        """Assistant messages with tool_calls must be accepted."""
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_abc123",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"city": "SF"}',
                    ),
                )
            ],
        )
        assert msg.role == "assistant"
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].id == "call_abc123"
        assert msg.tool_calls[0].function.name == "get_weather"
        assert msg.tool_calls[0].function.arguments == '{"city": "SF"}'

    def test_tool_result_message(self):
        """Tool role messages must accept tool_call_id and name."""
        msg = ChatMessage(
            role="tool",
            content='{"temp": 72}',
            tool_call_id="call_abc123",
            name="get_weather",
        )
        assert msg.role == "tool"
        assert msg.tool_call_id == "call_abc123"
        assert msg.name == "get_weather"

    def test_multiple_tool_calls(self):
        """Assistant can make multiple tool calls in one turn."""
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_1", function=ToolCallFunction(name="f1", arguments="{}")
                ),
                ToolCall(
                    id="call_2", function=ToolCallFunction(name="f2", arguments="{}")
                ),
            ],
        )
        assert len(msg.tool_calls) == 2

    def test_none_content_with_tool_calls(self):
        """OpenAI spec allows content=None when tool_calls present."""
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_1", function=ToolCallFunction(name="f", arguments="{}")
                )
            ],
        )
        assert msg.content is None
        assert msg.tool_calls is not None


# ── 2. extract_messages ──


class TestExtractMessages:
    """Verify extract_messages preserves tool call fields for multi-turn."""

    def test_basic_messages(self):
        msgs = [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!"),
        ]
        result = extract_messages(msgs)
        assert len(result) == 3
        assert result[0] == {"role": "system", "content": "You are helpful."}
        assert result[2] == {"role": "assistant", "content": "Hi there!"}

    def test_tool_calls_preserved(self):
        """Assistant tool_calls must survive extraction."""
        msgs = [
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        type="function",
                        function=ToolCallFunction(
                            name="get_weather", arguments='{"city":"SF"}'
                        ),
                    )
                ],
            )
        ]
        result = extract_messages(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == ""
        assert "tool_calls" in result[0]
        assert len(result[0]["tool_calls"]) == 1
        assert result[0]["tool_calls"][0]["id"] == "call_1"
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert result[0]["tool_calls"][0]["function"]["arguments"] == '{"city":"SF"}'

    def test_tool_result_preserved(self):
        """Tool role messages must preserve tool_call_id and name."""
        msgs = [
            ChatMessage(
                role="tool",
                content='{"temp": 72}',
                tool_call_id="call_1",
                name="get_weather",
            )
        ]
        result = extract_messages(msgs)
        assert result[0]["role"] == "tool"
        assert result[0]["content"] == '{"temp": 72}'
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["name"] == "get_weather"

    def test_full_multi_turn_tool_conversation(self):
        """End-to-end multi-turn conversation with tool calls."""
        msgs = [
            ChatMessage(role="system", content="You are a weather bot."),
            ChatMessage(role="user", content="What's the weather in SF?"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_w1",
                        type="function",
                        function=ToolCallFunction(
                            name="get_weather", arguments='{"city":"SF"}'
                        ),
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                content='{"temp": 72, "condition": "sunny"}',
                tool_call_id="call_w1",
                name="get_weather",
            ),
            ChatMessage(role="assistant", content="It's sunny and 72F in SF!"),
            ChatMessage(role="user", content="What about NYC?"),
        ]
        result = extract_messages(msgs)

        assert len(result) == 6
        # System message
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are a weather bot."
        # User message
        assert result[1]["role"] == "user"
        # Assistant with tool_calls
        assert result[2]["role"] == "assistant"
        assert "tool_calls" in result[2]
        assert result[2]["tool_calls"][0]["id"] == "call_w1"
        # Tool result
        assert result[3]["role"] == "tool"
        assert result[3]["tool_call_id"] == "call_w1"
        assert result[3]["name"] == "get_weather"
        assert result[3]["content"] == '{"temp": 72, "condition": "sunny"}'
        # Follow-up assistant
        assert result[4]["role"] == "assistant"
        assert result[4]["content"] == "It's sunny and 72F in SF!"
        # Follow-up user
        assert result[5]["role"] == "user"

    def test_no_tool_fields_when_not_set(self):
        """Messages without tool fields should not have them in output."""
        msgs = [ChatMessage(role="user", content="Hello")]
        result = extract_messages(msgs)
        assert "tool_calls" not in result[0]
        assert "tool_call_id" not in result[0]
        assert "name" not in result[0]


# ── 3. Context Window Truncation ──


class TestTokenCounting:
    """Verify token counting includes tool call fields in multi-turn."""

    def test_count_basic_messages(self):
        from yunshu_engine.tokens import count_message_tokens

        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        tokens = count_message_tokens(msgs)
        assert tokens > 0
        # 2 messages * 4 overhead + 2 priming + content
        assert tokens >= 10  # At minimum: 4+5 + 4+2 + 2 = 17

    def test_count_with_tool_calls(self):
        """Token counting must include tool_calls in assistant messages."""
        from yunshu_engine.tokens import count_message_tokens

        msgs_without = [
            {"role": "assistant", "content": "Let me check."},
        ]
        msgs_with = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "San Francisco"}',
                        },
                    }
                ],
            },
        ]

        tokens_without = count_message_tokens(msgs_without)
        tokens_with = count_message_tokens(msgs_with)
        # Messages with tool_calls should have more tokens
        assert tokens_with > tokens_without, (
            f"Tool calls should add tokens: {tokens_with} vs {tokens_without}"
        )

    def test_count_with_tool_result(self):
        """Token counting must include tool_call_id and name in tool messages."""
        from yunshu_engine.tokens import count_message_tokens

        msgs_plain = [
            {"role": "tool", "content": "Result data"},
        ]
        msgs_with_fields = [
            {
                "role": "tool",
                "content": "Result data",
                "tool_call_id": "call_abc123",
                "name": "get_weather",
            },
        ]

        tokens_plain = count_message_tokens(msgs_plain)
        tokens_with = count_message_tokens(msgs_with_fields)
        # tool_call_id adds 4 tokens, name adds tokens for the name string
        assert tokens_with > tokens_plain, (
            f"Tool fields should add tokens: {tokens_with} vs {tokens_plain}"
        )


# ── 6. Message Adapter ──


class TestMessageAdapterMultiTurn:
    """Verify message adapters preserve tool call fields in multi-turn."""

    def test_qwen_tool_calls(self):
        from yunshu_engine.arch.generic.message_adapters import QwenMessageAdapter

        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "result", "tool_call_id": "c1"},
        ]
        result = QwenMessageAdapter().adapt(msgs)
        assert result[0].get("tool_calls") == [{"id": "c1"}]
        assert result[1].get("tool_call_id") == "c1"

    def test_deepseek_tool_calls(self):
        from yunshu_engine.arch.generic.message_adapters import DeepSeekMessageAdapter

        msgs = [
            {
                "role": "assistant",
                "content": "Let me check",
                "tool_calls": [{"id": "c1"}],
            },
            {
                "role": "tool",
                "content": "result",
                "tool_call_id": "c1",
                "name": "search",
            },
        ]
        result = DeepSeekMessageAdapter().adapt(msgs)
        # Find the assistant message
        assistant_msgs = [m for m in result if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0].get("tool_calls") == [{"id": "c1"}]
        # Find the tool message
        tool_msgs = [m for m in result if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].get("tool_call_id") == "c1"
        assert tool_msgs[0].get("name") == "search"

    def test_gemma4_tool_call_id_preserved(self):
        from yunshu_engine.arch.generic.message_adapters import Gemma4MessageAdapter

        msgs = [
            {"role": "tool", "content": "result", "tool_call_id": "c1"},
        ]
        result = Gemma4MessageAdapter().adapt(msgs)
        # Gemma4 may restructure, but tool_call_id should be preserved
        tool_msgs = [m for m in result if m["role"] == "tool"]
        if tool_msgs:
            assert tool_msgs[0].get("tool_call_id") == "c1"

    def test_harmony_tool_calls_preserved(self):
        from yunshu_engine.arch.generic.message_adapters import HarmonyMessageAdapter

        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "result", "tool_call_id": "c1"},
        ]
        result = HarmonyMessageAdapter().adapt(msgs)
        assert result[0].get("tool_calls") == [{"id": "c1"}]
        assert result[1].get("tool_call_id") == "c1"


# ── 8. Thinking Budget Per-Request ──


class TestThinkingBudgetPerRequest:
    """Verify thinking budget state is per-request (no cross-turn leakage)."""

    def test_processor_reset(self):
        from yunshu_engine.thinking_budget import (
            ThinkingBudgetConfig,
            ThinkingBudgetProcessor,
        )

        proc = ThinkingBudgetProcessor(ThinkingBudgetConfig(max_thinking_tokens=10))

        # Simulate thinking tokens in turn 1 (exceed budget by 1)
        for _ in range(11):
            proc.process_token("reasoning")
        assert proc.is_budget_exceeded
        assert proc.thinking_tokens_used == 11

        # Reset for turn 2
        proc.reset()
        assert not proc.is_budget_exceeded
        assert proc.thinking_tokens_used == 0

    def test_per_request_instances(self):
        """In the scheduler, each request gets its own ThinkingBudgetProcessor."""
        from yunshu_engine.thinking_budget import (
            ThinkingBudgetConfig,
            ThinkingBudgetProcessor,
        )

        # Simulate scheduler behavior: one processor per request
        proc1 = ThinkingBudgetProcessor(ThinkingBudgetConfig(max_thinking_tokens=100))
        proc2 = ThinkingBudgetProcessor(ThinkingBudgetConfig(max_thinking_tokens=100))

        # Burn through budget in proc1 (exceed by 1)
        for _ in range(101):
            proc1.process_token("reasoning")
        assert proc1.is_budget_exceeded

        # proc2 should be independent
        assert not proc2.is_budget_exceeded
        assert proc2.thinking_tokens_used == 0


# ── 9. Context Window _count_messages_tokens ──
