"""A picture sent over the realtime socket reaches a vision model (B-082 M22: the cascade kept text only)."""

from __future__ import annotations

from yunshu_gateway.realtime.session import ConversationItem, RealtimeSession

URL = "data:image/png;base64,AAAA"


def _session():
    s = RealtimeSession.__new__(RealtimeSession)
    item = ConversationItem(
        item_id="i",
        item_type="message",
        role="user",
        content=[
            {"type": "input_image", "image_url": URL},
            {"type": "input_text", "text": "what is this"},
        ],
    )

    class _Conversation:
        items = [item]

    s.conversation = _Conversation()
    s.session = None
    return s


def test_a_vision_model_gets_the_picture():
    (m,) = _session()._build_messages(images=True)
    assert m["content"] == [
        {"type": "image_url", "image_url": {"url": URL}},
        {"type": "text", "text": "what is this"},
    ]


def test_a_text_model_gets_the_words_only():
    (m,) = _session()._build_messages()
    assert m["content"] == "what is this"
