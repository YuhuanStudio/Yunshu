"""(MED): the OpenAI bare-STRING image_url variant 500'd on the inference path.

A client may send {"type":"image_url","image_url":"https://…"} (a bare string, not the
{"url":…} object). The engine's _extract_images does part["image_url"].get("url") →
AttributeError → opaque 500. coerced this only in _check_has_media (the SSRF pre-check),
NOT in normalize_image_part on the path that actually feeds the engine. Now the gateway
normalizes the bare string to the canonical object, and the engine extraction guards against
a non-dict image_url defensively.
"""

from __future__ import annotations

import pytest

from yunshu_gateway.wire.parsers.openai_messages import normalize_image_part


def test_bare_string_image_url_coerced_to_object():
    part = {"type": "image_url", "image_url": "https://example.com/cat.png"}
    out = normalize_image_part(part)
    assert isinstance(out["image_url"], dict)
    assert out["image_url"]["url"] == "https://example.com/cat.png"
    assert out["type"] == "image_url"


def test_object_form_image_url_unchanged():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
    out = normalize_image_part(part)
    assert out["image_url"] == {"url": "https://example.com/x.png"}


def test_every_image_url_of_the_request_is_screened():
    """The media pre-check answers "has an image" and screens the URLs on the way — so it has to
    look at all of them. It returned at the first image part instead: a request whose *second*
    image pointed at a private host passed the check the route advertises and reached the
    downloader with that URL."""
    from fastapi import HTTPException

    from yunshu_gateway.routers._chat_shared import messages_have_images

    def one(*urls):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": u}} for u in urls
                ],
            }
        ]

    assert messages_have_images(one("https://example.com/a.png")) is True
    assert (
        messages_have_images(one("https://example.com/a.png", "https://e/b.png"))
        is True
    )
    with pytest.raises(HTTPException) as last:
        messages_have_images(
            one("https://example.com/a.png", "http://127.0.0.1/secret")
        )
    assert last.value.status_code == 400 and "SSRF" in last.value.detail
    # the first one screened is the case that always worked: it must not change
    with pytest.raises(HTTPException) as first:
        messages_have_images(
            one("http://127.0.0.1/secret", "https://example.com/a.png")
        )
    assert first.value.status_code == 400 and "SSRF" in first.value.detail


def test_a_private_image_in_a_later_message_is_screened_too():
    """Same, across messages: a public image in the first and a private one in the second."""
    from fastapi import HTTPException

    from yunshu_gateway.routers._chat_shared import messages_have_images

    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://e/a.png"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://169.254.169.254/"}}
            ],
        },
    ]
    with pytest.raises(HTTPException) as got:
        messages_have_images(messages)
    assert got.value.status_code == 400 and "SSRF" in got.value.detail


def test_image_and_image_data_types_still_normalized():
    # the pre-existing behavior must be preserved
    assert (
        normalize_image_part({"type": "image", "url": "https://e/x.png"})["image_url"][
            "url"
        ]
        == "https://e/x.png"
    )
    assert (
        "abc"
        in normalize_image_part({"type": "image_data", "data": "abc"})["image_url"][
            "url"
        ]
    )
