"""Gemini grounding segments count bytes from the start of their part, as the API defines them."""

from __future__ import annotations

from yunshu_gateway import gemini_tools


def test_grounding_offsets_are_bytes_within_their_part():
    answer = "台北今天晴 [1]。"
    resp = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": answer,
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://example.com",
                                "start_index": answer.index("[1]"),
                                "end_index": answer.index("[1]") + 3,
                            }
                        ],
                    }
                ],
            }
        ]
    }
    parts, grounding, _ = gemini_tools.gemini_parts(resp)
    seg = grounding["groundingSupports"][0]["segment"]
    raw = parts[seg.get("partIndex", 0)]["text"].encode()
    assert raw[seg["startIndex"] : seg["endIndex"]].decode() == "[1]"
