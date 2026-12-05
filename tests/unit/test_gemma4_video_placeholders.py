"""m3sweep 12-05: Gemma 4's processor dropped a sourceless {"type": "video"} part from the rendered prompt."""

import sys
import types

import pytest

from yunshu_engine import upstream_fixes


def _fake_processing(monkeypatch, drop_text=False):
    calls = []

    class Gemma4Processor:
        video_token = "<|video|>"

        def apply_chat_template(self, messages, **kwargs):
            # like upstream: text parts render in order, sourceless video parts vanish
            calls.append((messages, kwargs))
            out = []
            for m in messages:
                out.append(f"<{m['role']}>")
                for p in (
                    m["content"] if isinstance(m["content"], list) else [m["content"]]
                ):
                    if (
                        isinstance(p, dict)
                        and p.get("type") == "text"
                        and not drop_text
                    ):
                        out.append(p["text"])
                    elif isinstance(p, str):
                        out.append(p)
            return "".join(out)

    mod = types.SimpleNamespace(Gemma4Processor=Gemma4Processor)
    pkg = types.ModuleType("mlx_vlm.models.gemma4")
    pkg.processing_gemma4 = mod
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma4", pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma4.processing_gemma4", mod)
    monkeypatch.setattr(upstream_fixes, "_installed", set())
    return Gemma4Processor, calls


def test_each_video_part_renders_one_token_in_place_across_turns(monkeypatch):
    cls, calls = _fake_processing(monkeypatch)
    try:
        assert upstream_fixes.install_for("gemma4") == ["gemma4.video"]
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": "what colour?"},
                ],
            },
            {"role": "assistant", "content": "red"},
            {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
        ]
        out = cls().apply_chat_template(msgs, tokenize=False)
        assert out == "<user><|video|>what colour?<assistant>red<user>and now?"
        assert out.count("<|video|>") == 1
        # no video part, or a tokenizing call: the original runs untouched
        assert (
            cls().apply_chat_template(msgs[1:], tokenize=False)
            == "<assistant>red<user>and now?"
        )
        cls().apply_chat_template(msgs, tokenize=True)
        assert calls[-1][0] is msgs
        assert upstream_fixes.install_for("qwen3_5") == []
    finally:
        upstream_fixes.uninstall()


def test_a_template_that_drops_the_marker_fails_loudly(monkeypatch):
    cls, _ = _fake_processing(monkeypatch, drop_text=True)
    try:
        upstream_fixes.install_for("gemma4")
        with pytest.raises(ValueError, match="video placeholders"):
            cls().apply_chat_template(
                [{"role": "user", "content": [{"type": "video"}]}], tokenize=False
            )
    finally:
        upstream_fixes.uninstall()
