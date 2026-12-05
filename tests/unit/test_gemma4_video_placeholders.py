"""m3sweep 12-05: Gemma 4's processor dropped a sourceless {"type": "video"} part from the rendered prompt."""

import sys
import types

from yunshu_engine import upstream_fixes


def _fake_processing(monkeypatch):
    calls = []

    class Gemma4Processor:
        def _extract_media_from_messages(self, messages):
            n = sum(
                1
                for m in messages
                for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "video"
            )
            srcs = [
                p["video"] for m in messages for p in m["content"] if p.get("video")
            ]
            return [], [], srcs, {"images": 0, "audio": 0, "videos": n}

        def apply_chat_template(self, messages, **kwargs):
            calls.append(kwargs)
            return "ok"

    mod = types.SimpleNamespace(Gemma4Processor=Gemma4Processor)
    pkg = types.ModuleType("mlx_vlm.models.gemma4")
    pkg.processing_gemma4 = mod
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma4", pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma4.processing_gemma4", mod)
    monkeypatch.setattr(upstream_fixes, "_installed", set())
    return Gemma4Processor, calls


def test_sourceless_video_parts_get_placeholder_sources(monkeypatch):
    cls, calls = _fake_processing(monkeypatch)
    try:
        assert upstream_fixes.install_for("gemma4") == ["gemma4.video"]
        proc = cls()
        msgs = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "x"}, {"type": "video"}],
            }
        ]
        proc.apply_chat_template(msgs, tokenize=False)
        assert calls[-1]["videos"] == [""]
        # a tokenizing call or one naming its videos is left alone
        proc.apply_chat_template(msgs, tokenize=True)
        assert "videos" not in calls[-1]
        proc.apply_chat_template(msgs, tokenize=False, videos=["a.mp4"])
        assert calls[-1]["videos"] == ["a.mp4"]
        # no video part: nothing added
        proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        )
        assert "videos" not in calls[-1]
        assert upstream_fixes.install_for("qwen3_5") == []
    finally:
        upstream_fixes.uninstall()
