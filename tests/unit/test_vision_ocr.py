"""Apple Vision OCR backend: protocol with a fake helper, typed unavailability, and the OCR engine's placement (no Vision run)."""

from __future__ import annotations

import asyncio
import stat
import sys
import textwrap

import pytest

from yunshu_engine import vision_ocr


def _fake_helper(tmp_path):
    exe = tmp_path / "fake_vision"
    exe.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, sys
            for line in sys.stdin:
                d = json.loads(line)
                if d["path"].endswith("bad.png"):
                    print(json.dumps({{"error": "recognize failed"}}), flush=True)
                else:
                    print(json.dumps({{"ms": 12.5, "text": "hello " + str(d["lang"]), "lines": 1}}), flush=True)
            """
        )
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def test_recognize_protocol_and_language_mapping(tmp_path):
    v = vision_ocr.VisionOcr(binary=_fake_helper(tmp_path))
    try:
        assert v.recognize("a.png", "en") == (12.5, "hello en-US")
        assert v.recognize("a.png") == (12.5, "hello None")
        with pytest.raises(RuntimeError, match="recognize failed"):
            v.recognize("bad.png")
    finally:
        v.close()
    with pytest.raises(vision_ocr.VisionUnavailableError):
        v.recognize("a.png")


def test_unavailable_is_typed(monkeypatch):
    monkeypatch.setattr(vision_ocr, "available", lambda: False)
    with pytest.raises(vision_ocr.VisionUnavailableError):
        vision_ocr.build()


def _engine(monkeypatch, tmp_path, placement):
    from yunshu_engine.ocr_engine import OCREngine

    monkeypatch.setenv("YUNSHU_AUX_PLACEMENT", placement)
    monkeypatch.setattr(vision_ocr, "available", lambda: True)
    monkeypatch.setattr(vision_ocr, "build", lambda cache=None: _fake_helper(tmp_path))
    return OCREngine("/models/glm-ocr")


def test_ocr_engine_vision_placement_serves_text_without_loading_the_checkpoint(
    monkeypatch, tmp_path
):
    eng = _engine(monkeypatch, tmp_path, "ocr=ane")
    assert eng.placement.device == "ane" and eng.placement.honoured

    async def go():
        await eng.start()
        try:
            assert eng.is_loaded and eng._vlm is None
            out = await eng.extract_text("a.png", language="en")
            with pytest.raises(ValueError, match="plain text"):
                await eng.extract_text("a.png", task="table")
            return out
        finally:
            await eng.stop()

    out = asyncio.run(go())
    assert (
        out["text"] == "hello en-US"
        and out["backend"] == "apple-vision"
        and out["completion_tokens"] == 0
    )
    assert not eng.is_loaded


def test_ocr_engine_without_vision_refuses_with_a_typed_reason(monkeypatch):
    from yunshu_engine.ocr_engine import OCREngine

    monkeypatch.setenv("YUNSHU_AUX_PLACEMENT", "ocr=ane")
    monkeypatch.setattr(vision_ocr, "available", lambda: False)
    eng = OCREngine("/models/glm-ocr")
    assert (
        eng.placement.device == "gpu"
        and eng.placement.reason == "engine_has_no_ane_backend"
    )
