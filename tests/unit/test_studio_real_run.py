"""The pure helpers of scripts/research/studio_real_run.py (no server, no GPU)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "studio_real_run",
    Path(__file__).resolve().parents[2] / "scripts/research/studio_real_run.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_models_by_kind_groups_ids_by_lowercase_kind():
    s = {
        "models": [
            {"id": "a", "kind": "TTS"},
            {"id": "b", "kind": "tts"},
            {"id": "c", "kind": "asr"},
        ]
    }
    assert m.models_by_kind(s) == {"tts": ["a", "b"], "asr": ["c"]}


def test_parse_sse_reads_payloads_and_done():
    ev = m.parse_sse('data: {"step": 1}\n\ndata: [DONE]\n\n')
    assert ev == [{"step": 1}, "[DONE]"]


def test_png_size_reads_a_png_and_rejects_other_bytes():
    png = m.text_png("hi", 40, 20)
    assert m.png_size(png) == (40, 20)
    assert m.png_size(b"nope") is None
