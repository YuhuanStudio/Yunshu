"""The quantization probe compares every copy with the original's picture of the same prompt."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_compare(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_zimage_quant as quant

    for i in range(len(quant.PROMPTS)):
        Image.new("RGB", (4, 4), (0, 0, 0)).save(tmp_path / f"bf16-{i}.png")
        Image.new("RGB", (4, 4), (3, 0, 0)).save(tmp_path / f"q8-{i}.png")
    assert quant.compare(tmp_path)["q8"]["mean"] == 1.0
