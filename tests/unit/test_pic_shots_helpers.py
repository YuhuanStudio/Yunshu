"""The helpers of ``scripts/research/pic_slice0_shots.py``: the mask really is a hole, and a change outside it shows."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "pic_slice0_shots", ROOT / "scripts" / "research" / "pic_slice0_shots.py"
)
shots = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shots)


def test_the_mask_is_a_hole_and_a_change_outside_it_is_seen():
    mask = shots.hole_mask(64)
    alpha = Image.open(io.BytesIO(mask)).getchannel("A")
    assert alpha.getpixel((0, 0)) == 255 and alpha.getpixel((48, 48)) == 0
    grey = Image.new("RGB", (64, 64), (100, 100, 100))
    inside, outside = grey.copy(), grey.copy()
    inside.putpixel((48, 48), (0, 0, 0))
    outside.putpixel((1, 1), (0, 0, 0))
    before = shots.png(grey)
    assert shots.kept_unchanged(before, shots.png(inside), mask)
    assert not shots.kept_unchanged(before, shots.png(outside), mask)
    assert Image.open(io.BytesIO(shots.line_drawing(128))).getbbox()


def test_img2img_probe_varies_seed_and_strength(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_img2img_probe as probe

    assert [s for _, _, s in probe.SHOTS] == [None, 1.0]
    assert len({name for name, _, _ in probe.SHOTS}) == len(probe.SHOTS)


def test_the_speed_measurement_does_not_count_its_warmup(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_zimage_speed as speed

    calls = []
    out = speed.measure(lambda n, seed: calls.append((n, seed)), reps=2, steps=(4, 8))
    assert set(out) == {"4", "8"}
    assert calls == [(4, 1), (4, 11), (4, 12), (8, 11), (8, 12)]


def test_slice1_plan(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_slice1_shots as s1

    base = [s["name"] for s in s1.plan(False, "a")]
    turbo = [s["name"] for s in s1.plan(True, "a")]
    assert "4-controlnet" in base and "4-controlnet" not in turbo
    for names in (base, turbo):
        assert names.index("5-lora-off") < names.index("7-lora-off-again")


def test_parity_compare_sees_one_pixel(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_qwen_parity as parity

    for arm in ("yunshu", "mflux"):
        (tmp_path / arm).mkdir()
        for i, case in enumerate(parity.CASES):
            Image.new("RGB", (8, 8), (i, 0, 0)).save(tmp_path / arm / f"{case}.png")
    assert parity.compare(tmp_path) == 0
    off = Image.open(tmp_path / "mflux" / "mask.png")
    off.putpixel((0, 0), (200, 0, 0))
    off.save(tmp_path / "mflux" / "mask.png")
    assert parity.compare(tmp_path) == 1


def test_precision_probe_measures_a_difference(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    import pic_zimage_precision as precision

    def png(color):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color).save(buf, "PNG")
        return buf.getvalue()

    assert precision.apart(png((0, 0, 0)), png((0, 0, 0))) == (0, 0.0)
    assert precision.apart(png((0, 0, 0)), png((30, 0, 0))) == (30, 10.0)
