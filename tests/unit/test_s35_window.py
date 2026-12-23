"""SPEC-35 driver helpers (CPU only): arm → server layout, cell routing, wav tiling."""

import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import s35_window as w  # noqa: E402


def test_arm_servers_layouts(tmp_path):
    y = w.arm_servers("yunshu", 100, tmp_path)
    assert [s["name"] for s in y] == ["main"] and "YUNSHU_AUX_SLICE_MS=40" in y[0][
        "sets"
    ]
    a = w.arm_servers("yunshu_ane", 100, tmp_path)
    assert any("rerank=ane" in x for x in a[0]["sets"])
    s = w.arm_servers("separate", 100, tmp_path)
    assert [x["port"] for x in s] == [100, 101] and s[1]["sets"] == [
        "YUNSHU_AUX_SLICE_MS=0"
    ]
    assert w.arm_servers("omlx", 100, tmp_path)[0]["kind"] == "omlx"


def test_route_for():
    assert w.route_for("separate", "embed", {"main": 1, "aux": 2}) == 2
    assert w.route_for("separate", "none", {"main": 1, "aux": 2}) == 1
    assert w.route_for("omlx", "embed", {"main": 1}) == 1


def test_wav_tiling(tmp_path):
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(1000)
        o.writeframes(b"\x00\x00" * 6000)  # 6 s
    assert w.repeats(6000, 1000, 70.0) == 12
    with wave.open(io.BytesIO(w.wav_of(p, 10.0))) as r:
        assert r.getnframes() == 6000 * 2  # round(10/6) = 2 repeats
