"""scripts/research/vlm_dense_identity.py: the pure parts (the generated image, the two-arm comparison)."""

import base64
import importlib.util
import struct
import zlib
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "vlm_dense_identity",
    Path(__file__).resolve().parents[2] / "scripts/research/vlm_dense_identity.py",
)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_the_generated_png_is_a_valid_png_of_the_stated_size():
    url = tool.png_data_url(16)
    raw = base64.b64decode(url.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    assert (width, height) == (16, 16)
    idat = raw[raw.index(b"IDAT") + 4 : raw.index(b"IEND") - 8]
    assert len(zlib.decompress(idat)) == 16 * (1 + 16 * 3)


def _reply(text, lp):
    return {"text": text, "tokens": len(lp), "logprobs": lp, "finish": "stop"}


def test_compare_passes_identical_arms_and_fails_a_text_or_logprob_difference():
    a = {"layer": "not applicable", "replies": {"k": _reply("hi", [-0.1, -0.2])}}
    assert tool.compare(
        a, {"layer": "engaged", "replies": {"k": _reply("hi", [-0.1, -0.2000001])}}
    )[0]
    assert not tool.compare(
        a, {"layer": "engaged", "replies": {"k": _reply("ho", [-0.1, -0.2])}}
    )[0]
    assert not tool.compare(
        a, {"layer": "engaged", "replies": {"k": _reply("hi", [-0.1, -0.3])}}
    )[0]
    assert not tool.compare(a, {"layer": "engaged", "replies": {}})[0]
