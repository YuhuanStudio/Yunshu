import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_spec67_paths import same_reply  # noqa: E402


def test_same_reply_needs_the_same_opening_and_a_reply():
    assert same_reply("zebra-4711", " zebra-4711 ")
    assert same_reply(
        "The code is zebra-4711, as planted.", "The code is zebra-4711, as planteD"
    )
    assert not same_reply("zebra-4711", "zebra-4712")
    assert not same_reply("", "")
