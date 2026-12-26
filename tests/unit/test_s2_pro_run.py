"""The S2 Pro script's own arithmetic, without a server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))


def test_the_seconds_of_a_wav():
    import s2_pro_run
    from drama3_run import wav_bytes

    assert s2_pro_run.seconds_of(wav_bytes(b"\0\0" * 8000, 16000)) == 0.5
