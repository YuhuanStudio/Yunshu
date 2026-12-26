"""The comparison's summary, without a server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))


def test_the_summary_counts_the_bad_replies():
    import drama_int4_compare as c

    row = {"rtf": 0.3, "first_audio_ms": 500, "audio_s": 2.0}
    out = c.summary([{**row, "cer": 0.0}, {**row, "cer": 0.2}])
    assert (
        out["over_10pct"] == 1
        and out["cer_mean"] == 0.1
        and out["audio_s_total"] == 4.0
    )
