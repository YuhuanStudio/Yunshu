"""yunshu_verify.gpuq.Gpuq job reads reach the archive (review 9)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import gpuq  # noqa: E402


def test_job_reads_an_archived_record_when_the_live_file_is_gone(tmp_path):
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "old.json").write_text(
        json.dumps({"id": "old", "state": "done", "rc": 0})
    )
    (tmp_path / "live.json").write_text(
        json.dumps({"id": "live", "state": "done", "rc": 0})
    )
    q = gpuq.Gpuq(binary="true", jobs_dir=tmp_path)
    assert q.job("old").d["id"] == "old" and q.resolve("old").terminal
    assert q.job("live").d["id"] == "live"
