"""jobest: a verify run asks for the same history once per job; the stored run files are parsed once, not once per ask."""

import json
import pathlib

import pytest

from yunshu_verify import jobest


def _store(root, n):
    for i in range(n):
        d = root / "ab" / f"run{i:05d}"
        d.mkdir(parents=True)
        jobs = {}
        for k in range(3):
            key = f"identity.{k}"
            jobs[key] = {"final": True, "complete": True, "gpu_s": 100.0 + k, "job": f"j{i}_{k}"}
            (d / f"{key}.spec.json").write_text(json.dumps({"model": "m", "arms": [{"cells": ["a", "b"]}]}))
        (d / "state.json").write_text(json.dumps({"jobs": jobs}))
        ev = [{"t": "session", "model": "m", "status": "done", "load_s": 20.0}, {"t": "cell", "model": "m", "status": "PASS", "cell_id": "a", "wall_s": 3.0}]
        (d / "x.events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))


@pytest.mark.parametrize("n", [20, 80, 320])
def test_repeated_asks_read_no_files(tmp_path, monkeypatch, n):
    getattr(jobest, "_cache", {}).clear()
    _store(tmp_path, n)
    reads = [0]
    real = pathlib.Path.read_text

    def counting(self, *a, **k):
        reads[0] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", counting)
    first = (jobest.job_history(tmp_path, "m", limit=10_000), jobest.history(tmp_path, "m", limit=10_000))
    assert len(first[0]) == 1 and len(first[1]["loads"]) == n
    reads[0] = 0
    for _ in range(5):  # five more jobs of the same run ask again
        again = (jobest.job_history(tmp_path, "m", limit=10_000), jobest.history(tmp_path, "m", limit=10_000))
        assert again == first
    assert reads[0] == 0  # old: 5 * (4n + n) reads
    f = next((tmp_path / "ab").glob("run00000/state.json"))
    f.write_text(json.dumps({"jobs": {}}))  # a changed file is re-read
    assert sum(len(v) for v in jobest.job_history(tmp_path, "m", limit=10_000).values()) == 3 * (n - 1)
