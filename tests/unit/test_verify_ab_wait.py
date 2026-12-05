"""ab-wait resumes a chunk-paused run (review 15)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def test_ab_wait_resumes_a_chunk_paused_run_instead_of_reporting_infra(
    tmp_path, monkeypatch
):
    # review 15: a --chunk-min chunk ends with exit 75; ab-wait said "process gone without a verdict ... return 2"
    from yunshu_verify import cli_ab

    d = tmp_path / "run"
    d.mkdir()
    (d / "state.json").write_text(
        json.dumps(
            {"pid": 2**22 + 123, "status": "chunk_paused", "chunk_note": "120 min used"}
        )
    )
    (d / "resume.json").write_text(json.dumps(["--label", "x", "--suite", "speed"]))
    spawned = []

    class P:
        pid = 4242
        returncode = 0

        def poll(self):
            return 0

    def spawn(rd, args):
        spawned.append(args)
        # the resumed chunk finishes the run
        (rd / "verdict.json").write_text(json.dumps({"exit_code": 0}))
        return P()

    monkeypatch.setattr(cli_ab, "_spawn_ab", spawn)
    monkeypatch.setattr(cli_ab, "_ab_dir", lambda r: Path(r))
    monkeypatch.setattr(cli_ab, "never_queued", lambda d: None)
    assert cli_ab.cmd_ab_wait(type("A", (), {"run": str(d)})()) == 0
    assert spawned == [["--label", "x", "--suite", "speed"]]


def test_ab_wait_never_starts_a_second_process_while_its_resumed_chunk_lives(
    tmp_path, monkeypatch
):
    import time
    import types

    from yunshu_verify import cli_ab

    d = tmp_path / "run"
    d.mkdir()
    (d / "state.json").write_text(
        json.dumps({"pid": 2**22 + 123, "status": "chunk_paused"})
    )
    (d / "resume.json").write_text("[]")
    polls = iter([None, None, None, 0])
    spawned = []

    class P:
        pid = 1
        returncode = 0

        def poll(self):
            r = next(polls)
            if r is not None:
                (d / "verdict.json").write_text(json.dumps({"exit_code": 0}))
            return r

    monkeypatch.setattr(
        cli_ab, "_spawn_ab", lambda rd, args: spawned.append(args) or P()
    )
    monkeypatch.setattr(cli_ab, "_ab_dir", lambda r: Path(r))
    monkeypatch.setattr(cli_ab, "never_queued", lambda d: None)
    monkeypatch.setattr(
        cli_ab,
        "time",
        types.SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic),
    )
    assert cli_ab.cmd_ab_wait(type("A", (), {"run": str(d)})()) == 0
    assert len(spawned) == 1
