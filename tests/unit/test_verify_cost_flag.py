"""`--cost 0|1|2` selects the verification tier of a run: only cells whose declared cost is at most it; the flag reaches the queue job and the helper command."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import cli, queue, runner  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


def cell(i, cost, target=("server",)):
    return Cell(
        id=i, covers=("x",), level="L1", kind="http_case", target=target, cost=cost
    )


def test_select_keeps_only_cells_up_to_the_cost():
    cells = [cell("a", 0, ("inproc", "server")), cell("b", 1), cell("c", 2)]
    assert [c.id for c in runner.select(cells, target="server", cost=1).run] == [
        "a",
        "b",
    ]
    assert [c.id for c in runner.select(cells, target="server", cost=0).run] == ["a"]
    assert [c.id for c in runner.select(cells, target="server").run] == [
        "a",
        "b",
        "c",
    ], "no flag: every tier"


def test_the_flag_reaches_the_queue_job_and_the_helper_command(tmp_path):
    entry = {"id": "tiny-flashnext"}
    argv = queue.session_argv(
        entry, "r", tmp_path / "e.jsonl", None, [], None, False, False, 1
    )
    assert argv[-2:] == ["--cost", "1"]
    assert "--cost" not in queue.session_argv(
        entry, "r", tmp_path / "e.jsonl", None, [], None, False
    )


def test_run_session_and_gpu_accept_the_flag():
    parser_help = []
    import io
    import contextlib

    for sub in ("run", "session", "gpu"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            cli.main([sub, "--help"])
        parser_help.append("--cost" in buf.getvalue())
    assert parser_help == [True, True, True]
