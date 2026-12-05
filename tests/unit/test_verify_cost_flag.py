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
    import contextlib
    import io

    for sub in ("run", "session", "gpu"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            cli.main([sub, "--help"])
        parser_help.append("--cost" in buf.getvalue())
    assert parser_help == [True, True, True]


def test_a_model_may_declare_its_own_bringup_cap_and_nothing_else_moves():
    """Inkling-2-Mini's first bringup timed out at the global 25 min inside memory_ladder after a 20 GB load: the cap is per model (catalog bringup_timeout_min), never a global raise."""
    from yunshu_verify import queue

    assert (
        queue.tier_cap_min(None, "bringup") == 25
        and queue.tier_cap_min({}, "bringup") == 25
    )
    assert queue.tier_cap_min({"bringup_timeout_min": 60}, "bringup") == 60
    assert queue.tier_cap_min({"bringup_timeout_min": 60}, "merge") == 45, (
        "only the bringup tier reads it"
    )
    assert queue.tier_cap_min({"bringup_timeout_min": 10}, "bringup") == 25, (
        "a value below the tier cap does not lower it"
    )
    assert not queue.over_budget(
        40 * 60, "bringup", {"bringup_timeout_min": 60}
    ) and queue.over_budget(40 * 60, "bringup", {})
    assert queue.over_budget(40 * 60, "bringup")  # the old call shape keeps its meaning
