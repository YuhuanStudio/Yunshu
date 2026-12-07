"""``cli_help``: every command the CLI tree declares answers ``--help`` and lists its subcommands.

The commands come from the manifest items the cell covers (``cli:yunshu <path>``), read from the live typer app.
"""

from __future__ import annotations

import re
from typing import Any

from ..spec import Cell
from . import Ctx, Fail, Outcome, register

ROOT_OPTIONS = ("--url", "--json", "--version")
# typer forces a coloured, boxed help when GITHUB_ACTIONS is set (a hosted runner has no TTY); the styling splits an option
# name into separately coloured runs, so the checks read the text without it
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    import typer.main
    from typer.testing import CliRunner

    from yunshu_cli import app

    root = typer.main.get_command(app)
    runner = CliRunner()
    problems, n = [], 0
    for it in ctx.items(cell):
        path = it.id.split(":", 1)[1].split()[1:]
        cmd: Any = root
        for part in path:
            cmd = cmd.commands[part]
        res = runner.invoke(
            app, [*path, "--help"], prog_name="yunshu", terminal_width=200
        )
        n += 1
        output = _ANSI.sub("", res.output)
        if res.exit_code != 0 or "Usage" not in output:
            problems.append(
                f"{' '.join(path) or 'yunshu'} --help exited {res.exit_code}"
            )
            continue
        for sub in getattr(cmd, "commands", None) or {}:
            if not getattr(cmd.commands[sub], "hidden", False) and sub not in output:
                problems.append(
                    f"{' '.join(path) or 'yunshu'} --help does not list {sub}"
                )
        if not path:
            problems += [
                f"yunshu --help lacks {o}" for o in ROOT_OPTIONS if o not in output
            ]
    if not n:
        raise Fail("the cell covers no command")
    if problems:
        raise Fail(f"{len(problems)} problems: " + " | ".join(problems[:8]))
    return Outcome(metrics=[{"name": "commands_checked", "value": n, "unit": "count"}])


register("cli_help", run)
