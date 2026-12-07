"""The text of a typer / rich screen as the assertions read it: no ANSI styling, which typer forces on whenever GITHUB_ACTIONS is set
(a hosted runner has no TTY but a boxed, coloured help) and which splits ``--url`` into separately styled runs."""

import re

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def plain(text: str) -> str:
    return _ANSI.sub("", text)
