"""A capture server answers its own capture and nobody else.

A foreign client that reaches the server puts rows beside the captured ones; the engine then cuts the captured prompts
into shorter prefill spans, and a path that is not split-invariant writes other bits than the arm it is compared with
(B-148: 66 foreign chat requests on the capture port turned a bit-identical pair into INCONCLUSIVE). Every capture
server is started with a token of this process, and a run that saw a foreign prompt all the same is not a capture."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

TOKEN = secrets.token_hex(16)
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
#: the servers whose every prompt is one of the plan's
PLANNED = ("A", "B", "C", "D", "E")


def lock(settings: dict) -> tuple[dict, dict]:
    """``(settings, server environment)`` for a capture server: authentication on, with this process's token."""
    open_to_all = "YUNSHU_AUTH_DISABLED"
    return (
        {k: v for k, v in settings.items() if k != open_to_all},
        {"YUNSHU_AUTH_TOKEN": TOKEN},
    )


def refuse_foreign(out: Path, server: str) -> None:
    """Stop the job when the server ran a prompt that was not the capture's."""
    if server not in PLANNED or not (out / "_engage.json").exists():
        return
    foreign = json.loads((out / "_engage.json").read_text()).get(
        "prefill_foreign_segments", 0
    )
    if foreign:
        raise SystemExit(
            f"kld capture: {foreign} prefill span(s) of foreign prompts ran on server {server}: "
            "another client used the port, delete this capture and run it again"
        )
