"""`cli:yunshu <command path>` from the live typer application (groups, commands, aliases deduplicated)."""

from __future__ import annotations

import sys

from .. import REPO_ROOT
from ..items import Item


def extract() -> list[Item]:
    python_dir = str(REPO_ROOT / "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    import typer.main

    from yunshu_cli import app

    root = typer.main.get_command(app)
    items: dict[str, Item] = {}

    def walk(cmd, path):
        subs = getattr(cmd, "commands", None) or {}
        seen: set = set()
        for name, sub in sorted(subs.items()):
            p = f"{path} {name}"
            # `model` and `models` are one group mounted twice: the same help and the same children are one item
            shape = (sub.help, tuple(sorted(getattr(sub, "commands", None) or ())))
            if getattr(sub, "commands", None) and shape in seen:
                continue
            seen.add(shape)
            if getattr(sub, "hidden", False):
                continue
            items[p] = Item(
                f"cli:{p}",
                "cli",
                "python/yunshu_cli/__init__.py",
                (sub.help or "").split("\n")[0][:80],
            )
            walk(sub, p)

    walk(root, "yunshu")
    items["yunshu"] = Item(
        "cli:yunshu",
        "cli",
        "python/yunshu_cli/__init__.py",
        "global options (--url --json --version)",
    )
    return [items[k] for k in sorted(items)]
