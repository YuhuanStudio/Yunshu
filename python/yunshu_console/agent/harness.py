"""The adapter interface between the console and one coding-agent harness.

A harness (opencode, Codex, pi, dsh) runs as a subprocess in its machine mode, pointed at Yunshu's own endpoint with the
console's engine credential. An ``Adapter`` knows how to find and describe it (``detect``) and how to start one
``HarnessProcess`` for a session; the process turns the harness's output into the normalized events of ``events.py``.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from yunshu_common import process_group
from yunshu_engine import paths

Emit = Callable[[dict[str, Any]], None]


@dataclass
class Detection:
    harness: str
    label: str
    installed: bool
    version: str | None = None
    command: str | None = (
        None  # the executable that would run (path, or "npx <package>")
    )
    via: str | None = None  # "path" | "npx" | None
    install: str | None = (
        None  # the command to show the user; the console never runs it
    )
    note: str | None = None
    searched_path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness,
            "label": self.label,
            "installed": self.installed,
            "version": self.version,
            "command": self.command,
            "via": self.via,
            "install": self.install,
            "note": self.note,
            "searched_path": self.searched_path,
        }


@dataclass
class SessionSpec:
    """What a session needs; everything else (flags, config files) is the adapter's business."""

    harness: str
    project: Path  # a real directory inside a configured workspace root
    model: str
    engine_url: str  # the engine's origin, without /v1
    api_key: str = ""
    auto_approve_edits: bool = False
    context: int = 131072
    max_output: int = 32768
    reasoning: bool = False
    tools: bool = True
    home: Path = field(default_factory=lambda: paths.home() / "agent")


class HarnessProcess(ABC):
    """One running harness for one session."""

    def __init__(self, spec: SessionSpec, emit: Emit) -> None:
        self.spec = spec
        self.emit = emit

    @abstractmethod
    async def start(self) -> None:
        """Launch the harness and open its event stream; raise ``HarnessError`` with a user-readable message."""

    @abstractmethod
    async def send(self, text: str) -> None:
        """Hand the harness one user turn; returns once it is accepted (events stream afterwards)."""

    @abstractmethod
    async def answer(self, approval_id: str, decision: str) -> None:
        """``once | always | reject`` for a pending approval."""

    @abstractmethod
    async def cancel(self) -> None:
        """Stop the running turn; the session stays usable."""

    @abstractmethod
    async def close(self) -> None:
        """End the harness and its subprocess; idempotent."""


class HarnessError(RuntimeError):
    """A failure the user can act on (missing binary, bad config, the harness exited)."""


class Adapter(ABC):
    name: str
    label: str
    package: str | None = None  # npm package, for the install hint and the npx fallback
    binary: str = ""
    version_args: tuple[str, ...] = ("--version",)

    @abstractmethod
    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess: ...

    def install_hint(self) -> str | None:
        return f"npm install -g {self.package}" if self.package else None

    def executable(self) -> tuple[list[str], str | None]:
        """The argv prefix that runs the harness and how it was found (``path`` / ``npx`` / None)."""
        found = shutil.which(self.binary, path=search_path())
        if found:
            return [found], "path"
        if self.package and shutil.which("npx", path=search_path()):
            return [
                shutil.which("npx", path=search_path()) or "npx",
                "--yes",
                self.package,
            ], "npx"
        return [], None

    def detect(self) -> Detection:
        argv, via = self.executable()
        if via == "path":
            return Detection(
                self.name,
                self.label,
                True,
                _version([*argv, *self.version_args]),
                argv[0],
                "path",
                None,
                searched_path=search_path(),
            )
        if via == "npx":
            # Not installed: usable through npx (downloaded on first run), which is offered, never done silently.
            return Detection(
                self.name,
                self.label,
                False,
                None,
                f"npx {self.package}",
                "npx",
                self.install_hint(),
                "Not installed. npx can fetch it on first use.",
                search_path(),
            )
        return Detection(
            self.name,
            self.label,
            False,
            None,
            None,
            None,
            self.install_hint(),
            "Not installed.",
            search_path(),
        )


@lru_cache(maxsize=1)
def search_path() -> str:
    """Resolve the login shell PATH once, with a bounded wait and useful fallbacks."""
    shell_path = ""
    shell = os.environ.get("SHELL", "/bin/sh")
    try:
        result = subprocess.run(
            [shell, "-lc", 'printf "\\n__login_shell_path__%s\\n" "$PATH"'],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        shell_path = result.stdout.rsplit("__login_shell_path__", 1)[-1].splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    home = Path.home()
    parts = [
        *shell_path.split(os.pathsep),
        *os.environ.get("PATH", "").split(os.pathsep),
        "/opt/homebrew/bin",
        str(home / ".local/bin"),
        str(home / ".npm-global/bin"),
        str(home / ".bun/bin"),
    ]
    return os.pathsep.join(dict.fromkeys(p for p in parts if p))


def _version(argv: list[str]) -> str | None:
    try:
        out = subprocess.run(
            argv, capture_output=True, text=True, timeout=10, env=clean_env()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = (out.stdout or out.stderr).strip().splitlines()
    return line[0].strip() if line else None


# Variables a harness may inherit. Everything else of the console's environment (engine tokens, API keys of other
# services) stays out of the subprocess; the adapter adds what it needs explicitly.
_KEEP = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TERM",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "npm_config_cache",
    "NPM_CONFIG_CACHE",
)


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in _KEEP if k in os.environ}
    env["PATH"] = search_path()
    env.setdefault("TERM", "dumb")
    env["NO_COLOR"] = "1"
    if extra:
        env.update(extra)
    return env


async def read_lines(
    stream: asyncio.StreamReader, handle: Callable[[str], None]
) -> None:
    while True:
        line = await stream.readline()
        if not line:
            return
        handle(line.decode("utf-8", "replace").rstrip("\n"))


async def stop_tree(proc: asyncio.subprocess.Process, grace: float = 3.0) -> None:
    """End a harness and everything it started (npx and node wrappers leave children): its whole process group.

    Harnesses are spawned with ``start_new_session=True``, so the group id is the pid."""
    await process_group.stop(proc, grace, 2.0)
