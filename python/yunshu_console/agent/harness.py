"""The adapter interface between the console and one coding-agent harness.

A harness (any ACP agent) runs as a subprocess in its machine mode, pointed at Yunshu's own endpoint with the
console's engine credential. An ``Adapter`` knows how to find and describe it (``detect``) and how to start one
``HarnessProcess`` for a session; the process turns the harness's output into the normalized events of ``events.py``.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from yunshu_common import process_group
from yunshu_engine import paths

Emit = Callable[[dict[str, Any]], None]

# one line of a harness's output (a file read, a diff) can be far over asyncio's 64 KiB, and a line over the limit
# ends the reader; every harness is spawned with this one
LINE_LIMIT = 64 * 1024 * 1024

# "build" works as before; "plan" reads only, and the harness itself must hold it to that
MODES = ("build", "plan")


@dataclass
class Detection:
    harness: str
    label: str
    installed: bool
    version: str | None = None
    command: str | None = None  # the executable that would run
    install: str | None = (
        None  # the command to show the user; the console never runs it
    )
    note: str | None = None
    searched_path: str = ""
    modes: tuple[str, ...] = ("build",)
    # the agent is here and only this adapter is missing; ``install`` then installs the adapter alone
    needs: str | None = None
    # which of the settings it acts on: steps, subagents (turning them off), sandbox, map (leaving it out)
    honours: tuple[str, ...] = ()
    unchecked: bool = (
        False  # newer than the version the safety results were proven with
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness,
            "label": self.label,
            "installed": self.installed,
            "version": self.version,
            "command": self.command,
            "install": self.install,
            "needs": self.needs,
            "note": self.note,
            "searched_path": self.searched_path,
            "modes": list(self.modes),
            "unchecked": self.unchecked,
            "honours": list(self.honours),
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
    mode: str = "build"
    context: int = 131072
    max_output: int = 32768
    reasoning: bool = False
    tools: bool = True
    vision: bool = False  # the model sees pictures
    # what the settings page asks of an agent; one that cannot do a thing ignores it (``Detection.honours`` says which)
    max_steps: int | None = None
    subagents: bool = True
    sandbox: bool = False
    project_map: bool = True
    engine_tools: bool = False  # offer the engine's own MCP tools (picture, speech); off unless asked for
    home: Path = field(default_factory=lambda: paths.home() / "agent")
    session: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def private_home(self) -> Path:
        """The session's own folder, its agent's ``HOME``. It holds configs that may carry the engine credential and is
        removed with the session; the name says which console made it, for the next start after a crash."""
        return self.home / self.harness / f"{os.getpid()}-{self.session}"


class HarnessProcess(ABC):
    """One running harness for one session."""

    def __init__(self, spec: SessionSpec, emit: Emit) -> None:
        self.spec = spec
        self.emit = emit

    @abstractmethod
    async def start(self) -> None:
        """Launch the harness and open its event stream; raise ``HarnessError`` with a user-readable message."""

    @abstractmethod
    async def send(self, text: str, attachments: list[Any] | None = None) -> None:
        """Hand the harness one user turn; returns once it is accepted (events stream afterwards). ``attachments`` are
        content blocks built by ``attach``."""

    def attach(
        self, attachments: list[dict[str, Any]]
    ) -> tuple[list[Any], list[dict[str, str]]]:
        """The person's files as this agent can take them, and for each how it goes (``inline`` or ``link``)."""
        if attachments:
            raise HarnessError("This agent takes no attachments.")
        return [], []

    async def set_mode(self, mode: str) -> None:
        """Change mode between messages; an adapter with a plan mode overrides this and raises if it cannot enforce it."""
        if mode != "build":
            raise HarnessError("This agent has no plan mode.")
        self.spec.mode = mode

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
    binary: str = ""
    version_args: tuple[str, ...] = ("--version",)
    modes: tuple[str, ...] = ("build",)
    checked: str = ""  # the version the safety results were proven with
    honours: tuple[str, ...] = ()

    @abstractmethod
    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess: ...

    def install_hint(self) -> str | None:
        return None

    def version_env(self) -> dict[str, str]:
        return clean_env()

    def version_path(self, path: str) -> str:
        return path

    def executable(self) -> str | None:
        """The installed program; the console downloads nothing."""
        return shutil.which(self.binary, path=search_path())

    def detect(self) -> Detection:
        path = self.executable()
        version = (
            _version([self.version_path(path), *self.version_args], self.version_env())
            if path
            else None
        )
        # "codex-acp 2.18.0" and the like: the number is what the page shows and compares
        number = re.search(r"\d+\.\d+[\w.+-]*", version or "")
        version = number[0] if number else version
        return Detection(
            self.name,
            self.label,
            bool(path),
            version,
            path,
            None if path else self.install_hint(),
            None if path else "Not installed.",
            search_path(),
            self.modes,
            unchecked=newer_major(version, self.checked),
            honours=self.honours,
        )


def newer_major(installed: str | None, checked: str) -> bool:
    """Whether the installed version's major number is above the one the safety results were proven with."""
    found = re.search(r"(\d+)\.\d+", installed or "")
    proven = re.search(r"(\d+)\.\d+", checked)
    return bool(found and proven and int(found[1]) > int(proven[1]))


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
    # agents start in the project folder, where a relative entry would name the project's own programs
    return os.pathsep.join(dict.fromkeys(p for p in parts if os.path.isabs(p)))


def _version(argv: list[str], env: dict[str, str] | None = None) -> str | None:
    try:
        out = subprocess.run(
            argv, capture_output=True, text=True, timeout=10, env=env or clean_env()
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
    """End a harness and everything it started (node wrappers leave children): its whole process group.

    Harnesses are spawned with ``start_new_session=True``, so the group id is the pid."""
    await process_group.stop(proc, grace, 2.0)
