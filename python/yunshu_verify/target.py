"""Where a cell sends its requests: the gateway app in this process (no model), or a server process with one model."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import httpx

from . import REPO_ROOT, hermetic
from .psrun import ps_stdout
from .serverlaunch import POLL_S, free_port


@contextlib.contextmanager
def inproc() -> Iterator[httpx.Client]:
    """The production app on a throwaway HOME with auth off and no model; the environment is restored on exit."""
    from fastapi.testclient import TestClient

    keys = (
        "HOME",
        "YUNSHU_AUTH_DISABLED",
        "YUNSHU_DRAIN_TIMEOUT",
        "HF_HUB_OFFLINE",
        "YUNSHU_MODEL",
        "YUNSHU_CONFIG",
    )
    saved = {k: os.environ.get(k) for k in keys}
    with tempfile.TemporaryDirectory(prefix="verify-inproc-") as home:
        os.environ.update(
            HOME=home,
            YUNSHU_AUTH_DISABLED="true",
            YUNSHU_DRAIN_TIMEOUT="0",
            HF_HUB_OFFLINE="1",
        )
        for k in (
            "YUNSHU_MODEL",
            "YUNSHU_CONFIG",
        ):  # no model, no inherited config file
            os.environ.pop(k, None)
        try:
            from yunshu_gateway.main import create_app

            with TestClient(create_app(), raise_server_exceptions=False) as client:
                yield cast("httpx.Client", client)
        finally:
            from yunshu_engine import settings

            # live setting writes of a cell must not outlive the app
            settings.clear_overrides()
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def listener_pids(port: int, pids: set[int]) -> set[int]:
    """The members of ``pids`` that listen on TCP ``port``, from each process's own socket table (psutil, no ``lsof``: a
    host-wide lsof timed out after 10 s on a loaded machine and ended a readiness wait). A process that exited meanwhile is skipped."""
    import psutil

    found: set[int] = set()
    for pid in pids:
        try:
            conns = psutil.Process(pid).net_connections(kind="tcp")
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        if any(
            c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port
            for c in conns
        ):
            found.add(pid)
    return found


def process_tree(pid: int) -> set[int]:
    out = ps_stdout(["ps", "-axo", "pid=,ppid="], timeout=10)
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        a, b = line.split()
        kids.setdefault(int(b), []).append(int(a))
    seen, todo = {pid}, [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in seen:
                seen.add(k)
                todo.append(k)
    return seen


def load_timeout(model_dir: Path) -> float:
    """Readiness budget: 90 s plus 15 s per GiB of weights (a cold read of a 16 GiB checkpoint from the external disk took more
    than 185 s on 2026-11-15, which the earlier 6 s per GiB cut off)."""
    gib = (
        sum(f.stat().st_size for f in model_dir.glob("*.safetensors")) / 2**30
        if model_dir.is_dir()
        else 0.0
    )
    return 90 + 15 * gib


class LoadFailedError(RuntimeError):
    """The server is up but reports that its model failed to load."""


def tree_packages(root: Path, own: bool = False) -> tuple[str, ...]:
    """The ``yunshu_*`` packages the tree under test ships (``python/yunshu_*/__init__.py``), read from the tree itself: a candidate that
    deletes or adds a package changes the list, the verify tool's own copy of it never decides. ``yunshu_verify`` is the tool, not the
    server: only this runner's own tree (``own``) is held to it."""
    names = sorted(
        d.name
        for d in (root / "python").glob("yunshu_*")
        if (d / "__init__.py").is_file() and (own or d.name != "yunshu_verify")
    )
    return tuple(names)


def preflight_tree(tree: Path, python: str | None = None) -> None:
    """CPU check at submit time, before any GPU job: every package of ``tree`` resolves inside ``tree`` for the interpreter that will
    serve it (the same PYTHONPATH a server gets)."""
    root = Path(tree)
    env = {
        **{
            k: v
            for k, v in os.environ.items()
            if not k.startswith(hermetic.DROP_PREFIXES)
        },
        "PYTHONPATH": f"{root / 'python'}:{root}",
    }
    from .gpuq import InfraError

    try:
        assert_one_tree(env, root, tree_packages(root), python)
    except RuntimeError as exc:
        raise InfraError(f"tree preflight: {exc}") from exc


def assert_one_tree(
    env: dict[str, str],
    tree: Path | None = None,
    packages: tuple[str, ...] | None = None,
    python: str | None = None,
) -> None:
    """Raise RuntimeError unless every yunshu package resolves, under ``env``, inside ``tree`` (default: this runner's own tree)."""
    packages = (
        packages
        if packages is not None
        else tree_packages((tree or REPO_ROOT).resolve(), own=tree is None)
    )
    if (
        not packages and tree is None
    ):  # this runner's own tree must ship the packages it serves
        raise RuntimeError(
            f"the server would not import one tree ({tree or REPO_ROOT}): the tree ships no yunshu_* package (python/yunshu_*/__init__.py)"
        )
    code = f"import importlib.util as u;[print(n,(u.find_spec(n).origin or '') if u.find_spec(n) else '') for n in {packages!r}]"
    out = subprocess.run(
        [python or sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tempfile.gettempdir(),
    )
    root = str((tree or REPO_ROOT).resolve())
    bad = [
        ln
        for ln in out.stdout.splitlines()
        if not ln.split(" ", 1)[-1].startswith(root)
    ]
    if out.returncode or bad:
        raise RuntimeError(
            f"the server would not import one tree ({root}): {bad or out.stderr[-200:]}"
        )


def library_root(model_dir: Path) -> Path:
    """The models directory a checkpoint lives in (flat ``name`` or ``org/name`` layout): the nearest ancestor that is a known models dir, else the parent."""
    from .session import model_dirs

    known = {d.resolve() for d in model_dirs() if d.is_dir()}
    for anc in model_dir.resolve().parents[:3]:
        if anc in known:
            return anc
    return model_dir.parent


# `VERIFY_PIN_DEPTH=1` (a cell/arm proc_env): serve with the draft depth model pinned to its priors, exactly as the refequiv worker does
# (CostCurve.observe and RoundDriver.chain_ms are fed wall time, so the round shape, and with it the accepted length per round, varies
# between processes of the same tree). `python -c` keeps the tool's directory off sys.path: the server imports only its own tree.
PIN_DEPTH_CODE = (
    "import runpy, sys\n"
    "from yunshu_engine.round_driver import allocate\n"
    "from yunshu_engine.round_driver.driver import RoundDriver\n"
    "allocate.CostCurve.observe = lambda self, rows, ms, weight=0.2: None\n"
    "RoundDriver.chain_ms = property(lambda self: 0.0, lambda self, v: None)\n"
    "print('verify: draft depth pinned (CostCurve.observe no-op)', file=sys.stderr, flush=True)\n"
    "sys.argv = ['yunshu_cli'] + sys.argv[1:]\n"
    "runpy.run_module('yunshu_cli', run_name='__main__')\n"
)


class Server:
    """A Yunshu server for one model on an isolated HOME, killed as a process group on stop (never left running)."""

    def __init__(
        self,
        model_dir: Path,
        env: dict[str, str],
        log: Path,
        argv: list[str] | None = None,
        tree: Path | None = None,
        proc_env: dict[str, str] | None = None,
        python: str | None = None,
        models_dir: Path | None = None,
        home: str | None = None,
    ):
        """``home`` is a HOME the caller owns and keeps across servers (a restart cell: the second server starts on the first one's HOME,
        APC disk directory included); without it the server makes a throwaway HOME and removes it on stop.
        ``models_dir`` serves in multi-model mode (``--models-dir``; ``model_dir`` then only sizes the readiness budget).
        ``argv`` replaces the serve command (a stand-in server in tests); it receives the port as its last argument.
        ``tree`` is the checkout the server imports (an A/B arm); the default is the tree this runner runs from.
        ``python`` is the interpreter that serves (an arm with its own virtual environment); default: this runner's."""
        self._python = python
        self._models_dir = models_dir
        self.model_dir, self.log = model_dir, log
        self.model_id = ""
        self.effective: dict | None = (
            None  # non-default settings the running server reports (set by wait_ready)
        )
        self._lost: set[int] = (
            set()
        )  # ports another server bound between our probe and our bind
        self._argv = argv
        # a cell's ``env`` keys that are not YUNSHU_* settings (HF_HUB_OFFLINE=0 for a cell that reaches the real hub) go to the
        # server process environment, not to ``--set``
        self._env = {k: v for k, v in env.items() if k.startswith("YUNSHU_")}
        if argv is None and models_dir is None and "YUNSHU_MODELS_DIR" not in self._env:
            # the drafter auto-detect searches the models dir: on the isolated HOME it would be empty, so a single-model server
            # would never see the DFlash2 drafter a user's server finds next to the model (YUNSHU_DRAFT still wins)
            self._env["YUNSHU_MODELS_DIR"] = str(library_root(Path(model_dir)))
        proc_env = {
            **{k: str(v) for k, v in env.items() if not k.startswith("YUNSHU_")},
            **(proc_env or {}),
        }
        self._own_home = home is None
        self._home = (
            home if home is not None else tempfile.mkdtemp(prefix="verify-server-")
        )
        self._proc_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(hermetic.DROP_PREFIXES)
        }
        self._proc_env.update(
            {
                "HOME": self._home,
                "NO_PROXY": "127.0.0.1",
                "HF_HUB_OFFLINE": "1",
                **proc_env,
            }
        )
        if argv is None:
            # one tree only: the server imports exactly the tree this runner was started from, and fails closed otherwise
            root = Path(tree) if tree else REPO_ROOT
            self._proc_env["PYTHONPATH"] = f"{root / 'python'}:{root}"
            # the packages are the tree's own (an arm's tree may predate or have dropped any of them)
            assert_one_tree(
                self._proc_env, root, tree_packages(root, own=tree is None), python
            )
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._launch()

    def _command(self) -> list[str]:
        if self._argv is not None:
            return [*self._argv, str(self.port)]
        pin = getattr(self, "_proc_env", {}).get("VERIFY_PIN_DEPTH") == "1"
        cmd = [
            self._python or sys.executable,
            *(["-c", PIN_DEPTH_CODE] if pin else ["-m", "yunshu_cli"]),
            "serve",
            *(
                ["--models-dir", str(self._models_dir)]
                if self._models_dir
                else ["-m", str(self.model_dir)]
            ),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            # a measured server never starts the console sibling: during a production restart window it would
            # take 127.0.0.1:8100 and shadow the service's console (12-08)
            "--no-console",
        ]
        for k, v in sorted(self._env.items()):
            cmd += ["--set", f"{k}={v}"]
        return cmd

    def _launch(self) -> None:
        self.port = free_port(frozenset(self._lost))
        self.url = f"http://127.0.0.1:{self.port}"
        with self.log.open("wb") as lf:
            self.proc = subprocess.Popen(
                self._command(),
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=self._proc_env,
                start_new_session=True,
            )

    def tail(self, n: int = 30) -> str:
        try:
            return "".join(self.log.read_text(errors="replace").splitlines(True)[-n:])
        except OSError:
            return "(no server log)"

    def wait_ready(self, timeout: float | None = None) -> float:
        """Seconds until the model is served; raises RuntimeError with the log tail on exit, load failure or timeout."""
        timeout = timeout or load_timeout(self.model_dir)
        # the readiness probes are the session's own: with a token served, /v1/models needs it too
        headers = {"X-Yunshu-Internal": "1"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        t0 = time.monotonic()
        # what the wait was waiting on, named when it gives up
        last = "no answer from /health/ready yet"
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                if (
                    len(self._lost) < 3
                    and "address already in use" in self.tail(20).lower()
                ):
                    self._lost.add(
                        self.port
                    )  # lost a bind race: try the next free port
                    self._launch()
                    continue
                raise RuntimeError(
                    f"server exited rc={self.proc.returncode}; log tail:\n{self.tail()}"
                )
            try:
                ready = httpx.get(
                    self.url + "/health/ready",
                    timeout=3,
                    trust_env=False,
                    headers={"X-Yunshu-Internal": "1"},
                ).json()
                last = f"/health/ready answered {json.dumps(ready)[:200]}"
                if not ready.get("ready") and re.search(
                    r"\w+Error\b|load failed|cannot be served",
                    str(ready.get("reason") or ""),
                ):
                    # the model failed to load: waiting out the budget would only hide the cause (e.g. a missing dependency)
                    raise LoadFailedError(f"model load failed: {ready['reason']}")
                if ready.get("ready") and not self._owns_port():
                    # another server (a parallel session that probed the same free port) answered: not ours until our own process listens
                    time.sleep(POLL_S)
                    continue
                if ready.get("ready"):
                    data = httpx.get(
                        self.url + "/v1/models",
                        timeout=3,
                        trust_env=False,
                        headers=headers,
                    ).json()["data"]
                    if data:
                        self.model_id = data[0]["id"]
                        try:
                            self.effective = self._read_effective()
                        except Exception as exc:  # noqa: BLE001 - a failed hygiene check ends the wait at once (the generic handler below would retry it to the timeout)
                            raise LoadFailedError(
                                f"effective settings check failed: {exc}"
                            ) from exc
                        return time.monotonic() - t0
            except LoadFailedError:
                raise
            except Exception as exc:
                last = f"/health/ready probe failed: {type(exc).__name__}: {exc}"[:200]
            time.sleep(POLL_S)
        raise RuntimeError(
            f"server not ready after {timeout:.0f}s (last: {last}); log tail:\n{self.tail()}"
        )

    def _owns_port(self) -> bool:
        """The process that listens on our port is the one we started (or its child): readiness of someone else's server is no readiness."""
        return bool(listener_pids(self.port, process_tree(self.proc.pid)))

    def _read_effective(self) -> dict | None:
        """The server's own effective settings (``/v1/yunshu/config``), read once after ready: ``{name: [value, source]}`` of every non-default.
        A setting that came from the user file or an inherited variable and that the cell/arm did not declare fails the session (None for a
        stand-in server of a test, which has no such route)."""
        if self._argv is not None:
            return None
        headers = {"X-Yunshu-Internal": "1"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        r = httpx.get(
            self.url + "/v1/yunshu/config",
            params={"include": "all"},
            timeout=10,
            trust_env=False,
            headers=headers,
        )
        if r.status_code != 200:
            raise RuntimeError(
                f"cannot read the server's effective settings: GET /v1/yunshu/config -> {r.status_code}"
            )
        rows = r.json()["settings"]
        bad = hermetic.undeclared(rows, self._env)
        if bad:
            raise RuntimeError(
                f"server runs with undeclared settings from the user file or environment: {bad}"
            )
        return hermetic.non_default(rows)

    @property
    def token(self) -> str | None:
        """The bearer token the server was started with (a cell's env YUNSHU_AUTH_TOKEN), or None."""
        return self._env.get("YUNSHU_AUTH_TOKEN") or None

    def client(self) -> httpx.Client:
        return httpx.Client(base_url=self.url, timeout=300, trust_env=False)

    def stop(self, graceful: bool = False, timeout: float = 120.0) -> int | None:
        """Kill the server's process group; returns its exit code. ``graceful``: SIGTERM first and wait up to ``timeout`` s for the
        server's own shutdown (resident prefix-cache checkpoints persist at shutdown), SIGKILL only if it does not exit."""
        if self.proc.poll() is None:
            if graceful:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGTERM)
                with contextlib.suppress(Exception):
                    self.proc.wait(timeout=timeout)
            if self.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    self.proc.wait(timeout=30)
        if self._own_home:
            shutil.rmtree(self._home, ignore_errors=True)
        return self.proc.returncode
