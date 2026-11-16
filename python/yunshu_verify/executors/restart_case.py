"""``restart_case``: HTTP steps against a server that is stopped and started again inside one cell, on the same HOME.

Some claims are about what survives a server's end: prefix-cache checkpoints persisted at shutdown and restored by the next
start (optionally with another setting on the second start: a different encoding, a lower storage tier), a crash that
leaves no half-written state. The session's own server cannot show that (it lives for the whole session), so a cell of this
kind runs outside it: ``env = {VERIFY_OWN_SERVER = "1"}`` keeps the session from starting a server for the cell's group, and
the executor starts the cell's servers itself, one after another, each on the HOME of the first (the APC disk directory
lives under it) and with the session's usual environment (``/debug`` routes, auth off) plus the phase's ``env``.

    [cell.apc_restart_restore]
    kind = "restart_case"
    env = {VERIFY_OWN_SERVER = "1"}
    phases = [
      {env = {YUNSHU_VLM_APC_DISK = "1"}, stop = "term", step = [
        {method = "POST", path = "/v1/chat/completions", json = {...}, expect = [{status = 200}], save = {first = "choices.0.message.content"}},
      ]},
      {env = {YUNSHU_VLM_APC_DISK_ENCODING = "zstd"}, step = [
        {method = "POST", path = "/v1/chat/completions", json = {...}, expect = [{json = "choices.0.message.content", eq = "${first}"}, {json = "usage.prompt_tokens_details.cached_tokens", gt = 0}]},
      ]},
    ]

A phase is ``{env, stop, step}``: ``step`` is the ``http_case`` step list (the same expectations, ``save`` and ``${name}``
variables, which carry from phase to phase; ``${phase}`` is the phase's index and ``{log = true}`` judges that phase's server log);
``env`` the settings of that phase's server; ``stop`` how it ends after its steps: ``"term"`` (default: SIGTERM and wait for the
server's own shutdown, so resident checkpoints persist) or ``"kill"`` (SIGKILL: a crash). The last phase's server is stopped
the same way. A server that does not come up is an INFRA error (never a pass); the HOME is removed at the end.
"""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
from pathlib import Path

from ..spec import Cell
from . import Ctx, Fail, Outcome, http_case, register

PHASE_KEYS = {"env", "stop", "step"}
STOPS = ("term", "kill")


def validate(cell: Cell) -> None:
    phases = cell.params.get("phases")
    if not phases or not isinstance(phases, list):
        raise ValueError("restart_case needs a non-empty `phases` list")
    if dict(cell.env).get("VERIFY_OWN_SERVER") != "1":
        raise ValueError('restart_case runs outside the session server: set env = {VERIFY_OWN_SERVER = "1"}')
    if len(phases) < 2:
        raise ValueError("restart_case with one phase is an http_case: a restart needs at least two phases")
    for n, ph in enumerate(phases):
        where = f"phase {n}"
        if not isinstance(ph, dict) or set(ph) - PHASE_KEYS:
            raise ValueError(f"{where}: a phase is a table of {sorted(PHASE_KEYS)}")
        if ph.get("stop", "term") not in STOPS:
            raise ValueError(f"{where}: stop is one of {STOPS}")
        env = ph.get("env", {})
        if not isinstance(env, dict):
            raise ValueError(f"{where}: env is a table")
        sub = dataclasses.replace(cell, kind="http_case", params={"step": ph.get("step")})
        try:
            http_case.validate(sub)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc


def make_server(model_dir: Path, env: dict, log: Path, home: str):
    """One server of a restart cell (a seam: the unit tests put a stand-in server here)."""
    from ..target import Server

    return Server(model_dir, env, log, home=home)


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    v = ctx.vars
    if not v.get("model_dir") or "server_env" not in v:
        raise RuntimeError("restart_case needs a session that does not start a server for it (env VERIFY_OWN_SERVER) and gives it the model directory")
    log_root = Path(v.get("log_root") or tempfile.gettempdir())
    home = tempfile.mkdtemp(prefix="verify-restart-home-")
    saved: dict = {k: x for k, x in v.items() if k not in ("server_log",)}
    evidence: dict = {"phases": []}
    try:
        for i, ph in enumerate(cell.params["phases"]):
            env = {**v["server_env"], **{k: str(x) for k, x in ph.get("env", {}).items()}}
            log = log_root / f"{cell.id}.phase{i}.log"
            srv = make_server(Path(v["model_dir"]), env, log, home)
            try:
                load_s = srv.wait_ready()
                saved.update(model=srv.model_id, server_log=str(srv.log), phase=i)
                if env.get("YUNSHU_AUTH_TOKEN"):
                    saved["auth_token"] = env["YUNSHU_AUTH_TOKEN"]
                sub = dataclasses.replace(cell, kind="http_case", params={"step": ph["step"]})
                http_case.run(sub, Ctx(client=srv.client(), model=ctx.model, items=ctx.items, vars=saved, notes=ctx.notes), saved)
            except Fail as exc:
                raise Fail(f"phase {i}: {exc}\n--- phase {i} server log tail ---\n{srv.tail(25)}") from exc
            finally:
                rc = srv.stop(graceful=ph.get("stop", "term") == "term")
            evidence["phases"].append({"load_s": round(load_s, 2), "stop": ph.get("stop", "term"), "exit": rc})
    finally:
        shutil.rmtree(home, ignore_errors=True)
    return Outcome(evidence=evidence)


register("restart_case", run, validate)
