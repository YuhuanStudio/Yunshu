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
      {env = {YUNSHU_APC_DISK = "1"}, stop = "term", step = [
        {method = "POST", path = "/v1/chat/completions", json = {...}, expect = [{status = 200}], save = {first = "choices.0.message.content"}},
      ]},
      {env = {YUNSHU_APC_DISK_ENCODING = "zstd"}, step = [
        {method = "POST", path = "/v1/chat/completions", json = {...}, expect = [{json = "choices.0.message.content", eq = "${first}"}, {json = "usage.prompt_tokens_details.cached_tokens", gt = 0}]},
      ]},
    ]

``facts_vars = {head = [1, 200], tail = [1001, 20]}`` defines ``${head}`` and ``${tail}`` as that many numbered reference facts (a prompt past
the model's checkpoint grid without a literal in the spec). A phase is ``{env, stop, step, home, settle}``: ``home`` names the HOME the phase's server runs on (default ``"main"``, the first phase's;
another name is a HOME of its own, empty at its first use and kept for later phases of that name: a "fresh home" run next to a restored one);
``${home}`` in a value of ``env`` is that HOME's path (a lower storage tier directory under it); ``settle = {glob, within}`` waits, after
the steps and before the stop, until files matching ``glob`` under the HOME exist and none is a temp file and their total size has not
changed for 20 s (the write-behind finished: apc_variant_restore's drain: a SIGKILL after it loses nothing); ``step`` is the ``http_case`` step list (the same expectations, ``save`` and ``${name}``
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

PHASE_KEYS = {"env", "stop", "step", "home", "settle"}
STOPS = ("term", "kill")


def facts_text(start: int, count: int) -> str:
    """``count`` reference facts numbered from ``start`` (about 14 tokens each): a long prompt that is the same text in every phase."""
    return " ".join(
        f"Fact {i}: the archive shelf {i} holds ledger volume {i * 7 + 3}."
        for i in range(start, start + count)
    )


def validate(cell: Cell) -> None:
    fv = cell.params.get("facts_vars")
    if fv is not None and not (
        isinstance(fv, dict)
        and all(
            isinstance(v, list)
            and len(v) == 2
            and all(isinstance(x, int) and x >= 0 for x in v)
            for v in fv.values()
        )
    ):
        raise ValueError("facts_vars is {name = [start, count]}")
    phases = cell.params.get("phases")
    if not phases or not isinstance(phases, list):
        raise ValueError("restart_case needs a non-empty `phases` list")
    if dict(cell.env).get("VERIFY_OWN_SERVER") != "1":
        raise ValueError(
            'restart_case runs outside the session server: set env = {VERIFY_OWN_SERVER = "1"}'
        )
    if len(phases) < 2:
        raise ValueError(
            "restart_case with one phase is an http_case: a restart needs at least two phases"
        )
    for n, ph in enumerate(phases):
        where = f"phase {n}"
        if not isinstance(ph, dict) or set(ph) - PHASE_KEYS:
            raise ValueError(f"{where}: a phase is a table of {sorted(PHASE_KEYS)}")
        if ph.get("stop", "term") not in STOPS:
            raise ValueError(f"{where}: stop is one of {STOPS}")
        env = ph.get("env", {})
        if not isinstance(env, dict):
            raise ValueError(f"{where}: env is a table")
        if not isinstance(ph.get("home", "main"), str) or not ph.get("home", "main"):
            raise ValueError(f"{where}: home is a name")
        st = ph.get("settle")
        if st is not None and (
            not isinstance(st, dict)
            or set(st) - {"glob", "within"}
            or not isinstance(st.get("glob"), str)
            or not isinstance(st.get("within"), (int, float))
        ):
            raise ValueError(
                f'{where}: settle is {{glob = "exact_*", within = seconds}}'
            )
        sub = dataclasses.replace(
            cell, kind="http_case", params={"step": ph.get("step")}
        )
        try:
            http_case.validate(sub)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc


def make_server(model_dir: Path, env: dict, log: Path, home: str, **arm):
    """One server of a restart cell (a seam: the unit tests put a stand-in server here). ``arm`` (tree, python, proc_env) is an A/B arm's
    own checkout, so a restart cell judges the candidate's code and not the harness's."""
    from ..target import Server

    return Server(model_dir, env, log, home=home, **arm)


def spill_refused(log: Path) -> str | None:
    """The server log's free-space refusal ("APC disk: write skipped, X free would fall under the Y reserve"), or None."""
    try:
        for line in log.read_text(errors="replace").splitlines():
            if "APC disk: write skipped" in line:
                return line.split("APC disk:", 1)[1].strip()
    except OSError:
        pass
    return None


def settle(
    home: str,
    glob: str,
    within: float,
    quiet_s: float = 20.0,
    poll_s: float = 1.0,
    log: Path | None = None,
) -> None:
    """Wait until files matching ``glob`` exist under ``home``, none is a temp file (``.tmp`` in the name) and their total size has not
    changed for ``quiet_s`` seconds. Fails the cell when that does not happen within ``within`` seconds."""
    import time

    root = Path(home)
    t0, last, still = time.monotonic(), -1, 0.0
    while time.monotonic() - t0 < within:
        files = [p for p in root.rglob(glob) if p.is_file()]
        temp = [p for p in root.rglob("*.tmp*") if p.is_file()]
        size = sum(p.stat().st_size for p in files)
        if files and not temp and size == last:
            still += poll_s
            if still >= quiet_s:
                return
        else:
            still = 0.0
        last = size
        time.sleep(poll_s)
    refused = spill_refused(log) if log is not None else None
    if refused:
        # the host, not the engine: the volume has less free space than the cache's reserve, so the spill was refused by design (INFRA, not FAIL)
        raise RuntimeError(
            f"settle: the SSD spill was refused by the host's free-space reserve ({refused}); free disk space or run on a roomier volume"
        )
    raise Fail(f"settle: no stable {glob!r} files under the HOME within {within:g}s")


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    v = ctx.vars
    if not v.get("model_dir") or "server_env" not in v:
        raise RuntimeError(
            "restart_case needs a session that does not start a server for it (env VERIFY_OWN_SERVER) and gives it the model directory"
        )
    log_root = Path(v.get("log_root") or tempfile.gettempdir())
    homes: dict[str, str] = {}
    saved: dict = {k: x for k, x in v.items() if k not in ("server_log",)}
    evidence: dict = {"phases": []}
    for name, (start, count) in (
        cell.params.get("facts_vars") or {}
    ).items():  # ${name} in the steps: a prompt of `count` facts
        saved[name] = facts_text(int(start), int(count))
    try:
        for i, ph in enumerate(cell.params["phases"]):
            name = ph.get("home", "main")
            if name not in homes:
                homes[name] = tempfile.mkdtemp(prefix="verify-restart-home-")
            home = homes[name]
            env = {
                **v["server_env"],
                **{
                    k: str(x).replace("${home}", home)
                    for k, x in ph.get("env", {}).items()
                },
            }
            log = log_root / f"{cell.id}.phase{i}.log"
            arm = {
                k: Path(v[f"arm_{k}"]) if k == "tree" else v[f"arm_{k}"]
                for k in ("tree", "python")
                if v.get(f"arm_{k}")
            }
            srv = make_server(Path(v["model_dir"]), env, log, home, **arm)
            try:
                load_s = srv.wait_ready()
                saved.update(model=srv.model_id, server_log=str(srv.log), phase=i)
                if env.get("YUNSHU_AUTH_TOKEN"):
                    saved["auth_token"] = env["YUNSHU_AUTH_TOKEN"]
                sub = dataclasses.replace(
                    cell, kind="http_case", params={"step": ph["step"]}
                )
                http_case.run(
                    sub,
                    Ctx(
                        client=srv.client(),
                        model=ctx.model,
                        items=ctx.items,
                        vars=saved,
                        notes=ctx.notes,
                    ),
                    saved,
                )
                if ph.get("settle"):
                    settle(
                        home,
                        ph["settle"]["glob"],
                        float(ph["settle"]["within"]),
                        log=srv.log,
                    )
            except Fail as exc:
                raise Fail(
                    f"phase {i}: {exc}\n--- phase {i} server log tail ---\n{srv.tail(25)}"
                ) from exc
            finally:
                rc = srv.stop(graceful=ph.get("stop", "term") == "term")
            evidence["phases"].append(
                {"load_s": round(load_s, 2), "stop": ph.get("stop", "term"), "exit": rc}
            )
    finally:
        for h in homes.values():
            shutil.rmtree(h, ignore_errors=True)
    return Outcome(evidence=evidence)


register("restart_case", run, validate)
