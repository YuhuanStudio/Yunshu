"""A session: one server load for one model, and every cell of that model run against it.

Cells that need the same restart-class settings (``env``) share a server; a model with cells of two different
``env`` gets two sessions, the minimum the settings force. The session emits events through ``emit`` (stdout on the
helper Mac, the result store locally), so the caller decides where results go; the server is always killed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, diag, paths, power, reasoning_budget, runner
from .executors import Ctx, Outcome
from .runner import Emit
from .sources.models import load_catalog
from .spec import Cell
from .target import Server

DEFAULT_MODEL_DIRS = (str(paths.MODELS_PRIMARY), str(paths.MODELS_SECONDARY))


def catalog_entry(model_id: str) -> dict:
    if model_id.startswith(
        "tiny://"
        # a tiny random-weight checkpoint of an architecture (tinyckpt.py): catalog row tiny-<arch>
    ):
        model_id = "tiny-" + model_id[len("tiny://") :]
    for row in load_catalog():
        if row["id"] == model_id:
            return row
    base = Path(model_id).name  # a checkpoint path names its catalog row by directory
    for row in load_catalog():
        if model_id.startswith("/") and Path(row.get("dir", "")).name == base:
            return row
    raise KeyError(f"no catalog model {model_id!r}")


def model_dirs(extra: str | None = None) -> list[Path]:
    """Where checkpoints are looked up: --models-dir, $M3_MODELS (the helper Mac), then the default directory."""
    cands = [extra, os.environ.get("M3_MODELS"), *DEFAULT_MODEL_DIRS]
    return [Path(c) for c in cands if c]


STREAMED_ONLY_MARKERS = ("streamed-only", "experts-stripped", ".streamed_only")


def incomplete_reason(d: Path) -> str | None:
    """Why ``d`` cannot stand for a resident checkpoint: a streamed-only copy (experts stripped; marked, or its index names shards
    that are absent, or its shards hold fewer bytes than the index's ``total_size``). None when the weights are all there."""
    for m in STREAMED_ONLY_MARKERS:
        if (d / m).exists():
            return f"marked {m}"
    idx = d / "model.safetensors.index.json"
    if not idx.exists():
        return None
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except ValueError:
        return "unreadable safetensors index"
    shards = set((data.get("weight_map") or {}).values())
    missing = sorted(f for f in shards if not (d / f).exists())
    if missing:
        return (
            f"{len(missing)} shard(s) named by the index are absent ({missing[0]}...)"
        )
    total = (data.get("metadata") or {}).get("total_size")
    have = sum((d / f).stat().st_size for f in shards)
    if total and have < 0.98 * float(total):
        return f"shards hold {have / 2**30:.1f} GiB, the index says {float(total) / 2**30:.1f} GiB"
    return None


def resolve_model_dir(entry: dict, dirs: list[Path]) -> Path:
    name = entry.get("dir")
    if not name:
        raise FileNotFoundError(
            f"catalog model {entry['id']} declares no local checkpoint directory (`dir`)"
        )
    skipped = []
    for d in dirs:
        try:
            # a transformers / mlx checkpoint has config.json; a diffusers pipeline (Z-Image) has model_index.json instead
            present = (d / name / "config.json").exists() or (
                d / name / "model_index.json"
            ).exists()
        # a volume that refuses the read (EINVAL on the M3 helper, 2026-11-20) holds no usable copy
        except OSError as e:
            skipped.append(f"{d / name}: unreadable ({e.strerror or e})")
            continue
        if present:
            why = incomplete_reason(d / name)
            if why is None:
                return cast("Path", d / name)
            skipped.append(f"{d / name}: {why}")
    extra = (
        f"; skipped streamed-only or incomplete copies: {skipped}" if skipped else ""
    )
    raise FileNotFoundError(f"{name} not found in {[str(d) for d in dirs]}{extra}")


def group_by_env(cells: list[Cell]) -> dict[tuple, list[Cell]]:
    """Cells that can share one server: the same restart-class settings."""
    groups: dict[tuple, list[Cell]] = {}
    for c in cells:
        groups.setdefault(c.env, []).append(c)
    return groups


# A cell that needs a server with several registered models (the model manager: load, unload, copy, lazy load) names the extra
# catalog models in this reserved ``env`` key (comma separated ids). It is not a setting: the session strips it, links the
# primary and the extra checkpoints into one throwaway directory and serves it with ``--models-dir``.
MULTI_KEY = "VERIFY_MODELS"
# A cell that stops and starts its own servers (executors/restart_case.py) names this reserved ``env`` key: the session starts no server
# for its group, it only hands the cell the model directory and the environment a session server would get.
OWN_KEY = "VERIFY_OWN_SERVER"


def split_multi(env: tuple) -> tuple[dict, list[str]]:
    """(env without the reserved key, the extra catalog model ids it named)."""
    d = dict(env)
    extra = [m for m in d.pop(MULTI_KEY, "").split(",") if m]
    return d, extra


def expand_env(env: dict, models_dir: str | None = None) -> dict:
    """``${repo}`` (the checkout root) and ``${python}`` (this interpreter) inside an env value, so a cell can name a fixture script
    in the checkout; ``${models:NAME}`` is the checkpoint directory NAME in the session's model directories (an assistant drafter)."""
    from . import REPO_ROOT

    def models(m: re.Match) -> str:
        for d in model_dirs(models_dir):
            if (d / m.group(1)).is_dir():
                return str(d / m.group(1))
        raise FileNotFoundError(
            f"${{models:{m.group(1)}}} not found in {[str(d) for d in model_dirs(models_dir)]}"
        )

    return {
        k: re.sub(r"\$\{models:([^}]+)\}", models, v)
        .replace("${repo}", str(REPO_ROOT))
        .replace("${python}", sys.executable)
        if isinstance(v, str)
        else v
        for k, v in env.items()
    }


def hub_snapshot(src: Path, root: Path) -> str:
    """A Hugging Face hub-cache layout (``models--verify--snapshot/snapshots/<rev>/``) whose files are symlinks to ``src``'s: the path of the snapshot directory."""
    snap = (
        root
        / "models--verify--snapshot"
        / "snapshots"
        / "0123456789abcdef0123456789abcdef01234567"
    )
    snap.mkdir(parents=True)
    for f in src.iterdir():
        (snap / f.name).symlink_to(f.resolve())
    (root / "models--verify--snapshot" / "refs").mkdir()
    (root / "models--verify--snapshot" / "refs" / "main").write_text(snap.name)
    return str(snap)


def build_models_dir(
    entry: dict, extra: list[str], dirs: list[Path], root: Path
) -> tuple[Path, dict[str, Path]]:
    """A directory of symlinks to the primary and the extra checkpoints (by checkpoint directory name); returns it and name -> path."""
    root.mkdir(parents=True, exist_ok=True)
    links: dict[str, Path] = {}
    for e in [entry, *(catalog_entry(m) for m in extra if m != entry["id"])]:
        target = resolve_model_dir(e, dirs)
        link = root / target.name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        links[target.name] = target
    return root, links


def cfg_hash(env: tuple) -> str:
    return hashlib.sha256(repr(env).encode()).hexdigest()[:10]


# Every session mounts the read-only /debug diagnostics (memory-census) and opens them with AUTH_DISABLED, not a token: the
# cells' own raw clients (capmatrix, SDKs) send no Authorization header, and AUTH_DISABLED changes no inference output.
# A cell that checks the token itself sets env = {YUNSHU_AUTH_DISABLED = "0", YUNSHU_AUTH_TOKEN = "..."} (its own session;
# the readiness probe then sends the bearer, and steps with auth = "token" send it too).
# YUNSHU_OBSERVE is deliberately absent: it turns on host telemetry, token ids in logprobs, the audit log and capture files.
SESSION_ENV = {"YUNSHU_DEBUG_ROUTES": "1", "YUNSHU_AUTH_DISABLED": "1"}


def run_model(
    entry: dict,
    plan: runner.Plan,
    items,
    emit: Emit,
    *,
    run_id: str,
    models_dir: str | None = None,
    log_root: Path | None = None,
) -> list[str]:
    """Every cell of ``plan`` for one catalog model; returns the statuses. A server that does not come up is INFRA."""
    statuses = runner.execute(
        runner.Plan([], plan.na),
        Ctx(model=entry),
        emit,
        run_id=run_id,
        session_id=f"{run_id}/{entry['id']}",
        model=entry["id"],
    )
    groups = group_by_env(plan.run) if plan.run else {}
    for env, cells in groups.items():
        sid = f"{run_id}/{entry['id']}/{cfg_hash(env)}"
        base = {
            "t": "session",
            "session_id": sid,
            "run_id": run_id,
            "model": entry["id"],
            "cfg_hash": cfg_hash(env),
            "loads": 1,
            "reloads": 0,
        }
        emit({**base, "status": "running"})
        srv = multi_root = None
        if dict(env).get(OWN_KEY):
            statuses += _run_own_server_cells(
                entry,
                cells,
                env,
                sid,
                base,
                items,
                emit,
                run_id=run_id,
                models_dir=models_dir,
                log_root=log_root,
            )
            continue
        try:
            plain_env, extra = split_multi(env)
            dirs = model_dirs(models_dir)
            primary = resolve_model_dir(entry, dirs)
            links = None
            if extra:
                multi_root = Path(
                    tempfile.mkdtemp(prefix="verify-models-", dir=log_root or None)
                )
                multi_root, links = build_models_dir(entry, extra, dirs, multi_root)
            server_kw: dict[str, Any] = {"models_dir": multi_root} if multi_root else {}
            srv = Server(
                primary,
                SESSION_ENV | expand_env(plain_env, models_dir),
                (log_root or Path(tempfile.gettempdir()))
                / f"{sid.replace('/', '_')}.log",
                **server_kw,
            )
            load_s = srv.wait_ready()
            multi_vars: dict = {}
            if links is not None:
                ids = [
                    m["id"]
                    for m in srv.client()
                    .get(
                        "/v1/models",
                        headers={"Authorization": f"Bearer {srv.token}"}
                        if srv.token
                        else {},
                    )
                    .json()["data"]
                ]

                def pick(n):
                    return next((i for i in ids if i == n or i.endswith("/" + n)), n)

                multi_vars = {
                    "multi_models": ",".join(ids),
                    "multi_a": pick(primary.name),
                    "multi_b": pick(next((n for n in links if n != primary.name), "")),
                    "multi_c": pick(
                        list(n for n in links if n != primary.name)[1]
                        if len(links) > 2
                        else ""
                    ),
                    "multi_b_path": str(
                        next((p for n, p in links.items() if n != primary.name), "")
                    ),
                }
                multi_vars["multi_b_hf_snapshot"] = (
                    hub_snapshot(
                        Path(multi_vars["multi_b_path"]),
                        Path(
                            tempfile.mkdtemp(prefix="verify-hub-", dir=log_root or None)
                        ),
                    )
                    if multi_vars["multi_b_path"]
                    else ""
                )
            emit({**base, "status": "running", "load_s": round(load_s, 2)})
            rec = diag.Recorder()
            ctx = Ctx(
                client=reasoning_budget.wrap(
                    rec.attach(srv.client()), entry, srv.model_id, rec.notes
                ),
                model=entry,
                items=items,
                notes=rec.notes,
                vars={
                    "model": srv.model_id,
                    "nonce": uuid.uuid4().hex[:12],
                    "server_log": str(srv.log),
                    "model_dir": str(srv.model_dir),
                    **({"auth_token": srv.token} if srv.token else {}),
                    **multi_vars,
                },
            )
            power_sampler = power.PowerSampler(notes=rec.notes)
            power_sampler.start()
            try:
                statuses += runner.execute(
                    runner.Plan(cells, []),
                    ctx,
                    emit,
                    run_id=run_id,
                    session_id=sid,
                    model=entry["id"],
                )
            finally:
                power.flush(
                    power_sampler.stop(),
                    None,
                    run_id=run_id,
                    source="session",
                    model=entry["id"],
                    error=power_sampler.error,
                )
            diag.flush(
                rec,
                None,
                run_id=run_id,
                source="session",
                model=entry["id"],
                tree=REPO_ROOT,
            )
            emit({**base, "status": "done", "load_s": round(load_s, 2)})
        except Exception as exc:
            for c in cells:
                for e in runner.cell_events(
                    run_id,
                    sid,
                    entry["id"],
                    c,
                    Outcome("NOT_RUN", [f"session did not run: {exc}"[:400]]),
                    0.0,
                ):
                    emit(e)
            statuses += ["NOT_RUN"] * len(cells)
            emit({**base, "status": "INFRA"})
        finally:
            if srv is not None:
                srv.stop()
            if multi_root is not None:
                shutil.rmtree(multi_root, ignore_errors=True)
    return statuses


def _run_own_server_cells(
    entry,
    cells,
    env,
    sid,
    base,
    items,
    emit,
    *,
    run_id,
    models_dir,
    log_root,
    arm: dict | None = None,
) -> list[str]:
    """The cells of an OWN_KEY group: no session server; each cell starts its own (restart_case) from the model directory and the session
    environment given here. A checkpoint that is not on disk is INFRA for the group, like a server that does not come up."""
    try:
        primary = resolve_model_dir(entry, model_dirs(models_dir))
    except Exception as exc:
        for c in cells:
            for e in runner.cell_events(
                run_id,
                sid,
                entry["id"],
                c,
                Outcome("NOT_RUN", [f"session did not run: {exc}"[:400]]),
                0.0,
            ):
                emit(e)
        emit({**base, "status": "INFRA"})
        return ["NOT_RUN"] * len(cells)
    plain = {k: v for k, v in dict(env).items() if k not in (OWN_KEY, MULTI_KEY)}
    ctx = Ctx(
        model=entry,
        items=items,
        vars={
            "model_dir": str(primary),
            "server_env": SESSION_ENV | expand_env(plain, models_dir),
            "log_root": str(log_root or tempfile.gettempdir()),
            "nonce": uuid.uuid4().hex[:12],
            **(
                {
                    "arm_tree": arm["tree"],
                    **({"arm_python": arm["python"]} if arm.get("python") else {}),
                }
                if arm and arm.get("tree")
                else {}
            ),
        },
    )
    out = runner.execute(
        runner.Plan(cells, []),
        ctx,
        emit,
        run_id=run_id,
        session_id=sid,
        model=entry["id"],
    )
    emit({**base, "status": "done", "load_s": 0.0})
    return out


def qa_fixture(root: Path) -> str:
    """A throwaway result store with one failing and one passing run: what the read-only QA routes are checked against.
    It is a fixture of the routes' contract, written to a temp directory and never to the real store."""
    from .store import ResultStore

    st = ResultStore(root)
    for rid, started, bad in (("fixture-old", 1.0, False), ("fixture-new", 2.0, True)):
        st.append(
            rid,
            {
                "t": "run",
                "run_id": rid,
                "tier": "merge",
                "device": "inproc",
                "started": started,
                "ended": started + 1,
                "verdict": "FAIL" if bad else "PASS",
                "commit_sha": "abc123def",
                "branch": "main",
            },
        )
        st.append(
            rid,
            {
                "t": "session",
                "session_id": f"{rid}/s",
                "run_id": rid,
                "model": "m",
                "loads": 1,
                "status": "done",
                "load_s": 1.5,
            },
        )
        st.append(
            rid,
            {
                "t": "cell",
                "run_id": rid,
                "cell_id": "ok",
                "session_id": f"{rid}/s",
                "model": "m",
                "variant": "default",
                "status": "PASS",
                "wall_s": 0.1,
            },
        )
        st.append(
            rid,
            {
                "t": "cell",
                "run_id": rid,
                "cell_id": "bad",
                "session_id": f"{rid}/s",
                "model": "m",
                "variant": "default",
                "status": "FAIL" if bad else "PASS",
                "wall_s": 0.1,
                "reasons": ["fixture reason"],
            },
        )
        st.append(
            rid,
            {
                "t": "metric",
                "run_id": rid,
                "cell_id": "ok",
                "name": "decode_tps",
                "value": 12.5 if bad else 10.0,
                "unit": "tok/s",
                "kind": "speed",
            },
        )
        st.append(
            rid,
            {
                "t": "coverage",
                "run_id": rid,
                "item_id": "route:GET /x",
                "status": "FAIL" if bad else "PASS",
                "cell_ids": ["bad"],
            },
        )
    st.close()
    return str(root)


def run_inproc(plan: runner.Plan, items, emit: Emit, *, run_id: str) -> list[str]:
    """The in-process cells (no model): one app start for all of them."""
    from . import target

    sid = f"{run_id}/inproc"
    base = {
        "t": "session",
        "session_id": sid,
        "run_id": run_id,
        "model": "inproc",
        "cfg_hash": "",
        "loads": 1,
        "reloads": 0,
    }
    emit({**base, "status": "running"})
    t0 = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="verify-fixture-") as fixture,
        target.inproc() as client,
    ):
        load_s = round(time.monotonic() - t0, 2)
        ctx = Ctx(
            client=client, items=items, vars={"qa_fixture": qa_fixture(Path(fixture))}
        )
        statuses = runner.execute(
            plan, ctx, emit, run_id=run_id, session_id=sid, model="inproc"
        )
    emit({**base, "status": "done", "load_s": load_s})
    return statuses
