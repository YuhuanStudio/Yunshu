"""Run a stage's cells as gpuq jobs: resumable, fail-fast, fail closed."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .core import VERIFY_ROOT, Gpuq, InfraError, RunDir, sha

Validator = Callable[[Path], "tuple[bool, str]"]
# A timing cell whose job was CPU-contended or paused is resubmitted at most this many times.
TIMING_RETRIES = 2


@dataclass
class Cell:
    stage: str
    key: str  # unique within the stage, e.g. "base-1024"
    argv: list  # may contain "{out}" (replaced by the attempt file)
    mem_gb: float = 24
    timeout_min: float = 20
    stall_min: float = 10
    quiet: bool = False
    needs_out: bool = (
        True  # False: the tool writes its own evidence (quality); only rc matters
    )
    validate: Validator | None = None
    # extra attempts for a contended or paused timing cell
    retries: int = TIMING_RETRIES
    priority: int = 0
    meta: dict = field(default_factory=dict)
    # Deterministic evidence (greedy digests of a base arm) that any run with the same inputs may
    # reuse: a content key (commit, env, model, harness hash, cell parameters), never run paths.
    share_key: str = ""
    cwd: Path | None = None  # pinned source tree for remote route probes
    device: str = ""  # "any": small-model liveness cells may run on the M3 lane
    cwd: Path | None = None  # remote snapshots must come from this pinned arm

    @property
    def sig(self) -> str:
        return (
            sha(self.argv, self.quiet, str(self.cwd))
            if self.cwd
            else sha(self.argv, self.quiet)
        )


@dataclass
class CellResult:
    key: str
    ok: bool
    reason: str = ""
    job: str = ""
    evidence: Path | None = None
    contended: bool = False
    cached: bool = False


def timing_rejected(r: CellResult) -> bool:
    """A timing cell whose measurement was not trusted (contended or paused job), not a failure of
    the change: the cell is resubmitted, and a verdict that stays rejected is INCONCLUSIVE."""
    return not r.ok and (r.contended or "timing not trusted" in r.reason)


def reprioritize_run(run, gq: Gpuq, priority: int) -> list:
    """Make `priority` the run's priority for every later cell and move its queued jobs to it.
    Cells with an explicit cell priority keep theirs. Returns the job ids that moved."""
    run.set_priority(priority)
    moved: list = []
    for stage_file in sorted(run.path.glob("*.jsonl")):
        stage = stage_file.stem
        queued: dict = {}  # cell key -> its latest submission that has no outcome yet
        for r in run.rows(stage):
            if r.get("ev") == "cell_submitted":
                queued[r.get("cell")] = r
            elif r.get("ev") in ("cell_done", "cell_cancelled"):
                queued.pop(r.get("cell"), None)
        for sub in queued.values():
            if sub.get("inherit", True) and gq.reprioritize(sub["job"], priority):
                moved.append(sub["job"])
    return moved


def default_validate(path: Path) -> tuple[bool, str]:
    """Fail closed: evidence must exist and end with a record that says complete=true."""
    from .core import read_jsonl

    rows = read_jsonl(path)
    if not rows:
        return False, f"no evidence in {path.name}"
    if not any(r.get("complete") is True for r in rows):
        return False, f"{path.name} has no complete=true record (job ended early)"
    return True, ""


class Executor:
    def __init__(
        self,
        run: RunDir,
        gq: Gpuq,
        label: str,
        log: Callable[[str], None] = print,
        priority: int = 0,
        cache_dir: Path | None = None,
    ):
        self.cache_dir = (
            cache_dir if cache_dir is not None else VERIFY_ROOT / "cellcache"
        )
        self.run, self.gq, self.label, self.log = run, gq, label, log
        self._base_priority = priority
        self.jobs: list = []  # (stage, cell, job id) for the verdict

    @property
    def priority(self) -> int:
        """The run's current priority: `yv reprioritize` may change it while this run is live."""
        return self.run.priority_override(self._base_priority)

    # -- helpers
    def _cached(self, cell: Cell) -> CellResult | None:
        done = None
        for r in self.run.rows(cell.stage):
            if r.get("ev") == "cell_done" and r.get("cell") == cell.key:
                done = r
        if done and done.get("ok") and done.get("sig") == cell.sig:
            ev = self.run.cell_path(cell.stage, cell.key)
            if cell.needs_out:
                # cached evidence is re-validated: a truncated or edited file is not a pass
                ok, _ = (
                    (cell.validate or default_validate)(ev)
                    if ev.exists()
                    else (False, "")
                )
            else:
                ok = True
            if ok:
                self.jobs.append((cell.stage, cell.key, done.get("job", ""), True))
                return CellResult(
                    cell.key, True, "", done.get("job", ""), ev, False, True
                )
        return None

    def _shared(self, cell: Cell) -> CellResult | None:
        """Evidence another run already produced for the same inputs (see Cell.share_key)."""
        if not cell.share_key or not cell.needs_out:
            return None
        src = self.cache_dir / f"{cell.share_key}.jsonl"
        ok, _ = (
            (cell.validate or default_validate)(src) if src.exists() else (False, "")
        )
        if not ok:
            return None
        final = self.run.cell_path(cell.stage, cell.key)
        shutil.copyfile(src, final)
        self.run.append(
            cell.stage,
            {
                "ev": "cell_done",
                "cell": cell.key,
                "job": f"cache:{cell.share_key}",
                "sig": cell.sig,
                "ok": True,
                "rc": 0,
                "state": "cached",
                "contended": False,
                "reason": "",
            },
        )
        self.jobs.append((cell.stage, cell.key, f"cache:{cell.share_key}", True))
        return CellResult(
            cell.key, True, "", f"cache:{cell.share_key}", final, False, True
        )

    def _attempts(self, cell: Cell) -> int:
        return sum(
            1
            for r in self.run.rows(cell.stage)
            if r.get("ev") == "cell_submitted" and r.get("cell") == cell.key
        )

    def _inflight(self, cell: Cell) -> tuple[str, int] | None:
        """A job submitted by an earlier invocation that has no recorded outcome: re-attach."""
        sub = None
        for r in self.run.rows(cell.stage):
            if r.get("cell") != cell.key:
                continue
            if r.get("ev") == "cell_submitted" and r.get("sig") == cell.sig:
                sub = r
            elif r.get("ev") in ("cell_done", "cell_cancelled"):
                sub = None
        if sub:
            try:
                j = self.gq.resolve(sub["job"])
            except InfraError:
                return None
            if j.state in ("pending", "running") or (
                j.terminal and sub.get("attempt") is not None
            ):
                return j.id, int(sub["attempt"])
        return None

    def _submit(self, cell: Cell, attempt: int) -> str:
        out = self.run.cell_path(cell.stage, cell.key, f"a{attempt}.jsonl")
        if out.exists():
            out.unlink()
        argv = [str(a).replace("{out}", str(out)) for a in cell.argv]
        jid = self.gq.submit(
            f"{self.label}-{cell.stage}-{cell.key}-a{attempt}-{cell.sig[:4]}",
            argv,
            timeout_min=cell.timeout_min,
            stall_min=cell.stall_min,
            mem_gb=cell.mem_gb,
            priority=cell.priority if cell.priority else self.priority,
            quiet=cell.quiet,
            out=out if cell.needs_out else None,
            expect_complete=cell.needs_out,
            device=cell.device,
            **({"cwd": cell.cwd} if cell.cwd else {}),
        )
        self.run.append(
            cell.stage,
            {
                "ev": "cell_submitted",
                "cell": cell.key,
                "job": jid,
                "attempt": attempt,
                "sig": cell.sig,
                "argv": argv,
                # an explicit cell priority is not moved by `yv reprioritize`
                "inherit": not cell.priority,
            },
        )
        self.log(f"submitted {cell.stage}/{cell.key} -> {jid}")
        return jid

    def _finish(self, cell: Cell, jid: str, attempt: int) -> CellResult:
        j = self.gq.wait(jid)
        out = self.run.cell_path(cell.stage, cell.key, f"a{attempt}.jsonl")
        ok, reason = True, ""
        if j.state != "done" or j.rc != 0:
            ok = False
            # the job record's summary leads with the real error line (gpuq.result_summary)
            tail = j.d.get("summary") or self.gq.log_tail(j.id, 6)
            reason = f"job {j.id} {j.state} rc={j.rc}: " + tail
        elif cell.needs_out:
            # A validator that raises fails this cell with its exception text; it must not
            # abort the run as an infra error (the job itself finished, HARNESS_BUGS 19).
            try:
                ok, reason = (cell.validate or default_validate)(out)
            except Exception as exc:  # noqa: BLE001
                ok, reason = False, f"validator raised {type(exc).__name__}: {exc}"
            if not ok:
                reason = f"job {j.id}: {reason}"
        if ok and cell.quiet and j.contended:
            ok, reason = False, f"job {j.id} was CPU-contended (timing not trusted)"
        paused = bool(j.d.get("pauses") or j.d.get("paused"))
        if ok and cell.quiet and paused:
            ok, reason = False, f"job {j.id} was paused (timing not trusted)"
        final = self.run.cell_path(cell.stage, cell.key)
        if ok and cell.needs_out:
            # Keep gpuq's declared output for digest/watchdog; promote a copy atomically.
            promoted = final.with_suffix(".tmp")
            shutil.copyfile(out, promoted)
            os.replace(promoted, final)
            if cell.share_key:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_dir / f".{cell.share_key}.tmp"
                shutil.copyfile(final, tmp)
                os.replace(tmp, self.cache_dir / f"{cell.share_key}.jsonl")
        self.run.append(
            cell.stage,
            {
                "ev": "cell_done",
                "cell": cell.key,
                "job": j.id,
                "attempt": attempt,
                "sig": cell.sig,
                "ok": ok,
                "rc": j.rc,
                "state": j.state,
                "contended": j.contended,
                "paused": paused,
                "reason": reason,
            },
        )
        self.jobs.append((cell.stage, cell.key, j.id, False))
        self.log(f"{cell.stage}/{cell.key}: {'ok' if ok else 'FAILED'} {reason[:200]}")
        return CellResult(
            cell.key,
            ok,
            reason,
            j.id,
            final if ok and cell.needs_out else None,
            # only a job that finished can have had its timing interrupted: a failed one
            # (server exited early, rc != 0) is a failure, rerunning it changes nothing
            # (60 such reruns in 10 days, audit 2026-11-02)
            bool(j.contended) and j.state == "done" and j.rc == 0,
        )

    # -- API
    def run_cells(self, cells: list) -> dict:
        """Submit bounded windows, preserving cell order and fail-fast behavior."""
        try:
            window = int(os.environ.get("YV_MAX_PENDING", "6"))
        except ValueError as exc:
            raise InfraError("YV_MAX_PENDING must be an integer from 1 to 6") from exc
        if not 1 <= window <= 6:
            raise InfraError("YV_MAX_PENDING must be an integer from 1 to 6")
        results = {}
        for offset in range(0, len(cells), window):
            batch = self._run_cell_batch(cells[offset : offset + window])
            results.update(batch)
            if any(not result.ok for result in batch.values()):
                break
        return results

    def _run_cell_batch(self, cells: list) -> dict:
        """Run every cell not already completed; returns key -> CellResult. Stops at the first
        failure (fail-fast): at most six cells are queued; later batches stay unsubmitted."""
        results: dict = {}
        todo: list = []
        for c in cells:
            hit = self._cached(c) or self._shared(c)
            if hit:
                results[c.key] = hit
                self.log(f"{c.stage}/{c.key}: reused (job {hit.job})")
            else:
                todo.append(c)
        for offset in range(0, len(todo), 6):
            batch = todo[offset : offset + 6]
            live: dict = {}
            for c in batch:
                att = self._inflight(c)
                if att:
                    live[c.key] = att
                    self.log(f"{c.stage}/{c.key}: re-attached to {att[0]}")
                else:
                    n = self._attempts(c) + 1
                    live[c.key] = (self._submit(c, n), n)
            for c in batch:
                jid, attempt = live[c.key]
                r = self._finish(c, jid, attempt)
                tries = 0
                while timing_rejected(r):
                    tries += 1
                    if tries > c.retries:
                        break
                    self.log(f"{c.stage}/{c.key}: timing interrupted, rerunning")
                    n = self._attempts(c) + 1
                    r = self._finish(c, self._submit(c, n), n)
                results[c.key] = r
                if not r.ok:
                    for k2, (j2, _a) in live.items():
                        if k2 != c.key and k2 not in results:
                            # A sibling that already started keeps its result as evidence
                            # for a resume; only work that has not started is dropped (18 of
                            # 29 cancelled jobs had already finished, audit 2026-11-02).
                            try:
                                started = self.gq.job(j2).state in ("running", "done")
                            except Exception:  # unknown: cancel as before
                                started = False
                            if started:
                                results[k2] = self._finish(
                                    next(x for x in batch if x.key == k2), j2, _a
                                )
                                continue
                            self.gq.cancel(j2)
                            self.run.append(
                                c.stage,
                                {
                                    "ev": "cell_cancelled",
                                    "cell": k2,
                                    "job": j2,
                                    "why": f"{c.key} failed",
                                },
                            )
                    return results
        return results
