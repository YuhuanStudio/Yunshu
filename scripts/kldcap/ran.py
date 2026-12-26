"""What a capture server really ran: the source lines of the arm's own packages and the engagement counters, per request group.

``Tracer`` runs inside the hooked server. Each line of a file under ``<tree>/python`` is reported once per phase by ``sys.monitoring`` and
then switched off, so the cost is one callback per distinct line. A phase starts when the job driver asks for it (``begin``, a file handshake
answered by a thread here), before the first request of a group kind: what loading, the load probes and the warm-up request ran is phase
``load`` and never counts as "the capture ran it". ``_ran.json`` = ``{phase: {"lines": {file: [line, ...]}, "counters": {name: count}}}``; a
second server process on the same directory (the SSD cell's restart) adds to it.

``yunshu_verify/diffrun.py`` holds a candidate's changed code against this file. Nothing here knows about the change, so a cached capture
answers for any base."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

FILE = "_ran.json"
REQUEST = "_ran.request.json"
LOAD = "load"
POLL_S = 0.05


def load(path: Path) -> dict:
    try:
        doc: dict = json.loads(path.read_text())
        # gpuq stamps its device fields into every dict of a finished job's JSON, at every depth
        return {
            phase: dict(
                lines={f: v for f, v in got["lines"].items() if isinstance(v, list)},
                counters={
                    k: n
                    for k, n in got.get("counters", {}).items()
                    if isinstance(n, int)
                },
            )
            for phase, got in doc.items()
            if isinstance(got, dict) and "lines" in got
        }
    except FileNotFoundError:
        return {}


class Tracer:
    def __init__(self, tree: Path, outdir: Path):
        self.root = str(Path(tree).resolve() / "python") + "/"
        self.outdir = Path(outdir)
        self.phase = LOAD
        self.lines: dict[str, dict[str, set[int]]] = {LOAD: {}}
        self.counters: dict[str, dict[str, int]] = {LOAD: {}}
        self._base: dict[str, int] = {}  # counters at the start of the phase
        self._old = load(
            self.outdir / FILE
        )  # an earlier server process of this capture
        self._lock = threading.Lock()
        self._names: dict[str, str | None] = {}

    # ---- lines -------------------------------------------------------------------------------------------------
    def _rel(self, filename: str) -> str | None:
        got = self._names.get(filename, "")
        if got == "":
            full = str(Path(filename).resolve()) if filename[:1] == "/" else filename
            got = full[len(self.root) :] if full.startswith(self.root) else None
            self._names[filename] = got
        return got

    def _line(self, code, line: int):
        rel = self._rel(code.co_filename)
        if rel is not None:
            self.lines[self.phase].setdefault(rel, set()).add(line)
        return sys.monitoring.DISABLE

    def start(self) -> None:
        m = sys.monitoring
        m.use_tool_id(m.COVERAGE_ID, "yunshu-quality")
        m.register_callback(m.COVERAGE_ID, m.events.LINE, self._line)
        m.set_events(m.COVERAGE_ID, m.events.LINE)
        threading.Thread(target=self._serve, daemon=True, name="qg-ran").start()

    def stop(self) -> None:
        m = sys.monitoring
        m.set_events(m.COVERAGE_ID, 0)
        m.free_tool_id(m.COVERAGE_ID)
        self.flush()

    # ---- counters ----------------------------------------------------------------------------------------------
    @staticmethod
    def _counts() -> dict[str, int]:
        # this thread also looks while the engine is being imported: a module half way through its import has no ``snapshot`` yet, and has
        # counted nothing (1225-094137: the thread died of it, and every later request to it went unanswered)
        snapshot = getattr(
            sys.modules.get("yunshu_engine.engagement"), "snapshot", None
        )
        return {k: v["count"] for k, v in snapshot().items()} if snapshot else {}

    def _settle_counters(self) -> None:
        now = self._counts()
        self.counters[self.phase] = {
            k: v - self._base.get(k, 0)
            for k, v in now.items()
            if v > self._base.get(k, 0)
        }

    # ---- phases ------------------------------------------------------------------------------------------------
    def begin(self, phase: str) -> None:
        with self._lock:
            if phase == self.phase:
                return
            self._settle_counters()
            # a kind that comes back (its groups are interleaved) keeps what it had
            self._base = {
                k: v - self.counters.get(phase, {}).get(k, 0)
                for k, v in self._counts().items()
            }
            self.lines.setdefault(phase, {})
            self.counters.setdefault(phase, {})
            self.phase = phase
        sys.monitoring.restart_events()

    def document(self) -> dict:
        self._settle_counters()
        out: dict = {}
        for phase in {*self._old, *self.lines}:
            old = self._old.get(phase, {})
            lines = {f: set(v) for f, v in old.get("lines", {}).items()}
            for f, v in list(self.lines.get(phase, {}).items()):
                lines.setdefault(f, set()).update(list(v))
            counts = dict(old.get("counters", {}))
            for k, n in self.counters.get(phase, {}).items():
                counts[k] = counts.get(k, 0) + n
            out[phase] = dict(
                lines={f: sorted(v) for f, v in sorted(lines.items())}, counters=counts
            )
        return out

    def flush(self) -> None:
        with self._lock:
            tmp = self.outdir / (FILE + ".tmp")
            tmp.write_text(json.dumps(self.document()))
            tmp.rename(self.outdir / FILE)

    def _serve(self) -> None:
        """Answers the job driver: ``{"phase": name}`` starts a phase, ``{"flush": true}`` writes the file; the request file is removed
        when done. Writes on its own every second too, so a killed server loses at most that much."""
        req = self.outdir / REQUEST
        last = 0.0
        while True:
            time.sleep(POLL_S)
            try:
                doc = json.loads(req.read_text()) if req.is_file() else None
            except (OSError, ValueError):
                continue
            if doc is None and time.monotonic() - last < 1.0:
                continue
            if doc is not None and doc.get("phase"):
                self.begin(doc["phase"])
            self.flush()
            last = time.monotonic()
            if doc is not None:
                req.unlink(missing_ok=True)


def ask(outdir: Path, timeout: float = 20.0, **request) -> None:
    """The job driver's side: post a request and wait until the server's tracer has done it (fail closed)."""
    f = Path(outdir) / REQUEST
    tmp = Path(outdir) / (REQUEST + ".tmp")
    tmp.write_text(json.dumps(request))
    tmp.rename(f)
    end = time.monotonic() + timeout
    while f.is_file():
        if time.monotonic() > end:
            f.unlink(missing_ok=True)
            raise RuntimeError(
                f"the capture server's line tracer did not answer {request}"
            )
        time.sleep(0.02)
