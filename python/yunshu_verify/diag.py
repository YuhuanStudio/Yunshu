"""Diagnostic rows from correctness runs: the engine's own absolute numbers (the ``X-Yunshu-*`` headers of every non-streaming answer) that a
smoke / identity / apc / gate session already receives, written next to the results store with the full environment they ran in.

They are labelled ``diagnostic`` and never public: no pairing, no interval, whatever else the host was doing. ``trend.collect_diag`` reads
them as their own protocol (``diag``), so they never mix with the paired rows. File: ``<results>/diag/<run_id>.jsonl``, append-only; the first
line of a session is its ``session`` record (commit, dirty flag, environment fingerprint), every later line one ``req`` record."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

HEADERS = {
    "ttft_ms": "x-yunshu-ttft-ms",
    "decode_tps": "x-yunshu-decode-tps",
    "prefill_tps": "x-yunshu-prefill-tps",
    "cached_tokens": "x-yunshu-cached-tokens",
    "total_ms": "x-yunshu-total-ms",
}


def _num(v: str | None) -> float | None:
    try:
        return None if v is None else float(v)
    except ValueError:
        return None


class Recorder:
    """httpx event hooks that keep one row per answer carrying engine numbers. Thread-safe; never raises into the request."""

    def __init__(self, notes: dict | None = None):
        self.rows: list[dict] = []
        self.notes = notes if notes is not None else {}
        self._lock = threading.Lock()
        self._inflight = 0
        self._conc: dict[int, int] = {}

    def attach(self, client: Any) -> Any:
        hooks = getattr(client, "event_hooks", None)
        if hooks is None:  # an in-process test client has no hooks: nothing to record
            return client
        hooks["request"] = [*hooks.get("request", []), self._on_request]
        hooks["response"] = [*hooks.get("response", []), self._on_response]
        return client

    def _on_request(self, request: Any) -> None:
        with self._lock:
            self._inflight += 1
            self._conc[id(request)] = self._inflight

    def _on_response(self, response: Any) -> None:
        try:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)
                conc = self._conc.pop(id(response.request), 1)
            h = response.headers
            vals = {k: _num(h.get(v)) for k, v in HEADERS.items()}
            if vals["decode_tps"] is None and vals["ttft_ms"] is None:
                return
            usage: dict = {}
            if "json" in (h.get("content-type") or ""):
                response.read()
                body = response.json()
                usage = body.get("usage") or {} if isinstance(body, dict) else {}
            row = {
                "kind": "req",
                "ts": time.time(),
                "cell": self.notes.get("current_cell"),
                "path": response.request.url.path,
                "concurrency": conc,
                "prompt_tokens": usage.get("prompt_tokens")
                or usage.get("input_tokens"),
                "completion_tokens": usage.get("completion_tokens")
                or usage.get("output_tokens"),
                "cache_tier": h.get("x-yunshu-cache-tier"),
                "spec": h.get("x-yunshu-spec"),
                **{k: v for k, v in vals.items() if v is not None},
            }
            with self._lock:
                self.rows.append(row)
        except Exception:  # noqa: BLE001 - a diagnostic must never change a request
            return


def tree_state(tree: Path) -> tuple[str, int]:
    """(HEAD commit, dirty flag) of the tree a session served; ('', 0) when it is not a git tree."""

    def git(*a: str) -> str:
        try:
            return subprocess.run(
                ["git", *a], cwd=tree, capture_output=True, text=True, timeout=20
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return git("rev-parse", "HEAD"), int(
        bool(git("status", "--porcelain", "--untracked-files=no"))
    )


def flush(
    rec: Recorder,
    results: Path | str | None,
    *,
    run_id: str,
    source: str,
    model: str,
    tree: Path,
    arm: str | None = None,
) -> int:
    """Append the session record and the rows; returns the row count. Never raises (a diagnostic does not fail a run)."""
    if not rec.rows:
        return 0
    try:
        from .store import default_root
        from .store import runs as run_tables

        commit, dirty = tree_state(tree)
        root = Path(results) if results else default_root()
        out = root / "diag"
        out.mkdir(parents=True, exist_ok=True)
        head = {
            "kind": "session", "label": "diagnostic", "public": False, "run_id": run_id, "source": source, "arm": arm, "model": model,
            "commit": commit, "dirty": dirty, "env": run_tables.fingerprint(tree, commit or None), "ts": time.time(),
        }  # fmt: skip
        with open(out / f"{run_id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(head) + "\n")
            for r in rec.rows:
                f.write(
                    json.dumps({**r, "run_id": run_id, "source": source, "arm": arm})
                    + "\n"
                )
        return len(rec.rows)
    except Exception:  # noqa: BLE001
        return 0
