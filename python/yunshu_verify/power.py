"""Reporting-only power record of a verify session: SoC CPU + GPU energy, GPU active fraction and GPU P-state residency, sampled once a
second in the background and attributed to the cell that was running, written next to the diag rows (``<results>/diag/<run_id>.power.jsonl``).

The label is fixed: "SoC CPU+GPU energy (excludes DRAM/SSD/fans)". The source is IOReport's Energy Model through
``yunshu_engine.telemetry.apple.EnergySampler`` (no root; ``powermetrics`` reads the same counters). Nothing here changes a verdict or tunes
anything, and a host without IOReport records nothing. A whole-system SMC power read is deliberately absent: there is no documented
unprivileged interface for it."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

LABEL = "SoC CPU+GPU energy (excludes DRAM/SSD/fans)"
INTERVAL_S = 1.0


class PowerSampler:
    """Samples ``factory()`` (an object with ``read() -> reading`` and ``close()``) every ``interval`` seconds on a daemon thread. A reading
    exposes ``seconds``, ``gpu_watts``, ``watts`` (``CPU Energy`` key), ``gpu_active_fraction()`` and ``gpu_states``."""

    def __init__(
        self,
        notes: dict | None = None,
        factory: Callable[[], Any] | None = None,
        interval: float = INTERVAL_S,
    ):
        self.notes = notes if notes is not None else {}
        self.interval = interval
        self.samples: list[dict] = []
        self.error: str | None = None
        self._factory = factory
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        try:
            if self._factory is None:
                from yunshu_engine.telemetry import apple

                if not apple.available():
                    self.error = "IOReport unavailable"
                    return False
                self._factory = apple.EnergySampler
            self._sampler = self._factory()
        except Exception as exc:  # noqa: BLE001 - power is optional
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            return False
        self._thread = threading.Thread(target=self._run, name="yv-power", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                r = self._sampler.read()
                self.samples.append(
                    {
                        "ts": time.time(),
                        "cell": self.notes.get("current_cell"),
                        "seconds": float(r.seconds),
                        "cpu_w": r.watts.get("CPU Energy"),
                        "gpu_w": r.gpu_watts,
                        "gpu_active": r.gpu_active_fraction(),
                        "gpu_states": [[n, v] for n, v in r.gpu_states if v],
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"[:200]
                return

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with contextlib.suppress(Exception):
            self._sampler.close()
        return self.samples


def summarize(samples: list[dict]) -> dict[str, dict]:
    """Per cell (``None`` -> ``"(no cell)"``): sample count, seconds, mean / max CPU and GPU W, SoC energy J (CPU + GPU, W x s),
    mean GPU active fraction and the share of GPU time per P-state."""
    by: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by[s.get("cell") or "(no cell)"].append(s)
    out: dict[str, dict] = {}
    for cell, rows in by.items():
        secs = sum(r["seconds"] for r in rows) or 0.0

        def mean(key: str, rows=rows, secs=secs) -> float | None:
            vals = [(r[key], r["seconds"]) for r in rows if r.get(key) is not None]
            w = sum(t for _, t in vals)
            return sum(v * t for v, t in vals) / w if w else None

        def peak(key: str, rows=rows) -> float | None:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return max(vals) if vals else None

        states: dict[str, float] = defaultdict(float)
        for r in rows:
            for n, v in r.get("gpu_states") or []:
                states[n] += v
        tot = sum(states.values())
        joules = sum(
            ((r.get("cpu_w") or 0.0) + (r.get("gpu_w") or 0.0)) * r["seconds"]
            for r in rows
        )
        out[cell] = {
            "samples": len(rows),
            "seconds": round(secs, 2),
            "cpu_w_mean": mean("cpu_w"),
            "cpu_w_max": peak("cpu_w"),
            "gpu_w_mean": mean("gpu_w"),
            "gpu_w_max": peak("gpu_w"),
            "soc_energy_j": round(joules, 2),
            "gpu_active_mean": mean("gpu_active"),
            "gpu_state_share": {n: v / tot for n, v in sorted(states.items())}
            if tot
            else {},
        }
    return out


def flush(
    samples: list[dict],
    results: Path | str | None,
    *,
    run_id: str,
    source: str,
    model: str,
    error: str | None = None,
) -> int:
    """Write the summary record then the raw samples; returns the sample count. Never raises."""
    if not samples:
        return 0
    try:
        from .store import default_root

        out = (Path(results) if results else default_root()) / "diag"
        out.mkdir(parents=True, exist_ok=True)
        head = {
            "kind": "power_summary", "label": LABEL, "public": False, "run_id": run_id, "source": source, "model": model,
            "ts": time.time(), "interval_s": INTERVAL_S, "error": error, "cells": summarize(samples),
        }  # fmt: skip
        with open(out / f"{run_id}.power.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(head) + "\n")
            for s in samples:
                f.write(json.dumps({"kind": "power", "run_id": run_id, **s}) + "\n")
        return len(samples)
    except Exception:  # noqa: BLE001
        return 0
