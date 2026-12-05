"""The leak behind the xdist flake of test_verify_m3sweep: tfbench.main() ran in a test and left its heartbeat thread printing into the
captured stdout of later tests (scripts/research/tfbench.py ``_start_heartbeat`` now returns a stop event that main() sets)."""

from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))


def test_tfbench_main_stops_its_heartbeat_thread(monkeypatch, capsys):
    import tfbench

    monkeypatch.setattr(tfbench, "_main", lambda: 7)
    started = []
    real = tfbench._start_heartbeat
    monkeypatch.setattr(
        tfbench,
        "_start_heartbeat",
        lambda *a, **k: started.append(real(0.01, 600.0)) or started[-1],
    )
    assert tfbench.main() == 7
    assert started and started[0].is_set()
    for t in threading.enumerate():
        if t.name == "tfbench-heartbeat":
            t.join(timeout=2)
    assert not [
        t
        for t in threading.enumerate()
        if t.name == "tfbench-heartbeat" and t.is_alive()
    ]
    capsys.readouterr()


def test_tfbench_main_stops_its_heartbeat_when_the_run_raises(monkeypatch):
    import tfbench

    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(tfbench, "_main", boom)
    stops = []
    real = tfbench._start_heartbeat
    monkeypatch.setattr(
        tfbench,
        "_start_heartbeat",
        lambda *a, **k: stops.append(real(0.01, 600.0)) or stops[-1],
    )
    with contextlib.suppress(RuntimeError):
        tfbench.main()
    assert stops[0].is_set()
