"""Attribution pilot for the per-process fast/slow TTFT state (27B ttft_prefix@8k ~148 vs ~195 ms, warm@8k 21 vs 27-29 ms).

Starts servers one process at a time (``solo``) or two resident together (``pair``, as the A/A speed run does), and per process
records the memory ledger (GET /v1/yunshu/memory) after load, before the first 8k request and after the samples, the host memory
(vm_stat, swap, pmset thermal), and per sample the ttft, cached tokens and wall time of ttft_warm@8k / ttft_prefix@8k.
Output: one JSON line per event in --out. Exits nonzero on the first failed sample (no evidence = failure).

    python scripts/research/speedstate_pilot.py --model DIR --out FILE --plan solo,solo,pair,pair --samples 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402


def host_state() -> dict:
    """Host memory and thermal state, read with the system tools (each failure is recorded, not hidden)."""
    out: dict = {}
    for key, cmd in (
        ("vm_stat", ["vm_stat"]),
        ("swap", ["sysctl", "vm.swapusage"]),
        ("therm", ["pmset", "-g", "therm"]),
    ):
        try:
            out[key] = subprocess.run(
                cmd, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            out[key] = f"error: {type(exc).__name__}: {exc}"
    return out


def ledger(client) -> dict:
    r = client.get("/v1/yunshu/memory", timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"/v1/yunshu/memory -> {r.status_code}")
    return r.json()


def classify(per_process: dict[str, list[float]], split: float = 0.12) -> dict:
    """Fast/slow call for one process: its median prefix ttft against the lowest process median (``split`` = relative gap)."""
    med = {k: statistics.median(v) for k, v in per_process.items() if v}
    if not med:
        return {}
    low = min(med.values())
    return {k: ("fast" if m <= low * (1 + split) else "slow") for k, m in med.items()}


def run_process(srv, label: str, workloads, samples: int, emit) -> list[float]:
    client = srv.client()
    emit({"t": "loaded", "proc": label, "ledger": ledger(client), "host": host_state()})
    smp = ps.Sampler(client, srv.model_id, workloads, 128)
    emit({"t": "primed", "proc": label, "ledger": ledger(client), "host": host_state()})
    prefix: list[float] = []
    for i in range(samples):
        for w in workloads:
            r = smp.sample(w, f"{label}-{i}")
            emit(
                {
                    "t": "sample",
                    "proc": label,
                    "i": i,
                    "workload": w.name,
                    "ttft_ms": r["ttft_ms"],
                    "cached": r["cached"],
                    "wall_ms": r["wall_ms"],
                    "prompt_tokens": r["prompt_tokens"],
                }
            )
            if w.kind == "ttft_prefix":
                prefix.append(r["ttft_ms"])
    emit({"t": "done", "proc": label, "ledger": ledger(client), "host": host_state()})
    return prefix


def apc_brief(led: dict) -> dict:
    """The prefix-cache owners and storage tiers of one ledger (RAM bytes, tier occupancy): which tier a restore can come from."""
    return {
        "apc": [
            {k: o.get(k) for k in ("kind", "bytes", "source")}
            for o in led.get("owners", [])
            if str(o.get("kind", "")).startswith("apc")
        ],
        "tiers": led.get("storage_tiers"),
        "free_gb": led.get("free_gb"),
        "mlx": {k: (led.get("mlx") or {}).get(k) for k in ("active_gb", "cache_gb")},
    }


def run_mixed(servers, workloads, blocks: int, emit) -> dict[str, list[float]]:
    """The A/A mix: per block every process (order alternating) runs every workload once; the APC ledger is logged every 3 blocks."""
    smps = {
        label: ps.Sampler(srv.client(), srv.model_id, workloads, 128)
        for label, srv in servers
    }
    prefix: dict[str, list[float]] = {label: [] for label, _ in servers}
    for b in range(blocks):
        order = list(servers) if b % 2 == 0 else list(reversed(servers))
        for label, _srv in order:
            for w in workloads:
                r = smps[label].sample(w, f"{label}-{b}")
                emit(
                    {
                        "t": "sample",
                        "proc": label,
                        "i": b,
                        "workload": w.name,
                        "ttft_ms": r["ttft_ms"],
                        "decode_tps": r["decode_tps"],
                        "cached": r["cached"],
                    }
                )
                if w.name == "ttft_prefix@8k":
                    prefix[label].append(r["ttft_ms"])
        if b % 3 == 0:
            for label, srv in servers:
                emit(
                    {
                        "t": "apc",
                        "proc": label,
                        "i": b,
                        **apc_brief(ledger(srv.client())),
                    }
                )
    return prefix


def main(argv: list[str] | None = None, *, factory=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="solo,solo,pair,pair")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--mix", action="store_true", help="the A/A workload mix per block")
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args(argv)
    if factory is None:
        from yunshu_verify.session import SESSION_ENV
        from yunshu_verify.target import Server

        def factory(log):  # noqa: F811
            return Server(Path(a.model), dict(SESSION_ENV), log)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(a.log_dir or out.with_suffix(".logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = out.open("a")

    def emit(ev: dict) -> None:
        fh.write(json.dumps({**ev, "wall": time.time()}) + "\n")
        fh.flush()
        print(
            ev.get("t"),
            ev.get("proc", ""),
            ev.get("i", ""),
            ev.get("ttft_ms", ""),
            flush=True,
        )

    workloads = [
        ps.Workload("ttft_warm", a.size, 60),
        ps.Workload("ttft_prefix", a.size, 60),
    ]
    meds: dict[str, list[float]] = {}
    n = 0
    for step, mode in enumerate(a.plan.split(",")):
        k = 2 if mode == "pair" else 1
        servers = []
        try:
            for slot in range(k):
                n += 1
                srv = factory(log_dir / f"proc{n}.log")
                servers.append((f"{step}{mode}{slot}", srv))
                t0 = time.monotonic()
                srv.wait_ready()
                emit(
                    {
                        "t": "start",
                        "proc": f"{step}{mode}{slot}",
                        "mode": mode,
                        "slot": slot,
                        "load_s": round(time.monotonic() - t0, 2),
                    }
                )
            if a.mix:
                for label, srv in servers:
                    emit(
                        {
                            "t": "loaded",
                            "proc": label,
                            "ledger": ledger(srv.client()),
                            "host": host_state(),
                        }
                    )
                mix = ps.default_workloads(sizes=(1024, a.size))
                meds.update(run_mixed(servers, mix, a.samples, emit))
            else:
                for label, srv in servers:
                    meds[label] = run_process(srv, label, workloads, a.samples, emit)
        except Exception as exc:  # noqa: BLE001
            emit({"t": "error", "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1
        finally:
            for _, srv in servers:
                srv.stop()
    emit(
        {
            "t": "classes",
            "classes": classify(meds),
            "medians": {k: statistics.median(v) for k, v in meds.items()},
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
