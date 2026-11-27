"""A background sampler of ``/v1/yunshu/memory`` for the memory ladder: the stage levels of one request cycle.

Metal's peak only ever rises, so end totals cannot say which stage made it. The sampler records Metal active / peak / pool, the
process footprint and the ledger owners that move with a request (prefix cache RAM, live KV, allocator pool) every ``period_s``
while a request runs and through the handover after its reply (the held reply cache's store into the prefix cache), keeping a
row only when something moved by ``min_move_gib``. The rows are evidence: they itemize a rung's peak against the estimate's terms.
"""

from __future__ import annotations

import threading
import time

GIB = 1 << 30
TRACED_OWNERS = ("apc_ram", "live_kv", "mlx_cache", "other", "apc_draft_window")


def row(j: dict, t: float) -> dict:
    owners = {o["kind"]: (o.get("bytes") or 0) for o in j.get("owners", [])}
    mlx = j.get("mlx") or {}
    out = {
        "t": round(t, 1),
        "active": round((mlx.get("active_bytes") or 0) / GIB, 2),
        "peak": round((mlx.get("peak_bytes") or 0) / GIB, 2),
        "pool": round((mlx.get("cache_bytes") or 0) / GIB, 2),
        "footprint": round(
            ((j.get("process") or {}).get("footprint_bytes") or 0) / GIB, 2
        ),
    }
    for k in TRACED_OWNERS:
        out[k] = round(owners.get(k, 0) / GIB, 2)
    return out


def moved(a: dict, b: dict, min_move: float) -> bool:
    return any(abs(a[k] - b[k]) >= min_move for k in a if k != "t")


class Sampler:
    """``with Sampler(client): ...`` then ``.rows``. The client's GET is thread-safe (httpx)."""

    def __init__(
        self, client, period_s: float = 0.5, min_move_gib: float = 0.1
    ) -> None:
        self.client = client
        self.period_s = period_s
        self.min_move = min_move_gib
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            try:
                r = self.client.get("/v1/yunshu/memory")
                if r.status_code == 200:
                    cur = row(r.json(), time.monotonic() - t0)
                    if not self.rows or moved(self.rows[-1], cur, self.min_move):
                        self.rows.append(cur)
            except Exception:  # noqa: BLE001 - a busy or dead server just yields no row
                pass
            self._stop.wait(self.period_s)

    def __enter__(self) -> Sampler:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def stage_peaks(rows: list[dict], base_active: float) -> dict:
    """The itemized highs of one trace, GiB above the active level before the request: the highest sampled active, the highest
    prefix-cache RAM, live KV and pool, and the Metal peak the last row read."""
    if not rows:
        return {}
    top = {
        k: max(r[k] for r in rows)
        for k in ("active", "apc_ram", "live_kv", "pool", "footprint", "peak")
    }
    return {
        "active_over_base": round(top["active"] - base_active, 2),
        "peak_over_base": round(top["peak"] - base_active, 2),
        "apc_ram_high": top["apc_ram"],
        "live_kv_high": top["live_kv"],
        "pool_high": top["pool"],
        "footprint_high": top["footprint"],
    }
