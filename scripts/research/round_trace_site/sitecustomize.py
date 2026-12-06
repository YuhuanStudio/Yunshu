"""Per-round MTP trace for a server process (research; put this directory on PYTHONPATH, set TRACE_OUT=path).

Appends one JSON line per speculative round: {"t": perf_counter seconds, "drafted": n, "landed": k, ...}.
oMLX: wraps the mtp round loop's _record_speculative_round (called once per round right after the acceptance walk's sync).
yunshu: wraps RoundDriver._observe (windows with drafts) and RoundDriver._decode_step (every step, "step" lines).
Nothing is synchronised; the trace only timestamps host events, so it does not move the numbers.
"""

import json
import os
import sys
import threading
import time

_OUT = os.environ.get("TRACE_OUT")
_OMLX_MOD = "mlx_vlm" + ".speculative.mtp"


def _emit(rec: dict) -> None:
    rec["t"] = time.perf_counter()
    with open(_OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _patch_omlx(mod) -> None:
    orig = mod._record_speculative_round

    def rec(draft_model, accepted, drafted, *a, **k):
        _emit({"k": "round", "drafted": int(drafted), "landed": float(accepted)})
        return orig(draft_model, accepted, drafted, *a, **k)

    mod._record_speculative_round = rec


def _patch_yunshu(mod) -> None:
    cls = mod.RoundDriver
    obs, step = cls._observe, cls._decode_step

    def observe(self, row, drafted, landed):
        _emit(
            {
                "k": "round",
                "drafted": int(drafted),
                "landed": int(landed),
                "chain_ms": round(self.chain_ms, 3),
                "rows": len(self.batch.rows),
            }
        )
        return obs(self, row, drafted, landed)

    def decode_step(self):
        out = step(self)
        _emit({"k": "step", "rows": len(self.batch.rows)})
        return out

    cls._observe, cls._decode_step = observe, decode_step


def _watch() -> None:
    done = set()
    while "y" not in done:
        m = sys.modules.get(_OMLX_MOD)
        if "o" not in done and m is not None and hasattr(m, "_mtp_rounds"):
            _patch_omlx(m)
            done.add("o")
        y = sys.modules.get("yunshu_engine.round_driver.driver")
        if y is not None and hasattr(y, "RoundDriver"):
            _patch_yunshu(y)
            done.add("y")
            _emit({"k": "patched", "which": "yunshu"})
        time.sleep(0.2)


if _OUT:
    _emit({"k": "boot", "pid": os.getpid()})
    threading.Thread(target=_watch, daemon=True).start()
