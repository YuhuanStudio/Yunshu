"""Metal dispatch capture inside a running server (research probe; loaded by PYTHONPATH, needs DYLD_INSERT_LIBRARIES=libmetalrt_trace6).

A daemon thread waits for ``$STEPCAP_DIR/trigger``; then it opens a capture window of ``$STEPCAP_WINDOW_MS`` (default 150) with the
interposer, and writes ``window.json`` (host clock of the window), ``dump.txt`` (one line per dispatch: kernel name, grids) and
``profile.json`` (per-kernel GPU time, a replay of the captured dispatches: the process is only good for killing afterwards).
Inert without STEPCAP_DIR, so it is harmless in any other process that imports it.
"""

import contextlib
import ctypes
import json
import os
import threading
import time


def _capture(dirpath: str, window_s: float) -> None:
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"].split(":")[0])
    lib.metalrt_cap_end.restype = ctypes.c_int
    lib.metalrt_cap_dump.restype = ctypes.c_long
    lib.metalrt_cap_dump.argtypes = [ctypes.c_char_p, ctypes.c_long]
    lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    trigger = os.path.join(dirpath, "trigger")
    while not os.path.exists(trigger):
        time.sleep(0.005)
    # first a plain busy / idle window (no capture running: the capture itself slows the GPU), then the dispatch capture
    lib.metalrt_end.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.metalrt_begin()
    b0 = time.perf_counter()
    time.sleep(window_s)
    bbuf = ctypes.create_string_buffer(1 << 16)
    blen = lib.metalrt_end(bbuf, 1 << 16)
    b1 = time.perf_counter()
    with open(os.path.join(dirpath, "busy.json"), "w") as f:
        json.dump(
            {"t0": b0, "t1": b1, "busy": bbuf.raw[:blen].decode(errors="replace")}, f
        )
    lib.metalrt_cap_begin()
    t0 = time.perf_counter()
    time.sleep(window_s)
    n = lib.metalrt_cap_end()
    t1 = time.perf_counter()
    size = 1 << 22
    while True:
        buf = ctypes.create_string_buffer(size)
        need = lib.metalrt_cap_dump(buf, size)
        if need < size:
            break
        size = int(need) + 1024
    with open(os.path.join(dirpath, "dump.txt"), "w") as f:
        f.write(buf.value.decode(errors="replace"))
    lib.metalrt_cap_dump_bytes.restype = ctypes.c_long
    lib.metalrt_cap_dump_bytes.argtypes = [ctypes.c_char_p, ctypes.c_long]
    size = 1 << 22
    while True:
        bbuf = ctypes.create_string_buffer(size)
        need = lib.metalrt_cap_dump_bytes(bbuf, size)
        if need < size:
            break
        size = int(need) + 1024
    with open(os.path.join(dirpath, "bytes.txt"), "w") as f:
        f.write(bbuf.value.decode(errors="replace"))
    with open(os.path.join(dirpath, "window.json"), "w") as f:
        json.dump({"t0": t0, "t1": t1, "dispatches": n}, f)
    pbuf = ctypes.create_string_buffer(1 << 21)
    m = lib.metalrt_profile(600, pbuf, 1 << 21)
    with open(os.path.join(dirpath, "profile.json"), "w") as f:
        f.write(pbuf.raw[:m].decode(errors="replace"))


_dir = os.environ.get("STEPCAP_DIR")
if _dir and "metalrt_trace" in os.environ.get("DYLD_INSERT_LIBRARIES", ""):
    with contextlib.suppress(Exception):
        threading.Thread(
            target=_capture,
            args=(_dir, float(os.environ.get("STEPCAP_WINDOW_MS", "150")) / 1e3),
            daemon=True,
        ).start()


def _apply_flags(spec: str) -> None:
    """``STEPCAP_FLAGS="module:attr=value;..."``: set module globals as soon as the module is imported (a bisect of a server's patches).

    ``value`` is True / False or an integer. Applied by polling ``sys.modules`` every 20 ms, so it lands during the model load, before the
    first request; each (module, attribute) is set once."""
    import sys

    pending = []
    for item in filter(None, spec.split(";")):
        target, _, value = item.partition("=")
        module, _, attr = target.partition(":")
        parsed = {"True": True, "False": False}.get(value)
        pending.append((module, attr, parsed if parsed is not None else int(value)))
    while pending:
        for entry in list(pending):
            mod = sys.modules.get(entry[0])
            name, _, key = entry[1].partition("[")
            if mod is not None and hasattr(mod, name):
                if key:  # "_STATE[moe]": a dict item of a module global
                    getattr(mod, name)[key.rstrip("]")] = entry[2]
                else:
                    setattr(mod, name, entry[2])
                pending.remove(entry)
                with open(os.path.join(_dir or ".", "flags.log"), "a") as f:
                    f.write(f"{entry[0]}.{entry[1]}={entry[2]}\n")
        time.sleep(0.02)


_flags = os.environ.get("STEPCAP_FLAGS")
if _dir and _flags:
    with contextlib.suppress(Exception):
        threading.Thread(target=_apply_flags, args=(_flags,), daemon=True).start()
