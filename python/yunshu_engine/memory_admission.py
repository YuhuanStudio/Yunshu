"""Memory-aware admission: never admit work into swap.

Three pieces, all scheduling only (no output ever changes, only when and where work runs):

* :func:`plan_load` - the load-time budget: weights + minimum KV + OS reserve against physical
  memory; the APC RAM budget shrinks to what is left, and the load is refused with a clear
  message only when even the minimum does not fit.
* :class:`MemoryGate` - per-request admission against the *live* host headroom (macOS free +
  inactive + purgeable pages, MLX's reclaimable buffer cache, the kernel pressure level and
  swap growth). One rule, idle or busy: a request that does not fit waits in the queue with a reason.
  With nothing running, a shortage other programs cause ends in a retryable refusal after ``IDLE_WAIT_S``.
* the pressure signal that tells the runner to shed APC RAM entries (to SSD where configured)
  before the kernel starts swapping.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from . import fallbacks
from .exceptions import EngineStoppedError, OutOfMemoryError, is_resource_count_failure

logger = logging.getLogger(__name__)

GIB = 1 << 30
LEVEL_NORMAL, LEVEL_WARN, LEVEL_CRITICAL = 1, 2, 4
# Minimum room for the KV of a short request plus the prefill workspace.
MIN_WORKING_GIB = 1.0
MIN_CONTEXT_TOKENS = 8192
# Prefill workspace per token of a chunk: hidden size x bf16 x an intermediate expansion
# (MLP up/gate, attention scores, MoE gathers). Conservative; the live headroom is the truth.
ACT_EXPANSION = 24
# The one prefill chunk size (APC grid, cancel points); batch_runner, kldcap and the research scripts import it from here.
PREFILL_STEP = 2048
# The estimate of a long prefill ran 8% under the measured peak (GLM-5.3 oQ2e, 41K-token prompt: estimated
# 8.03 GiB, peak growth about 8.7 GiB; the workspace line is fitted on 2K-6K contexts and extrapolated), and
# the prediction misses by a larger share the longer the context. Admission asks for this share on top.
ESTIMATE_MARGIN = 0.12
# Swap growth (above the lowest reading of the last SWAP_WINDOW_S) that counts as "swapping now".
SWAP_GROWTH_BYTES = 512 << 20
# macOS rarely shrinks swap, so a floor kept since the engine started held every concurrent request for good
# after one old burst (production 12-11: 5 GiB swap, 27% RAM free, requests queued up to 357 s behind the
# running one). Only growth inside this window means the host is swapping now.
SWAP_WINDOW_S = 60.0


# Compressing this much and getting it back costs well under a second (12-23: 43 GB came back in 16.6 s), so nothing is
# ended or unloaded for less.
COMPRESS_FREELY_BYTES = 2 * GIB


@dataclass(frozen=True)
class HostMemory:
    """One reading of this Mac's memory. ``room`` is the one answer to "how much may something new take"; everything
    that asks goes through it."""

    total: int
    # what macOS hands out when it has to: free pages, and memory programs hold but have not used for a moment (it is
    # compressed then). Our own idle model is such memory too
    available: int
    swap_used: int
    level: int = LEVEL_NORMAL
    # the part of it no program holds (free, file cache, purgeable). None: not read
    unclaimed: int | None = None
    # our own MLX memory while the GPU rests (``own_idle_bytes``). A part of it is in ``available``: 40 % a minute after
    # the last request, more as time goes on, and the kernel does not say how much
    own_idle: int = 0

    def room(self, *, squeeze: bool) -> int:
        """Bytes something new may take. ``squeeze``: a person waits for it (a request and its chunks, a model load), so
        macOS may compress what nobody uses at the moment, as it does for any program. False for work that can wait
        (jobs beside the server): it takes only what nobody holds."""
        if squeeze:
            return max(0, self.available)
        if self.unclaimed is None:
            return self.without_ours()
        return max(0, min(self.available, self.unclaimed))

    def without_ours(self) -> int:
        """The part of ``room(squeeze=True)`` that is there without compressing our own idle model. At least: what is ours
        in ``available`` is not known, so all of it is taken off. Never a reason to let a person wait; it says when
        something of ours should go instead (``MemoryLedger.go_for``)."""
        rest = max(0, self.available - self.own_idle)
        if self.unclaimed is None:
            return rest
        return max(rest, min(self.available, self.unclaimed))


def default_reserve_bytes(total: int) -> int:
    """Memory kept free for macOS (page cache, compressor, other apps): 5% of RAM, at least
    4 GiB (128 GiB machine: 6.4 GiB; 16 GiB machine: 4 GiB)."""
    return int(max(4 * GIB, 0.05 * total))


# ---------------------------------------------------------------- host readings
_libc = None


def _sysctl_bytes(name: str, size: int) -> bytes | None:
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.dylib", use_errno=True)
        buf = ctypes.create_string_buffer(size)
        n = ctypes.c_size_t(size)
        if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(n), None, 0) != 0:
            return None
        return buf.raw[: n.value]
    except Exception:
        return None


def _sysctl_int(name: str) -> int | None:
    raw = _sysctl_bytes(name, 4)
    return int.from_bytes(raw, "little") if raw else None


def parse_vm_stat(text: str) -> int | None:
    """Available bytes from ``vm_stat`` output: free + inactive + speculative + purgeable."""
    page = 16384
    pages = {}
    for line in text.splitlines():
        if "page size of" in line:
            digits = "".join(
                c
                for c in line.split("page size of")[1].split("bytes")[0]
                if c.isdigit()
            )
            if digits:
                page = int(digits)
            continue
        key, _, val = line.partition(":")
        val = val.strip().rstrip(".")
        if val.isdigit():
            pages[key.strip()] = int(val)
    need = ("Pages free", "Pages inactive")
    if any(k not in pages for k in need):
        return None
    n = (
        pages["Pages free"]
        + pages["Pages inactive"]
        + pages.get("Pages speculative", 0)
        + pages.get("Pages purgeable", 0)
    )
    return n * page


class _VMStats64(ctypes.Structure):
    """mach/vm_statistics.h ``vm_statistics64`` (HOST_VM_INFO64)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


_HOST_VM_INFO64 = 4


def _vm_pages() -> tuple[_VMStats64, int] | None:
    """The kernel's page counts and the page size (host_statistics64: a few microseconds; ``vm_stat`` was a fork+exec
    of the serving process on every admission)."""
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.dylib", use_errno=True)
        stats = _VMStats64()
        count = ctypes.c_uint32(ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int))
        host = _libc.mach_host_self()
        if (
            _libc.host_statistics64(
                host, _HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(count)
            )
            != 0
        ):
            return None
        page = _sysctl_int("hw.pagesize") or _sysctl_int("vm.pagesize")
        return (stats, int(page)) if page else None
    except Exception:
        return None


def available_bytes() -> int | None:
    """``vm_stat``'s free + inactive + speculative + purgeable pages."""
    read = _vm_pages()
    if read is None:
        return None
    stats, page = read
    # vm_stat prints "Pages free" as free_count - speculative_count (speculative pages have their own
    # line), so the free + inactive + speculative + purgeable sum must not count them twice
    return int(stats.free_count + stats.inactive_count + stats.purgeable_count) * page


def unclaimed_bytes() -> int | None:
    """Free, file-backed and purgeable pages: what a new program can take without another program's memory being
    compressed. An idle model's weights are inactive pages after the wired limit is released, so ``available_bytes``
    counts them as room: a job granted that room pushed them out, and the next chat waited 16 s for its first token."""
    read = _vm_pages()
    if read is None:
        return None
    stats, page = read
    # speculative pages are in free_count and are file-backed: counted once
    free = stats.free_count - stats.speculative_count
    return int(free + stats.external_page_count + stats.purgeable_count) * page


def own_idle_bytes() -> int:
    """Our own MLX memory (weights, caches, freed buffers) while the GPU does not use it: macOS counts it as available.
    While it is used, and for a moment after, it is wired and in no reading; the raised wired limit alone wires nothing
    (measured 12-23, scripts/research/idle_weights_probe.py). 0 in a process without MLX."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return 0
    from .idle_memory import gpu_rests

    return int(mx.get_active_memory() + mx.get_cache_memory()) if gpu_rests() else 0


def host_room(*, squeeze: bool) -> int | None:
    """``HostMemory.room`` of a fresh reading; None when the host cannot be read."""
    host = read_host()
    return None if host is None else host.room(squeeze=squeeze)


def _available_from_vm_stat() -> int | None:
    out = subprocess.run(
        ["vm_stat"], capture_output=True, text=True, timeout=1.0, check=True
    ).stdout
    return parse_vm_stat(out)


def total_memory_bytes() -> int:
    """Installed RAM in bytes (``hw.memsize``); 0 when it cannot be read."""
    raw = _sysctl_bytes("hw.memsize", 8)
    return int.from_bytes(raw, "little") if raw else 0


def read_host() -> HostMemory | None:
    """Live host memory, or None when it cannot be read (callers then admit as before)."""
    try:
        available = available_bytes()
        if available is None:
            available = _available_from_vm_stat()
        total = _sysctl_bytes("hw.memsize", 8)
        if available is None or not total:
            return None
        swap = _sysctl_bytes(
            "vm.swapusage", 32
        )  # xsw_usage: total, avail, used (u64 x3)
        used = int.from_bytes(swap[16:24], "little") if swap and len(swap) >= 24 else 0
        level = _sysctl_int("kern.memorystatus_vm_pressure_level") or LEVEL_NORMAL
        return HostMemory(
            int.from_bytes(total, "little"),
            available,
            used,
            level,
            unclaimed_bytes(),
            own_idle_bytes(),
        )
    except Exception:
        logger.debug("host memory unreadable", exc_info=True)
        return None


# ---------------------------------------------------------------- sizing
class CacheCost(tuple):
    """Measured cache layout: (persistent bytes/token, prefill-only bytes/token, slot layers).

    ``fixed`` holds recurrent / convolution state and other bytes independent of length.
    Both served layer probes use this descriptor; config geometry remains a conservative
    floor when constructing the admission gate.
    """

    fixed: int = 0

    @classmethod
    def from_samples(
        cls, n1: int, n2: int, first: tuple[int, int, int], second: tuple[int, int, int]
    ) -> CacheCost:
        """Fit the retained and prefill-only bytes at two lengths; no allocator deltas or aliases."""
        if n1 < 0 or n2 <= n1:
            raise ValueError("cache cost samples need increasing nonnegative lengths")
        p1, s1, _ = first
        p2, s2, layers = second
        span = n2 - n1
        slope = max(0, (p2 - p1) // span)
        out = cls((slope, max(0, (s2 - s1) // span), layers))
        out.fixed = max(0, p1 - slope * n1)
        return out


def kv_bytes_per_token(config: dict, kv_bytes: int = 2) -> int:
    """KV bytes one token adds across the attention layers that store their own KV.

    Linear-attention layers keep a fixed state and add nothing per token; the last
    ``num_kv_shared_layers`` reuse earlier KV and add nothing either. Full-attention layers
    may use ``global_head_dim`` (and ``num_global_key_value_heads``). 0 when unreadable.
    """
    tc = config.get("text_config") or config
    layers = int(tc.get("num_hidden_layers") or tc.get("n_layers") or 0)
    if not layers:
        return 0
    types = tc.get("layer_types")
    shared = int(tc.get("num_kv_shared_layers") or 0)
    if isinstance(types, list) and types:
        own = types[: max(0, len(types) - shared)]
        full = sum(1 for t in own if "full" in str(t))
    else:
        interval = int(tc.get("full_attention_interval") or 0)
        own_layers = max(0, layers - shared)
        full = own_layers // interval if interval else own_layers
    heads = int(tc.get("num_attention_heads") or 0)
    kvh = int(tc.get("num_key_value_heads") or heads or 0)
    hd = int(
        tc.get("head_dim") or ((tc.get("hidden_size") or 0) // heads if heads else 0)
    )
    global_hd = int(tc.get("global_head_dim") or hd)
    global_kvh = int(tc.get("num_global_key_value_heads") or kvh)
    # sliding-window layers are bounded by their window, not per-token growth
    return 2 * kv_bytes * full * global_kvh * global_hd


def activation_bytes_per_token(config: dict) -> int:
    tc = config.get("text_config") or config
    return int(tc.get("hidden_size") or 0) * 2 * ACT_EXPANSION


def one_pass_share(context: int) -> float:
    """What one probe pass is raised by until a second: the spread of the whole workspace between passes (99th
    percentile against the median) over about 5,000 stored probes of five cache sizes was 1 to 15 % at 32,768 context
    tokens, where it is measured, 12 to 49 % at 60,000 and up to 2 times at 160,000 (review H131, 2026-12-26)."""
    points = (
        (32768, 1.15),
        (65536, 1.5),
        (160000, 2.0),
    )  # straight lines between the measured places
    if context <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if context <= x1:
            return y0 + (y1 - y0) * (context - x0) / (x1 - x0)
    return points[-1][1]


def unmeasured_workspace(config: dict) -> tuple[int, int]:
    """``(fixed, per context token)`` bytes a full prefill chunk is taken to need before the model was probed (a load
    beside running replies measures when idle). Well above what probes read: 2.3 GB fixed and 18 KB per context token
    on the 27B (hidden 2816) against 3.0 GB and 64 KB here; the config's dense formula reads ten times too little."""
    text = config.get("text_config") or config
    hidden = int(text.get("hidden_size") or 0) or 4096
    heads = int(text.get("num_attention_heads") or 0) or 32
    return PREFILL_STEP * hidden * 512, PREFILL_STEP * heads * 2


def weights_bytes_on_disk(
    model_path: str | Path, resident: float = 0.0, prune: float = 0.0
) -> int:
    """Bytes the weights will occupy: the safetensors files, less a Flash-Next PLE table that is read
    from the files instead of loaded (ple_ssd), and the routed experts streamed from disk (expert_stream)."""
    from .arch import registry

    try:
        on_disk = sum(p.stat().st_size for p in Path(model_path).glob("*.safetensors"))
    except OSError:
        return 0
    delta = 0
    if 0.0 < resident < 1.0 or (resident > 0.0 and prune > 0.0):
        from .expert_stream import weights_delta

        delta = weights_delta(model_path, resident, prune)
    return max(0, on_disk - registry.external_bytes_read(model_path) + delta)


def sibling_view(model_path: str | Path) -> Path | None:
    """A smaller view of the same checkpoint next to it (``<name>-ple-ssd``), if present."""
    p = Path(model_path)
    cand = p.with_name(p.name + "-ple-ssd")
    return cand if cand.is_dir() and cand != p else None


# ---------------------------------------------------------------- load-time plan
@dataclass
class LoadPlan:
    apc_gb: float
    notes: list[str] = field(default_factory=list)
    error: str | None = None


def plan_load(
    total_bytes: int,
    weights_bytes: int,
    apc_gb: float,
    *,
    kv_per_token: int = 0,
    reserve_bytes: int | None = None,
    model_path: str | Path | None = None,
) -> LoadPlan:
    """Fit weights + minimum KV/working set + OS reserve + APC budget into ``total_bytes``.

    The APC budget shrinks to the room left (0 = prefix cache off); the plan carries an error
    only when even the minimum (APC off, MIN_CONTEXT_TOKENS of KV, 1 GiB working set) does not
    fit. When the checkpoint has a ``-ple-ssd`` view the message names it."""
    reserve = (
        default_reserve_bytes(total_bytes) if reserve_bytes is None else reserve_bytes
    )
    minimum_kv = kv_per_token * MIN_CONTEXT_TOKENS + int(MIN_WORKING_GIB * GIB)
    base = weights_bytes + reserve + minimum_kv
    plan = LoadPlan(apc_gb=float(apc_gb))
    if base > total_bytes:
        hint = ""
        view = sibling_view(model_path) if model_path else None
        if view is not None:
            hint = f"; load the smaller view {view} instead"
        plan.apc_gb = 0.0
        plan.error = (
            f"model needs {base / GIB:.1f} GiB (weights {weights_bytes / GIB:.1f} + OS "
            f"reserve {reserve / GIB:.1f} + minimum KV and working set "
            f"{minimum_kv / GIB:.1f}) but only {total_bytes / GIB:.1f} GiB of memory is "
            f"available to the engine{hint}"
        )
        return plan
    room = (total_bytes - base) / GIB
    if plan.apc_gb > room:
        plan.notes.append(
            f"APC RAM budget lowered {plan.apc_gb:.1f} -> {max(0.0, room):.1f} GiB: weights "
            f"{weights_bytes / GIB:.1f} GiB leave {room:.1f} GiB after the "
            f"{reserve / GIB:.1f} GiB OS reserve and the minimum KV"
        )
        plan.apc_gb = max(
            0.0, float(int(room * 4) / 4)
        )  # quarter-GiB steps, round down
        if plan.apc_gb < 1.0:
            plan.apc_gb = 0.0
    view = sibling_view(model_path) if model_path else None
    if view is not None and weights_bytes / total_bytes > 0.6:
        plan.notes.append(f"a smaller view of this checkpoint exists: {view}")
    return plan


def plan_for_config(
    config: dict,
    weights_bytes: int,
    apc_gb: float,
    *,
    total_bytes: int,
    model_path: str | Path | None = None,
) -> LoadPlan:
    """``plan_load`` with the KV geometry of ``config`` and the reserve of the settings: what a load
    does, and what a check before the download says."""
    from . import settings

    reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
    return plan_load(
        total_bytes,
        weights_bytes,
        apc_gb,
        kv_per_token=kv_bytes_per_token(config),
        reserve_bytes=int(float(reserve) * GIB)
        if reserve is not None
        else default_reserve_bytes(total_bytes),
        model_path=model_path,
    )


# ---------------------------------------------------------------- admission gate
MEMORY_LIMIT_MARK = "[memory_limit] "
PROMPT_TOO_LONG_MARK = "[prompt_too_long] "
MEMORY_BUSY_MARK = "[memory_busy] "
# seconds a client waits before retrying a prompt that other work's memory kept out
BUSY_RETRY_S = 5
STOPPED_MARK = "[engine_stopped] "
MEMORY_OTHER_MARK = "[memory_other] "
# the device ran out of memory while the request was running: retryable, unlike the two above
OUT_OF_MEMORY_MARK = "[memory_oom] "


def memory_limit_error(text: str) -> Exception | None:
    """The stop or refusal rebuilt from an engine error string that carries the mark (the engine
    reports failures as text through its output queue)."""
    if text.startswith(STOPPED_MARK):
        return EngineStoppedError(text[len(STOPPED_MARK) :])
    if text.startswith(MEMORY_LIMIT_MARK):
        return MemoryAdmissionError(text[len(MEMORY_LIMIT_MARK) :])
    if text.startswith(MEMORY_OTHER_MARK):
        nbytes, _, detail = text[len(MEMORY_OTHER_MARK) :].partition(" ")
        return OtherModelMemoryError(int(nbytes), detail)
    if text.startswith(MEMORY_BUSY_MARK):
        seconds, _, detail = text[len(MEMORY_BUSY_MARK) :].partition(" ")
        return MemoryBusyError(detail, int(seconds))
    if text.startswith(OUT_OF_MEMORY_MARK):
        seconds, _, detail = text[len(OUT_OF_MEMORY_MARK) :].partition(" ")
        return OutOfMemoryError(detail, retry_after_s=int(seconds))
    if text.startswith(PROMPT_TOO_LONG_MARK):
        parts = text[len(PROMPT_TOO_LONG_MARK) :].split(" ", 2)
        n, m = int(parts[0]), int(parts[1])
        return PromptTooLongError(n, m, parts[2] if len(parts) > 2 else "")
    return None


def refusal_text(exc: BaseException) -> str:
    """The engine error string for an admission refusal or a stop (``memory_limit_error`` reads it back)."""
    if isinstance(exc, EngineStoppedError):
        return STOPPED_MARK + str(exc)
    if isinstance(exc, PromptTooLongError):
        return f"{PROMPT_TOO_LONG_MARK}{exc.prompt_tokens} {exc.fits_tokens} {exc}"
    if isinstance(exc, OtherModelMemoryError):
        return f"{MEMORY_OTHER_MARK}{exc.other_bytes} {exc.detail}"
    if isinstance(exc, MemoryBusyError):
        return f"{MEMORY_BUSY_MARK}{exc.retry_after_s} {exc}"
    if isinstance(exc, OutOfMemoryError):
        return f"{OUT_OF_MEMORY_MARK}{exc.retry_after_s} {exc}"
    return MEMORY_LIMIT_MARK + str(exc)


def is_memory_refusal(exc: BaseException) -> bool:
    """Whether ``refusal_text`` publishes ``exc`` as a marked refusal rather than as raw text.

    The engine's failures cross to the gateway as text (its output queue carries no exception), so
    one side decides and the other reads it back; this is that decision, shared by the generator and
    the row-end path so a new refusal class cannot be published unmarked."""
    return isinstance(
        exc,
        (
            EngineStoppedError,
            PromptTooLongError,
            OtherModelMemoryError,
            MemoryBusyError,
            MemoryAdmissionError,
            OutOfMemoryError,
        ),
    )


METAL_OOM_MARKS = (
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
    "Insufficient Memory",
)

# every spelling the engine itself calls a memory shortage (``out_of_memory``): a Python
# MemoryError, an allocation MLX refused, and the two command-buffer marks
SHORTAGE_PREFIX = ("[metal::malloc]", "[malloc]")
# one array larger than the device's largest buffer: no amount of free memory makes it fit
BUFFER_TOO_LARGE = "maximum allowed buffer size"


def metal_oom_refusal(
    exc: BaseException,
) -> OutOfMemoryError | MemoryAdmissionError | None:
    """A Metal memory refusal of a step, as the retryable refusal its request earns.

    The admission estimate is a prediction; when the real run still exhausts the working set the
    request that grew past it is answered with a 503 and a ``Retry-After`` (come back once memory is
    free), never an opaque internal error. A single array above the device's largest buffer is refused
    for good instead (507): the same request fails the same way however often it returns. None for
    a failure that is not the device running out of memory, and for one that already is a refusal."""
    if is_memory_refusal(exc):
        return None
    text = str(exc)
    if is_resource_count_failure(text):
        # the live-buffer maximum is held for the life of the process: restarting clears it, a retry
        # never does, so it keeps its own answer
        return None
    if text.startswith(SHORTAGE_PREFIX) and BUFFER_TOO_LARGE in text:
        return MemoryAdmissionError(
            "the request needs one array larger than the largest buffer this device allows; "
            "shorten the prompt or send smaller media"
        )
    if not (
        isinstance(exc, MemoryError)  # the builtin, as MLX and the allocator raise it
        or text.startswith(SHORTAGE_PREFIX)
        or any(mark in text for mark in METAL_OOM_MARKS)
    ):
        return None
    return OutOfMemoryError(
        "the request ran out of Metal memory while it was being processed; shorten the prompt "
        "or max_tokens, or lower the number of concurrent requests"
    )


def out_of_memory(exc: BaseException) -> bool:
    return (
        isinstance(exc, MemoryError)
        or str(exc).startswith(SHORTAGE_PREFIX)
        or metal_oom_refusal(exc) is not None
    )


def command_failed(exc: BaseException) -> bool:
    """A command the GPU had begun failed, so work queued beside it may be lost too; a refused allocation touched nothing."""
    return str(exc).startswith("[METAL]")


class HalfWrittenError(RuntimeError):
    """The shared decode set of some rows was left half written by another row that was to join them."""


def device_failure(exc: BaseException) -> bool:
    """What the rows hold on the device cannot be trusted (memory, timeout, hang), not the code that asked for it."""
    return (
        isinstance(exc, HalfWrittenError)
        or out_of_memory(exc)
        or str(exc).startswith(("[METAL]", "[metal::"))
    )


class MemoryAdmissionError(MemoryError):
    """A request that cannot fit even on an idle server (it would run the process out of
    Metal memory and take every running request with it): refused with the numbers."""


class OtherModelMemoryError(MemoryAdmissionError):
    """A prompt that fits only without another loaded, idle model. ``str`` is what any caller may
    read; who may unload a model is also told how much it holds (``wire.errors``)."""

    def __init__(self, other_bytes: int, detail: str = "") -> None:
        super().__init__(
            "the server is short of memory for this prompt; shorten it or try later"
        )
        self.other_bytes = other_bytes
        self.detail = detail


class MemoryBusyError(MemoryAdmissionError):
    """A non-LLM request waited ``MemoryLedger.HOLD_MAX_S`` for headroom that running work still holds: refused so the
    client can retry (503 + ``Retry-After``), not a request that can never fit."""

    def __init__(self, detail: str, retry_after_s: int) -> None:
        super().__init__(detail)
        self.retry_after_s = retry_after_s


class PromptTooLongError(MemoryAdmissionError):
    """The prompt alone does not fit: ``fits_tokens`` is the longest prompt that would, with the
    same max_tokens. Clients see this as the spec's context overflow, not a memory error."""

    def __init__(self, prompt_tokens: int, fits_tokens: int, detail: str = "") -> None:
        super().__init__(detail or f"prompt of {prompt_tokens} tokens does not fit")
        self.prompt_tokens = prompt_tokens
        self.fits_tokens = fits_tokens


@dataclass(frozen=True)
class Decision:
    admit: bool
    reason: str | None = None  # "memory" when held, "memory_limit" when refused
    detail: str = ""
    refuse: bool = False
    limit_bytes: int | None = None  # the free ceiling a refusal was measured against
    idle: bool = False  # held with nothing of ours running: the bounded wait counts
    busy: bool = False  # a refusal because other programs hold the memory: retry (503), never "prompt too long"
    short_bytes: int = (
        0  # what is missing (the reserve included while something of ours runs)
    )
    models: bool = (
        False  # held until other models are unloaded: our caches would not help
    )


# How long a request with nothing else of ours running waits for memory another program holds before it is refused as
# busy. Our own caches are released at once, so this covers memory being given back right now (a job that is exiting).
IDLE_WAIT_S = 5.0

# Longest an interactive request is held for memory running requests hold before it is refused as busy (503). The longest
# wait in a week of production was 473 s (lead/DESIGN_WORKSTATION_CORE.md, decision 3).
HELD_MAX_S = 600.0

# Flush bytes per prompt token as a multiple of the KV bytes per token. The end-of-prefill flush copies the checkpoint below
# the final one as well as the final one (the near-final skip is gone): Qwen3.8-27B memory_ladder, peak above the active
# level, run 20261116-162523 (skip kept) -> 20261116-235803 (skip removed): 32K 13.17 -> 14.70 GiB, 64K 22.91 -> 26.40 GiB;
# 1.15x fits the first, 1.7x covers the second within the ladder's 5 percent / 0.5 GiB margin at both depths.
APC_FLUSH_KV_FACTOR = 1.7


class HostAdmission:
    """Host headroom arithmetic shared by every host that admits work: the live macOS available memory + reclaimable MLX buffers,
    the kernel pressure level, swap growth and the hard ceiling. ``MemoryGate`` (the LLM runner) adds the KV / prefill estimator on top;
    the ``MemoryLedger`` owns one for the non-LLM engines. One ``decide`` judges both."""

    # bytes jobs outside the server were granted and have not taken yet: off this Mac's free memory, not off this
    # process's own working set (set by the gateway's lease loop)
    external_promise: Callable[[], int] = staticmethod(lambda: 0)
    # raised when a promise ends whose memory an older reading does not show yet (``forget_all``)
    _generation = 0

    def __init__(
        self,
        *,
        reserve_bytes: int = 0,
        reclaimable: Callable[[], int] = lambda: 0,
        ceiling_free: Callable[[], int | None] = lambda: None,
        read: Callable[[], HostMemory | None] = read_host,
        ttl_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.reserve = reserve_bytes
        # bytes of APC RAM entries: evictable before a prefill, so they are free room for admission
        self.apc_resident: Callable[[], int] = lambda: 0
        # bytes of a finished reply's cache the runner holds for its follow-up: dropped on demand, so free room for admission
        self.held_release: Callable[[], int] = lambda: 0
        self._reclaimable = reclaimable
        self._ceiling_free = ceiling_free
        self._read = read
        self._ttl = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._cached: HostMemory | None = None
        self._cached_at = -1e9
        self._cached_generation = 0
        self._swap_floor: int | None = None
        self._swap_seen: deque[tuple[float, int]] = deque()
        self.holds = 0  # distinct requests held at least once
        self.hold_checks = 0
        self.sheds = 0
        self.shed_bytes = 0
        self.last: dict = {}

    def host(self) -> HostMemory | None:
        now = self._clock()
        with self._lock:
            generation = HostAdmission._generation
            if (
                now - self._cached_at >= self._ttl
                or generation != self._cached_generation
            ):
                self._cached_generation = generation
                self._cached = self._read()
                self._cached_at = now
                if self._cached is not None:
                    seen = self._swap_seen
                    seen.append((now, self._cached.swap_used))
                    while seen[0][0] < now - SWAP_WINDOW_S:
                        seen.popleft()
                    self._swap_floor = min(v for _, v in seen)
            return self._cached

    def hard_free(self) -> int | None:
        """Bytes left under the hard limit, counting the APC RAM entries the prefill evicts first."""
        hard = self._ceiling_free()
        return (
            None
            if hard is None
            else hard + max(0, int(self.apc_resident())) + self.held_bytes()
        )

    def held_bytes(self) -> int:
        return max(0, int(self.held_release()))

    def needs_held_release(self, estimate: int) -> bool:
        """True when ``estimate`` (with the margin) fits only if the held reply cache is released: it does not fit
        now and does fit once the held bytes are freed (a request refused either way keeps the follow-up's cache)."""
        hard = self.hard_free()
        held = self.held_bytes()
        need = int(estimate * (1 + ESTIMATE_MARGIN))
        return hard is not None and held > 0 and hard - held < need <= hard

    @property
    def read_at(self) -> float:
        """When the cached host reading was taken."""
        return self._cached_at

    def forget(self) -> None:
        """Read the host again at the next look: something was just allocated or released."""
        with self._lock:
            self._cached_at = -1e9

    @staticmethod
    def forget_all() -> None:
        """``forget`` for every host of the process."""
        HostAdmission._generation += 1

    def available(self) -> int | None:
        """Bytes a request or a load may still take: the host's room for what a person waits for and our freed buffers,
        minus what outside jobs were promised, bounded by the configured ceiling when one is set."""
        host = self.host()
        return self._bounded(None if host is None else host.room(squeeze=True))

    def strained(self, host: HostMemory) -> bool:
        """macOS reports memory pressure, or swap has grown within the last minute."""
        return host.level > LEVEL_NORMAL or (
            self._swap_floor is not None
            and host.swap_used - self._swap_floor > SWAP_GROWTH_BYTES
        )

    def missing_without_ours(self, need: int) -> int:
        """Bytes of ``need`` that macOS would take from our own idle memory (at most)."""
        host = self.host()
        free = self._bounded(None if host is None else host.without_ours())
        return 0 if free is None else max(0, need - free)

    def perhaps_ours(self) -> int:
        """How much of the room that ``available`` counts may be our own idle memory."""
        host = self.host()
        return 0 if host is None else host.room(squeeze=True) - host.without_ours()

    def _bounded(self, room: int | None) -> int | None:
        limits = []
        if room is not None:
            limits.append(room + self._reclaimable() - self.external_promise())
        cap = self._ceiling_free()
        if cap is not None:
            limits.append(cap)
        return min(limits) if limits else None

    def decide(
        self, estimate: int, committed: int, any_active: bool, waited_s: float = 0.0
    ) -> Decision:
        """One rule, idle or busy: admit what leaves the reserve free on a calm host, else hold. ``committed`` is the
        not-yet-materialized part of what is already admitted anywhere in this process. With nothing running a prompt
        over the working set is refused at once; a shortage other programs cause is held for ``IDLE_WAIT_S``
        (``waited_s``) and then refused as busy."""
        host = self.host()
        avail = self.available()
        hard = self.hard_free()
        estimate = int(estimate * (1 + ESTIMATE_MARGIN))
        if not any_active and hard is not None and estimate > hard:
            self.last = {"available": avail, "estimate": estimate, "refused": True}
            return Decision(
                False,
                "memory_limit",
                f"needs {estimate / GIB:.2f} GiB but only {max(0, hard) / GIB:.2f} GiB "
                "of the Metal working set is free after the weights; shorten the prompt "
                "or max_tokens",
                refuse=True,
                limit_bytes=hard,
                short_bytes=estimate - hard,
            )
        if avail is None:
            self.last = {"available": avail, "estimate": estimate, "unread": True}
            return Decision(True)
        live = avail - committed
        self.last = {"available": avail, "committed": committed, "estimate": estimate}
        if not any_active:
            # nothing of ours is running: waiting can only help a request that does not fit, so what fits (without the
            # reserve, whatever pressure and swap say) is served at once, as an idle server always served it
            if estimate <= live:
                return Decision(True)
            return self._idle_short(estimate, live, waited_s)
        why = None
        if host is not None and host.level >= LEVEL_CRITICAL:
            why = "host memory pressure is critical"
        elif (
            host is not None
            and self._swap_floor is not None
            and host.swap_used - self._swap_floor > SWAP_GROWTH_BYTES
        ):
            why = f"swap grew {(host.swap_used - self._swap_floor) / GIB:.1f} GiB"
        elif live - estimate < self.reserve:
            why = (
                f"needs {estimate / GIB:.2f} GiB, headroom {max(0, live) / GIB:.2f} GiB "
                f"(keeping {self.reserve / GIB:.1f} GiB free)"
            )
        if why is None:
            return Decision(True)
        self.hold_checks += 1
        short = max(0, estimate + self.reserve - live)
        return Decision(False, "memory", why, short_bytes=short)

    def _idle_short(self, estimate: int, live: int, waited_s: float) -> Decision:
        """A request that does not fit what is free while nothing of ours runs: release what we keep (``short_bytes``),
        wait ``IDLE_WAIT_S`` for other programs, then refuse as busy."""
        self.hold_checks += 1
        short = estimate - live
        why = f"needs {estimate / GIB:.2f} GiB, {max(0, live) / GIB:.2f} GiB free"
        if waited_s < IDLE_WAIT_S:
            return Decision(
                False,
                "memory",
                f"{why}; waiting up to {IDLE_WAIT_S:.0f} s for other programs",
                idle=True,
                short_bytes=short,
            )
        # what fits once our own releasable caches go (another host's admission releases them after the verdict)
        if short <= max(0, int(self.apc_resident())) + self.held_bytes():
            return Decision(True)
        return Decision(
            False,
            "memory_busy",
            f"{why} after waiting {IDLE_WAIT_S:.0f} s; other programs hold the memory, "
            "retry when they are done",
            refuse=True,
            idle=True,
            busy=True,
            short_bytes=short,
        )

    def pressure_shortfall(self) -> int:
        """Bytes to free from reclaimable caches so the host is back above its reserve (0 when
        it is, or when the host cannot be read)."""
        host = self.host()
        if host is None:
            return 0
        room = host.room(squeeze=True)
        short = max(0, self.reserve - (room + self._reclaimable()))
        if host.level >= LEVEL_WARN:
            # the kernel is short now: what is missing is wanted back, whatever the caches could still give
            short = max(short, self.reserve - room)
        return short

    def snapshot(self) -> dict:
        host = self._cached
        return {
            "holds": self.holds,
            "hold_checks": self.hold_checks,
            "sheds": self.sheds,
            "shed_bytes": self.shed_bytes,
            "reserve_bytes": self.reserve,
            "available_bytes": self.last.get("available"),
            "swap_used_bytes": host.swap_used if host else None,
            "pressure_level": host.level if host else None,
        }


class MemoryGate(HostAdmission):
    # measured once: the workspace carries a margin (``one_pass_share``)
    one_pass: bool = False

    def __init__(
        self,
        *,
        kv_per_token: int,
        act_per_token: int,
        attn_heads: int = 0,
        expand_per_token: int = 0,
        workspace: tuple[int, int] | None = None,
        reserve_bytes: int = 0,
        reclaimable: Callable[[], int] = lambda: 0,
        ceiling_free: Callable[[], int | None] = lambda: None,
        read: Callable[[], HostMemory | None] = read_host,
        ttl_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Keep the model's K/V geometry when observations later include auxiliary
        # per-token state. Reference capture's cutoff counts these buffers alone.
        self.buffer_kv_per_token = kv_per_token
        super().__init__(
            reserve_bytes=reserve_bytes,
            reclaimable=reclaimable,
            ceiling_free=ceiling_free,
            read=read,
            ttl_s=ttl_s,
            clock=clock,
        )
        self.kv_per_token = kv_per_token
        self.act_per_token = act_per_token
        self.attn_heads = attn_heads
        self.expand_per_token = expand_per_token
        # bytes per prompt token the prefix cache's end-of-prefill flush copies (the checkpoints' arrays are
        # materialized while the request's own cache is still alive: APC_FLUSH_KV_FACTOR x the KV bytes);
        # 0 with no prefix cache
        self.flush_per_token = 0
        # bytes per prompt token of the prefill-only cache slots a family keeps across prefill spans while there is room
        # (all layers; GLM-5.3: 11 DSA layers x 64 KiB): kept slots are real memory, not the one-layer transient of expand_per_token
        self.retained_per_token = 0
        self.prefill_span = PREFILL_STEP
        # bytes of recurrent / conv state a cache holds at any length (from the measured cache)
        self.cache_fixed = 0
        # a float (unquantized) vocabulary head costs a transient copy of its matrix in the logits step (measured on the
        # 2B bf16: ~1 GiB over the estimate at 8K/16K); 0 for a quantized head (27B / Flash-Next stayed covered)
        self.head_bytes = 0
        # bytes per prompt token of the MTP head's KV with its growth copies (3 x one head layer's KV: the retained buffer
        # plus the concatenated versions a lazy prefill keeps; fitted on the 2B 34K-104K peaks); 0 without an MTP head
        self.draft_kv_per_token = 0
        # layer-major streamed prefill snapshots the caches at every checkpoint inside a step (expert_stream):
        # per checkpoint a copy of the prefix's cache (``ckpt_per_token`` per token plus the recurrent state
        # ``ckpt_fixed``), up to ``ckpt_spans`` of them held at once (one step's worth, flushed at the step's end)
        self.ckpt_per_token = 0
        self.ckpt_fixed = 0
        self.ckpt_spans = 0
        self.ckpt_grid = 2048
        # measured prefill workspace of one full PREFILL_STEP chunk: (fixed, per context token) bytes
        self.workspace = workspace
        # (bytes per context token, from this many context tokens): the family's declared long-context bound of the workspace slope (see chunk_workspace)
        self.workspace_bound: tuple[int, int] | None = None
        # a load beside running replies: judged on a generous bound until probed (never "prompt too long")
        self.unmeasured = False
        self.second_due = False  # one pass applied and the second still to come: a refusal is "later", not "never"
        self.rev = 0  # counts the measurements applied to this gate
        self.probe_wanted: threading.Event | None = (
            None  # set when the bound refuses: probe now
        )

    def estimate(
        self, prompt_tokens: int, max_tokens: int, cached_tokens: int = 0
    ) -> int:
        """KV for the prompt and the output plus the prefill workspace of one chunk: the
        activations (``act_per_token``) and the attention scores of the chunk against the
        whole prompt (chunk x prompt x heads x 2 bytes; measured on the 27B: 52K-token prompt,
        6.2 GiB over the resident state against 5.1 GiB from this formula)."""
        kv = (max(0, prompt_tokens) + max(0, max_tokens)) * self.kv_per_token
        chunk = min(max(0, prompt_tokens - cached_tokens), PREFILL_STEP)
        kept = self.retained_bytes(prompt_tokens)
        return (
            kv
            + self.cache_fixed
            # kept slots hold the expansion of every layer; dropped ones re-expand one layer at a time
            + (kept if kept else max(0, prompt_tokens) * self.expand_per_token)
            + self.chunk_workspace(chunk, prompt_tokens)
            + self.prompt_inputs(prompt_tokens)
            + self.flush_bytes(prompt_tokens)
            + self.snapshot_bytes(prompt_tokens)
            + self.head_bytes
            + max(0, prompt_tokens) * self.draft_kv_per_token
        )

    def snapshot_bytes(self, prompt_tokens: int) -> int:
        """Peak the interior checkpoints of a layer-major streamed prefill step hold: every checkpoint a step passes keeps
        its own copy of the cache (prefix KV and recurrent state) until the step ends. 0 unless streaming."""
        if not self.ckpt_spans or prompt_tokens <= 0:
            return 0
        held = min(self.ckpt_spans, prompt_tokens // max(1, self.ckpt_grid))
        return held * (prompt_tokens * self.ckpt_per_token + self.ckpt_fixed)

    def retained_bytes(self, prompt_tokens: int) -> int:
        """Bytes the prefill-only slots hold at the peak of this prompt's prefill. Kept: the same test
        ``generic.fit_prefill_only`` makes (the grown slots plus one span of the copy a growth step makes fit
        ``prefill_room``) holds them to the end of the prompt. Dropped: they are released after the first prefill step
        (``prefill_span`` tokens; 16384 when experts stream, else one 2048 chunk), so the peak holds that step's expansion.
        Measured on GLM-5.3 (80% resident, slots dropped): the 10240- and 42879-token prompts peaked 4.9 and 7.5 GiB over
        the estimate that charged one layer; the first step's expansion less that layer is 5.7 and 8.4. 0 for a family
        without such slots."""
        if self.retained_per_token <= 0 or prompt_tokens <= 0:
            return 0
        full = prompt_tokens * self.retained_per_token
        room = self.prefill_room(prompt_tokens)
        need = full + self.prefill_span * self.retained_per_token
        if room is None or need <= room:
            return full
        return min(prompt_tokens, self.prefill_span) * self.retained_per_token

    def flush_bytes(self, prompt_tokens: int) -> int:
        """Peak the prefix cache's checkpoint flush adds at the end of this prompt's prefill."""
        return max(0, prompt_tokens) * self.flush_per_token

    def apc_reserve_bytes(
        self,
        context_tokens: int,
        storing: bool = True,
        uncached_tokens: int | None = None,
    ) -> int | None:
        """What the prefix cache must leave free under the working set at ``context_tokens``. Storing a
        checkpoint: the estimate of the conversation's next request at that context (less its prefix KV, the
        checkpoint itself; the re-expanded slots and the measured prefill workspace), so a store never costs the next turn its
        room. Checking room for a prefill: that prefill's measured workspace (the cache growth is counted
        by the cache itself). None unless the prefill workspace was measured: elsewhere the cache keeps
        its default reserve. ``uncached_tokens``: the prompt tokens that will still be embedded (default: all of
        ``context_tokens``); an SSD restore passes 0, its prefill is the short tail past the loaded checkpoint."""
        if self.workspace is None or context_tokens <= 0:
            return None
        if storing:
            # the checkpoint being stored is that request's prefix KV: the cache counts it itself
            return max(
                0,
                self.estimate(context_tokens, 0)
                - context_tokens * self.kv_per_token
                - self.cache_fixed
                - self.flush_bytes(context_tokens)
                - self.head_bytes
                - context_tokens * self.draft_kv_per_token,
            )
        return self.chunk_workspace(PREFILL_STEP, context_tokens) + self.prompt_inputs(
            context_tokens if uncached_tokens is None else uncached_tokens
        )

    def prompt_inputs(self, prompt_tokens: int) -> int:
        """Bytes of the prompt's own input embeddings (bf16, every prompt token, alive through the prefill):
        the probe measures one chunk, so with a measured workspace this prompt-sized part is added here."""
        if self.workspace is None:
            return 0
        return max(0, prompt_tokens) * (self.act_per_token // ACT_EXPANSION)

    def chunk_workspace(self, chunk: int, context: int) -> int:
        """Peak bytes one prefill chunk of ``chunk`` tokens needs beyond the cache it grows, at ``context``
        tokens. Measured when the model was probed (``workspace``: a full chunk's fixed part plus its part
        per context token, which is flat past the window of a sparse-attention family because it was fitted
        across contexts on both sides of it) and scaled by chunk size; else the dense formula."""
        if self.workspace is not None:
            fixed, per_ctx = self.workspace
            ctx = max(0, context)
            if self.workspace_bound is not None:
                bound, start = self.workspace_bound
                # the fitted slope up to ``start`` context tokens, the family's declared bound (never above the fit) beyond
                scaled = per_ctx * min(ctx, start) + min(per_ctx, bound) * max(
                    0, ctx - start
                )
            else:
                scaled = per_ctx * ctx
            total = int(chunk / PREFILL_STEP * (fixed + scaled))
            return int(total * one_pass_share(ctx)) if self.one_pass else total
        return (
            chunk * self.act_per_token + chunk * max(0, context) * self.attn_heads * 2
        )

    def prefill_room(self, prompt_tokens: int) -> int | None:
        """Bytes a row's prefill-only cache slots may still grow into: what is free under the Metal working
        set after the workspace of one prefill chunk (activations and scores against the prompt) and the OS
        reserve. None when no ceiling is known."""
        hard = self.hard_free()
        if hard is None:
            return None
        chunk = min(max(0, prompt_tokens), PREFILL_STEP)
        return hard - self.chunk_workspace(chunk, prompt_tokens) - self.reserve

    def max_prompt_tokens(
        self, prompt_tokens: int, max_tokens: int, limit_bytes: int
    ) -> int:
        """The longest prompt below ``prompt_tokens`` whose estimate fits ``limit_bytes`` at this
        max_tokens (the estimate grows with the prompt, so a binary search finds it)."""
        lo, hi = 0, max(0, prompt_tokens - 1)

        def need(tokens: int) -> int:
            return int(self.estimate(tokens, max_tokens) * (1 + ESTIMATE_MARGIN))

        if need(0) > limit_bytes:
            return 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if need(mid) <= limit_bytes:
                lo = mid
            else:
                hi = mid - 1
        return lo


def prompt_refusal(
    gate: MemoryGate,
    prompt_tokens: int,
    max_tokens: int,
    limit_bytes: int,
    other_bytes: int,
    detail: str,
    needed_bytes: int | None = None,
    other_running: bool = False,
) -> MemoryAdmissionError:
    """What a refused LLM request is told. "Too long" makes an agent compact its conversation,
    which cannot be undone, so it is said only when the prompt is too large for this model by
    itself. ``other_bytes`` is what other models and running work hold, ``needed_bytes`` what
    this request was actually billed (its estimate may leave out a flush copy or adopted bytes).

    A request that fits without the others is answered "busy, retry" only while something of
    theirs is running (``other_running``); a model that merely stays loaded will not go away by
    waiting, so that is a plain memory refusal that says what to unload. A shortage no shorter
    prompt would cure is the plain refusal too."""
    other = max(0, other_bytes)
    fits_alone = needed_bytes is not None and needed_bytes <= limit_bytes + other
    if not fits_alone:
        if (
            gate.max_prompt_tokens(prompt_tokens, max_tokens, limit_bytes)
            >= prompt_tokens
        ):
            return MemoryAdmissionError(detail)
        alone = gate.max_prompt_tokens(
            prompt_tokens + 1, max_tokens, limit_bytes + other
        )
        if alone < prompt_tokens:
            return (
                PromptTooLongError(prompt_tokens, alone, detail)
                if alone > 0
                else MemoryAdmissionError(detail)
            )
    if not other:
        return MemoryAdmissionError(detail)
    if other_running:
        return MemoryBusyError(
            f"other models or requests hold the memory this prompt needs ({detail}); "
            f"retry in {BUSY_RETRY_S} s",
            BUSY_RETRY_S,
        )
    return OtherModelMemoryError(other, detail)


# ---------------------------------------------------------------- engine glue
def effective_total_bytes(physical: int, ceiling_gb: float | None) -> int:
    """Physical memory, lowered to ``YUNSHU_MAX_MEMORY_GB`` when that is set (> 0)."""
    if ceiling_gb:
        return min(physical, int(float(ceiling_gb) * GIB))
    return physical


def process_footprint() -> int:
    """phys_footprint of this process in bytes (0 when unavailable)."""
    from .footprint_sampler import self_footprint_bytes

    return self_footprint_bytes()


def gate_limit(ceiling_gb: float | None, working_set: int | None) -> int | None:
    """The hard limit the admission gate keeps requests under: the user's ceiling and the Metal recommended working
    set, whichever is lower (past the working set the OS swaps or Metal fails). None when neither is known. The
    gate's free-room check and the load-time plan below both read this one function."""
    limits = []
    if ceiling_gb:
        limits.append(int(float(ceiling_gb) * GIB))
    if working_set:
        limits.append(int(working_set))
    return min(limits) if limits else None


def mlx_reclaimable_bytes() -> int:
    """MLX's freed-buffer cache: memory the allocator gives back on the next allocation."""
    import mlx.core as mx

    return int(mx.get_cache_memory())


def working_set_bytes() -> int | None:
    """Metal's recommended working set (None when the device does not say)."""
    import mlx.core as mx

    value = mx.device_info().get("max_recommended_working_set_size")
    return int(cast("int", value)) if value else None


def ceiling_free_bytes(ceiling_gb: float | None) -> int | None:
    """Bytes left under the hard limit: the Metal recommended working set (running past it ends in "Insufficient
    Memory" for every request) and the user's ceiling, less the larger of MLX active and the process footprint (host
    buffers of expert reads and checkpoint copies grew 10 to 25 GiB beside MLX active on a streamed GLM-5.3 prefill;
    the load-time plan reserves that allowance). The freed-buffer cache is reclaimable (counted by ``available``)."""
    import mlx.core as mx

    limit = gate_limit(ceiling_gb, working_set_bytes())
    if limit is None:
        return None
    return limit - max(
        int(mx.get_active_memory()),
        process_footprint() - int(mx.get_cache_memory()),
    )


@dataclass
class ResidentPlan:
    """The load-time plan for streaming routed experts: how the budget the gate enforces splits."""

    share: float  # resident share of each layer's routed experts (0.0: everything resident, no streaming)
    limit: int  # gate_limit (or the machine memory when no limit is known)
    reserve: int
    context_bytes: int  # the gate's estimate (with its margin) for one prompt of the planned context
    working: int
    weights_resident: int  # weight bytes held at this share
    outside: int = (
        0  # process footprint outside the Metal working set (see outside_metal_bytes)
    )

    @property
    def used(self) -> int:
        return (
            self.weights_resident
            + self.context_bytes
            + self.working
            + self.reserve
            + self.outside
        )

    def describe(self) -> str:
        g = GIB
        return (
            f"limit {self.limit / g:.1f} GiB - reserve {self.reserve / g:.1f} - working set and prefix cache {self.working / g:.1f} "
            f"- context estimate {self.context_bytes / g:.1f} - outside Metal {self.outside / g:.1f} = "
            f"{(self.limit - self.reserve - self.working - self.context_bytes - self.outside) / g:.1f} "
            f"GiB for weights; resident share {100 * self.share:.0f}% -> weights {self.weights_resident / g:.1f} GiB, "
            f"total planned {self.used / g:.1f} GiB ({(self.limit - self.used) / g:.1f} GiB headroom)"
        )


HOST_READ_COPIES = 2  # a streamed layer's missing experts exist twice on the host: the read buffer and its packed-slice copy


def outside_metal_bytes(
    weights_bytes: int, experts_bytes: int, layer_expert_bytes: int
) -> int:
    """Process footprint a streamed model holds beyond what Metal reports (MLX active): the checkpoint's non-expert
    weights (the checkpoint's memory-mapped files and their bookkeeping) and the host buffers of one layer's expert reads
    (``HOST_READ_COPIES`` x the layer's expert bytes). GLM-5.3 oQ2e: 15.0 + 2 x 2.09 = 19.2 GiB, against the footprint
    minus MLX-active recorded in estream-diag-fu2..6 (8.8 to 19.3 GiB, 11 to 15.5 steady)."""
    return max(0, weights_bytes - experts_bytes) + HOST_READ_COPIES * max(
        0, layer_expert_bytes
    )


def recurrent_state_bytes(config: dict) -> int:
    """Bytes of recurrent state one cache holds whatever the prompt length, read from the config: the linear-attention
    (KDA / GDN) layers' head_dim x head_dim state per head in fp32. 0 when the model has no such layers."""
    tc = config.get("text_config") or config
    lin = tc.get("linear_attn_config") or {}
    if not lin:
        return 0
    layers = len(lin.get("kda_layers") or []) or sum(
        1 for t in (tc.get("layer_types") or []) if "linear" in str(t)
    )
    heads = int(lin.get("num_heads") or 0)
    hd = int(lin.get("head_dim") or 0)
    return layers * heads * hd * hd * 4


def plan_resident(
    config: dict,
    *,
    weights_bytes: int,
    experts_bytes: int,
    total_bytes: int,
    working_set: int | None,
    ceiling_gb: float | None,
    reserve_bytes: int,
    context_tokens: int,
    apc_bytes: int = 0,
    min_resident: float = 0.10,
    snapshot_ckpts: bool = False,
    outside_bytes: int = 0,
) -> ResidentPlan:
    """Resident share of routed experts so that the weights, one prompt of ``context_tokens`` (the gate's own
    estimate, margin included), the working set and the OS reserve fit the gate's limit. No streaming (share 0.0)
    when everything fits resident; never below ``min_resident`` (the admission check then refuses with the numbers).
    ``apc_bytes`` is the prefix cache's RAM budget (the engine's own automatic choice), counted with the working set.
    ``experts_bytes`` of 0 (no stackable experts) never streams."""
    limit = gate_limit(ceiling_gb, working_set)
    limit = total_bytes if limit is None else min(limit, total_bytes)
    gate = MemoryGate(
        kv_per_token=kv_bytes_per_token(config),
        act_per_token=activation_bytes_per_token(config),
        attn_heads=int(
            (config.get("text_config") or config).get("num_attention_heads") or 0
        ),
    )
    if snapshot_ckpts:  # the generic layer's layer-major prefill: checkpoint snapshots held during a step
        from .expert_stream import APC_GRID, STEP_TOKENS

        gate.ckpt_per_token = gate.kv_per_token
        gate.ckpt_fixed = recurrent_state_bytes(config)
        gate.ckpt_spans = max(0, STEP_TOKENS // APC_GRID - 1)
    context_bytes = int(gate.estimate(context_tokens, 0) * (1 + ESTIMATE_MARGIN))
    working = int(MIN_WORKING_GIB * GIB) + max(0, apc_bytes)
    room = limit - reserve_bytes - working - context_bytes
    plan = ResidentPlan(
        0.0, limit, reserve_bytes, context_bytes, working, weights_bytes
    )
    if weights_bytes <= room or experts_bytes <= 0:
        return plan  # fits resident: unchanged by the outside-Metal term (not measured for resident loads)
    fixed = weights_bytes - experts_bytes
    share = (room - max(0, outside_bytes) - fixed) / experts_bytes
    plan.share = min(0.95, max(min_resident, int(share * 100) / 100))
    plan.weights_resident = fixed + int(plan.share * experts_bytes)
    plan.outside = max(0, outside_bytes)
    return plan


def draft_kv_bytes_per_token(config: dict, kv_bytes: int = 2) -> int:
    """3 x the KV one token adds across the MTP head's attention layers (0 without a head)."""
    tc = config.get("text_config") or config
    layers = int(
        tc.get("mtp_num_hidden_layers") or config.get("mtp_num_hidden_layers") or 0
    )
    heads = int(tc.get("num_attention_heads") or 0)
    kvh = int(tc.get("num_key_value_heads") or heads or 0)
    hd = int(
        tc.get("head_dim") or ((tc.get("hidden_size") or 0) // heads if heads else 0)
    )
    return 3 * layers * 2 * kv_bytes * kvh * hd


def float_head_bytes(config: dict) -> int:
    """bf16 bytes of the vocabulary head matrix (x1.10 for its logits rows, fitted on the 2B 8K peak) when the checkpoint is not quantized, else 0."""
    text = config.get("text_config") or config
    if config.get("quantization") or text.get("quantization"):
        return 0
    vocab = int(text.get("vocab_size") or 0)
    hidden = int(text.get("hidden_size") or 0)
    return int(vocab * hidden * 2 * 1.10)


def build_gate(
    config: dict,
    *,
    total_bytes: int,
    ceiling_gb: float | None,
    reserve_gb: float | None,
    kv_bytes: int = 2,
    measured: tuple[int, int, int] | None = None,
    workspace: tuple[int, int] | None = None,
) -> MemoryGate | None:
    """The runner's admission gate (None when the model geometry is unknown).

    ``measured`` is ``generic.measure_cache_cost`` of the model's real caches: ``(persistent, prefill_only,
    slot_layers)`` bytes per token. The cache bytes per token are the larger of the config geometry and the
    measurement (the geometry formula knows plain K/V layers only: an MLA / sparse-attention family reads 0
    from it), and a model that re-expands its prefill-only slots needs that expansion as workspace."""
    kv = kv_bytes_per_token(config, kv_bytes)
    expand = 0
    retained = 0
    if measured is not None:
        persistent, slot, layers = measured
        kv = max(kv, persistent)
        expand = slot // layers if layers else 0
        retained = max(0, slot)
    if kv <= 0:
        fallbacks.record(
            "memory_gate_unavailable",
            f"{config.get('model_type') or 'unknown'}: no readable KV geometry and no measurement",
        )
        return None
    reserve = (
        int(float(reserve_gb) * GIB)
        if reserve_gb is not None
        else default_reserve_bytes(total_bytes)
    )

    def ceiling_free() -> int | None:
        return ceiling_free_bytes(ceiling_gb)

    gate = MemoryGate(
        kv_per_token=kv,
        act_per_token=activation_bytes_per_token(config),
        attn_heads=int(
            (config.get("text_config") or config).get("num_attention_heads") or 0
        ),
        expand_per_token=expand,
        workspace=workspace,
        reserve_bytes=reserve,
        reclaimable=mlx_reclaimable_bytes,
        ceiling_free=ceiling_free,
    )
    gate.cache_fixed = max(0, int(getattr(measured, "fixed", 0) or 0))
    gate.retained_per_token = retained
    gate.head_bytes = float_head_bytes(config)
    gate.draft_kv_per_token = draft_kv_bytes_per_token(config, kv_bytes)
    return gate
