"""One engine under the Metal dispatch interposer: capture a decode round and a prefill span, count hot calls, time host steps.

Run as a script (``python worker.py ...``) with ``PYTHONPATH=<tree>/python`` and ``DYLD_INSERT_LIBRARIES=libmetalrt_trace6.dylib``;
it imports only the standard library and the tree's ``yunshu_engine`` (never ``yunshu_verify``: the base tree's copy of it is a
different version). The refactor equivalence runner starts one worker per tree and drives both over stdin/stdout.

Protocol: after loading and the one-time capture the worker prints a JSON line ``{"ready": {...}}`` with the traces and call
counts, then answers each stdin line ``timing N`` with ``{"host_us": [...], "wall_us": [...]}`` (per decode step of one fixed
greedy request, N steps) and exits on ``quit``. Host time is the MLX thread's own CPU time (``time.thread_time``) inside
``RoundDriver._decode_step``: a thread blocked on the GPU is asleep, so GPU wait is excluded by construction.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import inspect
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass "
    "beyond the reef while the gulls wheeled and the fog crept in from the north. "
)
HOT = (
    "yunshu_engine",
    "mlx_vlm",
    "mlx_lm",
)  # python frames counted by call; builtins (mx ops) are counted by name
# the decode step (counted from the request's first) whose dispatches are captured
CAP_STEP = 10
COUNT_STEPS = 4  # steps CAP_STEP.. whose Python calls are counted


def _load_layerdiff() -> Any:
    """The worker runs as a plain script inside the tree under test (one tree: the tool's package is not importable there), and
    layerdiff imports nothing but the standard library: load it by path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "yv_layerdiff", Path(__file__).resolve().parents[1] / "layerdiff.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["yv_layerdiff"] = (
        mod  # a dataclass in it resolves its own module through sys.modules
    )
    spec.loader.exec_module(mod)
    return mod


def load_lib():
    path = os.environ.get("DYLD_INSERT_LIBRARIES", "")
    if "metalrt_trace" not in path:
        raise SystemExit("start with DYLD_INSERT_LIBRARIES=libmetalrt_trace6.dylib")
    cdll = ctypes.CDLL(path)
    if not hasattr(cdll, "metalrt_cap_dump"):
        raise SystemExit(
            f"{path} has no metalrt_cap_dump: build scripts/research/metalrt_trace.mm"
        )
    cdll.metalrt_cap_end.restype = ctypes.c_int
    # a captured window must not hold references to the buffers it bound: a streamed prefill binds every expert read
    # buffer, and retaining them kept the whole checkpoint alive (GLM-5.3 refequiv: 194-224 GB, killed)
    if hasattr(cdll, "metalrt_cap_retain"):
        cdll.metalrt_cap_retain.argtypes = [ctypes.c_int]
        cdll.metalrt_cap_retain(0)
    cdll.metalrt_cap_dump.argtypes = [ctypes.c_char_p, ctypes.c_long]
    cdll.metalrt_cap_dump.restype = ctypes.c_long
    return cdll


def dump_bytes(cdll) -> str:
    """The bound bytes per dispatch (cost model); "" for an interposer build without ``metalrt_cap_dump_bytes``."""
    if not hasattr(cdll, "metalrt_cap_dump_bytes"):
        return ""
    cdll.metalrt_cap_dump_bytes.argtypes = [ctypes.c_char_p, ctypes.c_long]
    cdll.metalrt_cap_dump_bytes.restype = ctypes.c_long
    n = cdll.metalrt_cap_dump_bytes(None, 0)
    buf = ctypes.create_string_buffer(n + 1)
    cdll.metalrt_cap_dump_bytes(buf, n + 1)
    return buf.value.decode()


def dump_cbs(cdll) -> str:
    """One line per command buffer of the capture window (first dispatch, last dispatch, start_us, end_us); "" without the export."""
    if not hasattr(cdll, "metalrt_cap_dump_cbs"):
        return ""
    cdll.metalrt_cap_dump_cbs.argtypes = [ctypes.c_char_p, ctypes.c_long]
    cdll.metalrt_cap_dump_cbs.restype = ctypes.c_long
    n = cdll.metalrt_cap_dump_cbs(None, 0)
    buf = ctypes.create_string_buffer(n + 1)
    cdll.metalrt_cap_dump_cbs(buf, n + 1)
    return buf.value.decode()


def dump(cdll) -> str:
    n = cdll.metalrt_cap_dump(None, 0)
    buf = ctypes.create_string_buffer(n + 1)
    cdll.metalrt_cap_dump(buf, n + 1)
    return buf.value.decode()


def pin_depth_model() -> None:
    """The draft depth comes from measured wall time (CostCurve.observe, RoundDriver.chain_ms), so the round shape and the
    specialised kernel names vary run to run. Pin both to their priors (tree-agnostic, from outside the engine)."""
    from yunshu_engine.round_driver import allocate
    from yunshu_engine.round_driver.driver import RoundDriver

    cast("Any", allocate.CostCurve).observe = lambda self, rows, ms, weight=0.2: None
    cast("Any", RoundDriver).chain_ms = property(lambda self: 0.0, lambda self, v: None)


class Probe:
    """Hooks ``RoundDriver._decode_step`` / ``_prefill_step`` from outside, so a base tree needs no engine change."""

    def __init__(self, mx, cdll):
        self.mx, self.cdll = mx, cdll
        self.mode = "idle"  # idle | capture | timing | count
        self.decode_i = 0
        self.prefill_i = 0
        # the prefill step (counted from the capture request's first) whose dispatches are captured
        self.prefill_nth = 1
        self.captured: dict[str, str] = {}
        self.counts: Counter = Counter()
        self.miss_calls = (
            lambda: 0
            # expert-stream loads that issue copies so far: arena loads + staged stacks with a missing expert (set by run(); 0 for a resident model)
        )
        self.stack_misses = lambda: 0
        self.host_us: list[float] = []
        self.wall_us: list[float] = []

    def install(self):
        from yunshu_engine.round_driver.driver import RoundDriver

        probe = self
        dec, pre = RoundDriver._decode_step, RoundDriver._prefill_step

        def decode(driver):
            if probe.mode == "idle":
                return dec(driver)
            probe.decode_i += 1
            i = probe.decode_i
            if probe.mode == "capture" and i == CAP_STEP:
                return probe._capture("decode", dec, driver)
            if probe.mode == "count" and CAP_STEP <= i < CAP_STEP + COUNT_STEPS:
                sys.setprofile(probe._profile)
                try:
                    return dec(driver)
                finally:
                    sys.setprofile(None)
            if probe.mode == "timing":
                c0, w0 = time.thread_time(), time.perf_counter()
                out = dec(driver)
                if i > 4:  # the first steps carry the join
                    probe.host_us.append((time.thread_time() - c0) * 1e6)
                    probe.wall_us.append((time.perf_counter() - w0) * 1e6)
                return out
            return dec(driver)

        def prefill(driver, *a, **k):
            if probe.mode == "capture" and "prefill" not in probe.captured:
                probe.prefill_i += 1
                if probe.prefill_i < probe.prefill_nth:
                    return pre(driver, *a, **k)
                return probe._capture("prefill", lambda d: pre(d, *a, **k), driver)
            return pre(driver, *a, **k)

        pin_depth_model()
        RoundDriver._decode_step = decode
        RoundDriver._prefill_step = prefill

    def _capture(self, name, fn, driver):
        self.mx.synchronize()
        m0, s0 = self.miss_calls(), self.stack_misses()
        self.cdll.metalrt_cap_begin()
        try:
            out = fn(driver)
            self.mx.synchronize()
        finally:
            n = self.cdll.metalrt_cap_end()
        self.captured[f"{name}_misses"] = str(
            self.miss_calls() - m0
            # arena loads + staged stacks with a missing expert inside the window: each issues copies
        )
        self.captured[f"{name}_stack_misses"] = str(self.stack_misses() - s0)
        self.captured[name] = dump(self.cdll)
        self.captured[f"{name}_bytes"] = dump_bytes(self.cdll)
        self.captured[f"{name}_cbs"] = dump_cbs(self.cdll)
        self.cdll.metalrt_cap_free()
        if not n:
            raise RuntimeError(
                f"{name}: the interposer captured no dispatch (not loaded before MLX started?)"
            )
        return out

    def _profile(self, frame, event, arg):
        if event == "call":
            co = frame.f_code
            fn = co.co_filename
            if any(f"/{h}/" in fn for h in HOT):
                self.counts[
                    f"{os.path.basename(fn)}:{getattr(co, 'co_qualname', co.co_name)}"
                ] += 1
        elif event == "c_call":
            mod = getattr(arg, "__module__", None) or ""
            if mod.startswith("mlx"):
                self.counts[f"c:{mod}.{getattr(arg, '__name__', '?')}"] += 1


_SEQ = [0]


def prompt_of(tokenizer, ctx: int) -> str:
    """The same text in every worker for the k-th request (a run id would make base and cand decode different text, so
    different drafts and different kernels); a changing tag keeps each request off the prefix cache."""
    _SEQ[0] += 1
    ids = tokenizer.encode(TEXT * (ctx // 40 + 1))[:ctx]
    return cast("str", f"[request {_SEQ[0]}] " + tokenizer.decode(ids))


def tokenizer_of(engine) -> Any:
    """The served tokenizer: a VLM engine keeps it on its processor, a text-only engine has no processor and exposes ``_tokenizer``."""
    proc = getattr(engine, "_processor", None)
    tok = getattr(proc, "tokenizer", None) or getattr(engine, "_tokenizer", None)
    if tok is None:
        raise RuntimeError(
            "the engine exposes no tokenizer (neither _processor.tokenizer nor _tokenizer)"
        )
    return tok


def is_text_checkpoint(model: str) -> bool:
    """True for a text-only checkpoint (what trees from before the text-mode removal serve with ``text_mode=True``)."""
    from yunshu_engine.model_manager import ModelType, _detect_model_type

    return _detect_model_type(model) == ModelType.LLM


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.types import EngineConfig

    # tool code, not product compatibility: the trees under test span the engine module rename
    try:
        from yunshu_engine.engine import Engine as VLMEngine
    except ImportError:
        from yunshu_engine.vlm_engine import VLMEngine  # type: ignore[no-redef]  # the trees under test span the module rename

    def set_setting(suffix: str, value) -> None:
        # tool code, not product compatibility: it drives trees from before and after the setting rename
        for prefix in ("YUNSHU_", "YUNSHU_" + "VLM_"):
            try:
                settings.set_override(prefix + suffix, value)
                return
            except KeyError:
                continue
        raise KeyError(suffix)

    cdll = load_lib()
    if args.mode == "mtp":
        set_setting("DRAFT", "mtp")
    # dflash / default / plain pin nothing: the engine picks its default drafter (so a commit that changes that default is probed)
    set_setting("APC_MEMORY_GB", 1.0)
    # the probe prompt is the same text in every process: a persistent SSD tier (the user config) would serve a later process from the earlier one's checkpoints
    set_setting("APC_DISK", False)
    # tool code, not product compatibility: a tree from before the text-mode removal serves a text checkpoint only with text_mode=True
    takes_text_mode = "text_mode" in inspect.signature(VLMEngine.__init__).parameters
    engine = VLMEngine(
        args.model,
        EngineConfig(prefill_step_size=2048),
        **(
            {"text_mode": True}
            if takes_text_mode and is_text_checkpoint(args.model)
            else {}
        ),
    )
    await engine.start()
    tok = tokenizer_of(engine)
    probe = Probe(mx, cdll)
    probe.prefill_nth = args.prefill_nth
    stack_misses = [0]
    # tool-side, tree-agnostic: a prefill chunk that routes more experts than the slots builds a staged stack, and each stack with a
    try:
        # missing expert copies the rows in (LayerArena.stack never bumps t["miss_calls"]: 11-24 GLM A/A saw 856 vs 859 copies with 0 loads)
        from yunshu_engine import expert_stream as _es

        _orig_stack = _es.LayerArena.stack

        def _counting_stack(self, distinct, *a, **k):
            if any(e not in self.slot_of for e in distinct):
                stack_misses[0] += 1
            return _orig_stack(self, distinct, *a, **k)

        _es.LayerArena.stack = _counting_stack  # type: ignore[method-assign]  # runtime monkeypatch of the arena's stack method
    except (ImportError, AttributeError):
        pass
    probe.stack_misses = lambda: stack_misses[0]
    probe.miss_calls = lambda: (
        stack_misses[0]
        + sum(
            int(a.t.get("miss_calls", 0))
            for a in (getattr(engine, "_estream_arenas", None) or [])
        )
    )
    probe.install()

    async def go(max_tokens: int, ctx: int) -> int:
        n = 0
        async for _ in engine.generate_stream(
            messages=[
                {
                    "role": "user",
                    "content": prompt_of(tok, ctx) + "\nContinue the story at length.",
                }
            ],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
        return n

    await go(24, 256)  # warm kernels and caches
    if (
        args.layers_out
    ):  # M33: localize a divergence, on request only (zero cost otherwise)
        LayerRecorder = _load_layerdiff().LayerRecorder

        rec = LayerRecorder(mx)
        rec.install(engine)
        rec.on = True
        await go(1, args.ctx)
        rec.on = False
        Path(args.layers_out).write_text(json.dumps(rec.rows), encoding="utf-8")
        print(json.dumps({"layers": len(rec.rows)}), flush=True)
        if not rec.rows:
            raise SystemExit(
                "no decoder layer call was recorded: no layer class of the loaded model (nor any *DecoderLayer) ran in the capture request"
            )
        return 0
    for mode in ("capture", "count"):
        probe.mode, probe.decode_i, probe.prefill_i = mode, 0, 0
        await go(
            160,
            args.ctx,
            # MTP/DFlash commit several tokens per step: enough tokens for CAP_STEP+COUNT_STEPS steps
        )
    probe.mode = "idle"
    for name in ("prefill", "decode"):
        if name not in probe.captured:
            raise SystemExit(
                f"no {name} window was captured: the hooked driver methods never ran"
            )
    ready = {
        "mode": args.mode,
        "ctx": args.ctx,
        "prefill_trace": probe.captured["prefill"],
        "decode_trace": probe.captured["decode"],
        "prefill_bytes": probe.captured.get("prefill_bytes", ""),
        "decode_bytes": probe.captured.get("decode_bytes", ""),
        "prefill_cbs": probe.captured.get("prefill_cbs", ""),
        "decode_cbs": probe.captured.get("decode_cbs", ""),
        "decode_counts": dict(probe.counts),
        "prefill_misses": int(probe.captured.get("prefill_misses", 0)),
        "decode_misses": int(probe.captured.get("decode_misses", 0)),
        "prefill_stack_misses": int(probe.captured.get("prefill_stack_misses", 0)),
        "pid": os.getpid(),
        "peak_gb": round(mx.get_peak_memory() / 2**30, 2),
        "settings_rows": [
            {k: r[k] for k in ("name", "value", "source")}
            for r in settings.effective(("stable", "experimental", "internal"))
        ],
    }
    print(json.dumps({"ready": ready}), flush=True)
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        cmd = line.split()
        if not cmd or cmd[0] == "quit":
            return 0
        if cmd[0] == "timing":
            probe.mode, probe.decode_i = "timing", 0
            probe.host_us, probe.wall_us = [], []
            await go(int(cmd[1]) * 4 + 8, args.ctx)
            probe.mode = "idle"
            print(
                json.dumps({"host_us": probe.host_us, "wall_us": probe.wall_us}),
                flush=True,
            )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--mode", choices=("mtp", "dflash", "default", "plain"), required=True
    )
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument(
        "--prefill-nth",
        type=int,
        default=1,
        help="capture the n-th prefill step of the request (2+ sees a chunk with a non-empty KV: the long-prompt path); needs --ctx above one step",
    )
    ap.add_argument(
        "--layers-out",
        help="write per-decoder-layer output statistics of one prefill to this JSON file and exit (M33)",
    )
    a = ap.parse_args(argv)
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
