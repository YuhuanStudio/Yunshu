# Patches upstream mlx-vlm 0.7.8 mlx_vlm.models.qwen3_5.language.Qwen3_5MLP.__call__ through an owned per-model override (vendor.json kind=patches)
"""Serving hook of the Splash-style ANE FFN split (YUNSHU_ANE_FFN_SPLIT=splash).

The split itself lives in ``yunshu_engine.ane`` (derived from Splash 1.4.0, Apache-2.0). This
module wires it into a Qwen3.5-family prefill: the dense MLP modules of THIS model own an ``__call__`` that asks
their runtime (``blocks.owned``; the upstream class is not patched, so two models in one process never share a
runtime or see each other's split; MS-059), keeps the per-layer order of one prompt
step, validates the step after its last layer and, when the Neural Engine's work failed, restores
the caches and runs the step again on the GPU alone. Only single-row prompt steps of at least
the calibrated rows take the split; decode, speculative verify and short tails run as before.
"""

from __future__ import annotations

import contextlib
import logging
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from yunshu_engine.blocks import owned

logger = logging.getLogger(__name__)

# live runtimes: the model's MLP modules hold the strong reference
_RUNTIMES: weakref.WeakSet[Runtime] = weakref.WeakSet()


class AneChunkFailed(RuntimeError):  # noqa: N818
    """The Neural Engine's part of a prompt step failed; the caller restores and reruns on the GPU."""


class Runtime:
    """One engine's split: the AneFfn, the per-step state and counters."""

    def __init__(self, split, reason: str):
        self.split = split
        self.reason = reason
        self.layers = len(split.layers)
        self.engaged = False  # inside a guarded prompt step
        self._chunk_ok = False
        self._expect = 0
        self.chunks_split = 0
        self.chunks_gpu = 0
        self.failures = 0
        self.trace = False
        self.released = False
        self.extra_bytes = 0
        self._t_exit = 0.0
        self._cpu_in: list[float] = []
        self._cpu_between: list[float] = []
        self.mlps: list[weakref.ref] = []  # the MLP modules ``bind`` gave this runtime

    # -- per layer ---------------------------------------------------------------------
    def run(self, module, x):
        """The split FFN of `module` for `x` ([1, rows, hidden] bf16) or None for the GPU path."""
        index = getattr(module, "_ane_index", None)
        if index is None or x.ndim != 3 or x.shape[0] != 1:
            return None
        rows = int(x.shape[1])
        if index == 0:
            self._expect = 0
            self._chunk_ok = bool(self.split.splits(rows)) and str(x.dtype).endswith(
                "bfloat16"
            )
            if self._chunk_ok and not self.split.begin():
                self._chunk_ok = False
            if not self._chunk_ok:
                self.chunks_gpu += 1
        if not self._chunk_ok or index != self._expect:
            return None
        from yunshu_engine.ane.ffn_split import AneRetired

        t_enter = time.perf_counter() if self.trace else 0.0
        try:
            out = self.split.add(index, x.reshape(rows, -1), None, rows)
        except AneRetired as exc:
            self.failures += 1
            raise AneChunkFailed(str(exc)) from exc
        self._expect += 1
        if self.trace:
            t_exit = time.perf_counter()
            if self._t_exit:
                self._cpu_between.append(t_enter - self._t_exit)
            self._cpu_in.append(t_exit - t_enter)
            self._t_exit = t_exit
        if index == self.layers - 1:
            self._chunk_ok = False
            if not self.split.finish():
                self.failures += 1
                raise AneChunkFailed(self.split.reason)
            self.chunks_split += 1
            if self.trace:
                self._trace_step(rows)
            if self.chunks_split in (1, 2, 4) or self.chunks_split % 16 == 0:
                logger.info("Neural Engine FFN split engaged: %s", self.summary())
        return out.reshape(1, rows, -1)

    def _trace_step(self, rows: int) -> None:
        times = self.split.ticket_times[-1] if self.split.ticket_times else []
        pairs = [t for t in times if t[0] and t[1]]
        if len(pairs) < 3:
            return
        ane = [r - s for s, r in pairs]
        gaps = [pairs[i + 1][0] - pairs[i][1] for i in range(len(pairs) - 1)]
        period = (pairs[-1][0] - pairs[0][0]) / (len(pairs) - 1)
        cpu_in = 1000 * sum(self._cpu_in) / max(len(self._cpu_in), 1)
        cpu_between = 1000 * sum(self._cpu_between) / max(len(self._cpu_between), 1)
        self._cpu_in.clear()
        self._cpu_between.clear()
        self._t_exit = 0.0
        prof = self.split.prof or {}
        phases = {
            k: round(1000 * v / max(self.layers, 1), 2)
            for k, v in prof.items()
            if k != "t0"
        }
        prof.clear()
        logger.info(
            "ANE FFN trace cpu_in_add_ms=%.2f cpu_between_layers_ms=%.2f phases_ms_per_layer=%s",
            cpu_in,
            cpu_between,
            phases,
        )
        logger.info(
            "ANE FFN trace rows=%d layers=%d ane_ms=%.2f gap_ms=%.2f period_ms=%.2f first_ready_to_last_report_ms=%.1f",
            rows,
            len(pairs),
            sum(ane) / len(ane),
            sum(gaps) / len(gaps),
            period,
            pairs[-1][1] - pairs[0][0],
        )
        self.split.ticket_times.clear()

    def release(self) -> bool:
        """Between steps: unload the ANE program so the service gives its memory back."""
        if self.released or self.engaged or self.retired:
            return False
        if self.split.pool.unload():
            self.released = True
            logger.info("Neural Engine FFN program unloaded while idle")
            return True
        self.split.pool.retire("its program did not unload")
        return False

    def ensure_loaded(self) -> None:
        """Load the program again before a step that follows an idle release."""
        if not self.released:
            return
        self.released = False
        start = time.perf_counter()
        if self.split.pool.load():
            logger.info(
                "Neural Engine FFN program reloaded in %.2f s",
                time.perf_counter() - start,
            )
        else:
            self.split.pool.retire("its program did not load again")

    def abandon(self) -> None:
        """A step that ended (or raised) before its last layer: settle the split's tickets."""
        if self._chunk_ok and self._expect:
            with contextlib.suppress(Exception):
                self.split.finish()
        self._chunk_ok = False
        self._expect = 0

    @property
    def retired(self) -> bool:
        return bool(self.split.retired())

    def summary(self) -> dict[str, Any]:
        return {
            "share": round(self.split.share, 3),
            "minimum_rows": self.split.minimum_rows,
            "chunks_split": self.chunks_split,
            "chunks_gpu": self.chunks_gpu,
            "failures": self.failures,
            "retired": self.retired,
            "ane_ms": round(self.split.served_ms, 1),
        }


class AneFfnMLP:
    """Mixin of an owned dense MLP: the split FFN of its runtime during a guarded prompt step, else the model's own call."""

    OWNED_BY = "ane_ffn_runtime"
    _ane_runtime: Runtime | None = None

    def __call__(self, x):
        rt = self._ane_runtime
        if rt is not None and rt.engaged:
            out = rt.run(self, x)
            if out is not None:
                return out
        return super().__call__(x)  # type: ignore[misc]


def bind(runtime: Runtime, mlps: list) -> Runtime:
    """Give ``mlps`` (one model's dense MLPs, in layer order) their layer index and ``runtime``, and own their call."""
    for index, mlp in enumerate(mlps):
        mlp._ane_index = index
        mlp._ane_runtime = runtime
        owned.own(mlp, AneFfnMLP)
        runtime.mlps.append(weakref.ref(mlp))
    _RUNTIMES.add(runtime)
    return runtime


def _layer_mlps(language_model: Any) -> list:
    layers = getattr(getattr(language_model, "model", None), "layers", None) or ()
    return [
        m for m in (getattr(layer, "mlp", None) for layer in layers) if m is not None
    ]


def runtime_of(language_model: Any) -> Runtime | None:
    """The split runtime this model's dense MLPs belong to (None: the GPU runs its FFN alone)."""
    for mlp in _layer_mlps(language_model):
        rt = getattr(mlp, "_ane_runtime", None)
        if rt is not None:
            return cast("Runtime", rt)
    return None


def install(
    language_model,
    cache_dir: Path,
    model_id: str,
    *,
    share=None,
    minimum_rows=None,
    targets: tuple[type, ...] = (),
):
    """Calibrate (or recall) and start the split on `language_model`'s dense MLPs.

    `targets` are the MLP classes the family declares (``LoadHooks.ane_ffn_targets``). Returns the Runtime,
    or None with the reason logged when the GPU runs the FFN alone.
    """
    from yunshu_engine.ane import ffn_startup
    from yunshu_engine.ane.ffn_split import layer_from_module

    targets = tuple(targets)
    if not targets:
        logger.info(
            "ANE FFN split: the family declares no dense MLP class; the GPU runs the FFN alone"
        )
        return None
    layers = getattr(getattr(language_model, "model", None), "layers", None)
    if not layers or not all(
        isinstance(getattr(layer, "mlp", None), targets) for layer in layers
    ):
        logger.info(
            "ANE FFN split: not a dense model of the declared MLP class; the GPU runs the FFN alone"
        )
        return None
    mlps = [layer.mlp for layer in layers]
    try:
        projections = [layer_from_module(m) for m in mlps]
    except (AttributeError, TypeError, ValueError) as exc:
        logger.info(
            "ANE FFN split: unsupported projections (%s); the GPU runs the FFN alone",
            exc,
        )
        return None
    import mlx.core as mx

    before = mx.get_active_memory()
    outcome = ffn_startup.start(
        projections,
        cache_dir,
        model_id,
        given_share=share,
        given_minimum_rows=minimum_rows,
    )
    if outcome.kind != "split" or outcome.split is None:
        logger.info("The GPU runs the prefill FFN alone: %s", outcome.reason)
        return None
    runtime = bind(Runtime(outcome.split, outcome.reason), mlps)
    runtime.extra_bytes = max(mx.get_active_memory() - before, 0)
    logger.info(
        "Neural Engine FFN split %s; %.2f GiB resident beyond the model",
        outcome.reason,
        runtime.extra_bytes / 2**30,
    )
    return runtime


def _close_runtime(rt: Runtime) -> None:
    """Close one runtime's ANE program and unbind it: its MLPs get the model's own class and no runtime back."""
    with contextlib.suppress(Exception):
        rt.split.close()
    for ref in rt.mlps:
        mlp = ref()
        if mlp is not None:
            mlp._ane_runtime = None
            owned.disown(mlp)
    rt.mlps.clear()
    _RUNTIMES.discard(rt)


def close(language_model: Any) -> bool:
    """This model unloads: close its runtime (other models keep theirs); False when it had none."""
    rt = runtime_of(language_model)
    if rt is None:
        return False
    _close_runtime(rt)
    return True


def uninstall() -> None:
    """Close every live runtime and put the model's own class back on the MLPs it owns."""
    for rt in list(_RUNTIMES):
        _close_runtime(rt)
    owned.release(AneFfnMLP.OWNED_BY)


# ---- prompt-step guard ----------------------------------------------------------------
def _snapshot(prompt_cache) -> list[tuple[Any, dict[str, Any]]]:
    saved = []
    for entry in prompt_cache or ():
        state: dict[str, Any] = {}
        for name in ("offset", "_idx"):
            if hasattr(entry, name):
                state[name] = getattr(entry, name)
        cache = getattr(entry, "cache", None)
        if isinstance(cache, list):
            state["cache"] = list(cache)
        saved.append((entry, state))
    return saved


def _restore(saved) -> None:
    for entry, state in saved:
        for name, value in state.items():
            setattr(entry, name, list(value) if name == "cache" else value)


def guarded(rt: Runtime | None, prompt_cache, step: Callable[[], Any]):
    """Run one prompt step of the model whose runtime is ``rt`` with the split engaged; on an ANE failure restore the
    caches and run the step again on the GPU alone."""
    if rt is None or rt.retired:
        return step()
    rt.ensure_loaded()
    if rt.retired:
        return step()
    saved = _snapshot(prompt_cache)
    rt.engaged = True
    try:
        return step()
    except AneChunkFailed as exc:
        logger.warning(
            "ANE FFN split failed in a prompt step (%s); rerunning it on the GPU", exc
        )
        rt.engaged = False
        _restore(saved)
        return step()
    finally:
        rt.engaged = False
        rt.abandon()


def release_idle() -> bool:
    """The engine went idle: let the Neural Engine give every live runtime's program memory back."""
    released = False
    for rt in list(_RUNTIMES):
        released = rt.release() or released
    return released


def kernel_suffix(language_model: Any) -> str:
    """Part of the APC kernel id: states computed with the split differ from the GPU's alone."""
    return "+ane-ffn-splash-v1" if runtime_of(language_model) is not None else ""
