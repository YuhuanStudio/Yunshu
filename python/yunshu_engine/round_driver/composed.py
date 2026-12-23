"""ComposedLayer: a ModelLayer whose every method runs the family adapter's stage (MODM M-1, DESIGN section 1).

Each method calls ``adapter.stages.<name>(self, ...)`` when that stage is set, else the ``_LayerBase`` default
(``logits`` is the identity and ``drafters`` the empty pair when unset). Per-instance state lives in ``self.state``.
"""

from __future__ import annotations

import logging
import types
from typing import Any

from ..arch.adapter import FamilyAdapter
from ..blocks.bind import BoundBlocks, bind_plan
from .layer import Drafters, _LayerBase

_log = logging.getLogger(__name__)


class ComposedLayer(_LayerBase):
    def __init__(self, adapter: FamilyAdapter, lm: Any, **kw: Any) -> None:
        """``share_bound``: another layer of the same model whose bound blocks (and the model-call hooks installed
        for them) this layer reuses instead of binding a second set (the background driver's layer)."""
        share = kw.pop("share_bound", None)
        super().__init__(lm)
        self.init_kw = dict(kw)  # what a sibling layer needs to be built the same way
        self.adapter = adapter
        self.name = adapter.name
        self.caps = adapter.caps
        self.aligned_spans = adapter.aligned_spans  # type: ignore[misc]
        self.inline_tail = adapter.inline_tail  # type: ignore[misc]
        self.scoring_span = adapter.scoring_span  # type: ignore[misc]
        self.state = types.SimpleNamespace()
        self.native = None
        self.native_mlp = None
        self.bound = (
            BoundBlocks()
        )  # the plan's blocks this adapter runs (adapter.binds)
        if share is not None:
            self.bound, self.native, self.native_mlp = (
                share.bound,
                share.native,
                share.native_mlp,
            )
        elif adapter.binds:
            self.bind_blocks()
        if adapter.init is not None:
            adapter.init(self, kw)

    def bind_blocks(self, plan: Any = None) -> BoundBlocks:
        """Bind the adapter's listed blocks from the layer plan (built from the model when not given). Runs in the
        constructor for an adapter with ``binds``, BEFORE the adapter's ``init`` (a bind sees no ``init`` state)."""
        import time

        from ..arch import plan_build
        from ..blocks.decoder import decoder_layers

        cfg = plan_build.text_config(self.lm)
        layers = decoder_layers(self.lm)
        t0 = time.perf_counter()
        try:
            if plan is None:
                plan = plan_build.build_plan(self.lm, cfg)
            t1 = time.perf_counter()
            self.bound = bind_plan(layers, plan, cfg, self.adapter.binds)
            _log.info(
                "plan build %.1f ms, bind %.1f ms (%d layers)",
                (t1 - t0) * 1000.0,
                (time.perf_counter() - t1) * 1000.0,
                len(layers),
            )
        except Exception as exc:  # a model the probes cannot walk keeps its own forward
            from .. import fallbacks

            fallbacks.record("plan_bind_failed", f"{type(exc).__name__}: {exc}")
            return self.bound
        from ..blocks import native

        self.native = native.install(
            layers, self.bound
        )  # the model's own calls reach the bound blocks
        self.native_mlp = native.install_mlp(layers, self.bound)
        return self.bound

    def new_cache(self) -> list:
        stage = self.adapter.stages.new_cache
        return stage(self) if stage is not None else super().new_cache()

    def logits(self, hidden: Any) -> Any:
        stage = self.adapter.stages.logits
        return stage(self, hidden) if stage is not None else hidden

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        stage = self.adapter.stages.drafters
        if stage is None:
            return Drafters(None, None, 0)
        out: Drafters = stage(
            self,
            model,
            drafter=drafter,
            dflash_drafter=dflash_drafter,
            plain_verify=plain_verify,
            kv_format=kv_format,
        )
        return out

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        return self.adapter.stages.decode_set(self, kv_format, dflash)

    def admit(self, row: Any, req: Any) -> None:
        stage = self.adapter.stages.admit
        return (  # type: ignore[return-value]
            stage(self, row, req) if stage is not None else super().admit(row, req)
        )

    def begin_step(self, model: Any, drafted: bool) -> None:
        stage = self.adapter.stages.begin_step
        return (  # type: ignore[return-value]
            stage(self, model, drafted)
            if stage is not None
            else super().begin_step(model, drafted)
        )

    def ple_prefetch(self, lm: Any) -> Any:
        stage = self.adapter.stages.ple_prefetch
        return stage(self, lm) if stage is not None else super().ple_prefetch(lm)

    def clear_verify_state(self) -> None:
        stage = self.adapter.stages.clear_verify_state
        return (  # type: ignore[return-value]
            stage(self) if stage is not None else super().clear_verify_state()
        )

    def verify_path(self) -> str | None:
        stage = self.adapter.stages.verify_path
        return stage(self) if stage is not None else super().verify_path()

    def apc_suffix(self) -> str:
        stage = self.adapter.stages.apc_suffix
        return stage(self) if stage is not None else super().apc_suffix()

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        stage = self.adapter.stages.decode_caches
        return (
            stage(self, driver, row)
            if stage is not None
            else super().decode_caches(driver, row)
        )

    def apc_view(self, cache: list) -> list:
        stage = self.adapter.stages.apc_view
        return stage(self, cache) if stage is not None else super().apc_view(cache)

    def prefill(
        self,
        row: Any,
        seg: Any,
        start: int,
        end: int,
        *,
        capture_ids: Any = (),
        captured: list | None = None,
    ) -> Any:
        return self.adapter.stages.prefill(
            self, row, seg, start, end, capture_ids=capture_ids, captured=captured
        )
