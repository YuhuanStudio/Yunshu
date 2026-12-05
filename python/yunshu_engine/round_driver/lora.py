"""Per-request LoRA adapters on the round driver: every row carries its own adapter (``Request.adapter``).

Rows share one set of base weights, so an adapter is never merged into them (the text engine's per-request
``LoRAAdapterManager`` did, which needed an exclusive model). Each targeted projection is wrapped once in
``RowLoRALinear``; the wrapper adds ``scale * (x @ A) @ B`` of the adapter the CURRENT row selected, and nothing for a row
without one. The generic layer calls the model once per row per step, so it brackets each call with
``RowLoRABank.use(adapter)``; a row's output is the base projection plus its own delta whatever other rows (with other
adapters, or none) share the round, exactly as one request alone. The arithmetic is mlx-lm's own ``LoRALinear``
(``y + (scale * (x @ A) @ B).astype(x.dtype)``), so a row equals what the text engine produced for the same adapter.

Layers (``LayerCaps.row_adapters``):

- generic: one model call per row, bracketed by ``use(adapter)`` (``generic.row_adapter``).
- dense: all rows in one forward; the base projection is the row-exact kernel and each row's delta is added from its own
  tokens (``dense.adapter_linear``), so a row's bits do not depend on the others. That is per-row application inside the
  batched forward. Grouped batching of many adapters through one launch (vLLM ``vllm/lora/punica_wrapper/punica_gpu.py``
  + ``vllm/lora/ops/triton_ops/lora_shrink_op.py`` / ``lora_expand_op.py``, punica BGMV/SGMV; SGLang
  ``python/sglang/srt/lora/lora_manager.py`` + ``backend/triton_backend.py``, S-LoRA's unified adapter pool) would lose the
  row invariance (a grouped GEMM rounds by group), so it is not used until it is shown bit-identical to one row alone.
- packed Qwen3.5 / Flash-Next: not held. Their speculative drafters (MTP head, DFlash, n-gram verify) read the target's
  own shared projections and the verify kernels fuse the lane projections of the whole window; an adapter on the target only
  would make every draft (computed from the base projections) disagree with its verification, and the fused lane
  projections have no per-row delta hook. Holding it needs an adapted drafter and a per-row delta in the lane kernels;
  until then a request with an adapter on those layers fails at ``RoundDriver.add`` (never base-model output).

Targets: ``nn.Linear`` and ``nn.QuantizedLinear`` projections. An adapter that targets anything else (MoE experts,
embeddings) fails to load, never loads as a partial adapter.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from .. import settings

logger = logging.getLogger(__name__)


def normalize_lora_key(key: str) -> tuple[str, str] | None:
    """Map a raw adapter weight key to ``(module_path, 'a'|'b')``.

    Handles both naming conventions:

    * **MLX-LM**: ``"<path>.lora_a"`` / ``"<path>.lora_b"``
    * **HuggingFace / PEFT**: ``"base_model.model.<path>.lora_A.weight"`` /
      ``".lora_B.weight"`` (also the ``.lora_A.<adapter_name>.weight`` variant).

    The PEFT ``"base_model.model."`` wrapper prefix is stripped so the returned
    ``module_path`` lives in the base model's ``named_modules()`` namespace.
    Returns ``None`` for keys that are not a LoRA A/B weight.

    NOTE: this normalizes *names* only. PEFT stores ``lora_A``/``lora_B`` with a
    different shape/transpose convention than mlx-lm's ``LoRALinear``; loading a
    genuine PEFT adapter may still need a transpose. Name normalization keeps an
    HF-named adapter from being *silently dropped* at the detection stage, but
    full PEFT-shape support is not verified here (no PEFT adapter on disk).
    """
    k = key
    if k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    # Match the LoRA A/B tag wherever it appears; the module path is the prefix
    # before it. find() (not endswith) handles the ``.weight`` /
    # ``.<adapter_name>.weight`` suffixes PEFT appends.
    for tag, ab in (
        (".lora_A", "a"),
        (".lora_B", "b"),
        (".lora_a", "a"),
        (".lora_b", "b"),
    ):
        idx = k.find(tag)
        if idx != -1:
            return k[:idx], ab
    return None


class RowLoRALinear(nn.Module):
    """A projection plus the delta of the adapter its bank has selected for the current row."""

    def __init__(self, base: nn.Module, bank: RowLoRABank, path: str):
        super().__init__()
        self.base = base
        object.__setattr__(self, "_bank", bank)
        object.__setattr__(self, "_path", path)

    def __call__(self, x: mx.array) -> mx.array:
        y: mx.array = self.base(x)
        adapter = self._bank.current
        if adapter is None:
            return y
        hit = self._bank.rows_of(adapter).get(self._path)
        if hit is None:
            return y
        a, b, scale = hit
        return cast(mx.array, y + (scale * ((x @ a) @ b)).astype(x.dtype))

    def __getattr__(self, name: str) -> Any:
        # callers that read a projection's weight / scales (shape probes) see the base layer's
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get("base")
            if base is None:
                raise
            return getattr(base, name)


class AdapterEntry:
    def __init__(self, adapter_id: str, path: str) -> None:
        self.adapter_id = adapter_id
        self.adapter_path = path
        self.rank = 8
        self.scale = 20.0
        self.is_loaded = False
        self.estimated_bytes = 0
        self.ref_count = 0
        self._digest: str | None = None

    def digest(self) -> str:
        """Content fingerprint of the adapter (config + weights files), computed once on first use: the prefix-cache key of a row
        that runs under it. The name is not identity: the directory can be retrained or replaced under the same name."""
        if self._digest is None:
            import hashlib

            h = hashlib.blake2b(digest_size=16)
            root = Path(self.adapter_path)
            for name in (
                "adapter_config.json",
                "adapters.safetensors",
                "adapter_model.safetensors",
            ):
                f = root / name
                h.update(name.encode())
                try:
                    with f.open("rb") as fh:
                        while chunk := fh.read(1 << 22):
                            h.update(chunk)
                except OSError:
                    h.update(b"\0missing")
            self._digest = h.hexdigest()
        return self._digest


class RowLoRABank:
    """The adapters of one model: registry, loaded weights and the per-row selection the wrappers read.

    ``current`` is set by ``use`` for the duration of one model call (the MLX thread runs one call at a time, so a
    plain attribute is the selection; no other thread reads it)."""

    def __init__(self, model: Any, max_loras: int | None = None) -> None:
        self.model = model
        self.max_loras = (
            int(settings.get("YUNSHU_MAX_LORAS")) if max_loras is None else max_loras
        )
        self.weights: dict[str, dict[str, tuple[mx.array, mx.array, float]]] = {}
        self.current: str | None = None
        self._adapters: dict[str, AdapterEntry] = {}
        self._lock = threading.Lock()
        self._modules: dict[str, nn.Module] | None = None

    # ── registry (the surface the gateway and the model manager use) ──────────
    def set_memory_callback(self, callback: Any) -> None:
        self._memory_cb = callback

    def register_adapter(
        self, adapter_id: str, adapter_path: str, estimated_bytes: int = 0
    ) -> None:
        if ".." in Path(adapter_path).parts:
            raise ValueError(
                f"path traversal not allowed in adapter path: {adapter_path}"
            )
        with self._lock:
            old = self._adapters.get(adapter_id)
            if old is not None:
                if old.adapter_path == adapter_path:
                    return
                # the same name now points elsewhere: the registry follows it (cached rows are keyed by content)
                if old.is_loaded:
                    raise ValueError(
                        f"adapter {adapter_id!r} is loaded from {old.adapter_path}; unload it before registering {adapter_path}"
                    )
            entry = AdapterEntry(adapter_id, adapter_path)
            entry.estimated_bytes = estimated_bytes
            entry.rank, entry.scale = _rank_scale(Path(adapter_path), adapter_id)
            self._adapters[adapter_id] = entry

    def discover_adapters(self, model_path: str) -> list[str]:
        found = []
        base = Path(model_path)
        for search in (base / "adapters", base):
            if not search.exists():
                continue
            for child in sorted(search.iterdir()):
                if child.is_dir() and (child / "adapter_config.json").exists():
                    size = sum(
                        f.stat().st_size for f in child.rglob("*") if f.is_file()
                    )
                    self.register_adapter(child.name, str(child), estimated_bytes=size)
                    found.append(child.name)
        return found

    def adapter_digest(self, adapter_id: str) -> str | None:
        """Content digest of a registered adapter (None: unknown id)."""
        entry = self._adapters.get(adapter_id)
        return entry.digest() if entry is not None else None

    def is_registered(self, adapter_id: str) -> bool:
        return adapter_id in self._adapters

    def has_adapters(self) -> bool:
        return bool(self._adapters)

    def list_adapters(self) -> list[dict]:
        return [
            {
                "adapter_id": e.adapter_id,
                "path": e.adapter_path,
                "rank": e.rank,
                "scale": e.scale,
                "loaded": e.is_loaded,
                "ref_count": e.ref_count,
            }
            for e in self._adapters.values()
        ]

    def get_stats(self) -> dict:
        return {
            "registered": len(self._adapters),
            "loaded": sum(e.is_loaded for e in self._adapters.values()),
        }

    def rows_of(self, adapter: str) -> dict[str, tuple[mx.array, mx.array, float]]:
        """The loaded projections of ``adapter``; an adapter that is not loaded is an error, never the base model."""
        loaded = self.weights.get(adapter)
        if loaded is None:
            raise RuntimeError(
                f"LoRA adapter {adapter!r} is not loaded while a row uses it (it would continue as the base model)"
            )
        return loaded

    def acquire_adapter(self, adapter_id: str) -> bool:
        """Load ``adapter_id`` if needed and count one request on it. Must run on the MLX thread."""
        if adapter_id not in self._adapters:
            return False
        self.load_adapter(adapter_id)
        self.weights[adapter_id] = self.weights.pop(
            adapter_id
        )  # most recently used goes last
        self._adapters[adapter_id].ref_count += 1
        return True

    def release_adapter(self, adapter_id: str) -> None:
        entry = self._adapters.get(adapter_id)
        if entry is not None and entry.ref_count > 0:
            entry.ref_count -= 1

    def unload_adapter(self, adapter_id: str) -> bool:
        entry = self._adapters.get(adapter_id)
        if entry is None or not entry.is_loaded:
            return False
        if entry.ref_count > 0:
            return False  # a row is still using it
        self.weights.pop(adapter_id, None)
        entry.is_loaded = False
        return True

    def shutdown(self) -> None:
        self.weights.clear()
        self._adapters.clear()

    # ── selection ─────────────────────────────────────────────────────────
    @contextlib.contextmanager
    def use(self, adapter: str | None) -> Iterator[None]:
        """Select ``adapter`` for the model calls inside the block (None: the base model)."""
        previous = self.current
        self.current = adapter
        try:
            yield
        finally:
            self.current = previous

    # ── loading ───────────────────────────────────────────────────────────
    def load_adapter(self, adapter_id: str) -> None:
        entry = self._adapters[adapter_id]
        if entry.is_loaded:
            return
        self._make_room()
        weights, rank, scale = _read_adapter(Path(entry.adapter_path), adapter_id)
        modules = self._linear_modules()
        wrapped: dict[str, tuple[mx.array, mx.array, float]] = {}
        for path, (a, b) in weights.items():
            module = modules.get(path)
            if module is None:
                raise ValueError(
                    f"LoRA adapter {adapter_id!r} targets {path!r}, which is not a projection of this model"
                )
            if not isinstance(module, RowLoRALinear):
                if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                    raise ValueError(
                        f"LoRA adapter {adapter_id!r} targets {path!r} ({type(module).__name__}); only "
                        "linear projections are supported on the round driver"
                    )
                module = self._wrap(path, module)
            wrapped[path] = (a, b, float(scale))
        mx.eval([t for ab in wrapped.values() for t in ab[:2]])
        self.weights[adapter_id] = wrapped
        entry.rank, entry.scale, entry.is_loaded = rank, scale, True
        logger.info(
            "LoRA adapter %s loaded: %d projections (rank=%s, scale=%s)",
            adapter_id,
            len(wrapped),
            rank,
            scale,
        )

    def _make_room(self) -> None:
        """Keep at most ``max_loras`` adapters loaded: unload the least recently used one no row holds."""
        while len(self.weights) >= self.max_loras:
            idle = [a for a in self.weights if self._adapters[a].ref_count == 0]
            if not idle:
                raise RuntimeError(
                    f"max_loras={self.max_loras} reached and every loaded LoRA adapter is in use"
                )
            self.unload_adapter(idle[0])

    def _linear_modules(self) -> dict[str, nn.Module]:
        return dict(self.model.named_modules())

    def _wrap(self, path: str, module: nn.Module) -> RowLoRALinear:
        wrapper = RowLoRALinear(module, self, path)
        *parents, leaf = path.split(".")
        holder: Any = self.model
        for part in parents:
            holder = (
                holder[int(part)]
                if isinstance(holder, (list, tuple))
                else getattr(holder, part)
            )
        setattr(holder, leaf, wrapper)
        return wrapper


def _rank_scale(adapter_path: Path, adapter_id: str) -> tuple[int, float]:
    """Rank and scale of an adapter from its config: mlx-lm's ``lora_parameters`` (explicit ``scale``) or
    PEFT's ``r`` / ``lora_alpha`` (scale = alpha / rank)."""
    rank, scale = 8, 20.0
    config_path = adapter_path / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text())
    except (OSError, ValueError):
        logger.debug("no readable adapter config for %s", adapter_id, exc_info=True)
        return rank, scale
    params = config.get("lora_parameters", {})
    rank = params.get("rank") or config.get("r") or rank
    explicit = params.get("scale")
    if explicit is not None:
        return int(rank), float(explicit)
    alpha = params.get("alpha") or config.get("lora_alpha") or rank
    return int(rank), (float(alpha) / rank if rank > 0 else 1.0)


def _read_adapter(
    adapter_path: Path, adapter_id: str
) -> tuple[dict[str, tuple[mx.array, mx.array]], int, float]:
    """``({module path: (A [in, r], B [r, out])}, rank, scale)`` of an adapter directory (mlx-lm
    ``adapters.safetensors`` or PEFT ``adapter_model.safetensors``; PEFT's transposed A/B are put in mlx-lm's
    orientation)."""
    config_path = adapter_path / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"no adapter_config.json in {adapter_path}")
    rank, scale = _rank_scale(adapter_path, adapter_id)
    weights_file = adapter_path / "adapters.safetensors"
    if not weights_file.exists():
        weights_file = adapter_path / "adapter_model.safetensors"
        if not weights_file.exists():
            raise FileNotFoundError(f"LoRA weights not found in {adapter_path}")
    raw = mx.load(str(weights_file))
    if not isinstance(raw, dict):
        raise ValueError(f"{weights_file} is not a tensor file")
    pairs: dict[str, dict[str, mx.array]] = {}
    for key, tensor in raw.items():
        norm = normalize_lora_key(key)
        if norm is not None:
            pairs.setdefault(norm[0], {})[norm[1]] = tensor
    if not pairs:
        raise ValueError(f"LoRA adapter {adapter_id!r} has no lora_a / lora_b tensors")
    out: dict[str, tuple[mx.array, mx.array]] = {}
    for path, ab in pairs.items():
        if set(ab) != {"a", "b"}:
            raise ValueError(
                f"LoRA adapter {adapter_id!r}: {path!r} lacks lora_a or lora_b"
            )
        a, b = ab["a"], ab["b"]
        if a.shape[0] == rank and a.shape[1] != rank:
            # PEFT stores A [r, in], B [out, r]; mlx-lm's are [in, r], [r, out]
            a, b = a.T, b.T
        out[path] = (a, b)
    return out, rank, scale
