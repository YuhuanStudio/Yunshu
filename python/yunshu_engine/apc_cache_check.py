"""Structural check of a prefix checkpoint read back from the SSD tier, from the cache objects themselves (no config field names).

The old validator pinned ONE ``num_key_value_heads`` and ONE ``head_dim`` for every layer, so a family with a second attention
geometry (Gemma-4's global layers, the sliding layers of Inkling / MiMo-V2 / Baichuan, latent caches) lost every checkpoint it
read back and silently re-prefilled cold. Here the geometry is whatever the model's own caches hold:

* ``CacheGeometry`` learns, per layer position (and per part of a composite layer), the key / value widths and dtype of the live
  caches the engine stores, so a file that disagrees with its own model is refused with the layer named;
* before anything is learned (the first request after a restart) the structural checks still hold: layer count and classes
  against ``make_cache()``, rank 4 and batch 1, keys and values agree on batch / heads / rows, offsets against the token count
  (a windowed cache keeps at most its window of rows), one dtype per layer, recurrent state arrays batch-1 and non-empty.

The file's key already binds the checkpoint identity, so this is a corruption / layout guard, not an identity check.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayerGeometry:
    cls: str
    kv_heads: int
    key_dim: int
    value_dim: int
    dtype: str
    window: int | None


def _leaf_geometry(c: Any) -> LayerGeometry | None:
    keys, values = getattr(c, "keys", None), getattr(c, "values", None)
    if keys is None or isinstance(keys, (tuple, list)) or getattr(keys, "ndim", 0) != 4:
        return None
    window = getattr(c, "max_size", None)
    return LayerGeometry(
        type(c).__name__,
        int(keys.shape[1]),
        int(keys.shape[3]),
        int(values.shape[3])
        if values is not None and getattr(values, "ndim", 0) == 4
        else 0,
        str(keys.dtype),
        int(window) if isinstance(window, int) else None,
    )


def _leaves(c: Any, path: tuple):
    """(path, leaf cache) for a layer: a composite layer's parts are leaves of their own."""
    parts = getattr(c, "caches", None)
    if parts is not None and not hasattr(c, "keys"):
        for j, sub in enumerate(parts):
            yield from _leaves(sub, (*path, j))
    else:
        yield path, c


class CacheGeometry:
    """Per-layer geometry learned from live caches (thread-safe; written by the store path, read by the validator)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._known: dict[tuple, LayerGeometry] = {}
        self.learned_from = 0

    def learn(self, prompt_cache: Any) -> None:
        """Record the geometry of every attention-style leaf of ``prompt_cache`` (first sight wins: a later cache that
        disagrees is a layout change the validator reports, not something to adopt)."""
        if not prompt_cache:
            return
        found: dict[tuple, LayerGeometry] = {}
        for i, c in enumerate(prompt_cache):
            for path, leaf in _leaves(c, (i,)):
                geom = _leaf_geometry(leaf)
                if geom is not None:
                    found[path] = geom
        if not found:
            return
        with self._lock:
            fresh = [p for p in found if p not in self._known]
            for p in fresh:
                self._known[p] = found[p]
            if fresh and not self.learned_from:
                logger.info(
                    "APC cache geometry learned from the live caches: %d attention layers, %d distinct shapes",
                    len(found),
                    len({(g.kv_heads, g.key_dim, g.value_dim) for g in found.values()}),
                )
            if fresh:
                self.learned_from += 1

    def get(self, path: tuple) -> LayerGeometry | None:
        with self._lock:
            return self._known.get(path)

    def __len__(self) -> int:
        with self._lock:
            return len(self._known)


def check(
    token_ids,
    prompt_cache,
    template=None,
    geometry: CacheGeometry | None = None,
    head_layers: int = 0,
) -> str | None:
    """None when the checkpoint is consistent with the live model, else the reason it is not.

    ``template`` is ``model.make_cache()``; ``head_layers`` the MTP head's layer count (the round driver's drafting checkpoints carry
    the head's KV after the target's layers, plain ``KVCache`` with the target's attention geometry)."""
    n_tokens = len(token_ids)
    if not prompt_cache or n_tokens <= 0:
        return "empty cache or no tokens"
    heads = max(0, int(head_layers or 0))
    if template is not None and len(prompt_cache) != len(template):
        if not heads or len(prompt_cache) != len(template) + heads:
            return f"{len(prompt_cache)} caches against the template's {len(template)} (head layers {heads})"

    def leaf_problem(c: Any, tmpl: Any, path: tuple, head_layer: bool) -> str | None:
        name = type(c).__name__
        if head_layer:
            from mlx_vlm.models.cache import KVCache

            # Flash-Next's head layers are a KVCache subclass carrying indexer keys
            if not isinstance(c, KVCache):
                return f"an MTP head layer is {name}, not a KVCache"
        elif tmpl is not None and type(tmpl).__name__ != name:
            return f"layer class {name} against the template's {type(tmpl).__name__}"
        keys, values = getattr(c, "keys", None), getattr(c, "values", None)
        if keys is not None or values is not None:
            if keys is None or values is None or isinstance(keys, (tuple, list)):
                return f"{name}: keys/values missing or tuple-valued"
            if keys.ndim != 4 or values.ndim != 4:
                return f"{name}: keys {tuple(keys.shape)} values {tuple(values.shape)} are not rank 4"
            if keys.shape[0] != 1 or keys.shape[:3] != values.shape[:3]:
                return f"{name}: keys {tuple(keys.shape)} and values {tuple(values.shape)} disagree on batch / heads / rows"
            # a keys-only (compressed / latent) cache keeps an empty placeholder value tensor
            if values.shape[-1] != 0 and keys.dtype != values.dtype:
                return f"{name}: keys {keys.dtype} against values {values.dtype}"
            offset = int(getattr(c, "offset", 0))
            rows = int(keys.shape[2])
            window = getattr(c, "max_size", None)
            window = int(window) if isinstance(window, int) else None
            if hasattr(c, "_idx") and hasattr(c, "keep") and window is not None:
                # a ring: its absolute position can exceed the physical rows; validate its own metadata (a multi-token prefill may
                # hold more than the window until the next decode update normalises the ring)
                if (
                    offset != n_tokens
                    or not 0 <= c.keep < window
                    or not 0 < c._idx <= rows
                    or (
                        tmpl is not None
                        and (window, c.keep)
                        != (
                            getattr(tmpl, "max_size", None),
                            getattr(tmpl, "keep", None),
                        )
                    )
                ):
                    return f"rotating cache metadata off (offset {offset}, tokens {n_tokens}, rows {rows})"
            elif window is not None:
                # any other windowed cache (an attention sink): the offset counts every token, the rows are the last window
                # rows beyond that are a pre-allocated buffer
                if offset != n_tokens or rows < min(n_tokens, window):
                    return f"windowed {name} metadata off (offset {offset}, tokens {n_tokens}, rows {rows}, window {window})"
                if tmpl is not None and getattr(tmpl, "max_size", window) != window:
                    return f"windowed {name} window {window} against the template's {getattr(tmpl, 'max_size', None)}"
            elif not (offset == n_tokens <= rows):
                return f"{name}: offset {offset}, rows {rows}, tokens {n_tokens}"
            if geometry is not None and not head_layer:
                want = geometry.get(path)
                got = _leaf_geometry(c)
                if want is not None and got is not None and want != got:
                    return f"{name} at layer {path}: {got} against the model's {want}"
            return None
        state = getattr(c, "cache", None)
        if state is None:
            state = getattr(c, "state", None)
        if state is None:
            return None  # an empty layer
        if tmpl is not None:
            tstate = getattr(tmpl, "cache", None)
            if tstate is not None and len(tstate) != len(state):
                return f"{name}: {len(state)} state arrays against the template's {len(tstate)}"
        for a in state:
            if a is None:
                continue
            if a.ndim < 2 or a.shape[0] != 1 or a.size == 0:
                return f"{name}: a state array of shape {tuple(a.shape)} is not batch-1 non-empty"
        return None

    def layer_problem(c: Any, tmpl: Any, i: int, head_layer: bool) -> str | None:
        # a composite layer: each part on its own
        if getattr(c, "caches", None) is not None and not hasattr(c, "keys"):
            parts = getattr(tmpl, "caches", None)
            if parts is not None and len(parts) != len(c.caches):
                return f"CacheList of {len(c.caches)} parts against the template's {len(parts)}"
            for j, sub in enumerate(c.caches):
                why = leaf_problem(
                    sub, parts[j] if parts is not None else None, (i, j), False
                )
                if why:
                    return why
            return None
        return leaf_problem(c, tmpl, (i,), head_layer)

    for i, c in enumerate(prompt_cache):
        in_template = template is not None and i < len(template)
        why = layer_problem(
            c,
            template[i] if in_template else None,
            i,
            template is not None and not in_template,
        )
        if why:
            return why
    return None


def pin_problem(prompt_cache, kv_heads=None, head_dim=None) -> str | None:
    """An explicit pin of the kv-head count / head width on every attention layer (None pins nothing)."""
    if kv_heads is None and head_dim is None:
        return None
    for i, c in enumerate(prompt_cache or ()):
        for _path, leaf in _leaves(c, (i,)):
            g = _leaf_geometry(leaf)
            # a keys-only (latent) cache has one head of its own width
            if g is None or g.value_dim == 0:
                continue
            if (kv_heads is not None and g.kv_heads != kv_heads) or (
                head_dim is not None and g.key_dim != head_dim
            ):
                return f"{g.cls}: kv_heads {g.kv_heads} head_dim {g.key_dim}, wanted kv_heads {kv_heads} head_dim {head_dim}"
    return None


class Validator:
    """The SSD tier's ``validator(token_ids, prompt_cache) -> bool``; ``learn`` is called with every live cache the engine stores."""

    def __init__(self, template=None, head_layers: int = 0) -> None:
        self.template = template
        self.head_layers = head_layers
        self.geometry = CacheGeometry()
        self.last_reason: str | None = None
        self.refused = 0

    def learn(self, prompt_cache: Any) -> None:
        try:
            self.geometry.learn(prompt_cache)
        except Exception:  # learning is an aid, never a reason to fail a store
            logger.debug("APC geometry learning failed", exc_info=True)

    def __call__(self, token_ids, prompt_cache) -> bool:
        why = check(
            token_ids, prompt_cache, self.template, self.geometry, self.head_layers
        )
        self.last_reason = why
        if why is not None:
            self.refused += 1
        return why is None
