# Upstream (patches): Blaizzy/mlx-vlm (MIT) mlx_vlm.models.nemotron_h.language NemotronHMamba2Mixer.__call__ and MoEGate.__call__ (see vendor.json)
"""Row-invariant recurrent mixers and routing gates for short decode windows on the generic layer.

A speculative window (2..8 positions, one upstream call) must give each position the bits of the one-token
decode call. For a Mamba2-style mixer stock mlx-vlm differs in two ways: a window takes the chunked
``ssm_attn`` (segsum / matmul) where one token takes the Metal ``ssm_update_kernel`` (probe 11-16, M3, tiny
random-weight model: 0/36 SSM calls bitwise equal, max abs 0.0039), and it writes the conv / SSM state straight
into the cache, so a window transaction (``start_speculative_cache``) finds "state changed without temporal
records" and refuses to commit.

Inside ``window_rows.window()`` (the decode window with more than one position), marked modules take the
one-token arithmetic per position:
- a Mamba2-style mixer (found by structure: ``conv1d``, ``in_proj``, ``out_proj``, ``A_log``, ``dt_bias``,
  ``_split_projected_states``) runs the conv per position, the SSM update per position through the one-token
  kernel with the state carried from position to position, and records the conv window and the per-position
  states with the cache (``update_window`` / ``update_recurrent``), so a transaction commits any accepted length;
- a routing gate (``weight`` + ``e_score_correction_bias``, ``__call__(self, x)``) runs per row.
Outside ``window()``, on one position, with a padded batch (``mask`` / ``cache.lengths``) or on a cache that
cannot record, the stock call runs.
"""

from __future__ import annotations

import inspect
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from . import install_registry
from .window_rows import _STATE as _WINDOW
from .window_rows import MAX_ROWS

_MARK = "_yunshu_window_ssm"
_SSM: dict[str, Any] = {"patched": {}}
_MIXER_ATTRS = (
    "conv1d",
    "in_proj",
    "out_proj",
    "norm",
    "A_log",
    "D",
    "dt_bias",
    "_split_projected_states",
    "intermediate_size",
    "n_groups",
    "ssm_state_size",
    "num_heads",
    "head_dim",
    "conv_kernel_size",
    "conv_dim",
    "time_step_limit",
)


def is_mixer(module: Any) -> bool:
    return all(hasattr(module, a) for a in _MIXER_ATTRS)


def is_gate(module: Any) -> bool:
    w = getattr(module, "weight", None)
    if not (isinstance(w, mx.array) and w.ndim == 2) or not isinstance(
        getattr(module, "e_score_correction_bias", None), mx.array
    ):
        return False
    params = list(inspect.signature(type(module).__call__).parameters)
    return params == ["self", "x"]


def _live(module: Any, x: mx.array) -> bool:
    return bool(
        _WINDOW["depth"]
        and getattr(module, _MARK, False)
        and x.ndim == 3
        and 1 < x.shape[1] <= MAX_ROWS
    )


def _mixer_window(self: Any, x: mx.array, mask: Any, cache: Any) -> mx.array:
    from mlx_vlm.models.ssm import ssm_update

    t, k = x.shape[1], self.conv_kernel_size
    gate, conv_input, dt = self._split_projected_states(self.in_proj(x))
    conv_state = cache[0]
    if conv_state is None:
        conv_state = mx.zeros(
            (x.shape[0], k - 1, self.conv_dim), dtype=conv_input.dtype
        )
    padded = mx.concatenate([conv_state, conv_input], axis=1)
    cache.update_window(0, padded, k - 1)
    conv = mx.concatenate([self.conv1d(padded[:, i : i + k]) for i in range(t)], axis=1)
    conv = nn.silu(conv)
    split = [
        self.intermediate_size,
        self.intermediate_size + self.n_groups * self.ssm_state_size,
    ]
    hidden, b, c = mx.split(conv, split, axis=-1)
    n = x.shape[0]
    hidden = hidden.reshape(n, t, self.num_heads, self.head_dim)
    b = b.reshape(n, t, self.n_groups, self.ssm_state_size)
    c = c.reshape(n, t, self.n_groups, self.ssm_state_size)
    d = self.D.astype(hidden.dtype)

    def update(state: mx.array, steps: Any) -> tuple[mx.array, mx.array, Any]:
        ys, states = [], []
        for i in range(t):
            sl = slice(i, i + 1)
            y, state = ssm_update(
                hidden[:, sl],
                self.A_log,
                b[:, sl],
                c[:, sl],
                d,
                dt[:, sl],
                self.dt_bias,
                state,
                self.time_step_limit,
                None,
            )
            ys.append(y)
            states.append(state[:, None])
        history = mx.concatenate(states[:-1], axis=1) if steps else None
        return mx.concatenate(ys, axis=1), state, history

    y, _ = cache.update_recurrent(1, t, update)
    cache.advance(t)
    return self.out_proj(self.norm(y.reshape(n, t, self.intermediate_size), gate))  # type: ignore[no-any-return]


def _can_record(cache: Any) -> bool:
    return (
        cache is not None
        and callable(getattr(cache, "update_recurrent", None))
        and callable(getattr(cache, "update_window", None))
        and getattr(cache, "lengths", None) is None
    )


def _patch(cls: type, make: Any) -> None:
    if cls not in _SSM["patched"]:
        _SSM["patched"][cls] = cls.__call__
        install_registry.touched("kernels.window_ssm")
        cls.__call__ = make(cls.__call__)  # type: ignore[method-assign]


def _mixer_call(stock: Any) -> Any:
    def call(self: Any, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        if _live(self, x) and mask is None and _can_record(cache):
            return _mixer_window(self, x, mask, cache)
        return stock(self, x, mask, cache)  # type: ignore[no-any-return]

    return call


def _gate_call(stock: Any) -> Any:
    def call(self: Any, x: mx.array) -> Any:
        if not _live(self, x):
            return stock(self, x)
        rows = [stock(self, x[:, i : i + 1]) for i in range(x.shape[1])]
        if isinstance(rows[0], tuple):
            return tuple(
                mx.concatenate([r[j] for r in rows], axis=1)
                for j in range(len(rows[0]))
            )
        return mx.concatenate(rows, axis=1)

    return call


def mark(language_model: Any) -> int:
    """Patch the class of every recurrent mixer / routing gate of ``language_model`` once and flag the instances."""
    n = 0
    for _, module in getattr(language_model, "named_modules", lambda: [])():
        if is_mixer(module):
            _patch(type(module), _mixer_call)
        elif is_gate(module):
            _patch(type(module), _gate_call)
        else:
            continue
        setattr(module, _MARK, True)
        n += 1
    return n


def uninstall() -> None:
    """Restore the patched classes (tests)."""
    for cls, call in _SSM["patched"].items():
        cls.__call__ = call
    _SSM["patched"] = {}


install_registry.register(
    "kernels.window_ssm",
    uninstall,
    requires=("kernels.window_rows",),
    active=lambda: bool(_SSM["patched"]),
)
