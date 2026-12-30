"""MLP blocks of the round driver (M4): one interface per structure, chosen per layer by structure.

``RoutedMoE`` for a layer with routed experts (a ``switch_mlp``: router, experts and a shared expert),
``DenseMLP`` for a gated SwiGLU (``gate_proj`` / ``up_proj`` / ``down_proj``). ``block_for`` picks one from the
module's attributes; nothing here names a model family. The bodies are the calls the layers made before M4:
``packed`` is the prefill / verify segment form (``forward._mlp``), ``verified`` the verifier's own
``_feed_forward`` (kept a method call, so the kernels that patch it still apply), and ``fused`` the Flash-Next
fused router + experts (``tf_hc_forward._moe``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Self, cast

import mlx.core as mx

from .protocol import Invariance
from .registry import register


def _cat(parts: list) -> mx.array:
    """Token-axis concatenation; one part is returned as is (a copy of every
    projection output of a 4096-row step costs ~0.2 s per 8K prompt)."""
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


def _project(
    lin, x: mx.array, spans: list[tuple[int, int]], lane: list[bool]
) -> mx.array:
    """``lin`` over the packed tokens, one matmul per segment: a segment's
    result is what it would be as the only segment of a step. Lane projections
    run MLX's quantized matmul on a transient stock-layout weight
    (``LaneLinear.prefill``); anything else is called per segment."""
    parts = [x[:, s:e] for s, e in spans]
    if not hasattr(lin, "prefill"):
        return _cat([lin(p) for p in parts])
    outs: list = [None] * len(parts)
    stock = [i for i, short in enumerate(lane) if not short]
    if stock:
        for i, o in zip(stock, lin.prefill([parts[i] for i in stock]), strict=True):
            outs[i] = o
    for i, short in enumerate(lane):
        if short:
            outs[i] = lin(parts[i])
    return _cat(outs)


_PROVIDERS: dict[str, Callable[..., Any]] = {}


def register_fused_moe(fn: Callable[[Any, mx.array], Any]) -> None:
    """The family's fused router + experts ``fn(mlp, x2d)``; the arch's install hook registers it."""
    _PROVIDERS["fused_moe"] = fn


def get_fused_moe() -> Callable[[Any, mx.array], Any]:
    """The registered fused router + experts. Raises when none is registered (no silent fallback)."""
    try:
        return _PROVIDERS["fused_moe"]
    except KeyError:
        raise RuntimeError(
            "no fused_moe provider registered: the family's install_kernels must run first"
        ) from None


def register_routed_rows(fn: Callable[[Any, mx.array], Any]) -> None:
    """The one-launch router + experts + shared expert ``fn(mlp, x2d) -> [rows, D] or None`` a decode / verify step of
    ``RoutedMoE.verified`` tries first; the arch's install hook registers it. None registered: the verifier's own path."""
    _PROVIDERS["routed_rows"] = fn


def register_swiglu(fn: Callable[[mx.array, mx.array], mx.array]) -> None:
    """The family's SwiGLU ``fn(gate, up)`` the packed dense MLP calls; the shared install hook registers it."""
    _PROVIDERS["swiglu"] = fn


def get_swiglu() -> Callable[[mx.array, mx.array], mx.array]:
    """The registered SwiGLU. Raises when none is registered (no silent fallback)."""
    try:
        return _PROVIDERS["swiglu"]
    except KeyError:
        raise RuntimeError(
            "no swiglu provider registered: the family's install_kernels must run first"
        ) from None


def routed(mlp: Any) -> bool:
    """True for a module with routed experts (the structure ``forward._mlp`` always split on)."""
    return hasattr(mlp, "switch_mlp")


def block_for(mlp: Any) -> DenseMLP | RoutedMoE:
    """The block of one layer's MLP module."""
    return RoutedMoE(mlp) if routed(mlp) else DenseMLP(mlp)


class LayerMLPs:
    """One MLP block per decoder layer, built once per language model: the packed Qwen3.5 decode / verify loops ask
    ``current(layers)`` once per forward instead of building ``block_for(layer.mlp)`` per layer per step. A layer whose ``mlp`` module was
    replaced since (a swap-in wrapper) gets its block rebuilt on the next ask, so a block never serves a module that is
    no longer the layer's."""

    def __init__(self, layers: Any) -> None:
        self._blocks = [block_for(layer.mlp) for layer in layers]

    def current(self, layers: Any) -> list[DenseMLP | RoutedMoE]:
        """The per-layer blocks, checked once for the whole stack (the caller iterates the list: no per-layer lookup)."""
        blocks = self._blocks
        for index, layer in enumerate(layers):
            if blocks[index].mlp is not layer.mlp:
                blocks[index] = block_for(layer.mlp)
        return blocks


_ATTR = "_yunshu_mlp_blocks"


def layer_mlps(lm: Any) -> LayerMLPs:
    """The language model's ``LayerMLPs``, kept on the model object itself (it dies with the model: no process-level
    table that would hold the weights after an engine stops)."""
    bound = getattr(lm, _ATTR, None)
    if bound is None or len(bound._blocks) != len(lm.model.layers):
        bound = LayerMLPs(lm.model.layers)
        object.__setattr__(lm, _ATTR, bound)
    return bound


def _swiglu() -> Any:
    try:
        from mlx_lm.models.activations import swiglu

        return swiglu
    except ImportError:  # pragma: no cover - older mlx-lm
        import mlx.nn as nn

        return lambda gate, up: nn.silu(gate) * up


def _gated(
    mlp: Any,
    activation: Callable[[mx.array, mx.array], mx.array],
    project: Callable[[Any, mx.array], mx.array],
    x: mx.array,
) -> mx.array:
    """The one gated feed-forward body of the dense blocks: ``down(activation(gate(x), up(x)))`` with every projection
    called through ``project(module, tensor)`` (the module itself, one segment at a time, or the row-exact linear)."""
    return project(
        mlp.down_proj, activation(project(mlp.gate_proj, x), project(mlp.up_proj, x))
    )


def _direct(module: Any, x: mx.array) -> mx.array:
    out: mx.array = module(x)
    return out


class DenseMLP:
    """Gated SwiGLU over ``gate_proj`` / ``up_proj`` / ``down_proj``."""

    kind: ClassVar[str] = "swiglu_dense"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, mlp: Any, index: int = 0) -> None:
        self.mlp = mlp
        self.index = int(index)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        return self.packed(x2d, spans, lane)

    def native(self, x: mx.array) -> mx.array:
        """The model's own ``mlp(x)``: ``down_proj(swiglu(gate_proj(x), up_proj(x)))`` through the module's own
        projections and mlx-lm's SwiGLU (never the registered provider), so it is bit-equal to the module."""
        return _gated(self.mlp, _swiglu(), _direct, x)

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        """The packed segment form: each projection per segment (lane projections as their own kernel)."""
        return _gated(
            self.mlp, get_swiglu(), lambda m, t: _project(m, t, spans, lane), x
        )

    def rows(self, x: mx.array, linear: Any) -> mx.array:
        """The decode-batch form: ``x`` [rows, D] through gate / up / SwiGLU / down with ``linear`` (row-exact)."""
        return _gated(self.mlp, _swiglu(), linear, x)

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        """The verifier's own feed-forward (a method call: the verify kernels patch it)."""
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out

    def fused(self, x2d: mx.array) -> Any:
        """The fused router + experts attempt. A dense layer has none: the call still runs (its plan check
        records the ``tf_moe_plan`` fallback, as it always did) and returns None."""
        return _fused(self.mlp, x2d)


def _geglu_of(mlp: Any) -> Callable[[mx.array, mx.array], mx.array]:
    """The module's own GeGLU: the ``geglu`` function of the module's python module when it has one (Gemma-4: a compiled
    ``gelu_approx(gate) * up``), else the plain ``gelu_approx(gate) * up`` (Gemma-3 text). The block never re-derives the
    activation, so its bits are the module's."""
    import sys

    own = getattr(sys.modules.get(type(mlp).__module__), "geglu", None)
    if callable(own):
        return own  # type: ignore[no-any-return]
    import mlx.nn as nn

    return lambda gate, up: nn.gelu_approx(gate) * up


class GegluDense:
    """Gated GeGLU over ``gate_proj`` / ``up_proj`` / ``down_proj`` (a non-SiLU gate activation: ``swiglu_dense`` would run
    SiLU and change the output). The activation is the module's own (``_geglu_of``)."""

    kind: ClassVar[str] = "geglu_dense"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, mlp: Any, index: int = 0) -> None:
        self.mlp = mlp
        self.index = int(index)
        self._act = _geglu_of(mlp)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        return self.packed(x2d, spans, lane)

    def native(self, x: mx.array) -> mx.array:
        """The model's own ``mlp(x)``: ``down_proj(geglu(gate_proj(x), up_proj(x)))`` through its own projections."""
        return _gated(self.mlp, self._act, _direct, x)

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        return _gated(self.mlp, self._act, lambda m, t: _project(m, t, spans, lane), x)

    def rows(self, x: mx.array, linear: Any) -> mx.array:
        return _gated(self.mlp, self._act, linear, x)

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out

    def fused(self, x2d: mx.array) -> Any:
        return None


class RoutedMoE:
    """Router, routed experts and shared expert of a sparse MoE block."""

    def __init__(self, mlp: Any) -> None:
        self.mlp = mlp

    @property
    def streamed(self) -> bool:
        """The experts are served from a slot arena (``expert_stream``): the router's picks are only known on
        the host, so the fused router + experts kernels (which route inside the kernel) cannot run."""
        from ..expert_stream import StreamedSwitch

        return isinstance(self.mlp.switch_mlp, StreamedSwitch)

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        """One call per segment: an expert matmul groups the tokens it is given, so packing segments would
        make a row depend on its neighbours. A single segment is the flat call."""
        return _cat([self.mlp(x[:, s:e]) for s, e in spans])

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        """Decode / verify rows: the routed kernels where they take the block, else the verifier's own path. That one weighs
        the experts with the router's fp32 values: its output goes back to the hidden dtype here, or every later layer
        (and the K/V it writes) runs in fp32."""
        rows = _PROVIDERS.get("routed_rows")
        if rows is not None and not self.streamed:
            y = rows(self.mlp, x.reshape(-1, x.shape[-1]))
            if y is not None:
                fused: mx.array = y.reshape(x.shape)
                return fused
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out if out.dtype == x.dtype else out.astype(x.dtype)

    def fused(self, x2d: mx.array) -> Any:
        """The fused router + experts (<= MAX_ROWS rows): ``("grouped", ...)`` or None (the caller falls back
        to ``verified``). Streamed experts: the same kernels, reading the arena slots of the call's picks."""
        return _fused(self.mlp, x2d)


def _fused(mlp: Any, x2d: mx.array) -> Any:
    return get_fused_moe()(mlp, x2d)


register("mlp", DenseMLP)
register("mlp", GegluDense)


# the two-matrix feed-forward spellings (input projection, output projection); the activation between them is the module's own child
# (``act`` / ``act_fn`` ...) or, when the module calls a function, the candidate that reproduces it on the bind probe
PLAIN_MLP_PAIRS = (
    ("up_proj", "down_proj"),
    ("c_fc", "c_proj"),
    ("fc1", "fc2"),
    ("dense_h_to_4h", "dense_4h_to_h"),
    ("fc_in", "fc_out"),
)
_ACT_CHILDREN = ("act", "act_fn", "activation_fn", "activation")


def plain_mlp_pair(mlp: Any) -> tuple[str, str] | None:
    for pair in PLAIN_MLP_PAIRS:
        if all(getattr(mlp, name, None) is not None for name in pair):
            return pair
    return None


def _activation_candidates() -> tuple[tuple[str, Callable[[mx.array], mx.array]], ...]:
    import mlx.nn as nn

    return (
        ("gelu", nn.gelu),
        ("gelu_approx", nn.gelu_approx),
        ("gelu_fast_approx", nn.gelu_fast_approx),
        ("relu2", nn.relu2),
        ("relu", nn.relu),
        ("silu", nn.silu),
    )


class PlainMLP:
    """``down(act(up(x)))``: a feed-forward with no gate (GPT / StarCoder / Phi / Nemotron / NanoChat style)."""

    kind: ClassVar[str] = "plain_mlp"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, mlp: Any, index: int = 0, activation: str | None = None) -> None:
        self.mlp = mlp
        self.index = int(index)
        pair = plain_mlp_pair(mlp)
        if pair is None:
            raise ValueError("plain_mlp: no (up, down) projection pair")
        self.up, self.down = getattr(mlp, pair[0]), getattr(mlp, pair[1])
        own = next(
            (
                getattr(mlp, n)
                for n in _ACT_CHILDREN
                if getattr(mlp, n, None) is not None
            ),
            None,
        )
        self.activation = activation
        self._act: Any = (
            own
            if own is not None
            else dict(_activation_candidates()).get(activation or "")
        )

    @property
    def probe_projection(self) -> Any:
        return self.up

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        probe = cls(module, index)
        if probe._act is not None:  # the module's own activation module
            return probe
        from .registry import projection_input

        width, dtype = projection_input(probe.up)
        x = mx.random.normal((1, 4, width), key=mx.random.key(0)).astype(dtype)
        want = module(x)
        for name, _ in _activation_candidates():
            made = cls(module, index, name)
            if bool(mx.array_equal(made.native(x), want)):
                return made
        raise ValueError(
            "plain_mlp: no activation reproduces the module (its own function is not one of gelu / relu / relu2 / silu)"
        )

    def native(self, x: mx.array) -> mx.array:
        return cast(mx.array, self.down(self._act(self.up(x))))

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        raise NotImplementedError(
            "plain_mlp: per-row native call only (the dense layer lists the kind as unproven)"
        )


register("mlp", PlainMLP)


# gated feed-forwards whose projections are not named gate / up / down: ((the two input projections), the output projection). Which input is the
# gate, and the gate activation, are not readable from the module: the bind probe takes the (order, activation) that reproduces it bit for bit
GATED_ALIASES = (
    (("c_fc_0", "c_fc_1"), "c_proj"),
    (("w1", "w3"), "w2"),
    (("w1", "w2"), "c_proj"),
)


def gated_alias(mlp: Any) -> tuple[tuple[str, str], str] | None:
    for pair, down in GATED_ALIASES:
        if all(getattr(mlp, name, None) is not None for name in (*pair, down)):
            return pair, down
    return None


def _gated_activations() -> tuple[
    tuple[str, Callable[[mx.array, mx.array], mx.array]], ...
]:
    import mlx.nn as nn

    return (
        ("swiglu", _swiglu()),
        ("geglu_approx", lambda gate, up: nn.gelu_approx(gate) * up),
        ("geglu", lambda gate, up: nn.gelu(gate) * up),
    )


class GatedMLP:
    """``down(act(gate(x), up(x)))`` over differently named projections (Qwen-1 w1 / w2 / c_proj, EXAONE c_fc_0 / c_fc_1 / c_proj, Llama-style w1 / w3 / w2)."""

    kind: ClassVar[str] = "gated_mlp"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(
        self,
        mlp: Any,
        index: int = 0,
        swap: bool = False,
        activation: str | None = None,
    ) -> None:
        self.mlp = mlp
        self.index = int(index)
        found = gated_alias(mlp)
        if found is None:
            raise ValueError("gated_mlp: no (gate, up, down) projection spelling")
        (first, second), down = found
        gate, up = (second, first) if swap else (first, second)
        self.gate, self.up, self.down = (
            getattr(mlp, gate),
            getattr(mlp, up),
            getattr(mlp, down),
        )
        self.activation = activation
        self._act: Any = dict(_gated_activations()).get(activation or "")

    @property
    def probe_projection(self) -> Any:
        return self.gate

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        from .registry import projection_input

        probe = cls(module, index, activation="swiglu")
        width, dtype = projection_input(probe.gate)
        x = mx.random.normal((1, 4, width), key=mx.random.key(0)).astype(dtype)
        want = module(x)
        for swap in (False, True):
            for name, _ in _gated_activations():
                made = cls(module, index, swap, name)
                if bool(mx.array_equal(made.native(x), want)):
                    return made
        raise ValueError("gated_mlp: no (gate order, activation) reproduces the module")

    def native(self, x: mx.array) -> mx.array:
        return cast(mx.array, self.down(self._act(self.gate(x), self.up(x))))

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        raise NotImplementedError(
            "gated_mlp: per-row native call only (the dense layer lists the kind as unproven)"
        )


register("mlp", GatedMLP)
