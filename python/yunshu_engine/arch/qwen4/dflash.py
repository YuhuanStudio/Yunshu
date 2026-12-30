# Patches upstream (MIT): mlx-vlm qwen4_exp.LanguageModel.__call__; see vendor.json.
"""DFlash layer features on the Qwen4 invariant forward (MTP keeps HC states)."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

_PATCHES = PatchSet()

_PREFILL_CAPTURE: ContextVar[Any] = ContextVar("qwen4_dflash_capture", default=None)


def stream_mean(hidden, hc_count, hidden_size):
    """Official DFlash2 features: completed layer outputs averaged over HC streams."""
    return hidden.reshape(*hidden.shape[:-1], hc_count, hidden_size).mean(axis=-2)


def next_layer_mix(next_layer, hidden):
    """The mix the NEXT layer's mixer reads from ``hidden`` (the HC streams a layer completed): its attention hyper-connection's first
    output. The feature of drafters whose family reads ``next_layer_mix`` (family.DRAFT_HIDDEN_REDUCTION); a next layer with PLE adds
    a term this path does not have, so it is refused."""
    if "ple" in next_layer:
        raise ValueError("next-layer-mix capture before a PLE layer is not supported")
    return next_layer.attn_hyper_connection(hidden)[0]


def reduction_of(model) -> str:
    """The target-hidden reduction set for this model when its drafter was prepared (stream_mean when none was)."""
    return getattr(model, "_yunshu_draft_reduction", "stream_mean")


def capture_selection(model, ids) -> dict:
    """``{id(layer): None | next layer}`` for the layers whose outputs the drafter reads: None takes the layer's own stream mean, a layer
    takes the mix that layer's mixer reads from the output (the family's reduction, set when the drafter was prepared)."""
    mix = reduction_of(model) == "next_layer_mix"
    return {
        id(layer): (model.layers[index + 1] if mix else None)
        for index, layer in enumerate(model.layers)
        if index in set(ids)
    }


def capture_forward(
    lm,
    inputs,
    cache,
    capture_layer_ids,
    *,
    inputs_embeds=None,
    position_ids=None,
    skip_logits=False,
):
    import mlx.core as mx
    from mlx_vlm.models.base import LanguageModelOutput

    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels.tf_hc_forward import _tf_model

    forward = getattr(
        lm,
        "_yunshu_qwen4_verifier",
        qwen4_first_module("language")._QWEN4_BATCH_INVARIANT_FORWARD,
    )
    if position_ids is None and cache is not None:
        offset = cache[lm.model.fa_idx].offset
        offsets = mx.array(offset).astype(mx.int64).reshape(-1)
        offsets = mx.broadcast_to(offsets, (inputs.shape[0],))
        if lm._rope_deltas is not None:
            offsets = offsets + lm._rope_deltas[: inputs.shape[0]].reshape(-1)
        position_ids = offsets[:, None] + mx.arange(inputs.shape[1])[None]
        if lm._position_ids is not None and lm._position_ids.ndim == 3:
            position_ids = mx.broadcast_to(position_ids[None], (3, *position_ids.shape))
    captured = []
    hidden = _tf_model(
        forward,
        lm.model,
        inputs,
        cache,
        inputs_embeds,
        position_ids,
        capture_layer_ids=set(capture_layer_ids),
        hidden_sink=captured,
    )
    if len(captured) != len(set(capture_layer_ids)):
        raise ValueError("Qwen4 DFlash capture layer is outside the target")
    logits = None
    if not skip_logits:
        mixed = forward._hyper_connection(lm.model.hyper_connection_mixer, hidden)
        logits = (
            forward._embedding_as_linear(lm.model.embed_tokens, mixed)
            if lm.args.tie_word_embeddings
            else forward._linear(lm.lm_head, mixed)
        )
    return LanguageModelOutput(logits=logits, hidden_states=captured), hidden


def install(lm: Any) -> None:
    """Preserve five mixed layer features during decode and transactional verify."""
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    cls = type(lm)
    if cls.__dict__.get("_yunshu_dflash_capture"):
        return
    original = cls.__call__
    language = qwen4_first_module("language")
    assert language is not None
    Qwen4ExpDecoderLayer = language.Qwen4ExpDecoderLayer
    layer_call = Qwen4ExpDecoderLayer.__call__

    def completed_layer(self, *args, **kwargs):
        hidden = layer_call(self, *args, **kwargs)
        active = _PREFILL_CAPTURE.get()
        if active is not None:
            selected, captured, streams, width = active
            if id(self) in selected:
                # None: this layer's stream mean; a layer: the mix it reads from this output
                following = selected[id(self)]
                captured.append(
                    stream_mean(hidden, streams, width)
                    if following is None
                    else next_layer_mix(following, hidden)
                )
        return hidden

    for layer in lm.model.layers:
        if isinstance(layer, Qwen4ExpDecoderLayer):
            _PATCHES.bind(layer, "__call__", completed_layer)

    def call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        layers = kwargs.get("capture_layer_ids")
        if layers and (inputs.shape[1] == 1 or kwargs.get("speculative_verify")):
            transaction = None
            if kwargs.get("speculative_verify"):
                transaction = start_speculative_cache(cache, inputs.shape[1])
            try:
                output, _ = capture_forward(
                    self,
                    inputs,
                    cache,
                    layers,
                    inputs_embeds=inputs_embeds,
                    position_ids=kwargs.get("position_ids"),
                    skip_logits=kwargs.get("skip_logits", False),
                )
                output.gdn_states = transaction
                return output
            except BaseException:
                if transaction is not None:
                    transaction.abort()
                raise
        if layers:
            # The upstream wrapper truncates return_hidden to one MTP HC state.
            # Public layer captures already contain all DFlash features.
            kwargs["return_hidden"] = False
            captured = []
            selected = capture_selection(self.model, layers)
            token = _PREFILL_CAPTURE.set(
                (selected, captured, self.args.hc_count, self.args.hidden_size)
            )
            try:
                output = original(self, inputs, inputs_embeds, mask, cache, **kwargs)
                if len(captured) != len(set(layers)):
                    raise ValueError("Qwen4 DFlash capture layer is outside the target")
                output.hidden_states = captured
                return output
            finally:
                _PREFILL_CAPTURE.reset(token)
        return original(self, inputs, inputs_embeds, mask, cache, **kwargs)

    def verify(self, inputs, cache, capture_layer_ids):
        transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            output, hidden = capture_forward(
                self,
                inputs,
                cache,
                capture_layer_ids,
                skip_logits=True,
            )
            return output.hidden_states, hidden, transaction
        except BaseException:
            transaction.abort()
            raise

    _PATCHES.bind(lm, "__call__", call)
    _PATCHES.bind(lm, "speculative_verify_dflash_hidden", verify)
    _PATCHES.bind(lm, "_yunshu_dflash_capture", True)


def uninstall() -> None:
    """Put back the Qwen4 decoder layer and language model call paths."""
    _PATCHES.restore()


install_registry.register("arch.qwen4.dflash", uninstall, patches=_PATCHES)
