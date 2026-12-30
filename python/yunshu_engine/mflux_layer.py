# Upstream (Apache-2.0): aigc-apps/VideoX-Fun, the ControlNet hints of the refiner blocks in the main transformer
# (tracked in vendor.json).
"""The one layer between a server and mflux's models: what a request needs, put on a model from outside.

mflux owns the model code and the denoise loop. Nothing here copies either: a picture is mflux's own
``generate_image`` call, run in a greenlet and paused between its parts so that a chat model gets the GPU in between.

* **slices**: the text encoding (its own, before the loop), one per denoise step (mflux's in-loop callback), the VAE
  decode. ``steps()`` yields between them.
* **strength**: ComfyUI's ``denoise`` expressed in mflux's own arguments (``comfy_img2img``).
* **mask**: the kept region follows the source at every step's noise level, by wrapping the step of the scheduler the
  call made; ``composite`` puts the source's pixels back over it afterwards.
* **adapters**: LoRA / LoKr put on the loaded transformer with mflux's loader and taken off after the picture.
* **ControlNet**: mflux's ControlNet class over the loaded components, the branch read from a local file.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import tempfile
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from PIL import Image

from yunshu_engine import engagement, mflux_decode

# -- the greenlet driver -------------------------------------------------------------------------------------


def shared_model(base: Any, cls: type) -> Any:
    """An upstream model view over the same parameters, callbacks and caches (never a reload)."""
    model: Any = cls.__new__(cls)  # type: ignore[call-overload]  # an mflux nn.Module class, constructed without loading
    nn.Module.__init__(model)
    for key, value in base.items():
        model[key] = value
    model.__dict__.update(
        {k: v for k, v in base.__dict__.items() if k not in model.__dict__}
    )
    return model


def _switch_out(value: Any) -> None:
    """Pause the model call that runs in this greenlet; outside one, do nothing."""
    from greenlet import getcurrent

    parent = getcurrent().parent
    if parent is not None:
        parent.switch(value)


class _StepPause:
    def __init__(self, on_step: Callable[[int, Any], None] | None = None) -> None:
        self.on_step = on_step

    def call_in_loop(self, t: int, latents: Any = None, **_kw: Any) -> None:
        # compute the step before pausing: mflux evaluates after its callbacks, so the step would otherwise run
        # in the next slice, together with that slice's own work
        if latents is not None:
            mx.eval(latents)
        if self.on_step is not None:
            self.on_step(t, latents)  # previews and progress, in the step's own slice
        _switch_out(t)


def drive(call: Callable[[], Any]) -> Generator[Any, None, Any]:
    """``call()`` as a generator: one yield wherever it pauses, its return value at the end. Closing the generator
    before the end unwinds the call on this thread (its ``finally`` blocks run)."""
    from greenlet import greenlet

    worker = greenlet(call)
    try:
        out = worker.switch()
        while not worker.dead:
            yield out
            out = worker.switch()
        return out
    finally:
        if not worker.dead:
            with contextlib.suppress(BaseException):  # the unwind is the point
                worker.throw(_stop_exception()("cancelled"))


def _stop_exception() -> type[BaseException]:
    try:
        from mflux.utils.exceptions import StopImageGenerationException
    except ImportError:
        return RuntimeError
    return StopImageGenerationException  # type: ignore[no-any-return]


@contextlib.contextmanager
def _method(obj: Any, name: str, replacement: Any) -> Iterator[None]:
    """``obj.name`` is ``replacement`` for the block, on this instance only."""
    absent = object()
    before = obj.__dict__.get(name, absent)
    obj.__dict__[name] = replacement
    try:
        yield
    finally:
        if before is absent:
            obj.__dict__.pop(name, None)
        else:
            obj.__dict__[name] = before


@contextlib.contextmanager
def _callbacks(registry: Any, *callbacks: Any) -> Iterator[None]:
    before = {
        name: list(getattr(registry, name)) for name in ("before_loop", "in_loop")
    }
    for callback in callbacks:
        registry.register(callback)
    try:
        yield
    finally:
        for name, value in before.items():
            getattr(registry, name)[:] = value


@contextlib.contextmanager
def prompt_reply_slices(model: Any) -> Iterator[None]:
    """The loaded prompt encoder's rewrite yields at each token's projection, without copying its decode loop.

    A rewrite may emit hundreds of tokens. Keeping that entire call in the first denoise
    task would hold chat and cancellation until it ended. The projection is evaluated
    exactly as upstream asks for it; its argmax and cache updates remain upstream's.
    """
    encoder = getattr(model, "text_encoder", None)
    head = getattr(encoder, "lm_head", None)
    if head is None:
        yield
        return

    class Head:
        def __getattr__(self, name: str) -> Any:
            return getattr(head, name)

        def __call__(self, *a: Any, **kw: Any) -> Any:
            assert head is not None
            out = head(*a, **kw)
            mx.eval(out)
            try:
                _switch_out("rewrite")
            except BaseException as exc:
                # mflux's best-effort rewrite catches Exception and falls back. A cancelled
                # greenlet must unwind, rather than falling back and drawing for nobody.
                raise asyncio.CancelledError("image prompt rewrite cancelled") from exc
            return out

    with _method(encoder, "lm_head", Head()):
        yield


# -- strength ------------------------------------------------------------------------------------------------


def comfy_img2img(steps: int, strength: float) -> tuple[int, float | None]:
    """``(num_inference_steps, image_strength)`` for mflux so that the run is ComfyUI's ``denoise`` = ``strength``:
    the last ``steps`` steps of a schedule of ``steps / strength``. ``None``: strength 1, the source is not used.
    (mflux's ``image_strength`` is the share of the schedule that is skipped.)"""
    if strength >= 1.0:
        return steps, None
    total = min(10_000, max(steps + 1, int(steps / strength)))
    # half a step over, so that int(total * image_strength) is exactly total - steps
    return total, (total - steps + 0.5) / total


# -- mask ----------------------------------------------------------------------------------------------------


class MaskBlend:
    """In-loop inpainting: after every step the kept region is the source noised to that step's level.

    ``source`` and ``noise`` are in the latent layout of the model, ``mask`` broadcasts over it (1 = paint anew).
    """

    def __init__(self, source: mx.array, noise: mx.array, mask: mx.array) -> None:
        self.source, self.noise, self.mask = source, noise, mask

    def call_before_loop(self, config: Any, **_kw: Any) -> None:
        scheduler = config.scheduler
        step, sigmas = scheduler.step, scheduler.sigmas

        def blended(noise: mx.array, timestep: int, latents: mx.array, **kw: Any):
            out = step(noise=noise, timestep=timestep, latents=latents, **kw)
            sigma = sigmas[timestep + 1]
            kept = (1 - sigma) * self.source + sigma * self.noise
            return (self.mask * out + (1 - self.mask) * kept).astype(out.dtype)

        scheduler.step = blended  # this call's scheduler: it goes with the call


def composite(
    source: Image.Image, painted: Image.Image, mask: Image.Image
) -> Image.Image:
    """``painted`` where ``mask`` (L, 255 = paint anew) says so, the source's own pixels elsewhere."""
    size = painted.size
    return Image.composite(
        painted.convert("RGB"),
        source.convert("RGB").resize(size, Image.Resampling.LANCZOS),
        mask.convert("L").resize(size, Image.Resampling.BILINEAR),
    )


# -- adapters ------------------------------------------------------------------------------------------------


def with_lokr(mapping: list[Any]) -> list[Any]:
    """``mapping`` with LoKr key names for every target that has none (mflux's Z-Image mapping reads LoRA only):
    the names its LoRA keys would have, with ``lokr_w1`` / ``lokr_w2`` in place of the matrix."""
    out = []
    for target in mapping:
        if not target.possible_lokr_w1_patterns and target.up_transform is None:
            bases = {
                p[: p.index(".lora")]
                for p in target.possible_up_patterns
                if ".lora" in p
            }
            target = dataclasses.replace(
                target,
                possible_lokr_w1_patterns=sorted(f"{b}.lokr_w1" for b in bases),
                possible_lokr_w2_patterns=sorted(f"{b}.lokr_w2" for b in bases),
            )
        out.append(target)
    return out


def with_kohya(mapping: list[Any]) -> list[Any]:
    """``mapping`` that also reads kohya's flat names: ``lora_unet_`` (or ``lora_transformer_``) and the module path
    with its dots as underscores."""
    fields = (
        [
            f.name
            for f in dataclasses.fields(mapping[0])
            if f.name.startswith("possible_")
        ]
        if mapping
        else []
    )
    out = []
    for target in mapping:
        flat = target.model_path.replace(".{block}.", "_{block}_").replace(".", "_")
        extra: dict[str, list[str]] = {}
        for name in fields:
            suffixes = set()
            for pattern in getattr(target, name):
                for mark in (
                    ".lora_down",
                    ".lora_up",
                    ".alpha",
                    ".lokr_w1",
                    ".lokr_w2",
                ):
                    if mark in pattern:
                        suffixes.add(pattern[pattern.index(mark) :])
            flats = [
                f"{head}{flat}{x}"
                for head in ("lora_unet_", "lora_transformer_")
                for x in sorted(suffixes)
            ]
            extra[name] = [*getattr(target, name), *flats]
        out.append(dataclasses.replace(target, **extra))
    return out


def restore_modules(root: Any, before: dict[str, Any]) -> None:
    """Put back every module of ``root`` that is no longer the object ``before`` (dotted name -> module) holds."""
    for name in sorted(before, key=lambda n: n.count(".")):
        if not name:
            continue
        *parents, leaf = name.split(".")
        obj = root
        for part in parents:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
        key: Any = int(leaf) if isinstance(obj, list) else leaf
        if obj[key] is not before[name]:
            obj[key] = before[name]


def unmatched_keys(keys: list[str], mapping: list[Any]) -> list[str]:
    """The keys of an adapter file that no target of ``mapping`` reads."""
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    patterns = LoRALoader._build_pattern_mappings(mapping)
    return [
        key
        for key in keys
        if not any(
            LoRALoader._match_pattern(key, p.source_pattern) is not None
            for p in patterns
        )
    ]


def apply_adapters(
    transformer: nn.Module, mapping: list[Any], files: list[tuple[str, float]]
) -> Callable[[], None]:
    """Wrap ``transformer`` with each ``(path, strength)``; returns the call that undoes it. ValueError when a file
    does not fit the model, and then nothing stays applied."""
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    mapping = with_kohya(with_lokr(mapping))
    for path, _ in files:
        try:
            loaded: Any = mx.load(path)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"cannot read the adapter {Path(path).name}: {exc}"
            ) from exc
        unknown = unmatched_keys(list(loaded), mapping)
        if unknown:
            raise ValueError(
                f"the adapter does not fit this model: {len(unknown)} of {len(loaded)} keys in "
                f"{Path(path).name} name no layer (e.g. {', '.join(sorted(unknown)[:3])})"
            )
    before = dict(transformer.named_modules())

    def restore() -> None:
        restore_modules(transformer, before)

    try:
        LoRALoader.load_and_apply_lora(
            mapping,
            transformer,
            [path for path, _ in files],
            [strength for _, strength in files],
            bake_lora=False,
        )
    except BaseException as exc:
        restore()
        if isinstance(exc, ValueError):
            raise ValueError(f"the adapter does not fit this model: {exc}") from exc
        raise
    return restore


# -- Z-Image -------------------------------------------------------------------------------------------------


#: above this the VAE decode runs in parts with pauses between them (the same picture: mflux_decode)
DECODE_IN_PARTS_ABOVE_PIXELS = 500_000


class _Vae:
    """This picture's view of a VAE, set on the one model object that draws it: the decode starts a slice of its own,
    and an encode is one too, or hands back what was encoded before the loop (``encoded``)."""

    def __init__(
        self, real: Any, encoded: mx.array | None = None, large: bool = False
    ) -> None:
        self.real, self.encoded, self.large = real, encoded, large

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def encode(self, image: mx.array) -> mx.array:
        if self.encoded is not None:
            return self.encoded
        out = self.real.encode(image)
        mx.eval(out)
        _switch_out("source")
        return out  # type: ignore[no-any-return]

    def decode(self, latents: mx.array) -> mx.array:
        _switch_out("decode")
        if not self.large:
            return self.real.decode(latents)  # type: ignore[no-any-return]
        return mflux_decode.in_parts(self.real, latents, SLICE_SECONDS, _pause_decode)


#: a step is cut between its blocks above this size, where the call is not compiled (a compiled graph hides the
#: blocks). 1024 x 1024 is above it: uncut, its steps of 0.9 s held a new chat's first token for up to 2.1 s; cut,
#: 1.0 s, for a picture 8 % slower (Z-Image-Turbo 8 bit, M5 Max, scripts/research/pic_chat_arrives.py)
SLICE_ABOVE_PIXELS = 500_000
#: blocks are evaluated in order; the picture pauses once this much time has passed since it went on
SLICE_SECONDS = 0.5
_BLOCK_LISTS = (
    "noise_refiner",
    "context_refiner",
    "layers",
    "transformer_blocks",
    "control_noise_refiner",
    "control_layers",
)


class _Noted:
    """One block of a transformer, unchanged but for keeping its output array while the graph is built."""

    def __init__(self, block: Any, sink: list[Any]) -> None:
        self._block, self._sink = block, sink

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return self._block.__class__  # type: ignore[no-any-return]  # mflux asks ``isinstance`` of some blocks

    def _keep(self, out: Any) -> Any:
        self._sink.append(
            [item[1] for item in tree_flatten([out]) if isinstance(item[1], mx.array)]
        )
        return out

    def __call__(self, *a: Any, **kw: Any) -> Any:
        return self._keep(self._block(*a, **kw))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._block, name)


@contextlib.contextmanager
def _noted_blocks(module: Any, sink: list[Any]) -> Iterator[None]:
    """While the graph of a call of ``module`` is built: every block's output goes into ``sink``."""
    names = [n for n in _BLOCK_LISTS if isinstance(getattr(module, n, None), list)]
    before = {
        name: module.__dict__.get(name) for name in names
    }  # a list this picture set already
    for name in names:
        module.__dict__[name] = [_Noted(block, sink) for block in getattr(module, name)]
    try:
        yield
    finally:
        for name in names:
            if before[name] is None:
                module.__dict__.pop(name, None)
            else:
                module.__dict__[name] = before[name]


def _build_noted(module: Any, call: Callable[[], Any]) -> tuple[Any, list[Any]]:
    """``call()`` with every block of ``module`` noted. Compile is off while the graph is built (a compiled function
    hides its blocks, and their arrays cannot be evaluated one by one)."""
    sink: list[Any] = []
    with _noted_blocks(module, sink):
        mx.disable_compile()
        try:
            out = call()
        finally:
            mx.enable_compile()
    return out, sink


def _pause_between_blocks() -> None:
    engagement.count("image.block_pause")
    _switch_out("blocks")


def _pause_decode() -> None:
    engagement.count("image.decode_pause")
    _switch_out("decode")


def _evaluate_in_slices(sink: list[Any]) -> None:
    """Compute the noted blocks in order, pausing between them: the same graph, the same arithmetic."""
    since = time.perf_counter()
    while sink:
        mx.eval(*sink.pop(0))  # dropped at once: the next block holds what it needs
        if sink and time.perf_counter() - since >= SLICE_SECONDS:
            _pause_between_blocks()
            since = time.perf_counter()


class _Paused:
    """A block that mflux runs by method and evaluates itself (Qwen-Image): its output is computed here, and the
    picture pauses once ``SLICE_SECONDS`` of block work have added up."""

    def __init__(self, block: Any, spent: list[float]) -> None:
        self.__dict__.update(_block=block, _spent=spent)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._block, name)
        if "forward" not in name or not callable(value):
            return value

        def run(*a: Any, **kw: Any) -> Any:
            since = time.perf_counter()
            out = value(*a, **kw)
            leaves = [item[1] for item in tree_flatten([out])]
            mx.eval([leaf for leaf in leaves if isinstance(leaf, mx.array)])
            self._spent[0] += time.perf_counter() - since
            if self._spent[0] >= SLICE_SECONDS:
                _pause_between_blocks()
                self._spent[0] = 0.0
            return out

        return run


@contextlib.contextmanager
def pausing_blocks(*modules: Any) -> Iterator[None]:
    """For transformers whose own loop evaluates block after block, so that the graph never holds more than one:
    every block of ``modules`` pauses after its evaluation when enough time has passed."""
    spent = [0.0]
    changed: list[tuple[Any, str, Any]] = []
    try:
        for module in modules:
            for name in ("transformer_blocks", "control_blocks"):
                blocks = getattr(module, name, None)
                if isinstance(blocks, list):
                    changed.append((module, name, module.__dict__.get(name)))
                    module.__dict__[name] = [_Paused(b, spent) for b in blocks]
        yield
    finally:
        for module, name, before in changed:
            if before is None:
                module.__dict__.pop(name, None)
            else:
                module.__dict__[name] = before


class _Sliced:
    """A transformer (or a ControlNet branch) whose call is computed a few blocks at a time."""

    def __init__(self, module: Any) -> None:
        self._module = module

    def __call__(self, *a: Any, **kw: Any) -> Any:
        out, sink = _build_noted(self._module, lambda: self._module(*a, **kw))
        _evaluate_in_slices(sink)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


def _in_model_precision(
    predict: Callable[..., Any], sliced: bool = False
) -> Callable[..., Any]:
    """mflux's ``_predict`` with the latents in the precision of the weights. Picture to picture starts from a float32
    interpolation and mflux keeps it, which runs every step in float32 (1.64 s against 0.90 s at 1024 px). With
    ``sliced`` the compiled call runs uncompiled and a few blocks at a time."""
    from mflux.models.common.config.model_config import ModelConfig

    def build(transformer: Any, **options: Any) -> Any:
        run = predict(transformer, **options)

        def cast(*, latents: mx.array, **kw: Any) -> Any:
            latents = latents.astype(ModelConfig.precision)
            if not sliced:
                return run(latents=latents, **kw)
            out, sink = _build_noted(transformer, lambda: run(latents=latents, **kw))
            _evaluate_in_slices(sink)
            return out

        return cast

    return build


def _weighted(
    model: Any, prompt: str, encode: Callable[[str], mx.array]
) -> tuple[str, mx.array]:
    """``encode`` of the prompt without its ``(word:1.2)`` marks, the weights then put on the tokens they name;
    returns the plain prompt and the encoding."""
    from .diffusion_features import (
        apply_prompt_weights,
        build_token_weights,
        parse_prompt_attention,
    )

    parsed = parse_prompt_attention(prompt)
    clean = "".join(segment for segment, _ in parsed)
    encoded = encode(clean)
    if any(abs(weight - 1.0) > 1e-3 for _, weight in parsed):
        tok = model.tokenizers["z_image"]
        formatted = tok.tokenizer.apply_chat_template(
            [{"role": "user", "content": clean}],
            tokenize=False,
            add_generation_prompt=True,
            **tok.chat_template_kwargs,
        )
        offsets = tok.tokenizer(
            formatted,
            max_length=tok.max_length,
            truncation=True,
            add_special_tokens=tok.add_special_tokens,
            return_offsets_mapping=True,
        )["offset_mapping"]
        weights = build_token_weights(
            parsed, clean, formatted, offsets, encoded.shape[0]
        )
        encoded = apply_prompt_weights(encoded, weights).astype(encoded.dtype)
    mx.eval(encoded)
    return clean, encoded


def zimage_controlnet(base: Any, weights_file: str | Path, config: Any = None) -> Any:
    """mflux's Z-Image ControlNet class over the components of ``base`` (a loaded ``ZImage``), the control branch
    read from the local ``weights_file``; nothing is loaded twice and nothing is downloaded."""
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.z_image.variants.controlnet.transformer_controlnet import (
        ZImageControlNet,
        ZImageControlNetConfig,
    )
    from mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet import (
        ZImageTurboControlnet,
    )
    from mflux.models.z_image.weights.z_image_controlnet_weight_definition import (
        ZImageControlnetWeightDefinition,
    )

    model = ZImageTurboControlnet.__new__(ZImageTurboControlnet)
    nn.Module.__init__(model)
    for key, value in base.items():
        model[key] = value
    model.__dict__.update(
        {k: v for k, v in base.__dict__.items() if k not in model.__dict__}
    )
    file = Path(weights_file).resolve()
    component = ZImageControlnetWeightDefinition.get_controlnet_component()
    weights = WeightLoader.load_single(
        component=component, repo_id=str(file.parent), file_pattern=file.name
    )
    config = config or dataclasses.replace(
        ZImageControlNetConfig.defaults_union_2_1(),
        dim=model.transformer.dim,
        n_heads=model.transformer.n_heads,
    )
    branch = ZImageControlNet(config=config)
    model.controlnet = ZImageControlNet.from_transformer(branch, model.transformer)
    WeightApplier.apply_and_quantize_single(
        weights=weights,
        model=model.controlnet,
        component=component,
        quantize_arg=base.bits,
        quantization_predicate=ZImageControlnetWeightDefinition.quantization_predicate,
    )
    return model


def _latent_mask(mask: Image.Image, height: int, width: int) -> mx.array:
    small = mask.convert("L").resize(
        (width // 8, height // 8), Image.Resampling.BILINEAR
    )
    values = mx.array(list(small.getdata()), dtype=mx.float32) / 255.0
    return values.reshape(1, 1, height // 8, width // 8)


def _hand_back(encoded: mx.array) -> tuple[dict[str, Any], Callable[..., mx.array]]:
    """A tokenizer and a text encoder that give mflux's ``PromptEncoder`` exactly ``encoded``: the ControlNet class
    calls it with its own two and has no method to hand the encoding to."""
    mask = mx.ones((1, encoded.shape[0]), dtype=mx.int32)

    class _Tokenizer:
        def tokenize(self, _prompt: str) -> Any:
            return SimpleNamespace(input_ids=mask, attention_mask=mask)

    return {"z_image": _Tokenizer()}, lambda *_a, **_kw: encoded[None]


def _view(module: Any) -> Any:
    """``module`` again, over the same submodules and weights: what one picture sets on it stays its own."""
    cls: Any = type(module)
    out: Any = cls.__new__(cls)
    nn.Module.__init__(out)
    for key, value in module.items():
        out[key] = value
    out.__dict__.update(
        {k: v for k, v in module.__dict__.items() if k not in out.__dict__}
    )
    return out


@contextlib.contextmanager
def _refiner_hints(transformer: Any, branch: Any, scale: float) -> Iterator[None]:
    """The hints of the ControlNet's refiner blocks, also added after the main transformer's noise-refiner blocks.

    The original does both (VideoX-Fun ``videox_fun/models/z_image_transformer2d_control.py``,
    ``BaseZImageTransformerBlock.forward`` and the ``noise_refiner`` loop of ``ZImageControlTransformer2DModel.forward``,
    ``kwargs["hints"] = refiner_hints``); mflux adds them only inside its control branch, and the picture then loses its
    scene at the strengths the model card names."""
    blocks = branch.control_noise_refiner
    places = branch.config.control_refiner_layers_places
    last: dict[str, Any] = {}

    class _Record:
        def __init__(self, block: Any) -> None:
            self._block = block

        @property  # type: ignore[misc]
        def __class__(self) -> type:
            return self._block.__class__  # type: ignore[no-any-return]

        def __call__(self, *a: Any) -> Any:
            last["stack"] = self._block(*a)
            return last["stack"]

    class _Add:
        def __init__(self, layer: Any, hint: int) -> None:
            self.layer, self.hint = layer, hint

        def __call__(self, **kw: Any) -> Any:
            return self.layer(**kw) + last["stack"][self.hint] * scale

    main = list(transformer.noise_refiner)
    for hint, place in enumerate(places[: len(blocks)]):
        main[place] = _Add(main[place], hint)
    branch.__dict__["control_noise_refiner"] = [*blocks[:-1], _Record(blocks[-1])]
    transformer.__dict__["noise_refiner"] = main
    try:
        yield
    finally:
        last.clear()  # the hints are 95 to 380 MB, and these classes hold them in a cycle
        branch.__dict__.pop("control_noise_refiner", None)
        transformer.__dict__.pop("noise_refiner", None)


def zimage_control_steps(
    controlled: Any,
    *,
    prompt: str,
    control: Image.Image,
    scale: float,
    seed: int,
    width: int,
    height: int,
    steps: int,
    adapters: list[tuple[str, float]] | None = None,
    on_step: Callable[[int, Any], None] | None = None,
) -> Generator[Any, None, Image.Image]:
    """Text to picture steered by ``control``, a control map as it is (no preprocessing); ``controlled`` is
    ``zimage_controlnet``'s model."""
    from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import (
        PromptEncoder,
    )
    from mflux.models.z_image.variants.controlnet.control_types import ControlSpec
    from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping

    restore = None
    if adapters:
        restore = apply_adapters(
            controlled.transformer, ZImageLoRAMapping.get_mapping(), adapters
        )
    try:
        prompt, encoded = _weighted(
            controlled,
            prompt,
            lambda text: PromptEncoder.encode_prompt(
                prompt=text,
                tokenizer=controlled.tokenizers["z_image"],
                text_encoder=controlled.text_encoder,
            ),
        )
        yield "encoded"
        tokenizers, text_encoder = _hand_back(encoded)

        def call() -> Any:
            # no type: mflux then takes the picture as the map itself
            spec = ControlSpec(
                type=None, image_path=control.convert("RGB"), strength=1.0
            )  # type: ignore[arg-type]
            return controlled.generate_image(
                seed=seed,
                prompt=prompt,
                controls=[spec],
                num_inference_steps=steps,
                width=width,
                height=height,
                controlnet_strength=scale,
            )

        branch, transformer = (
            _view(controlled.controlnet),
            _view(controlled.transformer),
        )

        class _Branch:
            config = branch.config
            run = _Sliced(branch)

            def __call__(self, **kw: Any) -> Any:
                out = self.run(**kw)
                mx.eval(out)
                _switch_out(
                    "control"
                )  # the transformer's part of the step is another slice
                return out

        with (
            _refiner_hints(transformer, branch, scale)
            if branch.control_noise_refiner is not None
            else contextlib.nullcontext(),
            _method(controlled, "controlnet", _Branch()),
            _method(controlled, "transformer", _Sliced(transformer)),
            _method(controlled, "tokenizers", tokenizers),
            _method(controlled, "text_encoder", text_encoder),
            _method(
                controlled,
                "vae",
                _Vae(
                    controlled.vae, large=width * height > DECODE_IN_PARTS_ABOVE_PIXELS
                ),
            ),
            _callbacks(controlled.callbacks, _StepPause(on_step)),
        ):
            generated = yield from drive(call)
    finally:
        if restore is not None:
            restore()
    picture: Image.Image = generated.image
    return picture


def zimage_steps(
    model: Any,
    *,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float | None = None,
    negative_prompt: str | None = None,
    source: Image.Image | None = None,
    strength: float = 1.0,
    mask: Image.Image | None = None,
    adapters: list[tuple[str, float]] | None = None,
    on_step: Callable[[int, Any], None] | None = None,
) -> Generator[Any, None, Image.Image]:
    """One Z-Image picture: ``source`` with ``strength`` is picture to picture, ``mask`` (255 = paint anew) with a
    ``source`` is inpainting. Yields between the parts; returns the picture."""
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    from mflux.models.z_image.latent_creator.z_image_latent_creator import (
        ZImageLatentCreator,
    )
    from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping

    if mask is not None and source is None:
        raise ValueError("a mask needs a source picture")
    if source is not None and strength <= 0:
        return source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    restore = None
    if adapters:
        restore = apply_adapters(
            model.transformer, ZImageLoRAMapping.get_mapping(), adapters
        )
    try:
        if adapters:
            mx.eval(model.transformer.parameters())
            yield "adapters"
        # the text encoder gets a slice of its own; the call is handed what it made
        positive: dict[str, Any] = {}

        def encode(text: str) -> mx.array:
            out, positive["negative"] = model._encode_prompts(
                prompt=text, negative_prompt=negative_prompt, guidance=guidance or 0.0
            )
            return out  # type: ignore[no-any-return]

        prompt, embeds = _weighted(model, prompt, encode)
        encoded = (embeds, positive["negative"])
        mx.eval([e for e in encoded if e is not None])
        yield "encoded"

        total, image_strength = (
            comfy_img2img(steps, strength) if source is not None else (steps, None)
        )
        blend: list[Any] = []
        clean = None
        if source is not None:
            clean = LatentCreator.encode_image(
                vae=model.vae,
                image_path=source,
                height=height,
                width=width,
                tiling_config=model.tiling_config,
            )
            mx.eval(clean)
            yield "source"
        if mask is not None:
            assert clean is not None
            packed = ZImageLatentCreator.pack_latents(clean, height, width)
            noise = ZImageLatentCreator.create_noise(seed, height, width)
            latent_mask = _latent_mask(mask, height, width)
            mx.eval(packed, noise, latent_mask)
            blend = [MaskBlend(packed, noise, latent_mask)]

        def call() -> Any:
            return model.generate_image(
                seed=seed,
                prompt=prompt,
                num_inference_steps=total,
                width=width,
                height=height,
                guidance=guidance,
                negative_prompt=negative_prompt,
                image_path=source if image_strength is not None else None,
                image_strength=image_strength,
            )

        with (
            _method(model, "_encode_prompts", lambda **_kw: encoded),
            _method(
                model,
                "_predict",
                _in_model_precision(
                    model._predict, width * height > SLICE_ABOVE_PIXELS
                ),
            ),
            # the decode goes through this picture's view of the VAE: a slice of its own, in parts when large
            _method(
                model,
                "vae",
                _Vae(model.vae, clean, width * height > DECODE_IN_PARTS_ABOVE_PIXELS),
            ),
            _callbacks(model.callbacks, *blend, _StepPause(on_step)),
        ):
            generated = yield from drive(call)
    finally:
        if restore is not None:
            restore()
    picture: Image.Image = generated.image
    if mask is not None and source is not None:
        picture = composite(source, picture, mask)
    return picture


# -- Qwen-Image-2.1 ------------------------------------------------------------------------------------------


@contextlib.contextmanager
def large_decode(model: Any, width: int, height: int) -> Iterator[None]:
    """For a picture above a megapixel on a model whose own call decodes it: the VAE decode in parts, with pauses."""
    if width * height <= DECODE_IN_PARTS_ABOVE_PIXELS:
        yield
        return
    with _method(model, "vae", _Vae(model.vae, large=True)):
        yield


def native_steps(
    model: Any,
    arguments: dict[str, Any],
    references: list[bytes],
    reference_argument: str = "image_paths",
    on_step: Callable[[int, Any], None] | None = None,
    encoding_method: str | None = None,
) -> Generator[Any, None, Any]:
    """An upstream call, unchanged, with the same callback driver for every declared family.

    Some encoders require filenames. Only uploaded bytes enter these request-local files;
    no caller can name a server path. Closing the generator removes them and callbacks.
    """
    with tempfile.TemporaryDirectory(prefix="yunshu-picture-") as directory:
        args = dict(arguments)
        if references:
            paths = []
            for i, blob in enumerate(references):
                path = Path(directory) / f"reference-{i}.png"
                path.write_bytes(blob)
                paths.append(str(path))
            args[reference_argument] = (
                paths[0] if reference_argument == "image_path" else paths
            )

        def encoded(*a: Any, **kw: Any) -> Any:
            assert encode is not None
            out = encode(*a, **kw)
            mx.eval(
                [
                    item[1]
                    for item in tree_flatten([out])
                    if isinstance(item[1], mx.array)
                ]
            )
            _switch_out("encoded")
            return out

        encode = getattr(model, encoding_method) if encoding_method else None
        encoding = (
            _method(model, encoding_method, encoded)
            if encoding_method
            else contextlib.nullcontext()
        )
        with encoding, _callbacks(model.callbacks, _StepPause(on_step)):
            generated = yield from drive(lambda: model.generate_image(**args))
        return generated
