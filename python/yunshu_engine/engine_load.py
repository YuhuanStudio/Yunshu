# Upstream (inspired): Blaizzy/mlx-vlm (MIT) mlx_vlm/utils.py load_model / load_model_weights @ v0.8.1 (tests/unit/test_load_model_mirror.py)
"""VLM checkpoint load: model/tokenizer/processor build, quantization and post-load wiring.

Moved verbatim from engine.py (q4b, no behaviour change). Engine inherits LoadMixin; module-level
helpers used only by the load path move here and are re-exported from engine for existing callers.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

from . import (
    engagement,
    gc_policy,
    remote_code,
    runner_build,
    settings,
    template_limit,
)
from .arch import registry
from .arch.formats import senses
from .moe_pack import tensor_quantization_override, unsupported_pack_reason

# same logger name as before the split (yunshu_engine.engine)
logger = logging.getLogger("yunshu_engine.engine")


def _import_family_processing(model_type: str | None) -> None:
    """Import the family's mlx-vlm processing module before ``load_processor``.

    Some families register their processor with AutoProcessor only on import (GLM-OCR's GlmOcrProcessor): without
    it AutoProcessor returns a tokenizer-only backend, ``prepare_inputs`` yields no pixel_values and an image request
    ran without its image (12-16, SPEC-46 L115 trace). The OCR engine imported it for itself; a chat load did not."""
    import importlib

    if not model_type:
        return
    for name in ("processing", f"processing_{model_type}"):
        try:
            importlib.import_module(f"mlx_vlm.models.{model_type}.{name}")
        except ModuleNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            logger.debug("family processing import failed", exc_info=True)


class _LowBitKV:
    """Families whose output the 2-4 bit KV format cannot carry, from a measured reference (not a guess about why)."""

    UNUSABLE = {
        "qwen2": (
            "stock mlx-lm QuantizedKVCache (group 64) on Qwen2.5-7B-Instruct-4bit measured KLD 9.2 / top-1 0.04 at 8K and "
            "KLD 8.6 / top-1 0.07 at 30K against its own bf16 KV (8-bit: KLD 0.0003, top-1 1.0); the engine's quantized read "
            "gives the same numbers (11-27 kvq stock reference)"
        )
    }


def low_bit_kv_refusal(model_path) -> str | None:
    """Why 2 / 3 / 4-bit KV quantization is refused for this checkpoint (its ``model_type`` has a measured unusable
    result), None when nothing is known against it (a checkpoint without a readable config is not refused)."""
    import json

    try:
        mtype = json.loads((Path(model_path) / "config.json").read_text()).get(
            "model_type"
        )
    except (OSError, ValueError):
        return None
    return _LowBitKV.UNUSABLE.get(mtype)


def _prepare_vlm_weights(model, model_class, model_config, weights):
    """Apply the upstream checkpoint transforms before quantization/filtering."""
    from mlx_vlm.utils import sanitize_weights

    weights = sanitize_weights(model, weights)
    for component in ("Vision", "Language", "Audio"):
        config_name = (
            "text_config" if component == "Language" else f"{component.lower()}_config"
        )
        cls = getattr(model_class, f"{component}Model", None)
        cfg = getattr(model_config, config_name, None)
        if cls is not None and cfg is not None:
            weights = sanitize_weights(cls, weights, cfg)
    return weights


def _vlm_module_quantization(model, quantization, path):
    """Honor checkpoint names before and after a model's key sanitation."""
    aliases = [path]
    if path.startswith("language_model."):
        aliases.append(path.removeprefix("language_model."))
    model_aliases = getattr(model, "quantization_path_aliases", None)
    if callable(model_aliases):
        aliases.extend(model_aliases(path))
    for alias in aliases:
        value = quantization.get(alias)
        if isinstance(value, dict) or value is False:
            return value
    return None


def _vlm_quantize_predicate(model, quantization, weights, overrides):
    """The per-module predicate ``nn.quantize`` uses on the VLM load path.

    Mirrors mlx_vlm.utils.load_model: quantization only touches modules whose
    ``.scales`` exist in the loaded manifest (e.g. language_model.* on
    Qwen3.5-9B-4bit, while vision_tower.* stays bf16 as authored), plus the
    per-layer / tensor-derived overrides below.

    With the manifest in hand, scales presence is the whole decision (upstream
    c3342fb7, "Load quantized per-head embeddings with odd row counts"): the
    old ``weight.size % 64 != 0`` early skip silently kept bf16 a quantized
    per-head embedding whose odd row count made the total element count
    indivisible by 64, even with its scales on disk — the strict load then met
    quantized tensors a bf16 module cannot hold. The size rule survives only
    as upstream's weights-less fallback, which this path never takes (the
    manifest is loaded first). The real packing constraint (last dim divisible
    by group_size) is guarded by ``_quantize_shape_safety_patch``, not here.
    """

    def predicate(p, m):
        # honor PER-LAYER quantization overrides. A model's
        # `quantization` config can map specific module paths to their own
        # settings (a dict) or to False (don't quantize). Qwen3-Omni-30B
        # (MoE) ships these per-path entries; the previous predicate
        # ignored them and fell through to the scales heuristic, mis-
        # quantizing the MoE experts → garbage weights → a Metal GPU
        # Address Fault on the first forward (the model loads fine via
        # mlx_vlm.load, which DOES honor this). Mirror
        # mlx_vlm.utils.get_class_predicate.
        per_module = _vlm_module_quantization(model, quantization, p)
        derived = tensor_quantization_override(
            weights,
            p,
            getattr(getattr(m, "weight", None), "shape", None),
            quantization,
            per_module,
        )
        if derived is not None:
            overrides[p] = derived
            return derived
        if per_module is not None:
            return per_module
        if not hasattr(m, "to_quantized"):
            return False
        return f"{p}.scales" in weights

    return predicate


def _quantize_shape_safety_patch():
    """Context manager that wraps `nn.Linear.to_quantized` so layers whose
    last-dim weight shape is not divisible by the quantization group size
    fall back to keeping bf16 weights (mixed-precision model) instead of
    raising a ValueError that aborts the whole model load.

    Why this exists
    ---------------
    mlx_vlm.utils.load_model gates which modules to quantize with this
    predicate (mlx_vlm 0.x):

        if hasattr(m, "weight") and m.weight.size % 64 != 0:
            return False

    It checks the **total element count** rather than the **last
    dimension**, but `mx.quantize` requires the *last* dim to be divisible
    by group_size. Shape (1152, 4304) has size 4,958,208 (passes the
    size-mod-64 check) but last dim 4304 % 64 == 16 (fails the real
    constraint). Result: every Qwen3-Omni-4bit and Qwen3.5-9B-MLX-4bit
    load aborted with `ValueError: [quantize] The last dimension of the
    matrix needs to be divisible by the quantization group size 64`.

    Upstream removed the size-mod-64 skip entirely (c3342fb7 — the skip also
    silently kept bf16 quantized per-head embeddings with odd row counts);
    our predicate now decides by scales presence like upstream's. The real
    constraint (last dim % group_size) is unchanged, so this patch still
    guards it.

    Patch strategy
    --------------
    Wrap `Linear.to_quantized` so it inspects shape[-1] before delegating
    to `QuantizedLinear.from_linear`. Bad shapes return self unchanged.

    This is a CONTEXT MANAGER (not a permanent monkey-patch) — we only
    apply it during mlx_vlm.load_model. The original method is restored
    on exit even if load raises.
    """
    import contextlib

    import mlx.nn as _nn

    @contextlib.contextmanager
    def _ctx():
        _orig = _nn.Linear.to_quantized

        def _safe_to_quantized(self, group_size=None, bits=None, mode="affine"):
            gs = group_size if group_size is not None else 64
            w = getattr(self, "weight", None)
            if w is not None and w.shape and w.shape[-1] % gs != 0:
                logger.debug(
                    "quantize-skip: Linear shape %s last-dim %d not divisible by gs=%d — keeping bf16",
                    tuple(w.shape),
                    w.shape[-1],
                    gs,
                )
                return self
            return _orig(self, group_size=group_size, bits=bits, mode=mode)

        _nn.Linear.to_quantized = _safe_to_quantized
        try:
            yield
        finally:
            _nn.Linear.to_quantized = _orig

    return _ctx()


def scale_tensors_dropped(extra: Any) -> list[str]:
    """The checkpoint tensors about to be dropped as unexpected that are quantization scales of a weight (NVFP4 outer scale,
    global scale, pre-quant scale): losing one changes every output of its module, so the load refuses instead. A drafter head's
    tensors (``mtp.`` prefix) are dropped on purpose and not counted."""
    suffixes = (
        "weight_scale_2",
        "weight_global_scale",
        "pre_quant_scale",
        # an fp8 checkpoint: the stock loader transforms it, this loader does not
        "weight_scale_inv",
    )
    return sorted(
        k
        for k in extra
        if k.endswith(suffixes) and ".mtp." not in f".{k}" and not k.startswith("mtp.")
    )


def _native_quantization(model: Any, config: dict, model_path: Any) -> dict | None:
    """The per-module quantization a checkpoint's native sidecar (``hf_quant_config.json``) declares, for a model class that
    reads it (``quantization_from_metadata``) under a ModelOpt ``quantization_config``; None otherwise. Mirrors
    ``mlx_vlm.utils.load_model``."""
    read = getattr(model, "quantization_from_metadata", None)
    qc = config.get("quantization_config")
    if qc is None and isinstance(config.get("text_config"), dict):
        qc = config["text_config"].get("quantization_config")
    sidecar = Path(model_path) / "hf_quant_config.json"
    if isinstance(qc, dict) and qc.get("quant_method") == "modelopt":
        if qc.get("quant_algo") == "MXFP8":
            # a ModelOpt MXFP8 export: the language module's own make_quantization_config (as the stock loader)
            import importlib

            language = getattr(model, "language_model", None)
            module = (
                importlib.import_module(type(language).__module__)
                if language is not None
                else None
            )
            make = getattr(module, "make_quantization_config", None)
            if make is not None:
                return make(model)  # type: ignore[no-any-return]
        if read is not None and sidecar.exists():
            import json

            return read(json.loads(sidecar.read_text()))  # type: ignore[no-any-return]
    return None


def _transform_quantized_weights(weights: dict, config: dict) -> dict:
    """Source-format quantized weights (ModelOpt NVFP4 scale layout, compressed-tensors) converted before the model's sanitize, and
    the quantization the conversion implies recorded in ``config``, as ``mlx_vlm.utils.load_model`` does. A checkpoint with
    neither passes through unchanged."""
    from mlx_vlm.quantization.checkpoint import transform_quantized_weights

    qc = config.get("quantization_config")
    if qc is None and isinstance(config.get("text_config"), dict):
        qc = config["text_config"].get("quantization_config")
    weights, quantization = transform_quantized_weights(weights, qc)
    if quantization is not None:
        config["quantization"] = quantization
        if (qc or {}).get("quant_method") != "fp8":
            config["quantization_config"] = quantization
    return weights


def _derive_vlm_quantization(config: dict) -> dict | None:
    """Resolve the effective ``quantization`` dict for a VLM checkpoint.

    _load_vision_model previously read only ``config.get("quantization")``,
    so a checkpoint that ships an HF-style ``quantization_config`` block (mxfp4 /
    compressed-tensors VLMs, possibly nested inside ``text_config``) but NO top-level
    ``quantization`` key loaded UN-quantized → model.load_weights() shape-mismatched
    against the packed/scales weights → a silent text-only mlx_lm fallback (vision lost)
    or a Metal fault. (The "mirrors mlx_vlm.utils.load_model" comment in _load_vision_model
    was only true for the affine ``quantization``-key case.) Mirror mlx_vlm's derivation;
    return None when the model is not quantized or uses an unsupported method.
    """
    q = config.get("quantization")
    if isinstance(q, dict):
        return q
    qc = config.get("quantization_config")
    if qc is None and isinstance(config.get("text_config"), dict):
        qc = config["text_config"].get("quantization_config")
    if not isinstance(qc, dict):
        return None
    qm = qc.get("quant_method")
    if qm == "compressed-tensors":
        return {"group_size": 32, "bits": 4, "mode": "affine"}
    if qm == "mxfp4":
        return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    if qm in ("awq", "gptq", "bitnet"):
        logger.warning(
            "VLM quantization method %s is not supported by mlx; loading un-quantized",
            qm,
        )
    return None


def resolve_external_ple_manifest(config: dict, model_path) -> None:
    """Make a relative ``text_config.ple_storage.manifest`` (external PLE checkpoints)
    absolute against the model directory, as ``mlx_vlm.utils.load_model`` does; without it the
    model opens ``ple-store.json`` relative to the server's working directory and fails to load."""
    ple = (config.get("text_config") or {}).get("ple_storage")
    manifest = ple.get("manifest") if isinstance(ple, dict) else None
    if isinstance(ple, dict) and manifest and not Path(manifest).is_absolute():
        ple["manifest"] = str(Path(model_path) / manifest)


def _config_has_audio(config: dict) -> bool:
    """True when the checkpoint config declares any audio component (top level or a
    thinker sub-config). Families differ in naming (audio_config, sound_config, ...),
    so any key mentioning audio counts; only a config with none is treated as text+vision."""

    def has(cfg) -> bool:
        return isinstance(cfg, dict) and any(
            m in str(k).lower() for k in cfg for m in ("audio", "sound", "speech")
        )

    return has(config) or has(config.get("thinker_config"))


def drop_absent_towers(model: Any, weights: Any) -> list[str]:
    """Remove the non-language top-level modules (vision / audio towers, projectors) of a vision-language class when a text-only
    checkpoint holds no tensor for them (OpenJev: a text-only Qwen3.5 stored in the language_model layout). The class builds them from
    default configs, the strict weight load then reports hundreds of missing parameters, and random towers would be evaluated and held
    for nothing. A module with at least one checkpoint tensor is kept (a partial tower still fails the strict load, as it should).
    Returns the dropped module names."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten as flatten_tree

    dropped: list[str] = []
    for name, child in list(model.children().items()):
        if name == "language_model" or not isinstance(child, nn.Module):
            continue
        if not flatten_tree(child.parameters()):
            continue
        prefix = name + "."
        if any(k.startswith(prefix) for k in weights):
            continue
        setattr(model, name, None)
        dropped.append(name)
    return dropped


def refuse_unused_head(extra: Any, weights: Any, model_params: Any) -> None:
    """Refuse a checkpoint whose own ``lm_head`` tensor goes unused. ``extra`` are the checkpoint keys the model does not take (they are
    filtered out of the load); a head among them while the class has no head parameter of its own means the class ties the head to the
    embedding, and a separate head that differs from the embedding is silently discarded (flat text-library key layouts through a class
    whose sanitize looks for the prefixed key: the output head of such a checkpoint would be the wrong one). A tied export that also
    ships a head equal to the embedding is fine. Raises RuntimeError naming the tensor."""
    import mlx.core as mx

    heads = [k for k in extra if k.endswith("lm_head.weight")]
    if not heads or any(k.endswith("lm_head.weight") for k in model_params):
        return
    embeds = [k for k in model_params if k.endswith("embed_tokens.weight")]
    for head in heads:
        tied = False
        for emb in embeds:
            a, b = weights.get(emb), weights[head]
            tied = (
                a is not None
                and tuple(a.shape) == tuple(b.shape)
                and bool(mx.array_equal(a, b).item())
            )
        if not tied:
            raise RuntimeError(
                f"the checkpoint ships its own output head ({head}) but the model class ties the head to the embedding: loading it would "
                "serve the wrong head (the weight is not used). The key layout is not the one the class expects."
            )


def install_arch_models(path: str | Path) -> None:
    """An arch package that ships its own mlx-vlm model class (``install_mlx_vlm_model``, e.g. Yunmo-Next) registers it
    before the loader looks up ``mlx_vlm.models.<model_type>``."""
    import json

    from yunshu_engine.arch import registry

    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return
    name = registry.resolve(config.get("model_type"))
    install = (
        getattr(registry.load(name), "install_mlx_vlm_model", None) if name else None
    )
    if install is not None:
        install()


def refuse_mlx_lm_only(path: str | Path) -> None:
    """Yunshu loads and generates through mlx-vlm only (the text library is a helper library): an architecture only the text library
    implements is refused at load, with the reason, instead of failing deeper in the loader."""
    import importlib.util
    import json

    from yunshu_engine.arch.formats import engine_kind

    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return
    model_type = engine_kind.remap(
        str(config.get("model_type", "")).lower().replace("-", "_")
    )
    if model_type and importlib.util.find_spec(f"mlx_vlm.models.{model_type}") is None:
        raise RuntimeError(
            f"model_type {model_type!r} is implemented only in mlx-lm. Yunshu loads and generates through mlx-vlm only, so this "
            f"architecture is not served; it needs an mlx-vlm model implementation (mlx_vlm.models.{model_type})."
        )


def refuse_without_language_model(model: Any, config: dict) -> None:
    """An mlx-vlm architecture with no ``language_model`` (a detector, segmenter or encoder) is refused at load with the reason."""
    if not hasattr(model, "language_model"):
        raise RuntimeError(
            f"model_type {config.get('model_type')!r}: this mlx-vlm architecture has no language model (a detector, segmenter "
            "or encoder). Yunshu serves autoregressive language and vision-language models; this checkpoint is not served."
        )


class LoadMixin:
    """Load path of Engine (checkpoint load, text/vision build, quantization, post-load wiring)."""

    # Provided by Engine (declared for the type checker only; no attribute is created here).
    _model_path: str
    _text_only: bool
    _memory_total_bytes: Callable[[], int]
    _memory_plan: Callable[..., Any]
    _family_hooks: Callable[[], Any]
    is_spec_model_type: Callable[[object], bool]
    # Set by the load path below.
    _tokenizer: Any
    _processor: Any
    _is_vlm: bool
    _model_default_thinking: Any
    _batch_runner: Any

    #: (checkpoint, its arrays, whether the external table was left unread)
    _prefetched: tuple[str, dict, bool] | None = None
    #: CPU tokenizer / processor assets, published only after the reader finished them.
    _prefetched_assets: tuple[str, Any, Any, str | None] | None = None
    _processor_prepared = False
    #: set when the load that reads is given up: the reading stops at the next file and keeps nothing
    _reading_stop: threading.Event | None = None

    @contextlib.contextmanager
    def _load_stage(self, name: str) -> Iterator[None]:
        """Load wall time by phase, including the thread that occupied it (no GPU synchronization)."""
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            stages = self.__dict__.setdefault("_load_stage_seconds", {})
            stages[name] = stages.get(name, 0.0) + elapsed
            logger.info(
                "Load stage %s: %.1f ms on %s",
                name,
                elapsed * 1000,
                threading.current_thread().name,
            )

    def _prefetch_load_files(self, handed: Callable[[int], None] | None = None) -> None:
        """File and CPU-only setup beside serving; model graphs and patches stay on the MLX thread."""
        self._prefetched_assets = None
        with self._load_stage("weight_read"):
            self.prefetch_weights(handed)
        model_path = Path(getattr(self, "_model_path", None) or "")
        if not (model_path.parts and model_path.is_dir()):
            return  # a remote checkpoint is resolved by load(), as before
        from mlx_lm.utils import load_config

        self._check_reading_stop()
        config = load_config(model_path)
        hooks = registry.load_hooks(config)
        with self._load_stage("cpu_assets"):
            tok, proc, refusal = self._read_load_assets(model_path, config, hooks)
        self._check_reading_stop()
        self._prefetched_assets = (str(model_path), tok, proc, refusal)

    def _check_reading_stop(self) -> None:
        stop = self._reading_stop
        if stop is not None and stop.is_set():
            raise RuntimeError("Model load cancelled")

    def _read_load_assets(
        self, model_path: Path, config: dict, hooks: Any
    ) -> tuple[Any, Any, str | None]:
        """Tokenizer / processor constructors and vocabulary caching do not need the serving stream."""
        from mlx_lm.utils import load_tokenizer

        template_limit.install()
        source = Path(hooks.tokenizer_dir(model_path, config=config))
        with remote_code.explained(source):
            tokenizer = load_tokenizer(
                source, {"trust_remote_code": remote_code.trusted()}
            )
        self._check_reading_stop()
        from .text_utils import cache_tokenizer_vocab

        cache_tokenizer_vocab(tokenizer)
        processor, refusal = self._read_processor(
            model_path, config, hooks, self._classified_text_only(model_path)
        )
        return tokenizer, processor, refusal

    @staticmethod
    def _read_processor(
        model_path: Path, config: dict, hooks: Any, text_only: bool
    ) -> tuple[Any, str | None]:
        if text_only:
            return None, None
        try:
            from mlx_vlm.utils import load_processor

            # assets are read beside the weights, maybe before the model's own load registers what mlx-vlm does not ship
            install_arch_models(model_path)
            _import_family_processing(config.get("model_type"))
            source = Path(
                hooks.tokenizer_dir(model_path, config=config) if hooks else model_path
            )
            with remote_code.explained(source):
                return load_processor(
                    source, trust_remote_code=remote_code.trusted()
                ), None
        except remote_code.RemoteCodeRefusedError as exc:
            logger.warning("Image, audio and video input is off: %s", exc)
            return None, str(exc)
        except Exception as exc:
            logger.warning("Could not load VLM processor: %s", exc)
            return None, None

    def prefetch_weights(self, handed: Callable[[int], None] | None = None) -> None:
        """Read the weight files before ``load``, off the MLX thread, so the rows of a running model keep their decode
        steps meanwhile. MLX reads safetensors on the CPU stream of the calling thread; an evaluated array has no
        stream, so the MLX thread takes it as it is. Nothing here builds a graph on the GPU (its streams are
        thread-local: an unevaluated GPU array could not be evaluated elsewhere). What the model is not given (an
        external table) stays unread. A download, or experts streamed from the files, is left to ``load``."""
        import glob

        from mlx_lm.utils import load_config

        self._prefetched = None
        model_path = Path(getattr(self, "_model_path", None) or "")
        if not (model_path.parts and model_path.is_dir()):
            return
        self._config = load_config(model_path)
        self._estream_resident = self._resolve_estream_resident(model_path)
        if self._estream_resident > 0:
            return
        import mlx.core as mx
        from mlx_vlm.utils import load_config as mlx_vlm_load_config

        from . import mlx_env

        config = mlx_vlm_load_config(model_path)
        hooks = registry.load_hooks(config)
        # the first MLX allocation of a process opens the device: the same settings first, as ``load`` sets them
        mlx_env.apply_ops_cap(hooks.max_ops_per_buffer)
        mlx_env.apply_mb_cap()
        mlx_env.apply_int8_qmm()
        mlx_env.relax_gpu_watchdog()
        self._preflight_memory(model_path)
        external = hooks.ple_from_files(config, model_path)
        weights: dict = {}
        stop = self._reading_stop
        lease_up = getattr(getattr(handed, "__self__", None), "given_up", None)

        def check() -> None:
            # the load ends here: going on to ``load`` would read every file again
            if (stop is not None and stop.is_set()) or (
                lease_up is not None and lease_up.is_set()
            ):
                raise RuntimeError("Model load cancelled")

        try:
            for wf in glob.glob(str(model_path / "*.safetensors")):
                check()
                if wf.endswith("consolidated.safetensors"):
                    continue
                part = cast("dict[str, Any]", mx.load(wf))
                read = [
                    v
                    for k, v in part.items()
                    if not (external and hooks.is_external_tensor(k))
                ]
                mx.eval(*read)
                if handed is not None:
                    handed(sum(v.nbytes for v in read))
                weights.update(part)
            check()
        except BaseException:
            weights.clear()  # the error's traceback holds this frame: nothing read stays with it
            part = read = None  # type: ignore[assignment]
            raise
        if weights:
            self._prefetched = (str(model_path), weights, bool(external))

    def _take_weights(
        self, model_path: Path, files: list[str], hooks: Any, external: bool
    ) -> dict[str, Any]:
        """The checkpoint's arrays: what ``prefetch_weights`` read, else the files (lazy). Whether the external table stays in
        its files depends on the memory free at that moment, so the reading and the load can answer differently. A table the
        reading left out still hangs on the reading thread's stream and cannot be evaluated here: it is taken from the files again."""
        import mlx.core as mx

        prefetched, self._prefetched = self._prefetched, None
        if prefetched is None or prefetched[0] != str(model_path):
            prefetched = (str(model_path), {}, False)
            again = files
        else:
            again = files if prefetched[2] and not external else []
        weights = prefetched[1]
        only_table = bool(weights)
        for wf in again:
            weights.update(
                (k, v)
                for k, v in cast("dict[str, Any]", mx.load(wf)).items()
                if not only_table or hooks.is_external_tensor(k)
            )
        return weights

    def load(self) -> None:
        """Load under this checkpoint's family scope (kernels/scope.py), then ``_load_impl``."""
        from mlx_lm.utils import load_config

        from .kernels import scope

        try:
            family = registry.load_hooks(load_config(Path(self._model_path))).family
        except (
            Exception
        ):  # not a local checkpoint yet (downloaded in _load_impl): unscoped load
            family = None
        # The executor also establishes this scope. Direct load callers (probes)
        # need the same engine-owned switches before hooks have been resolved.
        kernel_scope = getattr(self, "_kernel_scope", None)
        if kernel_scope is None:
            kernel_scope = self._kernel_scope = scope.ModelScope(family)
        kernel_scope.configure(family)
        with scope.model_scope(kernel_scope), scope.family_scope(family):
            self._load_impl()

    def _load_impl(self) -> None:
        """Load the model, tokenizer and processor with mlx_vlm.

        Runs on the MLX executor thread so weights and compute share the same
        GPU stream. A model mlx_vlm cannot load is an error; text-only checkpoints load here too
        (``_setup_text_only`` adds what only they carry).
        """
        from mlx_lm.utils import load_config

        model_path = Path(self._model_path)

        # Download if HF repo ID (not local path)
        if not model_path.exists():
            from mlx_lm.utils import _download

            model_path = Path(_download(self._model_path))

        self._config = load_config(model_path)
        self._estream_resident = self._resolve_estream_resident(model_path)
        prefetched = self._prefetched
        if prefetched is None or prefetched[0] != str(model_path):
            self._preflight_memory(model_path)

        thinker_cfg = self._config.get("thinker_config", {})
        self._has_vision = bool(
            self._config.get("vision_config") or thinker_cfg.get("vision_config")
        )
        self._has_audio = _config_has_audio(self._config)
        self._text_only = self._classified_text_only(model_path)
        # the model answers in speech through a path of ours (Qwen3-Omni's Talker)
        self._has_speech_out = "audio" in senses.of(self._config).served_outputs
        self._kv_format = self._text_kv_format(model_path, text=self._text_only)
        try:
            with self._load_stage("model_build"), _quantize_shape_safety_patch():
                self._model = self._load_vision_model(model_path)
        except Exception as e:
            err_str = str(e)
            if "needs to be divisible by the quantization group size" in err_str:
                raise RuntimeError(
                    f"VLM/Omni model {model_path.name} cannot be loaded: "
                    f"mlx_vlm quantization rejected weight shape "
                    f"({err_str.split('shape')[-1].strip().rstrip(').')} - "
                    f"last dim not divisible by group size 64). "
                    "Use a bf16 build of this model, or a 4-bit quant "
                    "produced with group_size matching the weight shapes."
                ) from e
            raise RuntimeError(f"mlx_vlm could not load {model_path.name}: {e}") from e
        assets, self._prefetched_assets = self._prefetched_assets, None
        if assets is None or assets[0] != str(model_path):
            with self._load_stage("cpu_assets"):
                assets = (
                    str(model_path),
                    *self._read_load_assets(model_path, self._config, self._hooks),
                )
        self._tokenizer, self._processor, self._media_refusal = assets[1:]
        self._processor_prepared = True
        if self._text_only:
            self._setup_text_only(model_path)
        from .tool_call_grammar import prewarm_for_engine

        prewarm_for_engine(self)  # background llguidance token tables
        self._resolve_reasoning_channel_ids()
        self._is_vlm = not self._text_only
        logger.info(
            "Loaded %s via mlx_vlm (vision=%s)",
            "text model" if self._text_only else "model",
            self._has_vision,
        )
        with self._load_stage("runner_setup"):
            self._finish_engine_load(model_path)

    def _note_generic_family(self, config: dict, hooks: Any) -> None:
        """A model_type no arch entry claims runs on mlx-vlm's own forward: say so once per load (what it gets and what it does not)."""
        text = config.get("text_config")
        types = [
            config.get("model_type"),
            text.get("model_type") if isinstance(text, dict) else None,
        ]
        name_hint = str(getattr(self, "model_name", "") or "")
        if hooks.family != "generic" or any(
            isinstance(t, str)
            and (registry.resolve(t) or registry.declares(t, name_hint))
            for t in types
        ):
            return
        name = next((t for t in types if isinstance(t, str) and t), "?")
        from . import engagement

        hint = registry.structural_family_hint(config)
        if hint is not None:
            from . import fallbacks

            fallbacks.record(
                "generic_known_structure",
                f"model_type {name!r} served by generic hooks resembles {hint}; registry has no family entry for this model_type",
            )
            engagement.count("generic_known_structure_refused")
        engagement.count("generic_family")
        logger.info(
            "model_type %r has no Yunshu family entry: serving it on mlx-vlm's own forward (generic layer: no drafter, "
            "stock prefill, per-row caches; prefix cache, sampling, tools, constrained decoding and the chat profile "
            "come from the checkpoint itself)",
            name,
        )

    def _extend_context(self, hooks, config: dict) -> None:
        """``YUNSHU_YARN_FACTOR``: the family declares the extension in the config the model is built from and in the
        engine's own copy (the context limit the gateway reads); a family without one refuses to load."""
        factor = float(settings.get("YUNSHU_YARN_FACTOR"))
        if factor == 1:
            return
        hooks.extend_context(config, factor)
        hooks.extend_context(self._config, factor)

    @staticmethod
    def _text_kv_format(model_path: Path, text: bool = True) -> str:
        """KV precision of a checkpoint's decode rows, from ``YUNSHU_KV_PRECISION`` or model_settings.json ``kv_precision``
        (an explicit ``bf16`` beats the file). Lossless ``bf16`` by default; the lossy user options are ``int8``, and on a
        text-only checkpoint (``text=True``; a vision-language checkpoint carries bf16 or int8 and refuses the rest at load)
        ``auto`` (8-bit once a row's KV reaches 2 GiB) and ``q2`` / ``q3`` / ``q4`` (that many bits)."""
        from .model_settings import load_model_settings

        value: str | None = settings.get("YUNSHU_KV_PRECISION")
        if value == "bf16" and not settings.is_set("YUNSHU_KV_PRECISION"):
            per_model = load_model_settings(
                str(model_path), Path(model_path).name
            ).kv_precision
            value = per_model if per_model is not None else "bf16"
        if value in ("bf16", "int8"):
            return str(value)
        if value not in ("auto", "q2", "q3", "q4"):
            raise RuntimeError(
                f"unsupported KV quantization {value!r}: use bf16, int8, auto, q2, q3 or q4"
            )
        if not text:
            raise RuntimeError(
                f"KV precision {value!r} (YUNSHU_KV_PRECISION / kv_precision) is available on text-only "
                "checkpoints; a vision-language checkpoint carries bf16 or int8: set one of those or leave it unset"
            )
        if value != "auto":
            why = low_bit_kv_refusal(model_path)
            if why:
                raise RuntimeError(
                    f"KV precision {value} refused: {why}; use int8 or leave it unset"
                )
        return str(value)

    @staticmethod
    def _classified_text_only(model_path: Path) -> bool:
        """Whether the checkpoint serves as a text model: the classification ``model_manager`` makes of every checkpoint
        (``ModelType.LLM``: no vision or audio part, and a family both libraries know), so a text-only family only mlx-vlm
        implements (DeepSeek-V4) keeps the loading and processor it had."""
        from .model_manager import ModelType, _detect_model_type

        return bool(_detect_model_type(str(model_path)) == ModelType.LLM)

    def _setup_text_only(self, model_path: Path) -> None:
        """What only a text-only checkpoint carries: its per-request LoRA bank, the family's model patches, the
        per-model settings (default thinking, MoE top-k) and the embedder the embeddings routes use. The model itself
        loaded through ``_load_vision_model`` like every checkpoint."""
        self._lora_manager = None
        from .round_driver.lora import RowLoRABank

        language_model = self._model.language_model
        bank = RowLoRABank(language_model)
        found = bank.discover_adapters(str(model_path))
        if found:
            logger.info(
                "LoRA adapters registered (per-request, loaded on first use): %s", found
            )
            language_model.row_adapters = bank
            self._lora_manager = bank
        # per-model settings.json: the checkpoint's default for enable_thinking and the MoE top-k cap
        from .model_settings import load_model_settings

        per_model = load_model_settings(str(model_path), Path(model_path).name)
        self._model_default_thinking = per_model.enable_thinking
        if per_model.moe_top_k > 0:
            from .moe_optimization import apply_moe_top_k

            applied = apply_moe_top_k(language_model, per_model.moe_top_k)
            if applied["patched_layers"] > 0:
                logger.info("MoE top-k applied: %s", applied)
        from .text_embedder import TextEmbedder

        embedder = TextEmbedder(language_model, self._tokenizer, str(self._model_path))
        self.embed = embedder.embed  # type: ignore[method-assign]
        self.pool = embedder.pool  # type: ignore[method-assign]

    def _load_vision_model(self, model_path):
        """Load a vision model using mlx_vlm with proper nested config handling."""
        install_arch_models(model_path)
        refuse_mlx_lm_only(model_path)
        # Apply mlx-vlm patches BEFORE load: the nemotron model_type remap must be
        # in MODEL_REMAPPING before get_model_and_args() reads the config, else
        # newer Nemotron omni variants fail "model type … not supported".
        import glob

        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten as flatten_tree
        from mlx_vlm.utils import (
            get_model_and_args,
            update_module_configs,
        )
        from mlx_vlm.utils import (
            load_config as mlx_vlm_load_config,
        )

        config = mlx_vlm_load_config(model_path)
        hooks = registry.load_hooks(config)
        self._hooks = hooks
        if kernel_scope := getattr(self, "_kernel_scope", None):
            kernel_scope.configure(hooks.family)
            from .kernels import scope

            scope.activate(kernel_scope)
        self._note_generic_family(config, hooks)
        from . import mlx_env, upstream_fixes

        upstream_fixes.install_for(config.get("model_type"))

        mlx_env.apply_ops_cap(hooks.max_ops_per_buffer)
        mlx_env.apply_mb_cap()
        mlx_env.apply_int8_qmm()
        # Before the first Metal call of the load: the AGX driver reads the
        # watchdog variable when it opens the device (mlx_env.relax_gpu_watchdog).
        mlx_env.relax_gpu_watchdog()
        hooks.before_load(config)
        self._extend_context(hooks, config)

        weight_files = [
            wf
            for wf in glob.glob(str(Path(model_path) / "*.safetensors"))
            if not wf.endswith("consolidated.safetensors")
        ]
        if not weight_files:
            raise FileNotFoundError(f"No safetensors in {model_path}")

        ple_from_files = hooks.ple_from_files(config, model_path)
        weights = self._take_weights(model_path, weight_files, hooks, ple_from_files)
        hooks.check_weights(config, weights)
        if ple_from_files:
            # the n-gram table is read row by row from these files (ple_ssd); mx.load is lazy, so
            # dropping the entries here means the table is never read into memory
            weights = {
                k: v for k, v in weights.items() if not hooks.is_external_tensor(k)
            }
        weights = hooks.collect_weights(weights, bool(ple_from_files))
        from .checkpoint_keys import checkpoint_key_remaps

        weights = checkpoint_key_remaps(config, weights)

        reason = unsupported_pack_reason(config, weights)
        if reason:
            raise ValueError(f"unsupported checkpoint pack: {reason}")

        if self._text_only:
            qconfig = settings.get("YUNSHU_QUANT_CONFIG")
            if qconfig:
                from .engine_policy import _parse_quant_config_env

                override = _parse_quant_config_env(qconfig)
                if override is None:
                    raise ValueError(
                        f"YUNSHU_QUANT_CONFIG={qconfig!r} is not JSON or bits[,group_size]: refusing to serve "
                        "the checkpoint at a precision the operator did not ask for"
                    )
                config["quantization"] = override
        try:
            model_class, _ = get_model_and_args(config=hooks.loader_config(config))
        except ValueError as exc:
            from .checkpoint_kind import mlx_lm_only_refusal

            why = mlx_lm_only_refusal(config)
            if why:
                raise RuntimeError(why) from exc
            raise

        from .upstream_fixes import install as install_upstream_fixes

        # gemma3 head, qwen3_next q/k norm eps, minicpm3 token embedding scale (the text library's behaviour)
        install_upstream_fixes()
        if not (hasattr(model_class, "Model") and hasattr(model_class, "ModelConfig")):
            from .checkpoint_kind import incomplete_vlm_class_refusal

            raise RuntimeError(incomplete_vlm_class_refusal(config, model_class))
        config.setdefault("text_config", config.pop("llm_config", {}))
        config.setdefault("vision_config", {})
        config.setdefault("audio_config", {})
        resolve_external_ple_manifest(config, model_path)
        hooks.install_parallel_reads(int(settings.get("YUNSHU_PLE_READ_THREADS")))
        hooks.install_kernels()

        build_config = hooks.loader_config(config)
        model_config = model_class.ModelConfig.from_dict(build_config)
        modules = ["text", "vision", "perceiver", "projector", "audio"]
        model_config = update_module_configs(
            model_config, model_class, build_config, modules
        )
        if hasattr(model_config, "model_path"):
            model_config.model_path = str(model_path)

        model = model_class.Model(model_config)
        from .rope_scaling import apply_rope_scaling, untruncate_yarn

        apply_rope_scaling(model, config)
        # (its states are keyed apart: `_apc_disk_namespace`)
        self._yarn_untruncated = bool(untruncate_yarn(model, config))
        refuse_without_language_model(model, config)
        weights = _transform_quantized_weights(weights, config)
        weights = hooks.prepare_weights(
            model,
            weights,
            lambda w: _prepare_vlm_weights(model, model_class, model_config, w),
        )

        if self._text_only:
            dropped = drop_absent_towers(model, weights)
            if dropped:
                logger.info(
                    "text-only checkpoint of a vision-language class: no tensors for %s, those modules are not built",
                    dropped,
                )

        resident = self._estream_resident
        # Apply quantization BEFORE filtering — the predicate needs to see
        # `.scales` keys to decide which modules to quantize. If we filter
        # first, scales/biases get dropped (they're not in the bf16 model's
        # parameters() yet) and the predicate falls through to bf16,
        # producing shape-mismatch on load_weights.
        #
        # The predicate mirrors mlx_vlm.utils.load_model so quantization
        # only touches modules whose scales exist in the saved file
        # (e.g. language_model.* on Qwen3.5-9B-4bit, while vision_tower.*
        # stays bf16 as authored).
        # derive the quantization dict (handles mxfp4 / compressed-tensors
        # quantization_config, incl. text_config nesting) instead of reading only the
        # top-level "quantization" key — see _derive_vlm_quantization.
        quantization = _native_quantization(
            model, config, model_path
        ) or _derive_vlm_quantization(config)
        if quantization is None and any(k.endswith(".scales") for k in weights):
            # Native packed tensors without a quantization block (e.g. mx fp4/fp8 packs):
            # the tensor shapes decide per module.
            quantization = {}
            logger.info("checkpoint has scales but no quantization config; deriving")
        if quantization is not None:
            config["quantization"] = (
                quantization  # so the per-layer predicate (p in ...) holds
            )

            _quant_overrides: dict[str, dict] = {}

            nn.quantize(
                model,
                group_size=quantization.get("group_size", 64),
                bits=quantization.get(
                    "bits", 4
                ),  # .get — a per-layer-only dict has no top-level bits
                mode=quantization.get("mode", "affine"),
                class_predicate=_vlm_quantize_predicate(
                    model, quantization, weights, _quant_overrides
                ),
            )
            if _quant_overrides:
                logger.warning(
                    "quantization config disagreed with %d tensors; used tensor-derived "
                    "bits/group_size (first: %s)",
                    len(_quant_overrides),
                    next(iter(_quant_overrides.items())),
                )

        # NVFP4 outer scales (``weight_scale_2``): the modules that carry one become their scaled variants, as the
        # stock loader does; without this the scales are dropped below as unexpected and every such expert is
        # off by the outer scale (Inkling-2-Mini: ~4.5e-5, i.e. garbage text)
        from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears

        replace_scaled_quantized_linears(model, weights)

        # NOW the model's parameter set reflects QuantizedLinear's
        # (weight + scales + biases), so we can safely drop weights the
        # model does not expect (e.g. MTP heads).
        model_params = set(dict(flatten_tree(model.parameters())).keys())
        weight_params = set(dict(weights).keys())
        extra = weight_params - model_params
        refuse_unused_head(extra, weights, model_params)
        # the census asserts this is empty (a silently dropped tensor is a wrong model)
        self._dropped_weights = sorted(extra)
        if extra:
            dropped = scale_tensors_dropped(extra)
            if dropped:
                raise ValueError(
                    f"{len(dropped)} quantization scale tensors of the checkpoint have no module to carry them "
                    f"(first: {dropped[:3]}); loading without them would scale every such weight wrongly"
                )
            logger.warning(
                "Filtering %d of %d checkpoint tensors the model has no parameter for: %s...",
                len(extra),
                len(weight_params),
                sorted(extra)[:5],
            )
            weights = {k: v for k, v in weights.items() if k in model_params}

        model.load_weights(list(weights.items()))
        hooks.after_load(model)
        from .kernels import vision_head_pad

        if padded := vision_head_pad.install(model):
            logger.info("vision attention of head_dim 72/80 padded to 96: %s", padded)
        if resident > 0:
            # Before the eval below: the stacked expert tensors (still lazy) are replaced by slot arenas
            # and never read from the files here.
            from . import expert_stream

            self._estream_arenas = expert_stream.attach(
                model,
                model_path,
                min(resident, 1.0),
                prune=float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE")),
                prune_mode=str(settings.get("YUNSHU_ESTREAM_PRUNE_MODE")),
                prune_criterion=str(settings.get("YUNSHU_ESTREAM_PRUNE_CRITERION")),
            )
            engagement.count("expert_stream")
            if float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE")) > 0.0:
                logger.warning(
                    "expert pruning (lossy, YUNSHU_ESTREAM_PRUNE_COVERAGE=%.4f, mode %s, criterion %s): %d of %d experts kept in %d of %d layers",
                    float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE")),
                    settings.get("YUNSHU_ESTREAM_PRUNE_MODE"),
                    settings.get("YUNSHU_ESTREAM_PRUNE_CRITERION"),
                    sum(a.eligible for a in self._estream_arenas if a.keep is not None),
                    sum(
                        a.num_experts
                        for a in self._estream_arenas
                        if a.keep is not None
                    ),
                    sum(1 for a in self._estream_arenas if a.keep is not None),
                    len(self._estream_arenas),
                )
            logger.info(
                "expert streaming: %d layers, %.0f%% of each layer's experts resident "
                "(%d of %d slots loaded at attach, %d layers filled completely)",
                len(self._estream_arenas),
                100 * min(resident, 1.0),
                sum(len(a.slot_of) for a in self._estream_arenas),
                sum(a.slots for a in self._estream_arenas),
                sum(1 for a in self._estream_arenas if a.warm),
            )
        from .apc_manager import total_memory_bytes
        from .weight_residency import eval_set

        to_eval, lazy_names = eval_set(
            flatten_tree(model.parameters()), total_memory_bytes()
        )
        mx.eval(to_eval)
        if lazy_names:
            logger.info(
                "weights take most of RAM: %d vision tensors stay lazy until an image request",
                len(lazy_names),
            )
        model.eval()
        return model

    def _quantize_language_model(self) -> bool:
        """``YUNSHU_QUANT_MODE`` on a vision-language checkpoint quantizes the language model's projections in
        memory (a lossy user option; the vision / audio towers and already-quantized layers are left alone)."""
        quant_mode = settings.get("YUNSHU_QUANT_MODE")
        if not quant_mode:
            return False
        from .weight_quant import quantize_on_load

        n = quantize_on_load(self._model.language_model, quant_mode)
        logger.info(
            "On-the-fly quantization: mode=%s, %d layers quantized", quant_mode, n
        )
        return n > 0

    def _finish_engine_load(self, model_path) -> None:
        """Common post-load initialization."""

        self._quantize_language_model()
        from .kernels import prefill_window
        from .round_driver import layer as round_layer

        # at most two decoder layers of a prompt span in flight on the GPU, for every family (kernels/prefill_window.py)
        lm = round_layer.language_model(self._model)
        prefill_window.install(lm, self._family_hooks().prefill_window_layers(lm))
        from .arch import plan_build

        plan_build.register_checkpoint_config(
            self._config, self._model, getattr(self._model, "language_model", None)
        )

        # The processor prepares image/audio/video inputs and renders media
        # chat templates; every mlx_vlm model needs it for media requests.
        if not self._text_only:
            from .image_processor_fixes import install as install_image_fixes

            # The helpers are resolved when the processor encodes an image. Keep
            # process-wide patches on the serving thread, after CPU construction.
            install_image_fixes()
        if not self._processor_prepared:
            self._processor, self._media_refusal = self._read_processor(
                Path(model_path),
                self._config,
                getattr(self, "_hooks", None),
                self._text_only,
            )
        if self._processor is not None:
            from .media_ids import carry_placeholder_ids

            carry_placeholder_ids(self._model, self._processor)

        _enc = registry.chat_encoder(self._config.get("model_type"))
        if _enc is not None:
            if _enc.install(self._tokenizer, self._processor):
                logger.info(f"{_enc.__name__}: installed the family's chat encoder")
                # the encoder may declare the output frame (a release with no template): read the profile again
                self.__dict__.pop("_chat_profile_cache", None)
                self.__dict__.pop("_reasoning_markers_cache", None)
                self._resolve_reasoning_channel_ids()

        from .chat_profile import template_text
        from .reasoning_parser import declare_reasoning_format

        declare_reasoning_format(
            str(self._model_path),
            template_text(self._tokenizer, getattr(self, "_processor", None)),
            str(self._config.get("model_type") or ""),
            profile=self._chat_profile(),
        )

        # Large VLMs (e.g. 30B-MoE) GPU-hang under sustained load unless the MLX
        # buffer pool is released between requests. Use the on-disk weight size
        # (an MoE's .parameters() can undercount lazily-structured experts);
        # the runner clears the pool whenever its batch drains.
        try:
            import glob as _glob

            _bytes = 0
            for _f in _glob.glob(os.path.join(self._model_path, "*.safetensors")):
                with contextlib.suppress(OSError):
                    _bytes += os.path.getsize(_f)
            _thresh = 10 * 1024**3
            self._mx_large_model = _bytes > _thresh
            logger.info(
                "VLM model ~%.1fGiB on disk, large=%s (clear buffer pool on idle %s)",
                _bytes / (1 << 30),
                self._mx_large_model,
                "ON" if self._mx_large_model else "off",
            )
        except Exception:
            logger.debug("VLM model-size probe failed", exc_info=True)

        logger.info(f"Engine loaded: {self._model_path} (vision={self._has_vision})")
        # Every request goes through the runner; a model it cannot serve fails
        # at load instead of silently taking another path.
        runner = runner_build.build_batch_runner(self, str(model_path))
        self._batch_runner = runner
        policy = settings.get("YUNSHU_GC_POLICY")
        self._gc_policy = policy
        runner.gc_guard = gc_policy.install(policy)
        # YUNSHU_GIL_SWITCH_MS is reload-class: re-read it on every model load.
        from . import gil_switch

        gil_switch.apply()

    def _resolve_estream_resident(self, model_path: Path) -> float:
        """The resident share of routed experts for this load: the setting when it is 0 (never) or a share;
        automatic (-1): the share ``memory_admission.plan_resident`` computes from the gate's own limit and estimate
        (0 unless the weights plus a prompt of YUNSHU_ESTREAM_CONTEXT_TOKENS exceed it). Cold-expert pruning
        (YUNSHU_ESTREAM_PRUNE_COVERAGE, lossy) needs the slot arenas: when it is on and the automatic share is 0, the kept
        experts load as full arenas (1.0 of the kept set); an explicit 0 (never stream) wins and prunes nothing."""
        value = float(settings.get("YUNSHU_ESTREAM_RESIDENT"))
        prune = float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE")) > 0.0
        if value >= 0:
            if prune and value == 0.0:
                logger.warning(
                    "YUNSHU_ESTREAM_PRUNE_COVERAGE ignored: YUNSHU_ESTREAM_RESIDENT=0 (never stream) keeps every expert"
                )
            return min(value, 1.0)
        if not settings.get("YUNSHU_MEMORY_ADMISSION"):
            return 1.0 if prune else 0.0
        import mlx.core as mx

        from .apc_manager import auto_memory_gb
        from .expert_stream import experts_total, layer_expert_bytes
        from .memory_admission import (
            GIB,
            MIN_CONTEXT_TOKENS,
            default_reserve_bytes,
            outside_metal_bytes,
            plan_resident,
            weights_bytes_on_disk,
        )

        total = self._memory_total_bytes()
        reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
        weights = weights_bytes_on_disk(model_path)
        apc = settings.get("YUNSHU_APC_MEMORY_GB")
        apc_gb = float(apc) if apc is not None else auto_memory_gb(total, weights)
        experts = experts_total(model_path)
        plan = plan_resident(
            getattr(self, "_config", {}) or {},
            weights_bytes=weights,
            apc_bytes=int(apc_gb * GIB),
            experts_bytes=experts,
            total_bytes=total,
            working_set=int(
                mx.device_info().get("max_recommended_working_set_size") or 0
            )
            or None,
            ceiling_gb=settings.get("YUNSHU_MAX_MEMORY_GB"),
            reserve_bytes=int(float(reserve) * GIB)
            if reserve is not None
            else default_reserve_bytes(total),
            context_tokens=int(settings.get("YUNSHU_ESTREAM_CONTEXT_TOKENS"))
            or MIN_CONTEXT_TOKENS,
            outside_bytes=outside_metal_bytes(
                weights, experts, layer_expert_bytes(model_path)
            ),
            snapshot_ckpts=not self.is_spec_model_type(
                getattr(self, "_config", {}).get("model_type")
            ),
        )
        if plan.share > 0:
            logger.warning("Expert streaming (automatic): %s", plan.describe())
        return plan.share if plan.share > 0 or not prune else 1.0

    def _preflight_memory(self, model_path: Path) -> None:
        """Refuse a load that cannot fit before touching the weights: a model whose weights
        leave no room for the OS reserve and a minimum KV only ends in swap."""
        if not settings.get("YUNSHU_MEMORY_ADMISSION"):
            return
        from .memory_admission import weights_bytes_on_disk

        plan = self._memory_plan(
            weights_bytes_on_disk(
                model_path,
                self._estream_resident,
                float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE")),
            ),
            0.0,
            model_path,
        )
        if plan.error:
            raise MemoryError(f"Cannot load {model_path.name}: {plan.error}")
        for note in plan.notes:
            logger.warning("Memory plan: %s", note)

    def _resolve_reasoning_channel_ids(self) -> None:
        """Resolve the single-token ids for Gemma-style reasoning channels.

        Gemma 4 emits reasoning as ``<|channel>thought\\n … <channel|>`` where
        ``<|channel>`` / ``<channel|>`` are SINGLE special tokens that decode to
        '' under skip_special_tokens — so the markers vanish before the string-
        based ``<think>`` reasoning machinery (and reasoning_parser) ever see
        them, and the channel text leaks into content. Capture the ids here so
        the decode path can segment on them at the TOKEN level instead.
        Returns (None, None) for models without these tokens (the common case)."""
        self._reasoning_channel_ids: tuple[int | None, int | None] = (None, None)
        self._reasoning_channel_names = ("<|channel>", "<channel|>", True)
        self._message_framing_ids: tuple[int, frozenset[int], int | None] | None = None
        # Harmony-style channel headers: (header id, channel id, message id, end id or None, label -> field)
        self._channel_framing: (
            tuple[int, int, int, int | None, dict[str, str]] | None
        ) = None
        tok = getattr(self, "_tokenizer", None)
        if tok is None:
            return

        def _single(s: str) -> int | None:
            try:
                ids = tok.encode(s, add_special_tokens=False)
            except TypeError:
                ids = tok.encode(s)
            except Exception:
                return None
            return ids[0] if ids and len(ids) == 1 else None

        open_id, close_id = _single("<|channel>"), _single("<channel|>")
        if open_id is not None and close_id is not None:
            self._reasoning_channel_ids = (open_id, close_id)
            logger.info(
                "Reasoning channel tokens resolved: open=%d close=%d (Gemma-style)",
                open_id,
                close_id,
            )
        # every other family: what the checkpoint's own tokenizer / template says (chat_profile), not a name table
        profile = self._chat_profile()
        if open_id is None and profile.reasoning_open and profile.reasoning_close:
            o, c = _single(profile.reasoning_open), _single(profile.reasoning_close)
            if o is not None and c is not None and profile.reasoning_open != "<think>":
                self._reasoning_channel_ids = (o, c)
                self._reasoning_channel_names = (
                    profile.reasoning_open,
                    profile.reasoning_close,
                    bool(profile.reasoning_label),
                )
                logger.info(
                    "Reasoning tokens from the %s: %s ... %s",
                    profile.source.get("reasoning", "checkpoint"),
                    profile.reasoning_open,
                    profile.reasoning_close,
                )
        frame = profile.frame
        if frame is not None and frame.header:
            header = _single(frame.header)
            kinds = frozenset(
                i
                for field, toks in frame.kinds.items()
                if field == "content"
                for i in (_single(t) for t in toks)
                if i is not None
            )
            tool = next(
                (
                    i
                    for i in (_single(t) for t in frame.kinds.get("tool_calls", ()))
                    if i is not None
                ),
                None,
            )
            ch, msg = _single(frame.channel or ""), _single(frame.message or "")
            if (
                header is not None
                and ch is not None
                and msg is not None
                and frame.labels
            ):
                self._channel_framing = (
                    header,
                    ch,
                    msg,
                    _single(frame.close or ""),
                    dict(frame.labels),
                )
                logger.info(
                    "Channel-framed output from the %s: %s<role>%sLABEL%s",
                    profile.source.get("frame", "checkpoint"),
                    frame.header,
                    frame.channel,
                    frame.message,
                )
            if header is not None and kinds:
                self._message_framing_ids = (header, kinds, tool)
                logger.info(
                    "Framed-message output from the %s: header %s",
                    profile.source.get("frame", "checkpoint"),
                    frame.header,
                )

    def _chat_profile(self):
        """What this checkpoint's tokenizer and chat template say about its chat format (``chat_profile``), derived once."""
        cached = self.__dict__.get("_chat_profile_cache")
        if cached is None:
            from . import chat_profile

            cached = chat_profile.derive(
                getattr(self, "_tokenizer", None), getattr(self, "_model_path", None)
            )
            self._chat_profile_cache = cached
        return cached
