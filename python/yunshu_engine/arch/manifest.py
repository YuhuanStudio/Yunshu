"""Capability manifest schema: what an architecture supports, as data.

``MANIFEST`` of an arch package maps every ``Feature`` to a ``Support``. An unsupported feature must say why;
a supported one may carry a detail (formats, limits). ``validate`` is the schema check; docs and the path matrix
are meant to be generated from manifests, and ``caps_view`` derives the driver's ``LayerCaps`` booleans.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import cast


class Feature(StrEnum):
    SPEC_MTP = "spec_mtp"  # checkpoint MTP head drafts
    SPEC_DFLASH = "spec_dflash"  # external DFlash drafter
    SPEC_NGRAM = "spec_ngram"  # head-less row drafters (n-gram, draft LM, assistant)
    COPY_DRAFT = "copy_draft"  # prompt-copy windows (blocks/copy_draft.py) in place of the model's draft for a round
    KV_INT8 = "kv_int8"  # int8 KV precision on the round driver
    SPLIT_INVARIANT_PREFILL = (
        "split_invariant_prefill"  # span plan is a function of the prompt alone
    )
    # a prompt cut anywhere on the 64 grid gives the same bits (a split plan can be installed and still not do so)
    CUTS_CHANGE_NO_BIT = "cuts_change_no_bit"
    REPLAY_SLOTS = "replay_slots"  # prompt-tail replay capture / restore
    SLOT_DECODE = "slot_decode"  # decode over shared slot buffers
    LAZY_HEAD = "lazy_head"  # the head runs on window rows only
    IDENTITY_LOGITS = "identity_logits"  # the layer returns logits, not hidden rows
    PER_TOKEN_ROWS = "per_token_rows"  # prefill returns one hidden row per token
    FN_TRACE = "fn_trace"  # Flash-Next span / step telemetry
    ROW_ADAPTERS = (
        "row_adapters"  # a row may carry its own LoRA adapter (one model call per row)
    )
    UPSTREAM_ROWS = "upstream_rows"  # rows run the model's own upstream forward (layer-major streamed pass, inline checkpoints)


class Block(StrEnum):
    """Shared optimized blocks (``yunshu_engine/blocks``, kernels): every arch picks them by structure, so a block
    engaged by one arch only is an outlier the engagement report flags (``outliers``)."""

    LANE_MATMUL = (
        "lane_matmul"  # row-invariant quantized projections (blocks/linear.py)
    )
    FUSED_SWIGLU_XSUM = (
        "fused_swiglu_xsum"  # fused SwiGLU + activation row-sum verify kernels
    )
    ATTN_PREP = "attn_prep"  # fused QKV norm / rope / cache-write prep
    INT8_KV = "int8_kv"  # int8 KV buffers (kernels/int8_kv.py)
    SLOT_KV = "slot_kv"  # slot-buffer ragged KV (blocks/kv.py)
    FUSED_HEADS = "fused_heads"  # lazy window-row head
    ROUTED_MOE = "routed_moe"  # routed experts block (blocks/mlp.py)
    GDN_ROWS = (
        "gdn_rows"  # per-row-window gated-delta recurrence (blocks/gdn_window.py)
    )


@dataclass(frozen=True)
class Support:
    supported: bool
    detail: str = ""  # e.g. formats or limits when supported
    reason: str = ""  # required when not supported


@dataclass(frozen=True)
class CheckpointAliases:
    """Ordered checkpoint-name rewrites an arch applies before its upstream sanitize (data, not code).

    ``rules`` are (regex, replacement) pairs applied in order with ``re.sub`` to every tensor name of a
    checkpoint whose ``model_type`` the arch serves. Prior art: vLLM ``WeightsMapper`` (``orig_to_new_prefix``
    / ``orig_to_new_substr`` / ``orig_to_new_regex``, declared on the model class) and HF transformers
    ``key_mapping`` / ``_checkpoint_conversion_mapping``. A rule that matches nothing is a no-op, so a rule set
    retires itself once the upstream layout already matches.
    """

    rules: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PrefillOnlyCaches:
    """Sub-cache slots of a layer's ``CacheList`` that only prefill reads (data, not code).

    ``slots`` index ``CacheList.caches`` (negative counts from the end). Decode never reads them, so the
    round driver's generic layer releases their arrays when a row's prefill ends, keeps them out of APC
    snapshots, and stops growing them once the memory budget is gone (the model then re-expands from the
    compact cache, its own fallback). Prior art: vLLM ``mla_attention.py`` keeps one latent entry per token
    (:27) and expands it to per-head K/V only inside the prefill forward (``forward_mha`` :2246, ``kv_b_proj``
    :2269), decoding absorbed on the latent (``forward_mqa`` :2319); SGLang ``MLATokenToKVPool``
    (memory_pool.py:4860) stores the latent only.
    """

    slots: tuple[int, ...] = ()


@dataclass(frozen=True)
class MtpHead:
    """The one-layer MTP head a family's checkpoint ships, drafted by the round driver's generic layer (data).

    ``drafter`` names the upstream mlx-vlm drafter package (``mlx_vlm.speculative.drafters.<drafter>``, its
    ``Model`` / ``ModelConfig``); ``rules`` rename the checkpoint's ``mtp.<n>.<rest>`` tensor names (``rest``)
    to that drafter's parameter names, applied in order with ``re.sub``. The stock loader drops ``mtp.*``, so
    the engine reads them from the served checkpoint itself (``round_driver/mtp_head.py``).
    """

    drafter: str
    rules: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Family:
    """A tuned family as the console names it (data, not code): the display ``name`` and the checkpoint shapes that are
    its first tier. ``first_tier`` holds ``(text_config key, value)`` pair tuples, a checkpoint matching all pairs of any
    one tuple is first tier; the empty tuple matches every checkpoint of the family."""

    name: str
    first_tier: tuple[tuple[tuple[str, object], ...], ...] = ()

    def is_first_tier(self, text_config: dict) -> bool:
        return any(
            all(text_config.get(key) == value for key, value in shape)
            for shape in self.first_tier
        )


@dataclass(frozen=True)
class ApcCapacity:
    """A family's measured APC resident size for one model shape (data, not code).

    ``match`` are text_config (key, value) pairs that select this calibration; the family is the arch package that
    declares the table. The resident size of a checkpoint is ``fixed_bytes + tokens * per_token_bytes``; the APC
    gate admits a prompt when ``size * margin`` fits the RAM budget (``margin`` covers history growth).
    """

    match: tuple[tuple[str, object], ...]
    fixed_bytes: int
    per_token_bytes: int
    margin: float
    calibrated_from: str


@dataclass(frozen=True)
class Traits:
    """Per-model_type behaviour the engine asks the registry for (data, not code).

    ``chat_encoder`` is a module inside the arch package that declares the Traits (``registry.chat_encoder``
    resolves it) whose ``install(tokenizer, processor)`` replaces the checkpoint chat template; ``adapt_messages`` False skips the generic message adapter (the encoder owns it);
    ``thinking_default`` is the reasoning default when the request does not set one (None: the template's own);
    ``name_hints`` are model-name substrings that also select these traits; ``assistant_setting`` names the setting
    that selects the family's assistant drafter; ``mtp_head`` declares the checkpoint's own MTP head drafter
    (``YUNSHU_GENERIC_HEAD``); ``joint_head`` marks a backbone the Clef joint schema head is defined on;
    ``embedding_instruction`` is the instruction prefix an embedding family's queries take ("" = none);
    ``prefill_step`` is the family's prompt tokens per prefill forward, also its APC checkpoint grid (0 = the caller's default);
    ``draft_block_offset`` makes drafts per round max(0, (block or 2) - offset) (None = the family sets none);
    ``frame_time_pattern`` is the wording the family's own processor gives a frame's time in a clip, and
    ``frame_time_after`` says whether it writes it after the frame's picture instead of before (the default is the
    Gemma 4 ``mm:ss `` rule before the picture, which a family with no rule of its own also falls back to);
    ``video_as_frames``: the chat template refuses a video part and takes one picture per frame, whatever the
    processor could do with a whole video.
    """

    chat_encoder: str = ""
    adapt_messages: bool = True
    thinking_default: bool | None = None
    name_hints: tuple[str, ...] = ()
    assistant_setting: str = (
        ""  # the setting that names this family's assistant drafter ("" = none)
    )
    mtp_head: MtpHead | None = None
    joint_head: bool = False
    embedding_instruction: str = ""
    prefill_step: int = 0
    draft_block_offset: int | None = None
    prefill_chunk: int = 0  # prompt tokens per prefill atom of the generic layer's driver (0 = the driver's own); a model that builds a dense per-chunk x context bias (Inkling) bounds its prefill peak with it
    frame_time_pattern: str = "{mm:02d}:{ss:02d} "  # how a family says when one of a clip's frames was, in its processor's own words
    frame_time_after: bool = False  # the family writes that wording after the frame's picture, not before (GLM-5)
    video_as_frames: bool = False
    video_with_sound: bool = (
        False  # the model hears a video's sound, second by second beside its pictures
    )


class LoadHooks:
    """Family install points the VLM engine calls at load / build time (defaults: nothing to do).

    An arch package declares ``LOAD_HOOKS`` (a ``LoadHooks`` subclass; the engine makes one instance per loaded
    model, so a hook may keep load-time state) and the engine asks ``registry.load_hooks(config)`` instead of
    branching on a family. ``own_forward`` marks a family whose layer is its own packed forward, so the shared
    Qwen3.5 lane / ragged-KV / preempt installs do not apply.
    """

    own_forward: bool = False
    # set by serving_kernels.install: the label ``install_split_prefill`` returned (None: split-invariant prefill not engaged)
    split_label: str | None = None
    row_exact_verify: bool = (
        False  # dense positions verify row-exact through the shared seam
    )
    kv_format: str | None = (
        None  # a KV format the family forces (None: the user's precision)
    )
    # the Metal command-buffer op cap the family wants (None: MLX's own); YUNSHU_MLX_MAX_OPS_PER_BUFFER overrides it
    max_ops_per_buffer: int | None = None

    @property
    def family(self) -> str:
        """The arch package name (``qwen35``, ``qwen4``, ...): the key of this family's per-family kernel state (kernels/scope.py)."""
        parts = type(self).__module__.split(".")
        return (
            parts[2]
            if parts[:2] == ["yunshu_engine", "arch"] and parts[2] != "manifest"
            else "generic"
        )

    def before_load(self, config: dict) -> None:
        """Before any weight is read and before the first Metal command."""

    def extend_context(self, config: dict, factor: float) -> dict | None:
        """YUNSHU_YARN_FACTOR: declare a context extension in ``config`` before the model is built (returns what it
        declared). A family without it refuses by name: a silently native long-context run is worse than no load."""
        if factor == 1:
            return None
        raise ValueError(
            f"YUNSHU_YARN_FACTOR={factor:g}: the {self.family} family has no context extension"
        )

    def loader_config(self, config: dict) -> dict:
        """The config ``mlx_vlm.utils.get_model_and_args`` reads to pick the model package (default: as is)."""
        return config

    def tokenizer_dir(self, model_path, *, config: dict | None = None):
        """The directory the stock tokenizer loader reads for this checkpoint (default: the checkpoint itself). A family whose
        checkpoint ships a tokenizer only as remote code returns a directory with a plain fast tokenizer."""
        return model_path

    def check_weights(self, config: dict, weights: dict) -> None:
        """After the files are read, before any tensor is dropped: refuse a checkpoint that disagrees with its config."""

    def collect_weights(self, weights: dict, external_ple: bool) -> dict:
        """After the files are read: record or drop checkpoint tensors; returns the weights to continue with."""
        return weights

    def install_kernels(self) -> None:
        """Before the model object exists: patch the upstream classes the family's kernels replace.

        Subclasses call ``super().install_kernels()`` first: the shared Qwen3.5 verify seam learns whether this
        family's dense positions verify row-exact (spec on == spec off)."""
        from yunshu_engine.kernels.omlx import verify_sdpa_split

        verify_sdpa_split.set_model_row_exact(self.row_exact_verify, family=self.family)
        self.register_shared_providers()

    def adapt_dflash_drafter(self, drafter, directory):
        """The loaded drafter in the shape the family's draft path reads (another generation of the format)."""
        return drafter

    def stock_layout_paths(self, lm) -> tuple[str, ...]:
        """Path parts of the projections a kernel of the family reads in the stock quantized layout: not converted to lanes."""
        return ()

    def register_shared_providers(self) -> None:
        """The row-exact quantized projection the shared blocks call. Also reached by the text-only load, which
        never runs install_kernels: a quantized dense model would otherwise hit the fail-loud getter."""
        from yunshu_engine.blocks import linear as shared_linear
        from yunshu_engine.kernels.omlx import row_exact_qmv

        # blocks/linear.py (REF-GUARD-ARCH; kernels/window_rows reads the same registration): the row-exact projection is a family kernel;
        # registered here so every family's hooks reach it through super() before any shared call
        shared_linear.register_quantized_linear(row_exact_qmv.quantized_linear)
        shared_linear.register_quantized_supported(row_exact_qmv.row_supported)
        # blocks/mlp.py: the SwiGLU the shared dense MLP block calls (the same function it imported before)
        from yunshu_engine.blocks import mlp as shared_mlp

        def swiglu(gate, up):
            # imported at the first call: a text load of a family that never runs the packed dense MLP
            # must not depend on this module
            from mlx_vlm.models.qwen3_5.language import swiglu as stock

            return stock(gate, up)

        shared_mlp.register_swiglu(swiglu)

    def configure_mtp_lane(self, lm, drafter, kernels: dict, tokenizer) -> None:
        """The MTP drafter's lane setup (copy-row budget, fused residual+norm layers); default: none."""
        return None

    def draft_full_readout(self, lm):
        """The full-vocabulary argmax of a head input, for a drafter whose own readout is not the target head's
        (the reduced draft vocabulary falls back to it); default: the drafter's own."""
        return None

    def configure_serving(
        self, lm, drafter, block: int | None
    ) -> tuple[dict | None, int | None]:
        """An own-forward family's served-kernel setup: ``(kernels, block)`` (the shared Qwen3.5 installs skip it)."""
        return None, block

    def prefill_window_layers(self, lm) -> int | None:
        """How many leading decoder layers the bounded prompt-span window (kernels/prefill_window.py) covers; None = all.  A family
        whose last layers feed only the logits (KV-shared layers: no cache of their own) declares the layers before them, because a
        prompt span that returns no logits never computes those, and forcing their outputs would make that dead work live."""
        return None

    def install_split_prefill(self, lm) -> str | None:
        """The family's side of split-invariant prefill (a prompt row never runs on the decode forward, so a
        cache-on prompt tail equals a cold prefill): install it on ``lm`` and return its label for the kernel
        report, or None when the family has no such path (the shared prefill kernels then stay unsplit)."""
        return None

    def prepare_weights(self, model, weights: dict, prepare) -> dict:
        """The sanitize / remap step (``prepare(weights)`` is the generic one)."""
        return cast(dict, prepare(weights))

    def after_load(self, model) -> None:
        """After ``load_weights``."""

    def forget(self, model) -> None:
        """When the engine stops."""

    def fingerprint_extra(self) -> dict:
        """Entries the APC checkpoint fingerprint must include."""
        return {}

    def wants_round_driver(self, lm) -> bool:
        """True when the family's layer serves this language model on the round driver unconditionally."""
        return False

    def exact_speculative_verifier(self, lm=None) -> object:
        """The family's exact speculative verifier: the row-invariant verify ops a packed decode batch runs.
        None when the family has none."""
        return None

    def load_draft_head(self, config: dict, model_path):
        """The family's native MTP draft head loaded from ``model_path`` (None: not this family's mechanism)."""
        return None

    def prepare_dflash_drafter(self, drafter, lm, bits: int) -> None:
        """Make an external DFlash drafter ready to serve this target (quantize, stack projections, install the
        context window); a family with no DFlash drafter does nothing."""

    def configure_dflash_serving(self, lm, drafter, kernels: dict) -> None:
        """After the kernels are installed: choose the DFlash copy / fast-tree plan and record it in ``kernels``."""

    def workspace_per_context_cap(self) -> tuple[int, int] | None:
        """``(bytes per context token, from this many context tokens)`` a prefill chunk's workspace is known not to exceed at long context
        (the admission probe fits at short contexts, below where a family's long-context bounds start), or None: the probe's own fit."""
        return None

    def prepare_tables(self, model) -> int:
        """Rearrange resident lookup tables for the family's serving path at load, drafter or not (a lookup that
        would otherwise sync the host mid-graph); returns how many tables were prepared."""
        return 0

    def warm(self, model) -> int:
        """Build, at load, state the family's kernels would otherwise build on the first request (so the
        post-load memory baseline already holds it); returns how many objects were built."""
        return 0

    def release(self) -> None:
        """Drop load-time state the build no longer needs."""

    def ple_from_files(self, config: dict, model_path) -> bool:
        """Switch ``config`` to reading the family's big embedding table from the checkpoint files (True when
        the loader must skip those tensors, see ``is_external_tensor``)."""
        return False

    def is_external_tensor(self, key: str) -> bool:
        """True for a checkpoint tensor the loader leaves on disk (see ``ple_from_files``)."""
        return False

    def install_parallel_reads(self, threads: int) -> None:
        """Read the external tensors with ``threads`` workers (0 restores the upstream reader)."""

    def external_bytes_read(self, model_path) -> int:
        """Bytes of the checkpoint the loader leaves on disk (the load-time memory plan does not count them)."""
        return 0

    def ane_ffn_targets(self) -> tuple[type, ...]:
        """The dense MLP classes the Neural Engine FFN split patches (none: the GPU runs the FFN alone)."""
        return ()


def yes(detail: str = "") -> Support:
    return Support(True, detail)


def no(reason: str) -> Support:
    return Support(False, reason=reason)


def validate(name: str, manifest: dict[Feature, Support]) -> list[str]:
    """Schema problems of one manifest (empty when valid): every feature declared, no unknown key, a reason on
    every unsupported feature, no reason on a supported one."""
    problems: list[str] = []
    for f in Feature:
        if f not in manifest:
            problems.append(f"{name}: feature {f.value} not declared")
    for k, v in manifest.items():
        if not isinstance(k, Feature):
            problems.append(f"{name}: unknown key {k!r}")
        elif not isinstance(v, Support):
            problems.append(f"{name}: {k.value} is not a Support")
        elif not v.supported and not v.reason.strip():
            problems.append(f"{name}: {k.value} unsupported without a reason")
        elif v.supported and v.reason:
            problems.append(f"{name}: {k.value} supported but carries a reason")
    return problems


def caps_view(manifest: dict[Feature, Support]) -> dict[str, bool]:
    """The ``LayerCaps`` fields a manifest implies (field name -> value)."""
    return {
        "split_invariant": manifest[Feature.SPLIT_INVARIANT_PREFILL].supported,
        "exact_cuts": manifest[Feature.CUTS_CHANGE_NO_BIT].supported,
        "replay": manifest[Feature.REPLAY_SLOTS].supported,
        "ngram": manifest[Feature.SPEC_NGRAM].supported,
        "lazy_head": manifest[Feature.LAZY_HEAD].supported,
        "slot_decode": manifest[Feature.SLOT_DECODE].supported,
        "identity_logits": manifest[Feature.IDENTITY_LOGITS].supported,
        "per_token_rows": manifest[Feature.PER_TOKEN_ROWS].supported,
        "fn_trace": manifest[Feature.FN_TRACE].supported,
        "kv_int8": manifest[Feature.KV_INT8].supported,
        "row_adapters": manifest[Feature.ROW_ADAPTERS].supported,
        "upstream_rows": manifest[Feature.UPSTREAM_ROWS].supported,
    }


def validate_blocks(name: str, blocks: dict[Block, Support]) -> list[str]:
    """Same schema rules as ``validate`` for the block declarations."""
    problems: list[str] = []
    for b in Block:
        if b not in blocks:
            problems.append(f"{name}: block {b.value} not declared")
    for k, v in blocks.items():
        if not isinstance(k, Block):
            problems.append(f"{name}: unknown block key {k!r}")
        elif not v.supported and not v.reason.strip():
            problems.append(f"{name}: block {k.value} not engaged without a reason")
        elif v.supported and v.reason:
            problems.append(f"{name}: block {k.value} engaged but carries a reason")
    return problems


def engagement(per_arch: dict[str, dict[Block, Support]]) -> dict[Block, list[str]]:
    """Per block, the archs that engage it (sorted)."""
    return {b: sorted(a for a, m in per_arch.items() if m[b].supported) for b in Block}


def outliers(per_arch: dict[str, dict[Block, Support]]) -> list[Block]:
    """Blocks engaged by exactly one arch while others exist: a model-specific optimization."""
    if len(per_arch) < 2:
        return []
    return [b for b, archs in engagement(per_arch).items() if len(archs) == 1]


def report(per_arch: dict[str, dict[Block, Support]]) -> str:
    """Markdown table of the engagement matrix plus the outlier list (generated from the manifests)."""
    names = sorted(per_arch)
    lines = ["| block | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for b in Block:
        cells = [("yes" if per_arch[n][b].supported else "no") for n in names]
        lines.append(f"| {b.value} | " + " | ".join(cells) + " |")
    out = outliers(per_arch)
    lines.append("")
    lines.append(
        "outliers (one arch only): " + (", ".join(b.value for b in out) or "none")
    )
    return "\n".join(lines)
