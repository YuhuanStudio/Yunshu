# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/drafters/mtp_base.py + glm5_next_mtp @ 0.7.12
"""MTP-head drafter of the generic layer: the one-layer head a checkpoint ships (``num_nextn_predict_layers``).

The checkpoint's ``mtp.0.*`` tensors (``enorm`` / ``hnorm`` / ``eh_proj`` over (next-token embedding, target
hidden), one decoder block, a final norm) are what the stock loader drops (``sanitize`` skips ``mtp.``);
``MtpHead.load`` reads them from the served checkpoint, already in MLX layout and quantized per module, into
the upstream drafter named by the family's ``Traits.mtp_head`` (no family name here: the arch package
declares the drafter and the tensor renames).

The head reads the target's last-layer hidden after its final norm at every committed position (the
``LAST_HIDDEN`` tap: the layer captures it with ``return_hidden`` beside the logits it computes anyway). Per row
the drafter keeps its own cache over those positions: position ``j``'s hidden pairs with the token at ``j + 1``,
so a proposal feeds the positions committed since the last one (tokens from the row's context, the pending token
last) and drafts ``room`` tokens by chaining one-token steps (each step feeds the previous draft and the head's
own output). The chained positions are rolled back after the proposal (a cache transaction when a sub-cache
cannot trim, e.g. pooled indexer keys), so the cache only ever holds committed positions and nothing waits for
the verify. Drafts only decide how many tokens a window can commit, never which: the target verifies.
"""

from __future__ import annotations

import json
import logging
import re
import struct
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from .generic import _trimmable
from .ngram import LAST_HIDDEN, NgramDrafter

logger = logging.getLogger(__name__)

_NO_PROPOSER = object()
MAX_BLOCK = 4  # drafts per window (the head is trained for one: deeper chains reuse it autoregressively)
DEFAULT_DRAFTS = 2  # drafts per window when YUNSHU_MTP_BLOCK_SIZE is unset (upstream's runtime default block of 3)
FEED_CHUNK = 256  # positions per catch-up forward (bounds the head's activation peak after a long cool-down)
_KEY = re.compile(r"^(?P<prefix>(?:.*\.)?)mtp\.(?P<stage>\d+)\.(?P<rest>.+)$")


def _config_depth(cfg: dict) -> int:
    for src in (cfg, cfg.get("text_config") or {}):
        value = src.get("num_nextn_predict_layers")
        if value:
            return int(value)
    return 0


def detect(model_path: str) -> dict | None:
    """The checkpoint's MTP head (config depth + the ``mtp.<n>.*`` tensors in the weight index), else None.

    A DSpark checkpoint (``dspark_target_layer_ids``) has ``mtp.*`` tensors too but is a block drafter, not
    this head."""
    root = Path(model_path)
    try:
        cfg = json.loads((root / "config.json").read_text())
        index = json.loads((root / "model.safetensors.index.json").read_text())
    except (OSError, ValueError):
        return None
    if cfg.get("dspark_target_layer_ids"):
        return None
    depth = _config_depth(cfg)
    stages: dict[int, list[str]] = {}
    for key in index.get("weight_map", {}):
        m = _KEY.match(key)
        if m:
            stages.setdefault(int(m["stage"]), []).append(key)
    if not depth or not stages:
        return None
    return {
        "config": cfg,
        "depth": depth,
        "stages": sorted(stages),
        "index": index["weight_map"],
    }


def head_bytes(model_path: str, index: dict) -> int:
    """Bytes the head's ``mtp.*`` tensors take once loaded (they stay quantized as stored), from the
    safetensors headers alone."""
    root = Path(model_path)
    total = 0
    for shard in sorted({v for k, v in index.items() if _KEY.match(k)}):
        with open(root / shard, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for key, meta in header.items():
            if _KEY.match(key):
                lo, hi = meta["data_offsets"]
                total += hi - lo
    return total


def rename(
    weights: dict[str, Any], rules: tuple[tuple[str, str], ...]
) -> dict[str, Any]:
    """``<prefix>mtp.0.<rest>`` -> the drafter's parameter name: ``rest`` through the family's ordered rules."""
    out: dict[str, Any] = {}
    for key, value in weights.items():
        m = _KEY.match(key)
        if m is None:
            continue
        name = m["rest"]
        for pattern, repl in rules:
            name = re.sub(pattern, repl, name)
        out[name] = value
    return out


def drafter_text_config(cfg: dict) -> dict:
    """The drafter's ``ModelConfig`` input: the checkpoint's text config with the MTP depth set."""
    text = dict(cfg.get("text_config") or cfg)
    text.setdefault("num_nextn_predict_layers", _config_depth(cfg))
    return text


class MtpSession:
    """One row's head state: its own cache and the next position index."""

    __slots__ = ("cache", "pos")

    def __init__(self, cache: list) -> None:
        self.cache = cache
        self.pos: int | None = (
            None  # absolute position of the next fed row (set at the first feed)
        )


class MtpHead:
    """The loaded head, shared by every row (per-row state lives in ``MtpSession``).

    ``model`` is an upstream autoregressive MTP drafter (``mtp_base.AutoregressiveMTPDraftModel``): it keeps
    its cache and position on itself, so a call swaps the row's state in and out (one MLX thread, no overlap)."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def drafter(self) -> MtpDrafter:
        return MtpDrafter(self)

    @classmethod
    def load(
        cls,
        model_path: str,
        language_model: Any,
        spec: Any,
        room_bytes: int | None = None,
    ) -> MtpHead:
        import importlib

        import mlx.nn as nn
        from mlx.utils import tree_flatten

        found = detect(model_path)
        if found is None:
            raise ValueError(f"{model_path}: no MTP head tensors")
        if found["depth"] != 1 or found["stages"] != [0]:
            raise ValueError(
                f"the checkpoint's MTP head has depth {found['depth']} and stages {found['stages']}: "
                "only a one-layer head (num_nextn_predict_layers=1, mtp.0) is supported"
            )
        cfg, weight_map = found["config"], found["index"]
        need = head_bytes(model_path, weight_map)
        if room_bytes is not None and need > room_bytes:
            raise MemoryError(
                f"the MTP head needs {need / 2**30:.1f} GiB resident but only {max(room_bytes, 0) / 2**30:.1f} GiB "
                "is free under the memory reserve (it would swap): set YUNSHU_GENERIC_HEAD=off"
            )
        pkg = importlib.import_module(f"mlx_vlm.speculative.drafters.{spec.drafter}")
        draft_cfg = pkg.ModelConfig.from_dict(
            {"model_type": spec.drafter, "text_config": drafter_text_config(cfg)}
        )
        model = pkg.Model(draft_cfg)
        check = getattr(model, "validate_target_compatibility", None)
        if check is not None:
            check(language_model)

        root = Path(model_path)
        raw: dict[str, mx.array] = {}
        for shard in sorted({v for k, v in weight_map.items() if _KEY.match(k)}):
            for key, value in cast(
                dict[str, mx.array], mx.load(str(root / shard))
            ).items():
                if _KEY.match(key):
                    raw[key] = value
        mapped = model.sanitize(rename(raw, tuple(spec.rules)))
        default_mode = (cfg.get("quantization") or {}).get("mode", "affine")

        def predicate(path: str, module: Any) -> Any:
            scales = mapped.get(f"{path}.scales")
            if scales is None:
                return False
            # bits / group size are read off the stored tensors (the config's per-module table names the
            # checkpoint's layout, before the drafter fuses q_a / kv_a): packed columns over input features
            in_features = module.weight.shape[-1]
            bits = mapped[f"{path}.weight"].shape[-1] * 32 // in_features
            mode = "affine" if f"{path}.biases" in mapped else default_mode
            return {
                "bits": bits,
                "group_size": in_features // scales.shape[-1],
                "mode": mode,
            }

        nn.quantize(model, class_predicate=predicate)
        have = {
            k for k, _ in cast(list[tuple[str, Any]], tree_flatten(model.parameters()))
        }
        missing = sorted(have - set(mapped))
        extra = sorted(set(mapped) - have)
        if missing or extra:
            raise ValueError(
                f"MTP head does not match the checkpoint: missing {missing[:6]}, unexpected {extra[:6]}"
            )
        model.load_weights(list(mapped.items()))
        model.eval()
        mx.eval(model.parameters())
        model.bind(language_model)
        return cls(model)

    def new_session(self) -> MtpSession:
        return MtpSession(self.model.make_cache())

    def feed(self, sess: MtpSession, tokens: mx.array, hidden: mx.array) -> mx.array:
        """The head over positions ``tokens`` [1, T] with the target hiddens ``hidden`` [1, T, D] at the
        row's next positions; returns the head's output at the last one, [1, 1, D]."""
        m = self.model
        m._cache, m._next_position = sess.cache, sess.pos
        try:
            _, out = m._forward_tokens(tokens, hidden, mx.int32, last_only=True)
            sess.pos = m._next_position
        finally:
            m._cache, m._next_position = [], 0
        return cast(mx.array, out[:, -1:, :])

    def logits(self, hidden: mx.array) -> mx.array:
        return cast(mx.array, self.model._lm_head_fn(hidden))


def load_head(
    model_path: str, lm: Any, mtp_head: Any, room_bytes: int | None
) -> MtpHead:
    """The checkpoint's MTP head for the family's declared drafter (``arch.manifest.MtpHead``)."""
    if mtp_head is None:
        raise RuntimeError(
            "checkpoint MTP head requested (YUNSHU_GENERIC_HEAD) but this model family declares no "
            "MTP-head drafter (arch Traits.mtp_head): set YUNSHU_GENERIC_HEAD=off"
        )
    try:
        head = MtpHead.load(model_path, lm, mtp_head, room_bytes)
    except Exception as exc:
        raise RuntimeError(
            f"checkpoint MTP head requested (YUNSHU_GENERIC_HEAD) but failed to load: {exc}"
        ) from exc
    logger.info(
        "Round driver: checkpoint MTP head loaded (drafter %s)", mtp_head.drafter
    )
    return head


class MtpDrafter(NgramDrafter):
    name = mode = "mtp-head"
    lone_only = False  # the cache is the row's own: rows draft side by side
    taps = (LAST_HIDDEN,)
    window = 512  # prompt positions the head sees (its first feed); a longer prompt's older part is not read

    def __init__(self, head: MtpHead) -> None:
        super().__init__("mtp-head", proposer=_NO_PROPOSER)
        self.head = head
        from yunshu_engine import settings

        want = settings.get(
            "YUNSHU_MTP_BLOCK_SIZE"
        )  # window length incl. the pending token
        self.k = min(MAX_BLOCK, (want - 1) if want else DEFAULT_DRAFTS)
        self.sess = head.new_session()
        self.pending: list[
            mx.array
        ] = []  # hidden rows absorbed since the last proposal

    def absorb(self, hidden: Any) -> None:
        if hidden is not None and hidden.shape[0]:
            self.pending.append(hidden)

    def _rollback(self, txn: Any, steps: int) -> None:
        if txn is not None:
            txn.commit([0])
        else:
            for c in self.sess.cache:
                c.trim(steps)
        self.sess.pos = (self.sess.pos or 0) - steps

    def _propose(self, context: list[int], room: int) -> list[int]:
        if not self.pending:
            return []
        rows = (
            self.pending[0] if len(self.pending) == 1 else mx.concatenate(self.pending)
        )
        self.pending = []
        n, count = len(context), int(rows.shape[0])
        if count > n - 1:
            return []
        first = (
            n - 1 - count
        )  # position of the first absorbed row; context[j + 1] is the token paired with row j
        sess = self.sess
        if sess.pos is not None and sess.pos != first:
            # the absorbed rows are not contiguous with the cache (a cut window): start over from these rows
            self.sess = sess = self.head.new_session()
        if sess.pos is None:
            sess.pos = first
        head = self.head
        h = None
        for at in range(0, count, FEED_CHUNK):
            end = min(at + FEED_CHUNK, count)
            toks = mx.array(context[n - count + at : n - count + end], dtype=mx.int32)
            h = head.feed(sess, toks[None], rows[None, at:end])
        room = min(room, MAX_BLOCK)
        tok = mx.argmax(head.logits(cast(mx.array, h)), axis=-1)
        toks_out = [tok]
        steps = room - 1
        if steps > 0:
            from mlx_vlm.speculative.cache_state import start_speculative_cache

            txn = (
                None
                if all(_trimmable(c, steps) for c in sess.cache)
                else start_speculative_cache(sess.cache, steps)
            )
            try:
                for _ in range(steps):
                    h = head.feed(sess, tok.astype(mx.int32), cast(mx.array, h))
                    tok = mx.argmax(head.logits(h), axis=-1)
                    toks_out.append(tok)
                out = mx.concatenate(toks_out, axis=1)
                mx.eval(out)
            except BaseException:
                if txn is not None:
                    txn.abort()
                self.sess = (
                    head.new_session()
                )  # a half-run chain leaves the row's cache unusable
                raise
            self._rollback(txn, steps)
        else:
            out = tok
        return [int(t) for t in cast(list, out[0].tolist())]
