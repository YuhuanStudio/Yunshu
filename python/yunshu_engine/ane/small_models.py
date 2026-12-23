# Original Yunshu code (no upstream).
"""Small embedding / rerank models on the native ANE (no Core ML): XLM-R cross-encoders and Qwen3-0.6B embedder / reranker.

Several sequences are packed into one fixed-length call (``plan_calls``) so one pass over the weights serves many sequences
(the weight bytes streamed per call decide the cost to a GPU decode running beside it). Everything numeric that is not a
big matmul (embedding lookup, the first LayerNorm, the final norm, the pooling and the classifier head) runs on the CPU in
fp32. fp16 on the device: lossy against the GPU path, so it is a placement option, never a default.

``UnavailableError`` is the typed refusal: no native runtime, a program the device compiler rejects, a model it cannot express.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

BUCKETS = (128, 256, 512)


class UnavailableError(RuntimeError):
    """The native ANE path cannot serve this model here (reason in the message)."""


# ── packing (pure) ────────────────────────────────────────────────────────────


def plan_calls(
    lengths: Sequence[int], buckets: Sequence[int] = BUCKETS
) -> list[tuple[int, list[int]]]:
    """Group sequence indices into calls: [(bucket T, [indices])]. First-fit decreasing into the largest bucket, then each
    group is run in the smallest bucket that holds it. A sequence longer than the largest bucket is an error."""
    top = max(buckets)
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    if order and lengths[order[0]] > top:
        raise ValueError(
            f"sequence of {lengths[order[0]]} tokens exceeds the largest bucket {top}"
        )
    groups: list[list[int]] = []
    used: list[int] = []
    for i in order:
        for g, u in enumerate(used):
            if u + lengths[i] <= top:
                groups[g].append(i)
                used[g] += lengths[i]
                break
        else:
            groups.append([i])
            used.append(lengths[i])
    return [
        (min(b for b in buckets if b >= u), sorted(g))
        for g, u in zip(groups, used, strict=True)
    ]


def block_mask(lengths: list[int], tokens: int, causal: bool) -> np.ndarray:
    """Additive [T, T] mask for packed sequences (bidirectional or causal inside a block, nothing across blocks)."""
    from .qwen3_program import packed_causal_mask

    if causal:
        return packed_causal_mask(lengths, tokens)
    m = np.full((tokens, tokens), -1e4, np.float32)
    o = 0
    for n in lengths:
        m[o : o + n, o : o + n] = 0.0
        o += n
    for i in range(o, tokens):
        m[i, i] = 0.0
    return m


def dequant_affine(
    w: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    bits: int = 8,
    group: int = 64,
) -> np.ndarray:
    """MLX affine quantisation: ``w`` uint32 [out, in*bits/32] holds the codes little-endian; value = code*scale + bias per group."""
    if bits != 8:
        raise ValueError("only 8-bit affine weights are read here")
    codes = (
        np.ascontiguousarray(w)
        .view(np.uint8)
        .reshape(w.shape[0], -1)
        .astype(np.float32)
    )
    out, n = codes.shape
    g = codes.reshape(out, n // group, group)
    return (
        g * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    ).reshape(out, n)


def _bf16(a: np.ndarray) -> np.ndarray:
    """bfloat16 held as uint16 to float32."""
    return (np.ascontiguousarray(a).astype(np.uint32) << 16).view(np.float32)


# ── checkpoints ───────────────────────────────────────────────────────────────


class _SafeTensors:
    """Minimal safetensors reader (numpy only: bfloat16 and the MLX uint32 codes come back as raw arrays)."""

    _DT = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
        "U32": np.uint32,
        "I64": np.int64,
        "U8": np.uint8,
    }

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            self.meta = json.loads(fh.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self):
        return [k for k in self.meta if k != "__metadata__"]

    def __iter__(self):
        return iter(self.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        m = self.meta[name]
        a, b = m["data_offsets"]
        raw = np.asarray(self.mm[self.base + a : self.base + b])
        arr = raw.view(self._DT[m["dtype"]]).reshape(m["shape"])
        return _bf16(arr) if m["dtype"] == "BF16" else arr


def _safetensors(path: Path) -> _SafeTensors:
    files = sorted(path.glob("model*.safetensors"))
    if len(files) != 1:
        raise UnavailableError(f"expected one model.safetensors in {path}")
    return _SafeTensors(files[0])


def _tensor(f, name: str) -> np.ndarray:
    t = f.get_tensor(name)
    return cast(np.ndarray, t if t.dtype == np.uint32 else t.astype(np.float32))


def _dense(f, prefix: str, quant: bool) -> np.ndarray:
    if not quant:
        return _tensor(f, prefix + ".weight")
    return dequant_affine(
        _tensor(f, prefix + ".weight"),
        _tensor(f, prefix + ".scales"),
        _tensor(f, prefix + ".biases"),
    )


@dataclass
class EncoderCheckpoint:
    layers: list
    word: np.ndarray
    pos: np.ndarray
    ln_g: np.ndarray
    ln_b: np.ndarray
    type0: np.ndarray
    head: dict | None
    heads: int
    eps: float
    pos_offset: int


def load_xlmr(path: str | Path) -> EncoderCheckpoint:
    """bge-reranker-base (fp32) or bge-reranker-v2-m3 (MLX affine 8-bit): XLM-R encoder + classification head."""
    from .encoder_program import LayerWeights

    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    quant = "quantization" in cfg
    f = _safetensors(path)
    names = set(f.keys())
    pre = next(
        (q for q in ("roberta.", "bert.") if any(n.startswith(q) for n in names)), ""
    )
    layers = []
    for i in range(cfg["num_hidden_layers"]):
        p = f"{pre}encoder.layer.{i}."
        v = lambda n: _tensor(f, p + n)  # noqa: E731
        d = lambda n: _dense(f, p + n, quant)  # noqa: E731
        layers.append(
            LayerWeights(
                v("attention.output.LayerNorm.weight"), v("attention.output.LayerNorm.bias"),
                d("attention.self.query"), v("attention.self.query.bias"),
                d("attention.self.key"), v("attention.self.key.bias"),
                d("attention.self.value"), v("attention.self.value.bias"),
                d("attention.output.dense"), v("attention.output.dense.bias"),
                v("output.LayerNorm.weight"), v("output.LayerNorm.bias"),
                d("intermediate.dense"), v("intermediate.dense.bias"),
                d("output.dense"), v("output.dense.bias"),
            )
        )  # fmt: skip
    e = pre + "embeddings."
    head = None  # an embedding checkpoint has no classification head
    if "classifier.out_proj.weight" in names:
        head = {
            "dense_w": _dense(f, "classifier.dense", quant),
            "dense_b": _tensor(f, "classifier.dense.bias"),
            "out_w": _dense(f, "classifier.out_proj", quant),
            "out_b": _tensor(f, "classifier.out_proj.bias"),
        }
    roberta = cfg.get("model_type") in ("roberta", "xlm-roberta")
    return EncoderCheckpoint(
        layers,
        _dense(f, e + "word_embeddings", quant).astype(np.float16),
        _dense(f, e + "position_embeddings", quant),
        _tensor(f, e + "LayerNorm.weight"),
        _tensor(f, e + "LayerNorm.bias"),
        _dense(f, e + "token_type_embeddings", quant)[0],
        head,
        cfg["num_attention_heads"],
        float(cfg["layer_norm_eps"]),
        int(cfg["pad_token_id"]) + 1 if roberta else 0,
    )


def encoder_inputs(ck: EncoderCheckpoint, ids: list[int]) -> np.ndarray:
    """Embeddings of one sequence [n, C]: word + position (XLM-R positions start after the padding index) + token-type row 0,
    then the embedding LayerNorm."""
    n = len(ids)
    x = (
        ck.word[np.asarray(ids)].astype(np.float32)
        + ck.pos[np.arange(n) + ck.pos_offset]
        + ck.type0
    )
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return cast(np.ndarray, (x - m) / np.sqrt(v + ck.eps) * ck.ln_g + ck.ln_b)


def xlmr_score(ck: EncoderCheckpoint, cls: np.ndarray) -> float:
    assert ck.head is not None, "an embedding checkpoint has no classification head"
    h = np.tanh(cls @ ck.head["dense_w"].T + ck.head["dense_b"])
    return float((h @ ck.head["out_w"].T + ck.head["out_b"])[0, 0])


def xlmr_reference(ck: EncoderCheckpoint, ids: list[int]) -> float:
    """fp32 numpy score of one pair (exact erf-GELU, no packing): the host-side check of the device path."""
    import math

    t = len(ids)
    x = encoder_inputs(ck, ids)
    c = x.shape[1]
    d = c // ck.heads

    def ln(v, g, b):
        m = v.mean(-1, keepdims=True)
        s = ((v - m) ** 2).mean(-1, keepdims=True)
        return (v - m) / np.sqrt(s + ck.eps) * g + b

    erf = np.vectorize(math.erf)
    for lw in ck.layers:
        sp = lambda a: a.reshape(t, ck.heads, d).transpose(1, 0, 2)  # noqa: E731
        s = (
            sp(x @ lw.wq.T + lw.bq)
            @ sp(x @ lw.wk.T + lw.bk).transpose(0, 2, 1)
            / np.sqrt(d)
        )
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = (s @ sp(x @ lw.wv.T + lw.bv)).transpose(1, 0, 2).reshape(
            t, c
        ) @ lw.wo.T + lw.bo
        x = ln(x + o, lw.ln1_g, lw.ln1_b)
        h = x @ lw.w1.T + lw.b1
        x = ln(
            x + (0.5 * h * (1 + erf(h / math.sqrt(2)))) @ lw.w2.T + lw.b2,
            lw.ln2_g,
            lw.ln2_b,
        )
    return xlmr_score(ck, x[0:1])


# ── device sessions ───────────────────────────────────────────────────────────


class Stack:
    """Layer groups compiled as separate native programs of one bucket, run one after the other on [C, T] fp16 surfaces."""

    def __init__(self, sessions: list, n_inputs: int):
        self.sessions, self.n_inputs = sessions, n_inputs
        self.run_ms: list[float] = []

    def run(self, side: list[np.ndarray], x: np.ndarray) -> np.ndarray:
        """``side`` are the per-call inputs before x (mask, cos, sin); returns y [C, T] float32."""
        cur = x.astype(np.float16)
        for s in self.sessions:
            for i, v in enumerate(side):
                s.copy_input(v.astype(np.float16), i)
            s.copy_input(cur, len(side))
            ms = s.run()
            if ms is None:
                raise UnavailableError(f"native ANE eval failed: {s.reason}")
            self.run_ms.append(ms)
            cur = s.copy_output()
        if not np.isfinite(cur).all():
            raise UnavailableError("non-finite device output")
        return cur.astype(np.float32)

    def close(self) -> None:
        for s in self.sessions:
            s.close()


def _compile(builder, groups, shapes, out_shape, cache: Path) -> Stack:
    from .native import NativeSession

    sessions: list[Any] = []
    for g in groups:
        mil, blob = builder(g)
        s, why = NativeSession.try_create(mil, blob, shapes, out_shape, cache)
        if s is None:
            for t in sessions:
                t.close()
            raise UnavailableError(f"native ANE compile failed: {why}")
        sessions.append(s)
    return Stack(sessions, len(shapes))


def split_layers(n: int, per_program: int) -> list[range]:
    return [range(i, min(n, i + per_program)) for i in range(0, n, per_program)]


class EncoderReranker:
    """bge-reranker (XLM-R) on the native ANE: pairs packed into fixed buckets, scores equal the checkpoint's logits."""

    def __init__(
        self,
        path: str | Path,
        cache: Path,
        *,
        per_program: int | None = None,
        pre_scale: float = 1.0,
        buckets=BUCKETS,
    ):
        from tokenizers import Tokenizer

        self.path, self.cache = Path(path), Path(cache)
        self.ck = load_xlmr(self.path)
        self.channels, self.n_layers = (
            self.ck.layers[0].wq.shape[1],
            len(self.ck.layers),
        )
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.buckets, self.per_program, self.pre_scale = (
            tuple(buckets),
            per_program or self.n_layers,
            pre_scale,
        )
        self.stacks: dict[int, Stack] = {}

    def stack(self, t: int) -> Stack:
        if t not in self.stacks:
            from .encoder_program import encoder_program

            c = self.channels
            groups = split_layers(self.n_layers, self.per_program)
            self.stacks[t] = _compile(
                lambda g: encoder_program(
                    [self.ck.layers[i] for i in g], t, self.ck.heads, pre_ln=False, eps=self.ck.eps,
                    pre_scale=self.pre_scale, masked=True,
                ),
                groups, [(t, t), (c, t)], (c, t), self.cache,
            )  # fmt: skip
        return self.stacks[t]

    def warm(self) -> None:
        """Compile every bucket now (a few seconds each) and drop the host copy of the layer weights: the programs hold them."""
        for t in self.buckets:
            self.stack(t)
        self.ck.layers = []

    def encode(self, query: str, docs: list[str]) -> list[list[int]]:
        return self.encode_pairs([(query, d) for d in docs])

    def encode_pairs(self, pairs: list[tuple[str, str]]) -> list[list[int]]:
        top = max(self.buckets)
        out = []
        for q, d in pairs:
            ids = self.tok.encode(q, d).ids
            if len(ids) > top:  # keep <s> ... </s>, cut the document tail
                ids = ids[: top - 1] + ids[-1:]
            out.append(ids)
        return out

    def score_ids(self, ids: list[list[int]]) -> list[float]:
        scores = [0.0] * len(ids)
        for t, grp in plan_calls([len(i) for i in ids], self.buckets):
            c = self.channels
            x = np.zeros((t, c), np.float32)
            lens, o = [], 0
            for i in grp:
                n = len(ids[i])
                x[o : o + n] = encoder_inputs(self.ck, ids[i])
                lens.append(n)
                o += n
            y = (
                self.stack(t)
                .run([block_mask(lens, t, causal=False)], np.ascontiguousarray(x.T))
                .T
            )
            o = 0
            for i, n in zip(grp, lens, strict=True):
                scores[i] = xlmr_score(self.ck, y[o : o + 1])
                o += n
        return scores

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        return self.score_ids(self.encode(query, docs))

    def close(self) -> None:
        for s in self.stacks.values():
            s.close()


class EncoderEmbedder(EncoderReranker):
    """BERT / XLM-R sentence encoder on the native ANE: CLS or mean pooling (from the checkpoint's sentence-transformers config), L2-normalised."""

    def __init__(self, path: str | Path, cache: Path, *, pooling: str = "MEAN", **kw):
        if pooling not in ("MEAN", "CLS"):
            raise UnavailableError(
                f"pooling {pooling!r} has no native program (MEAN and CLS only)"
            )
        super().__init__(path, cache, **kw)
        self.pooling = pooling

    def encode_texts(self, texts: list[str]) -> list[list[int]]:
        top = max(self.buckets)
        out = []
        for t in texts:
            ids = self.tok.encode(t).ids
            out.append(ids if len(ids) <= top else ids[: top - 1] + ids[-1:])
        return out

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ids = self.encode_texts(texts)
        out = np.zeros((len(ids), self.channels), np.float32)
        for t, grp in plan_calls([len(i) for i in ids], self.buckets):
            x = np.zeros((t, self.channels), np.float32)
            lens, o = [], 0
            for i in grp:
                n = len(ids[i])
                x[o : o + n] = encoder_inputs(self.ck, ids[i])
                lens.append(n)
                o += n
            y = self.stack(t).run(
                [block_mask(lens, t, causal=False)], np.ascontiguousarray(x.T)
            )
            o = 0
            for i, n in zip(grp, lens, strict=True):
                out[i] = (
                    y[:, o] if self.pooling == "CLS" else y[:, o : o + n].mean(axis=1)
                )
                o += n
        return cast(
            np.ndarray,
            out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12),
        )


class Qwen3Ane:
    """Qwen3-Embedding-0.6B (kind='embed') or Qwen3-Reranker-0.6B (kind='rerank') on the native ANE."""

    RPREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    RSUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    RINST = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(
        self,
        path: str | Path,
        kind: str,
        cache: Path,
        *,
        per_program: int = 28,
        buckets=BUCKETS,
    ):
        from tokenizers import Tokenizer

        from .qwen3_program import Qwen3Layer

        self.path, self.kind, self.cache = Path(path), kind, Path(cache)
        cfg = json.loads((self.path / "config.json").read_text())
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", cfg["hidden_size"] // self.nh)
        self.eps, self.theta = (
            float(cfg["rms_norm_eps"]),
            float(cfg.get("rope_theta", 1e6)),
        )
        f = _safetensors(self.path)
        pre = "model." if any(k.startswith("model.") for k in f) else ""
        g = lambda n: _tensor(f, pre + n)  # noqa: E731
        self.layers = [
            Qwen3Layer(
                g(f"layers.{i}.input_layernorm.weight"), g(f"layers.{i}.post_attention_layernorm.weight"),
                g(f"layers.{i}.self_attn.q_norm.weight"), g(f"layers.{i}.self_attn.k_norm.weight"),
                g(f"layers.{i}.self_attn.q_proj.weight"), g(f"layers.{i}.self_attn.k_proj.weight"),
                g(f"layers.{i}.self_attn.v_proj.weight"), g(f"layers.{i}.self_attn.o_proj.weight"),
                g(f"layers.{i}.mlp.gate_proj.weight"), g(f"layers.{i}.mlp.up_proj.weight"), g(f"layers.{i}.mlp.down_proj.weight"),
            )
            for i in range(cfg["num_hidden_layers"])
        ]  # fmt: skip
        self.embed = g("embed_tokens.weight")
        self.norm = g("norm.weight")
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.buckets, self.per_program = tuple(buckets), per_program
        self.rope_tile = False
        self.skip: frozenset[str] = frozenset()
        self.w8 = False
        self.scales: list[dict] | None = None
        self.calibrate_on = True
        if kind == "rerank":
            no, yes = self.tok.token_to_id("no"), self.tok.token_to_id("yes")
            if no is None or yes is None:
                raise UnavailableError(
                    "the reranker tokenizer has no 'no' / 'yes' token"
                )
            self.head = self.embed[[no, yes]]
        self.stacks: dict[int, Stack] = {}

    CALIBRATION = (
        "The quarterly review covers three themes. First, the local inference server now answers most requests without leaving the machine.",
        "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] <= b[0] else b.pop(0))\n    return out + a + b",
        "本地推理服务器现在可以在不离开这台机器的情况下回答大多数请求，这降低了响应时间。",
    )

    def calibrate(self) -> None:
        """Per-layer RMSNorm pre-scales from the host fp32 forward of a few unlike texts (the smallest scale per site wins): an
        activation stream with a 6000-sized outlier channel and layer-0 inputs of 0.05 cannot share one fp16 scale."""
        from .qwen3_program import (
            calibrate_scales,
            packed_causal_mask,
            packed_positions,
            rope_tables,
        )

        best: list[dict] | None = None
        for text in self.CALIBRATION:
            ids = self.tok.encode(text).ids[:96]
            n = len(ids)
            cos, sin = rope_tables(packed_positions([n], n), self.hd, self.theta)
            got = calibrate_scales(
                self.layers,
                self.embed[np.asarray(ids)],
                packed_causal_mask([n], n),
                cos,
                sin,
                self.nh,
                self.nkv,
                self.hd,
                self.eps,
            )
            best = (
                got
                if best is None
                else [
                    {k: min(a[k], b[k]) for k in a}
                    for a, b in zip(best, got, strict=True)
                ]
            )
        self.scales = best

    def stack(self, t: int) -> Stack:
        if t not in self.stacks:
            from .qwen3_program import input_shapes, qwen3_program

            if self.scales is None and self.calibrate_on:
                self.calibrate()

            c = self.embed.shape[1]
            groups = split_layers(len(self.layers), self.per_program)
            self.stacks[t] = _compile(
                lambda g: qwen3_program(
                    [self.layers[i] for i in g], t, self.nh, self.nkv, self.hd, eps=self.eps, rope_tile=self.rope_tile, skip=self.skip, w8=self.w8,
                    scales=None if self.scales is None else self.scales[g.start : g.stop],
                ),
                groups, input_shapes(t, c, self.hd), (c, t), self.cache,
            )  # fmt: skip
        return self.stacks[t]

    def encode(self, texts: list[str]) -> list[list[int]]:
        top = max(self.buckets)
        return [self.tok.encode(t).ids[:top] for t in texts]

    def rerank_prompts(
        self, query: str, docs: list[str], instruction: str | None = None
    ) -> list[str]:
        return [
            f"{self.RPREFIX}<Instruct>: {instruction or self.RINST}\n<Query>: {query}\n<Document>: {d}{self.RSUFFIX}"
            for d in docs
        ]

    def last_states(self, ids: list[list[int]]) -> np.ndarray:
        """Final-norm hidden state of every sequence's last token, [N, C] float32 (CPU final RMSNorm)."""
        from .qwen3_program import packed_causal_mask, packed_positions, rope_tables

        out = np.zeros((len(ids), self.embed.shape[1]), np.float32)
        for t, grp in plan_calls([len(i) for i in ids], self.buckets):
            lens = [len(ids[i]) for i in grp]
            x = np.zeros((t, self.embed.shape[1]), np.float32)
            o = 0
            for i, n in zip(grp, lens, strict=True):
                x[o : o + n] = self.embed[np.asarray(ids[i])]
                o += n
            cos, sin = rope_tables(packed_positions(lens, t), self.hd, self.theta)
            y = (
                self.stack(t)
                .run([packed_causal_mask(lens, t), cos, sin], np.ascontiguousarray(x.T))
                .T
            )
            o = 0
            for i, n in zip(grp, lens, strict=True):
                h = y[o + n - 1]
                out[i] = h / np.sqrt((h * h).mean() + self.eps) * self.norm
                o += n
        return out

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        h = self.last_states(self.encode(texts))
        return cast(np.ndarray, h / np.linalg.norm(h, axis=1, keepdims=True))

    def warm(self) -> None:
        """Calibrate, compile every bucket now, and drop the host copy of the layer weights (the programs hold them)."""
        for t in self.buckets:
            self.stack(t)
        self.layers = []

    def pair_ids(
        self, pairs: list[tuple[str, str]], instruction: str | None = None
    ) -> list[list[int]]:
        """Model-card recipe as the GPU engine builds it (scoring_engine.qwen_input_ids): system prefix, the truncated body, answer suffix."""
        fam = _families()["qwen3"]
        enc = lambda t: self.tok.encode(t, add_special_tokens=False).ids  # noqa: E731
        prefix, suffix = enc(fam["prefix"]), enc(fam["suffix"])
        budget = max(self.buckets) - len(prefix) - len(suffix)
        inst = fam["default_instruction"] if instruction is None else instruction
        out = []
        for q, d in pairs:
            body = enc(f"<Instruct>: {inst}\n<Query>: {q}\n<Document>: {d}")
            out.append(prefix + body[:budget] + suffix)
        return out

    def pair_gaps(
        self, pairs: list[tuple[str, str]], instruction: str | None = None
    ) -> list[float]:
        """logit(yes) - logit(no) of every (query, document) pair (what the GPU engine reports before its sigmoid)."""
        h = self.last_states(self.pair_ids(pairs, instruction))
        lg = h @ self.head.T  # [N, 2] (no, yes)
        return cast(list[float], (lg[:, 1] - lg[:, 0]).tolist())

    def rerank_gaps(
        self, query: str, docs: list[str], instruction: str | None = None
    ) -> list[float]:
        return self.pair_gaps([(query, d) for d in docs], instruction)

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        """P(yes) of every document."""
        return [1.0 / (1.0 + float(np.exp(-g))) for g in self.rerank_gaps(query, docs)]

    def close(self) -> None:
        for s in self.stacks.values():
            s.close()


def _families() -> dict:
    return cast(
        dict,
        json.loads(
            (Path(__file__).parents[1] / "data" / "scoring_families.json").read_text()
        ),
    )


# ── engine hooks ──────────────────────────────────────────────────────────────


def available() -> bool:
    """Apple Silicon macOS with a C++ toolchain for the native runtime (the device itself is checked at load: UnavailableError)."""
    import platform
    import shutil

    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and shutil.which("clang++") is not None
    )


def supports_scoring(config: dict, kind: str | None) -> bool:
    """Checkpoints the native scoring path can run: XLM-R / RoBERTa sequence classifiers (kind 'head') and Qwen3 yes/no rerankers."""
    if kind == "qwen3":
        return config.get("model_type") == "qwen3"
    return kind == "head" and config.get("model_type") in ("xlm-roberta", "roberta")


def default_cache() -> Path:
    from .. import settings

    return settings.state_dir() / "ane_cache" / "small"


class _EncoderScoring:
    """What TextScoringEngine holds for ``rerank=ane``: logits of (query, document) pairs from the native programs."""

    def __init__(self, model: EncoderReranker | Qwen3Ane):
        self.model = model

    def score_pairs(
        self, pairs: list[tuple[str, str]], instruction=None
    ) -> list[float]:
        if isinstance(self.model, Qwen3Ane):
            return self.model.pair_gaps(pairs, instruction)
        return self.model.score_ids(self.model.encode_pairs(pairs))

    def close(self) -> None:
        self.model.close()


def load_scoring(path: str, config: dict, kind: str | None):
    """Build and compile the native scorer of a checkpoint (blocking: run it on the ANE worker). Typed refusal otherwise."""
    if not available():
        raise UnavailableError("native ANE needs Apple Silicon macOS with clang++")
    if not supports_scoring(config, kind):
        raise UnavailableError(
            f"no native ANE program for {config.get('model_type')!r} / {kind!r}"
        )
    cache = default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    model: EncoderReranker | Qwen3Ane
    model = (
        Qwen3Ane(path, "rerank", cache)
        if kind == "qwen3"
        else EncoderReranker(path, cache)
    )
    try:
        model.warm()
    except BaseException:
        model.close()
        raise
    return _EncoderScoring(model)
