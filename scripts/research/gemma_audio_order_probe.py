"""SPEC-177 probe: where the Gemma 4 audio block lands, and what changes it.

CPU only — tokenizers, templates and the processor, no weights, no MLX.
The engine's real rendering code (PromptMixin._apply_vlm_template_with_cache)
runs against the local checkpoint's processor; ``mlx`` is stubbed because
engine_prompt imports it only for ``mx.array`` in tokenizing helpers this
probe never calls.

Questions this answers for SPEC-177 item 2 (the repair rule):

1. Does the rendered token multiset depend on where the client put the audio
   part? (sorted ids equal for [audio, text] vs [text, audio] => position is
   the only difference, as SPEC-158's first-4 diff suggests.)
2. Is ``add_special_tokens`` a no-op for this processor? (SPEC-158 stored
   engine=True / stock=False with identical lengths.)
3. Where do boa / audio-placeholder / eoa sit in each render?
4. Do the two orders reproduce the stored SPEC-158 diff at its index 4
   (the shared <bos><|turn>user\n wrapper prefix; then engine
   [256000, 258881, 258881, 258881] vs stock [6974, 1679, 7121, 1144],
   prompt_len 252/252)?
5. Are ``mm_token_type_ids`` consistent with the token ids' media positions?
"""

from __future__ import annotations

import json
import os
import sys
import types

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# --- stub mlx before anything imports the engine ---------------------------
# transformers probes sys.modules["mlx"].__spec__ at import (is_mlx_available),
# so the stub carries a real ModuleSpec; nothing here ever touches a device.
import importlib.machinery

_mlx = types.ModuleType("mlx")
_core = types.ModuleType("mlx.core")
_core.array = lambda x, **kw: x
_core.asnumpy = lambda x: x
_mlx.core = _core
_mlx.__spec__ = importlib.machinery.ModuleSpec("mlx", None)
_core.__spec__ = importlib.machinery.ModuleSpec("mlx.core", None)
sys.modules.setdefault("mlx", _mlx)
sys.modules.setdefault("mlx.core", _core)

MODEL = "/Volumes/P5Plus/models/mlx-community/gemma-4-e4b-it-4bit"
CLIP = "/Volumes/P5Plus/yunshu-build/k-asr-data/libri/032.wav"
PROMPT = "Write down exactly what is said, nothing else."

# Stored SPEC-158 report (Micron yunshu-kld-cache qgate b595-parts-158-c32).
STORED_ENGINE_FIRST4 = [256000, 258881, 258881, 258881]
STORED_STOCK_FIRST4 = [6974, 1679, 7121, 1144]
STORED_PROMPT_LEN = 252


class _Cache:
    """The template cache of PromptMixin, never hitting."""

    def get_template_text(self, key):
        return None

    def put_template_text(self, key, text):
        pass


from yunshu_engine.engine_prompt import PromptMixin


class Host(PromptMixin):
    """Just enough of the Engine for PromptMixin's render path."""

    def __init__(self, processor, config):
        self._config = config
        self._processor = processor
        self._tokenizer = processor.tokenizer
        self.tokenizer = processor.tokenizer
        self._text_prompt_cache = _Cache()
        self._model_default_thinking = False
        self._reasoning_markers = lambda *a, **k: None
        self._native_video_for = lambda messages: False

    @property
    def model_name(self):
        return "gemma-4-e4b-it-4bit"


def req(parts_order):
    """An OpenAI-style chat request; parts_order says where audio stands."""
    audio = {"type": "input_audio", "input_audio": {"data": "DUMMY", "format": "wav"}}
    text = {"type": "text", "text": PROMPT}
    content = [audio, text] if parts_order == "audio_first" else [text, audio]
    return [{"role": "user", "content": content}]


def load_clip(path):
    """16-bit PCM wav -> float32 in [-1, 1) (stdlib only; no soundfile here)."""
    import wave

    import numpy as np

    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2, w.getsampwidth()
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return audio, rate


def expand(processor, rendered, add_special_tokens, clip):
    audio, rate = clip
    enc = processor(
        text=rendered,
        audio=[audio],
        sampling_rate=rate,
        add_special_tokens=add_special_tokens,
        return_tensors=None,
    )
    return enc


def row(batch):
    """The stored harness read ``_np(raw["input_ids"])[0]``; do the same here."""
    b = list(batch)
    return list(b[0]) if b and isinstance(b[0], (list, tuple)) else b


def positions(ids, token_id):
    return [i for i, t in enumerate(ids) if t == token_id]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    from transformers import AutoProcessor

    with open(f"{MODEL}/config.json") as f:
        config = json.load(f)
    processor = AutoProcessor.from_pretrained(MODEL)
    tok = processor.tokenizer

    # token identities from the checkpoint itself
    vocab = {v: k for k, v in tok.get_added_vocab().items()}
    boa_id = tok.convert_tokens_to_ids("<|audio>")
    ph_id = tok.convert_tokens_to_ids("<|audio|>")
    eoa_id = tok.convert_tokens_to_ids("<audio|>")
    print(
        f"boa(<|audio>)={boa_id}  placeholder(<|audio|>)={ph_id}  eoa(<audio|>)={eoa_id}"
    )
    for tid in (boa_id, ph_id, eoa_id):
        print(f"  id {tid} -> {vocab.get(tid, tok.convert_ids_to_tokens(tid))!r}")

    host = Host(processor, config)

    renders = {}
    for order in ("audio_first", "text_first"):
        text = host._apply_vlm_template_with_cache(
            req(order), enable_thinking=False, num_audios=1
        )
        renders[order] = text
        head = text[:120].replace("\n", "\\n")
        print(f"\nrender[{order}] ({len(text)} chars): {head!r} ...")
        print(f"  <|audio|> placeholder count: {text.count('<|audio|>')}")

    clip = load_clip(CLIP)
    print(
        f"\nclip: {len(clip[0])} samples @ {clip[1]} Hz "
        f"({len(clip[0]) / clip[1]:.2f} s)"
    )
    enc_af = expand(processor, renders["audio_first"], True, clip)
    enc_tf = expand(processor, renders["text_first"], True, clip)
    ids_af = row(enc_af["input_ids"])
    ids_tf = row(enc_tf["input_ids"])

    ok_len = len(ids_af) == STORED_PROMPT_LEN and len(ids_tf) == STORED_PROMPT_LEN
    print(
        f"\nlen(audio_first)={len(ids_af)}  len(text_first)={len(ids_tf)}"
        f"  stored={STORED_PROMPT_LEN}  match={ok_len}"
    )
    print(f"multiset equal: {sorted(ids_af) == sorted(ids_tf)}")

    # add_special_tokens no-op check
    enc_af_false = expand(processor, renders["audio_first"], False, clip)
    ids_af_false = row(enc_af_false["input_ids"])
    print(
        f"add_special_tokens True==False (audio_first): {ids_af == ids_af_false}"
        f"  (len {len(ids_af)} vs {len(ids_af_false)})"
    )

    # media block positions
    for name, ids in (("audio_first", ids_af), ("text_first", ids_tf)):
        boa, ph, eoa = (
            positions(ids, boa_id),
            positions(ids, ph_id),
            positions(ids, eoa_id),
        )
        print(
            f"\n{name}: boa at {boa}, eoa at {eoa}, placeholder run "
            f"{len(ph)} tokens at [{ph[0] if ph else '-'}, {ph[-1] if ph else '-'}]"
        )
        if boa and eoa:
            print(f"  block = ids[{boa[0]}..{eoa[0]}] (len {eoa[0] - boa[0] + 1})")

    # the stored harness diffed the two arms at index 4: the shared wrapper
    # prefix <bos><|turn>user\n, then engine boa-first vs stock text-first
    d = first_diff(ids_af, ids_tf)
    print(f"\nfirst diff audio_first vs text_first at {d}  (stored harness: 4)")
    print(
        f"  audio_first[4:8] = {ids_af[4:8]}  stored engine {STORED_ENGINE_FIRST4}"
        f"  match={ids_af[4:8] == STORED_ENGINE_FIRST4}"
    )
    print(
        f"  text_first[4:8] = {ids_tf[4:8]}  stored stock {STORED_STOCK_FIRST4}"
        f"  match={ids_tf[4:8] == STORED_STOCK_FIRST4}"
    )

    # mm_token_type_ids consistency
    for name, enc, ids in (
        ("audio_first", enc_af, ids_af),
        ("text_first", enc_tf, ids_tf),
    ):
        mm = enc.get("mm_token_type_ids")
        if mm is None:
            print(f"\n{name}: no mm_token_type_ids in batch")
            continue
        mm = row(mm)
        nz = [i for i, v in enumerate(mm) if v != 0]
        boa, ph, eoa = (
            positions(ids, boa_id),
            positions(ids, ph_id),
            positions(ids, eoa_id),
        )
        vals = sorted({mm[i] for i in nz})
        print(
            f"\n{name}: mm non-zero at {len(nz)} positions (values {vals}), "
            f"placeholder run {len(ph)} at [{ph[0] if ph else '-'}, {ph[-1] if ph else '-'}]"
        )
        print(f"  non-zero positions == placeholder run: {nz == ph}")
        print(
            f"  mm at boa={mm[boa[0]] if boa else '-'} eoa={mm[eoa[0]] if eoa else '-'}"
            f"  (0 = plain special token, embeddings attach to the placeholder run)"
        )

    print("\nbatch keys:", sorted(enc_af.keys()))


if __name__ == "__main__":
    main()
