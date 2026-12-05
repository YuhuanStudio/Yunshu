# Upstream (inspired): huggingface/transformers (Apache-2.0) convert_slow_tokenizer.py TikTokenConverter, Qwen/Qwen4-35B-A3B tokenization_qwen4.py (Apache-2.0); see vendor.json
"""A fast tokenizer for the official Qwen4 release, built from its ``tiktoken.model``.

The official checkpoint's tokenizer is remote code (``tokenization_qwen4.py``: tiktoken + xgrammar + a Python chat encoder) and
the MLX conversions ship only ``tiktoken.model``. The BPE is plain byte-level BPE with a fixed split pattern, so the same ids
come from a Hugging Face ``tokenizer.json`` (the official repo's ``tokenizer-compat/`` has one). ``ensure_tokenizer_dir`` returns a
directory the stock loader reads with no remote code: the checkpoint itself when it already has a ``tokenizer.json``, its
``tokenizer-compat/`` folder, else a cache directory this module builds once from ``tiktoken.model`` (merges recovered from the
ranks, the 276 special slots named from ``tokenizer_config.json``'s ``added_tokens_decoder``, reserved ones as
``<|reserved_token_N|>``, as ``tokenization_qwen4.py`` names them).

Control tokens inside message text are the chat encoder's business (``qwen4_chat``): the official protocol never lets data
become a control token.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# the split pattern tokenization_qwen4.py hard-codes (tiktoken syntax == the regex the tokenizers library takes)
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
# special slots after the base vocabulary: 248044 + 276 = the config's vocab_size 248320
NUM_RESERVED = 276
_FORMAT_VERSION = 1


def load_ranks(path: str | Path) -> dict[bytes, int]:
    """``tiktoken.model``: one ``base64(token) rank`` per line."""
    ranks: dict[bytes, int] = {}
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
    return ranks


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable character table (what byte-level BPE vocabularies are written in)."""
    keep = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, (chr(c) for c in chars), strict=True))


def vocab_and_merges(
    ranks: dict[bytes, int],
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Byte-level vocabulary and merge list (by merge rank) that reproduce tiktoken's BPE exactly."""
    table = bytes_to_unicode()

    def text(b: bytes) -> str:
        return "".join(table[c] for c in b)

    vocab = {text(token): rank for token, rank in ranks.items()}
    merges: list[tuple[int, int, int, str, str]] = []
    for token, rank in ranks.items():
        if len(token) == 1:
            continue
        # every split whose two halves are tokens is a candidate (as transformers' TikTokenConverter lists them), ordered
        # by the halves' own ranks; the merge list is then ordered by the rank of the token the merge forms
        for i in range(1, len(token)):
            left, right = token[:i], token[i:]
            lr, rr = ranks.get(left), ranks.get(right)
            if lr is not None and rr is not None:
                merges.append((rank, lr, rr, text(left), text(right)))
    merges.sort(key=lambda m: (m[0], m[1], m[2]))
    return vocab, [(a, b) for _, _, _, a, b in merges]


def special_tokens(tokenizer_config: dict, num_base: int) -> dict[str, int]:
    """name -> id for the 276 slots after the base vocabulary (named ones from ``added_tokens_decoder``)."""
    known: dict[int, Any] = {
        int(i): (v.get("content") if isinstance(v, dict) else str(v))
        for i, v in (tokenizer_config.get("added_tokens_decoder") or {}).items()
    }
    return {
        known.get(i, f"<|reserved_token_{i}|>"): i
        for i in range(num_base, num_base + NUM_RESERVED)
    }


def build_tokenizer_json(ranks: dict[bytes, int], specials: dict[str, int]) -> str:
    """The ``tokenizer.json`` text: byte-level BPE, the split pattern, the specials as added tokens."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    vocab, merges = vocab_and_merges(ranks)
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(SPLIT_PATTERN), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    ordered = sorted(specials.items(), key=lambda kv: kv[1])
    if [i for _, i in ordered] != list(range(len(ranks), len(ranks) + len(ordered))):
        raise ValueError(
            "special token ids must follow the base vocabulary without a gap"
        )
    tok.add_special_tokens(  # ids are assigned in this order, after the base vocabulary
        [AddedToken(name, special=True, normalized=False) for name, _ in ordered]
    )
    return tok.to_str()


def _cache_root() -> Path:
    from yunshu_engine import paths

    return paths.home() / "cache" / "qwen4_tokenizer"


def ensure_tokenizer_dir(
    model_path: str | Path, cache_root: Path | None = None
) -> Path:
    """A directory the stock tokenizer loader reads without remote code (see the module docstring)."""
    model_path = Path(model_path)
    if (model_path / "tokenizer.json").is_file():
        return model_path
    compat = model_path / "tokenizer-compat"
    if (compat / "tokenizer.json").is_file():
        return compat
    src = model_path / "tiktoken.model"
    if not src.is_file():
        raise FileNotFoundError(
            f"{model_path}: a Qwen4 checkpoint needs tokenizer.json or tiktoken.model"
        )
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out = (cache_root or _cache_root()) / f"{digest}-v{_FORMAT_VERSION}"
    if (out / "tokenizer.json").is_file() and (out / "tokenizer_config.json").is_file():
        return out
    ranks = load_ranks(src)
    config = {}
    cfg_path = model_path / "tokenizer_config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text())
    specials = special_tokens(config, len(ranks))
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(build_tokenizer_json(ranks, specials))
    # the stock fast tokenizer: no auto_map / remote class, the checkpoint's own control tokens
    fast = {
        k: v
        for k, v in config.items()
        if k not in ("auto_map", "tokenizer_class", "chat_template")
    }
    fast["tokenizer_class"] = "PreTrainedTokenizerFast"
    (out / "tokenizer_config.json").write_text(json.dumps(fast, indent=1))
    logger.info(
        "Qwen4 tokenizer built from tiktoken.model (%d base tokens) into %s",
        len(ranks),
        out,
    )
    return out


_FRONTEND_COPIES = ("preprocessor_config.json", "video_preprocessor_config.json")


def _fast_tokenizer_config(source: Path) -> dict:
    """``tokenizer_config.json`` without the remote class: the stock fast tokenizer reads the checkpoint's control tokens."""
    config = json.loads(source.read_text()) if source.is_file() else {}
    fast = {
        k: v
        for k, v in config.items()
        if k not in ("auto_map", "tokenizer_class", "chat_template")
    }
    fast["tokenizer_class"] = "PreTrainedTokenizerFast"
    return fast


def ensure_frontend_dir(
    model_path: str | Path, loader_config: dict, cache_root: Path | None = None
) -> Path:
    """One directory the stock tokenizer loader and the processor loader both read without remote code.

    The release declares its processor as remote code too (``processing_qwen4.Qwen4VLProcessor``) and its ``model_type`` is one no
    processor registry knows. The directory holds the tokenizer (``ensure_tokenizer_dir``), a ``config.json`` that is the loader's
    view of the checkpoint (``loader_config``: the implementing package's ``model_type``, which mlx-vlm's own processor hook keys on),
    the image / video preprocessor settings without their ``auto_map``, and an empty processor config. Built once per input set."""
    model_path = Path(model_path)
    tok_dir = ensure_tokenizer_dir(model_path, cache_root)
    sources = [model_path / name for name in _FRONTEND_COPIES]
    h = hashlib.sha256(json.dumps(loader_config, sort_keys=True).encode())
    h.update(str((tok_dir / "tokenizer.json").resolve()).encode())
    h.update(str((tok_dir / "tokenizer.json").stat().st_size).encode())
    for src in sources:
        h.update(src.read_bytes() if src.is_file() else b"-")
    out = (
        cache_root or _cache_root()
    ) / f"frontend-{h.hexdigest()[:16]}-v{_FORMAT_VERSION}"
    done = out / ".complete"
    if done.is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json",):
        link = out / name
        link.unlink(missing_ok=True)
        link.symlink_to((tok_dir / name).resolve())
    tok_cfg = tok_dir / "tokenizer_config.json"
    if not tok_cfg.is_file():
        tok_cfg = model_path / "tokenizer_config.json"
    (out / "tokenizer_config.json").write_text(
        json.dumps(_fast_tokenizer_config(tok_cfg), indent=1)
    )
    (out / "config.json").write_text(json.dumps(loader_config, indent=1))
    for src in sources:
        if src.is_file():
            data = {
                k: v
                for k, v in json.loads(src.read_text()).items()
                if k not in ("auto_map", "processor_class")
            }
            (out / src.name).write_text(json.dumps(data, indent=1))
    (out / "processor_config.json").write_text("{}")
    done.write_text("ok")
    return out
