"""Prompt-length labels: one definition, one helper, one check.  CPU-only; never imports MLX.

DEFINITION.  A benchmark cell's length label (1024, 8192, "32K", ...) is the server-reported
``usage.prompt_tokens`` of the cell's FIRST turn: chat template, system prompt, and media (image/audio/video)
tokens all included.  Later turns add the previous reply and are not held to the label.  A label is therefore
never "content tokens", "characters / 4" or "filler tokens"; a harness that cannot hit the label within
``tol`` (default max(16, 1%)) fails the cell instead of recording a mislabelled number.

Use ``build_text`` to make text whose rendered chat prompt is exactly the target (given the tokenizer, its chat
template and a known media token count) and ``check_served_length`` on every turn-1 response.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

DEFAULT_MODEL = str(host.MODELS_PRIMARY / "Jundot/Qwen3.8-27B-oQ4e-mtp")
FILLER = (
    "The quick brown fox jumps over the lazy dog while the committee reviews "
    "quarterly figures, notes on weather, travel schedules and unrelated trivia. "
)


class PromptLengthMismatchError(AssertionError):
    """The served prompt_tokens differ from the cell's label by more than the tolerance."""


def default_tol(label: int) -> int:
    return max(16, math.ceil(0.01 * label))


def check_served_length(label, usage, turn=1, tol=None):
    """Raise PromptLengthMismatchError unless usage['prompt_tokens'] is within tol of label (turn 1 only).

    Returns the served prompt_tokens (or None for turn > 1, where the reply is legitimately part of the prompt).
    A missing usage / prompt_tokens fails closed."""
    if turn != 1:
        return None
    served = (usage or {}).get("prompt_tokens")
    if not isinstance(served, int) or isinstance(served, bool):
        raise PromptLengthMismatchError(
            f"no usage.prompt_tokens to check against label {label}: {usage!r}"
        )
    tol = default_tol(label) if tol is None else tol
    if abs(served - label) > tol:
        raise PromptLengthMismatchError(
            f"length label {label} but the server received prompt_tokens={served} (|diff|={abs(served - label)} > tol {tol})"
        )
    return served


def load_tokenizer(path=DEFAULT_MODEL):
    """The checkpoint's tokenizer, read from the directory the engine itself uses: a release that ships a remote-code tokenizer
    (Qwen4) has its family hand out a plain fast tokenizer built from the checkpoint's files."""
    import json
    from pathlib import Path

    from transformers import AutoTokenizer

    where = str(path)
    cfg = Path(where) / "config.json"
    if cfg.is_file():
        try:
            from yunshu_engine.arch import registry

            config = json.loads(cfg.read_text())
            hooks = registry.load_hooks(config)
            hooks.before_load(config)
            where = str(hooks.tokenizer_dir(path))
        except Exception:  # noqa: BLE001 - a family without hooks reads the checkpoint directory itself
            where = str(path)
    tok = AutoTokenizer.from_pretrained(where, local_files_only=True)
    if where != str(path):
        tok.name_or_path = str(
            path
        )  # the family encoder is found by the checkpoint's config.json
    return tok


def _ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def _family_encoder(tok):
    """The arch registry's chat encoder for the checkpoint ``tok`` was loaded from, or None."""
    import json
    from pathlib import Path

    cfg = Path(str(getattr(tok, "name_or_path", ""))) / "config.json"
    if not cfg.is_file():
        return None
    from yunshu_engine.arch.registry import chat_encoder

    return chat_encoder(json.loads(cfg.read_text()).get("model_type"))


def chat_tokens(tok, text, system=None, **template_kwargs):
    """Token count of the rendered chat prompt (template + generation prompt) for one user message."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": text}
    ]
    kw = {"enable_thinking": False}
    kw.update(template_kwargs)
    if not getattr(tok, "chat_template", None):
        # no shipped template: the server renders with its family's encoder (arch registry, by config.json model_type)
        encoder = _family_encoder(tok)
        if encoder is not None:
            text = encoder.render(msgs, add_generation_prompt=True, **kw)
            return len(tok.encode(text, add_special_tokens=False))
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def served_tokens(tok, text, media_tokens=0, system=None, **kw):
    """What a server using this tokenizer + template will report for text (+ known media tokens)."""
    return chat_tokens(tok, text, system, **kw) + media_tokens


def build_text(tok, source, target, suffix="", media_tokens=0, system=None, **kw):
    """Text (prefix of source + suffix) whose served length is exactly target = template + system + media + text.

    source is repeated if shorter than needed.  Raises ValueError when the target is below the fixed overhead
    or the length cannot be hit exactly (BPE joins make a +-1 wobble; padding fixes the short side)."""
    fixed = served_tokens(tok, "", media_tokens, system, **kw)
    if target - fixed - len(_ids(tok, suffix)) < 1:
        raise ValueError(f"target {target} is below fixed overhead {fixed} + suffix")
    budget = target - fixed - len(_ids(tok, suffix))
    ids = _ids(tok, source)
    if not _ids(tok, "\n" + source):
        raise ValueError("empty source text")  # the repeat loop below would never end
    while len(ids) < budget + 64:
        ids = ids + _ids(tok, "\n" + source)
    text = tok.decode(ids[:budget]) + suffix
    for _ in range(64):
        actual = served_tokens(tok, text, media_tokens, system, **kw)
        if actual == target:
            return text
        if actual > target:
            budget -= actual - target
            if budget < 1:
                break
            text = tok.decode(ids[:budget]) + suffix
        else:
            text = tok.decode(ids[:budget]) + " a" * (target - actual) + suffix
            if served_tokens(tok, text, media_tokens, system, **kw) > target:
                budget += 1
                text = tok.decode(ids[:budget]) + suffix
    # a cut can jump the count past target (BPE re-merge): scan nearby cuts and single-token pads for an exact hit
    for cut in range(max(1, budget - 8), budget + 9):
        for pad in ("", " ", "\n", ".", " a", " a a"):
            text = tok.decode(ids[:cut]) + pad + suffix
            if served_tokens(tok, text, media_tokens, system, **kw) == target:
                return text
    raise ValueError(f"cannot construct served length {target}")


def fit_text(tok, body, label, suffix="", tol=None, media_tokens=0, system=None, **kw):
    """body + suffix, calibrated to this tokenizer + template: unchanged when its served length is within tol of
    label, else rebuilt from body so the served length is exactly label (suffix kept at the end)."""
    text = body + suffix
    tol = default_tol(label) if tol is None else tol
    if abs(served_tokens(tok, text, media_tokens, system, **kw) - label) <= tol:
        return text
    # exact first; a BPE join can make the exact length unreachable, so try the nearest lengths inside tol
    for delta in sorted(range(-tol, tol + 1), key=abs):
        try:
            return build_text(
                tok,
                body,
                label + delta,
                suffix=suffix,
                media_tokens=media_tokens,
                system=system,
                **kw,
            )
        except ValueError:
            continue
    raise ValueError(f"cannot construct a served length within {tol} of {label}")


def filler_source(n_chars):
    return (FILLER * (n_chars // len(FILLER) + 1))[:n_chars]


def tokens_from_chars(tok, n_chars):
    """Deprecated-alias helper: the token length of n_chars of filler (what --ctx-chars used to mean)."""
    return len(_ids(tok, filler_source(n_chars)))
