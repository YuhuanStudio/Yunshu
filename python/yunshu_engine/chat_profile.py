"""What a model's tokenizer and chat template say about its own chat format, derived once per load (no MLX import).

A model mlx-vlm already runs must not need a Yunshu family entry to be served correctly. The facts the engine used to take from
name-keyed tables are read here from the checkpoint itself, through a ladder (first rung that answers wins, each answer records
its source):

1. ``tokenizer_config.json`` ``response_template`` (Transformers 5: the model author's declarative output schema);
2. the tokenizer's special tokens (a start / end pair whose names say think / reason / thought) and the template's own text;
3. probe renders of the chat template (does a variable change the prompt, which rungs does it accept, where does a turn end).

``derive`` never raises: a rung that fails answers nothing and the field stays ``None`` (the caller keeps its table value and
counts the miss). The result is cached by tokenizer + template identity.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_THINK_WORD = re.compile(r"think|reason|thought|channel", re.I)
_EXCLUDE = re.compile(r"no_?think|/nothink|think\|>$", re.I)
_CLOSE_WORD = re.compile(r"(?:^|[^a-z])(end|close|stop|finish)(?:[^a-z]|$)", re.I)
_OPEN_WORD = re.compile(r"(?:^|[^a-z])(start|begin|open)(?:[^a-z]|$)", re.I)
_EFFORT_RUNGS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_SWITCH_NAME = re.compile(r"\b([a-z_]*(?:think|reason)[a-z_]*)\b", re.I)
_PROBE_USER = [{"role": "user", "content": "PROBE_USER_Q"}]
_PROBE_ANSWER = "PROBE_ANSWER_ZX"
_NOT_A_RUNG = "zz_not_a_rung"


@dataclass(frozen=True)
class MessageFrame:
    """A family whose output is framed messages (``response_template`` fields with their own open / close anchors).

    ``header`` opens a message (the text up to the kind marker is the recipient), ``kinds`` maps a field name
    (``reasoning_content`` / ``content`` / ``tool_calls``) to the kind tokens that open it, ``close`` is the token that ends a message."""

    header: str | None
    kinds: dict[str, tuple[str, ...]]
    close: str | None
    # Harmony-style channel headers (gpt-oss, Yunmo-Next): ``<|start|>role<|channel|>LABEL<|message|>``. The kind of a message is
    # ordinary text between two shared special tokens, so ``labels`` maps that text to a field (``reasoning_content`` /
    # ``content``); ``channel`` and ``message`` are the tokens around the label.
    channel: str | None = None
    message: str | None = None
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSyntax:
    """How the model writes a tool call, from a ``response_template`` ``tool_calls`` field whose content is JSON: ``start`` the token
    that opens the call body (a kind marker), ``transform`` the template's mapping of the parsed JSON onto
    ``{"type": "function", "function": {"name": ..., "arguments": ...}}`` (``{content.args}`` placeholders)."""

    start: str
    transform: dict


@dataclass
class ChatProfile:
    reasoning_open: str | None = None
    reasoning_close: str | None = None
    # text the model writes after the open marker ("thought" for a channel)
    reasoning_label: str | None = None
    # the generation prompt ends inside an open reasoning block (default switches)
    prompt_preopens: bool | None = None
    # template variable that turns reasoning on / off
    thinking_switch: str | None = None
    # what the template does when the switch is not given
    thinking_default: bool | None = None
    effort_levels: tuple[str, ...] = ()
    effort_default: str | None = None
    # special token the template writes after an assistant turn
    turn_end: str | None = None
    frame: MessageFrame | None = None
    tool_syntax: ToolSyntax | None = None
    source: dict[str, str] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)


# ── helpers ──────────────────────────────────────────────────────────────────


def _template_text(tokenizer: Any) -> str:
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, dict):
        tpl = tpl.get("default") or next(iter(tpl.values()), None)
    if isinstance(tpl, list):
        tpl = next((t.get("template") for t in tpl if isinstance(t, dict)), None)
    return tpl if isinstance(tpl, str) else ""


def _special_tokens(tokenizer: Any) -> list[str]:
    """Added / special token strings (the markers a model is trained on are always among them)."""
    out: set[str] = set()
    with contextlib.suppress(Exception):
        out.update(tokenizer.get_added_vocab())
    with contextlib.suppress(Exception):
        out.update(str(t) for t in tokenizer.all_special_tokens)
    return sorted(out)


def _render(tokenizer: Any, messages: list[dict], **kwargs: Any) -> str | None:
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    except Exception:
        return None
    return text if isinstance(text, str) else None


def _norm(token: str) -> str:
    low = token.lower()
    low = re.sub(
        r"\b(start|begin|open|end|close|stop|finish)\b|[_:]?(start|begin|open|end|close|stop|finish)[_:]?",
        "",
        low,
    )
    return re.sub(r"[^a-z]", "", low)


def _is_close(token: str) -> bool:
    if "/" in token or _CLOSE_WORD.search(token):
        return True
    return token.endswith("|>") and not token.startswith("<|")  # <channel|>


def _pair_from_tokens(tokens: list[str]) -> tuple[str, str] | None:
    groups: dict[str, list[str]] = {}
    for tok in tokens:
        if len(tok) > 40 or not _THINK_WORD.search(tok) or _EXCLUDE.search(tok):
            continue
        if not re.match(r"^[<\[]", tok):
            continue
        groups.setdefault(_norm(tok), []).append(tok)
    best: tuple[str, str] | None = None
    for toks in groups.values():
        opens = [t for t in toks if not _is_close(t)]
        closes = [t for t in toks if _is_close(t)]
        if len(opens) == 1 and len(closes) == 1:
            pair = (opens[0], closes[0])
            if best is None or "think" in pair[0].lower():
                best = pair
    return best


# ── rung 1: response_template ────────────────────────────────────────────────


def _field_anchor(spec: dict, which: str) -> tuple[re.Pattern | None, list[str]]:
    lit = spec.get(which)
    pat = spec.get(f"{which}_pattern")
    lits = (
        [lit]
        if isinstance(lit, str)
        else [s for s in (lit or []) if isinstance(s, str)]
    )
    if isinstance(pat, str):
        try:
            return re.compile(pat), lits
        except re.error:
            return None, lits
    if lits:
        return re.compile("|".join(re.escape(s) for s in lits)), lits
    return None, lits


def _read_response_template(tokenizer: Any, model_path: Any) -> Any:
    """``tokenizer.response_template``, else the same key of the checkpoint's tokenizer_config.json (wrappers do not forward it)."""
    rt = getattr(tokenizer, "response_template", None)
    if rt or model_path is None:
        return rt
    try:
        from pathlib import Path

        return json.loads((Path(model_path) / "tokenizer_config.json").read_text()).get(
            "response_template"
        )
    except (OSError, ValueError):
        return None


def _from_response_template(
    tokenizer: Any, tokens: list[str], p: ChatProfile, rt: Any = None
) -> None:
    rt = rt if rt is not None else getattr(tokenizer, "response_template", None)
    if not isinstance(rt, dict) or not isinstance(rt.get("fields"), dict):
        return
    fields = rt["fields"]
    kinds: dict[str, tuple[str, ...]] = {}
    close_tokens: dict[str, list[str]] = {}
    headers: set[str] = set()
    for name, spec in fields.items():
        if not isinstance(spec, dict):
            continue
        open_re, _ = _field_anchor(spec, "open")
        _, close_lits = _field_anchor(spec, "close")
        if open_re is None:
            continue
        opens = [t for t in tokens if open_re.fullmatch(t)]
        kinds[name] = tuple(opens)
        close_tokens[name] = [c for c in close_lits if c in tokens]
        # an optional leading token (the message header) the pattern accepts before the kind marker
        for h in tokens:
            if opens and any(
                open_re.fullmatch(f"{h}x{o}") or open_re.fullmatch(f"{h}{o}")
                for o in opens
            ):
                headers.add(h)
    calls = fields.get("tool_calls")
    if (
        isinstance(calls, dict)
        and calls.get("content") == "json"
        and isinstance(calls.get("transform"), dict)
        and kinds.get("tool_calls")
    ):
        p.tool_syntax = ToolSyntax(kinds["tool_calls"][0], calls["transform"])
        p.source["tool_syntax"] = "response_template"
    reasoning = kinds.get("reasoning_content")
    if reasoning:
        p.reasoning_open = reasoning[0]
        closes = close_tokens.get("reasoning_content") or []
        if closes:
            p.reasoning_close = closes[0]
        p.source["reasoning"] = "response_template"
    if len(headers) == 1 or (headers and kinds):
        closes = [c for cl in close_tokens.values() for c in cl]
        p.frame = MessageFrame(
            header=sorted(headers)[0] if headers else None,
            kinds=kinds,
            close=closes[0] if closes else None,
        )
        p.source["frame"] = "response_template"


# ── rung 2 / 3 ───────────────────────────────────────────────────────────────


def _reasoning_from_tokens(
    tokenizer: Any, tokens: list[str], text: str, p: ChatProfile
) -> None:
    if p.reasoning_open is not None:
        return
    pair = _pair_from_tokens(tokens)
    if pair is None:
        return
    p.reasoning_open, p.reasoning_close = pair
    p.source["reasoning"] = "special_tokens"
    m = re.search(re.escape(pair[0]) + r"([A-Za-z]+)\\n", text)
    if m:
        p.reasoning_label = m.group(1)


def _switch(tokenizer: Any, text: str, p: ChatProfile) -> None:
    """The template variable that turns reasoning on / off: a name in the template that changes the prompt when flipped."""
    names = []
    for n in _SWITCH_NAME.findall(text):
        if n not in names and n not in (
            "reasoning_content",
            "reasoning",
            "thinking_content",
        ):
            names.append(n)
    base = _render(tokenizer, _PROBE_USER, add_generation_prompt=True)
    if base is None:
        p.misses.append("render")
        return
    for name in names:
        if "effort" in name or "budget" in name:
            continue
        on = _render(tokenizer, _PROBE_USER, add_generation_prompt=True, **{name: True})
        off = _render(
            tokenizer, _PROBE_USER, add_generation_prompt=True, **{name: False}
        )
        if on is None or off is None or on == off:
            continue
        p.thinking_switch = name
        p.thinking_default = True if base == on else False if base == off else None
        p.source["switch"] = "probe"
        if p.reasoning_open and (
            on.rstrip().endswith(p.reasoning_open)
            or off.rstrip().endswith(p.reasoning_open)
        ):
            p.prompt_preopens = base.rstrip().endswith(p.reasoning_open)
        return
    if p.reasoning_open and base.rstrip().endswith(p.reasoning_open):
        p.prompt_preopens = True


def _effort(tokenizer: Any, text: str, p: ChatProfile) -> None:
    if "reasoning_effort" not in text:
        return
    base = _render(tokenizer, _PROBE_USER, add_generation_prompt=True)
    bad = _render(
        tokenizer, _PROBE_USER, add_generation_prompt=True, reasoning_effort=_NOT_A_RUNG
    )
    levels: list[str] = []
    default = None
    for rung in _EFFORT_RUNGS:
        got = _render(
            tokenizer, _PROBE_USER, add_generation_prompt=True, reasoning_effort=rung
        )
        if got is None or (bad is not None and got == bad):
            continue
        levels.append(rung)
        if base is not None and got == base and default is None:
            default = rung
    p.effort_levels = tuple(levels)
    p.effort_default = default
    if levels:
        p.source["effort"] = "probe"


def _turn_end(tokenizer: Any, tokens: list[str], p: ChatProfile) -> None:
    one = _render(
        tokenizer, [*_PROBE_USER, {"role": "assistant", "content": _PROBE_ANSWER}]
    )
    if one is None or _PROBE_ANSWER not in one:
        return
    tail = one.split(_PROBE_ANSWER, 1)[1]
    special = set(tokens)
    best = None
    for m in re.finditer(r"<[^<>\s]{1,40}>|\[[A-Z_/]{2,30}\]", tail):
        if m.group(0) in special:
            best = m.group(0)
            break
    if best is not None:
        p.turn_end = best
        p.source["turn_end"] = "probe"


def derive(tokenizer: Any, model_path: Any = None) -> ChatProfile:
    p = ChatProfile()
    if tokenizer is None:
        p.misses.append("no tokenizer")
        return p
    text = _template_text(tokenizer)
    tokens = _special_tokens(tokenizer)
    for step in (
        lambda: _from_response_template(
            tokenizer, tokens, p, _read_response_template(tokenizer, model_path)
        ),
        lambda: _reasoning_from_tokens(tokenizer, tokens, text, p),
        lambda: _switch(tokenizer, text, p),
        lambda: _effort(tokenizer, text, p),
        lambda: _turn_end(tokenizer, tokens, p),
    ):
        try:
            step()
        except Exception as exc:  # a rung must never take a load down
            p.misses.append(repr(exc)[:80])
            logger.debug("chat profile rung failed", exc_info=True)
    # a family whose release ships no template declares its frame on the tokenizer (its chat encoder's install)
    declared = getattr(tokenizer, "_yunshu_message_frame", None)
    if p.frame is None and isinstance(declared, MessageFrame):
        p.frame = declared
        p.source["frame"] = "family chat encoder"
    if p.frame is None and (harmony := _harmony_frame(tokens, text)) is not None:
        p.frame = harmony
        p.source["frame"] = "channel headers in the template"
    return p


def _harmony_frame(tokens: list[str], text: str) -> MessageFrame | None:
    """Harmony's channel headers (``<|start|>role<|channel|>LABEL<|message|>...<|end|>``), read from the template:
    gpt-oss writes them in every reply and declares no ``response_template``."""
    marks = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>")
    if not all(m in tokens and m in text for m in marks):
        return None
    if "analysis" not in text or "final" not in text:
        return None
    return MessageFrame(
        header="<|start|>",
        kinds={},
        close="<|end|>",
        channel="<|channel|>",
        message="<|message|>",
        labels={
            "analysis": "reasoning_content",
            "commentary": "content",
            "final": "content",
        },
    )


def template_text(*sources: Any) -> str:
    """The chat template of the first of ``sources`` (tokenizer, processor) that has one, else ""."""
    for source in sources:
        text = _template_text(source)
        if text:
            return text
    return ""


def for_tokenizer(tokenizer: Any) -> ChatProfile:
    """``derive(tokenizer)`` once per tokenizer object (kept on it; a tokenizer that refuses attributes is derived each time)."""
    cached = getattr(tokenizer, "_yunshu_chat_profile", None)
    if isinstance(cached, ChatProfile):
        return cached
    profile = derive(tokenizer)
    with contextlib.suppress(Exception):  # a slotted / frozen tokenizer
        tokenizer._yunshu_chat_profile = profile
    return profile
