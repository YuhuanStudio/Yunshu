"""Prompt cache intent and diagnostic rendering; never modify the model's prompt.

Markers ride through the gateway's existing conversion, then live only in a
shadow request. The renderer must reproduce the unmarked prompt byte for byte.
The full tokenization determines seams; a token straddling a seam is replayed.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import uuid
from bisect import bisect_left, bisect_right


def ttl(control: dict) -> int:
    if control.get("type") != "ephemeral" or control.get("ttl", "5m") not in (
        "5m",
        "1h",
    ):
        raise ValueError("cache_control requires type=ephemeral and ttl=5m or 1h")
    return 3600 if control.get("ttl") == "1h" else 300


def mark_anthropic(req) -> dict:
    """Add diagnostic markers before conversion; caller strips them before serving."""
    markers: dict[str, int] = {}
    tools = {}
    marker_ends = {}
    write_markers = set()
    write_tools = set()
    source_blocks = [
        b
        for c in [req.system, *(m.content for m in req.messages)]
        if isinstance(c, list)
        for b in c
        if isinstance(b, dict)
    ]
    active = bool(
        getattr(req, "cache_control", None)
        or any(b.get("cache_control") for b in source_blocks)
        or any(getattr(t, "cache_control", None) for t in (req.tools or []))
    )
    nonce = "YUNSHUCACHE" + uuid.uuid4().hex

    def blocks(content):
        content = copy.deepcopy(content)
        if not active:
            return content
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            return content
        for block in content:
            control = block.get("cache_control")
            if not control and block.get("type") not in (
                "text",
                "tool_use",
                "tool_result",
                "image",
                "document",
            ):
                continue
            marker = nonce + str(len(markers)) + "END"
            duration = ttl(control) if control else 300
            if control:
                write_markers.add(marker)
            # These fields are preserved by the existing converter. Other blocks
            # are resolved after rendering through their serialized representation.
            key = "text" if block.get("type") == "text" else None
            if key and not block.get(key) and not control:
                continue
            if (
                block.get("type") == "document"
                and (block.get("source") or {}).get("type") == "text"
            ):
                block["_yunshu_cache_marker"] = marker
                markers[marker] = duration
            elif key:
                block[key] = block.get(key, "") + marker
                markers[marker] = duration
            elif block.get("type") == "tool_result" and isinstance(
                block.get("content"), str
            ):
                block["content"] += marker
                markers[marker] = duration
            elif block.get("type") == "tool_use":
                block["_yunshu_cache_marker"] = marker
                markers[marker] = duration
                marker_ends[marker] = "tool_use"
            elif block.get("type") == "thinking":
                block["thinking"] = block.get("thinking", "") + marker
                markers[marker] = duration
            elif block.get("type") == "image":
                block["_yunshu_cache_marker"] = marker
                markers[marker] = duration
            elif block.get("type") == "tool_result" and isinstance(
                block.get("content"), list
            ):
                inner = block["content"]
                last = next(
                    (b for b in reversed(inner) if b.get("type") == "text"), None
                )
                if last is None or inner[-1] is not last:
                    # no text endpoint to carry the marker (a tool result that ends in an
                    # image, as Claude Code sends screenshots): the Anthropic API accepts the
                    # breakpoint, and the prefix cache keys on the prompt anyway, so this
                    # breakpoint is skipped instead of failing the request with a 400
                    continue
                last["text"] += marker
                markers[marker] = duration
            else:
                raise ValueError(
                    "cache_control block has no supported rendered endpoint"
                )
        return content

    automatic = getattr(req, "cache_control", None)
    if automatic:
        # Automatic caching moves to the last eligible source content block;
        # an identical explicit marker there uses the same write slot.
        duration = ttl(automatic)
        for message in reversed(req.messages):
            content = copy.deepcopy(message.content)
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if not isinstance(content, list):
                continue
            candidate = next(
                (
                    b
                    for b in reversed(content)
                    if b.get("type") in ("text", "document", "tool_result")
                ),
                None,
            )
            if candidate is None:
                continue
            existing = candidate.get("cache_control")
            if existing and ttl(existing) != duration:
                raise ValueError(
                    "automatic and final explicit cache_control TTL differ"
                )
            candidate["cache_control"] = automatic
            index = req.messages.index(message)
            req.messages[index] = message.model_copy(update={"content": content})
            break
    req.system = blocks(req.system)
    req.messages = [
        m.model_copy(update={"content": blocks(m.content)}) for m in req.messages
    ]
    for i, tool in enumerate(req.tools or []):
        control = getattr(tool, "cache_control", None)
        if control:
            tools[i] = ttl(control)
            write_tools.add(i)
        elif active:
            tools[i] = 300
    if len(write_markers) + len(write_tools) > 4:
        raise ValueError("at most four cache_control breakpoints are supported")
    return {
        "markers": markers,
        "marker_ends": marker_ends,
        "write_markers": write_markers,
        "write_tools": write_tools,
        "tools": tools,
        "points": [],
        "written": 0,
        "resolved": False,
    }


def strip_markers(value, markers):
    if isinstance(value, str):
        for marker in markers:
            value = value.replace(marker, "")
        return value
    if isinstance(value, list):
        return [strip_markers(v, markers) for v in value]
    if isinstance(value, dict):
        return {k: strip_markers(v, markers) for k, v in value.items()}
    return value


def _tool_ends(prompt: str, tools: list[dict]) -> list[int | None]:
    """End offset of each tool's rendered JSON definition (None when the template has none).

    Every ``{`` is decoded at most once for all tools (``raw_decode(prompt, at)`` parses in place,
    ``str.find`` jumps between braces), and only successful decodes are revisited by later tools.
    """
    decoder = json.JSONDecoder()
    # (start, object, length) of every JSON object
    parsed: list[tuple[int, object, int]] = []
    starts: list[int] = []
    scan = 0  # next offset to look for a '{' from
    ends: list[int | None] = []
    cursor = 0
    for tool in tools:
        wanted = (tool, tool.get("function"))
        end = None
        scan = max(scan, cursor)
        k = bisect_left(starts, cursor)
        while True:
            while k < len(parsed):
                _, obj, n = parsed[k]
                if obj == wanted[0] or obj == wanted[1]:
                    end = starts[k] + n
                    break
                k += 1
            if end is not None:
                break
            at = prompt.find("{", scan)
            if at < 0:
                scan = len(prompt)
                break
            scan = at + 1
            try:
                obj, stop = decoder.raw_decode(prompt, at)
            except ValueError:
                continue
            parsed.append((at, obj, stop - at))
            starts.append(at)
        if end is not None:
            cursor = end
        ends.append(end)
    return ends


def tool_boundaries(
    prompt: str, tools: list[dict], controls: dict[int, int]
) -> list[tuple[int, int]]:
    """Find complete template-rendered JSON definitions, including closing braces.

    Accept either OpenAI's function wrapper or the function itself; compare
    parsed objects so escaping, whitespace and key order cannot fool us.
    """
    return _tool_boundaries_from(_tool_ends(prompt, tools), controls)


def _tool_boundaries_from(
    ends: list[int | None], controls: dict[int, int]
) -> list[tuple[int, int]]:
    found = []
    for i, end in enumerate(ends):
        if i not in controls:
            continue
        if end is None:
            raise ValueError("tool cache breakpoint is absent from rendered template")
        found.append((end, controls[i]))
    return found


def token_boundaries(
    prompt, char_points, tokenizer, ids, *, return_map=False, reach_of=None
):
    """Map rendered character endpoints against the actual full token IDs."""
    # A fast tokenizer's full-prompt offsets handle byte-fallback and non-ASCII
    # token seams. Verify its IDs against the engine's tokenization first.
    raw = getattr(tokenizer, "_tokenizer", tokenizer)
    offsets = None
    reach = None
    if reach_of is not None:
        # the engine's prefix cache knows the reach of the tokens it kept from the previous turn: only the new tail is encoded
        reach = reach_of(prompt, ids)
        if reach is not None and len(reach) != len(ids):
            reach = None
    if reach is not None:
        pass
    elif callable(raw):
        try:
            enc = raw(prompt, add_special_tokens=False, return_offsets_mapping=True)
            plain = list(enc["input_ids"])
            shift = len(ids) - len(plain)
            if shift in (0, 1) and list(ids[shift:]) == plain:
                offsets = [(0, 0)] * shift + list(enc["offset_mapping"])
        except (TypeError, ValueError, NotImplementedError, KeyError):
            pass
    points = []
    endpoint_map = {}
    if offsets is not None:
        # Prefix only: a special token with offset (0,0) later in the sequence must never jump
        # over intervening uncached content. The running maximum of (start, end) is monotone, so
        # the count of leading tokens inside a character endpoint is one bisect, not a walk.
        reach = list(itertools.accumulate((max(a, b) for a, b in offsets), max))
    for char_end, duration in char_points:
        if reach is not None:
            n = bisect_right(reach, char_end)
        else:
            # No substring count: retain only IDs identical to the full render.
            try:
                prefix = tokenizer.encode(prompt[:char_end], add_special_tokens=False)
            except TypeError:
                prefix = tokenizer.encode(prompt[:char_end])
            n = 0
            for a, b in zip(ids, prefix, strict=False):
                if a != b:
                    break
                n += 1
        if 0 < n < len(ids):
            points.append((n, duration))
            endpoint_map[char_end] = (n, duration)
    points = sorted(set(points))
    return (points, endpoint_map) if return_map else points


def _json_object_end_after(text: str, at: int) -> int | None:
    """Largest end offset of a JSON value that starts at a ``{`` before ``at`` and ends past it.

    ``raw_decode(text, start)`` parses in place (the old ``text[start:]`` copied the whole tail for
    every brace) and ``str.find`` jumps between braces."""
    decoder = json.JSONDecoder()
    best = None
    start = text.find("{", 0, at)
    while start >= 0:
        try:
            _, end = decoder.raw_decode(text, start)
        except ValueError:
            end = -1
        if end > at and (best is None or end > best):
            best = end
        start = text.find("{", start + 1, at)
    return best


def _marker_occurrences(text: str, markers) -> dict[str, list[int]]:
    """Every start offset of every marker in one pass over ``text``.

    Markers are ``nonce + index + "END"``: the shared prefix is searched with ``str.find`` and the
    marker at each hit is looked up by length, so the cost is linear in the text plus the markers
    instead of one scan of the whole text per marker."""
    out: dict[str, list[int]] = {m: [] for m in markers}
    if not out:
        return out
    names = list(out)
    prefix = os.path.commonprefix(names)
    if len(prefix) < 8:
        for m in names:
            at = text.find(m)
            while at >= 0:
                out[m].append(at)
                at = text.find(m, at + len(m))
        return out
    sizes = sorted({len(m) for m in names})
    at = text.find(prefix)
    while at >= 0:
        for size in sizes:
            hit = text[at : at + size]
            if hit in out:
                out[hit].append(at)
                at = text.find(prefix, at + size)
                break
        else:
            at = text.find(prefix, at + 1)
    return out


def _strip_found(text: str, occurrences: dict[str, list[int]], markers) -> str:
    """``strip_markers(text, markers)`` from the offsets ``_marker_occurrences`` already found."""
    cuts = sorted((at, len(m)) for m, occ in occurrences.items() for at in occ)
    parts = []
    last = 0
    for at, size in cuts:
        parts.append(text[last:at])
        last = at + size
    parts.append(text[last:])
    return "".join(parts)


def rendered_boundaries(
    prompt,
    marked_prompt,
    markers,
    tokenizer,
    ids,
    *,
    tools=None,
    tool_controls=None,
    marker_ends=None,
    selection=None,
    reach_of=None,
):
    chars = []
    write_chars = set()
    marker_chars = {}
    occurrences = _marker_occurrences(marked_prompt, markers)
    positions = {m: (occ[0] if occ else -1) for m, occ in occurrences.items()}
    placed = sorted((pos, len(m)) for m, pos in positions.items() if pos >= 0)
    placed_at = [pos for pos, _ in placed]
    placed_len = list(itertools.accumulate(size for _, size in placed))
    for marker, duration in markers.items():
        at = positions[marker]
        if at < 0 or len(occurrences[marker]) != 1:
            raise ValueError(
                "cache breakpoint was removed or duplicated by rendered template"
                f" (marker {list(markers).index(marker) + 1} of {len(markers)}, "
                f"found {len(occurrences[marker])} times)"
            )
        end = at
        if (marker_ends or {}).get(marker) == "tool_use":
            close = marked_prompt.find("</tool_call>", at)
            if close >= 0:
                end = close + len("</tool_call>")
            else:
                end = _json_object_end_after(marked_prompt, at)
                if end is None:
                    raise ValueError(
                        "tool_use cache endpoint is absent from rendered template"
                    )
        k = bisect_left(placed_at, end)  # markers rendered before this endpoint
        end -= placed_len[k - 1] if k else 0
        chars.append((end, duration))
        marker_chars[marker] = end
        if selection is None or marker in selection.get("write_markers", markers):
            write_chars.add(end)
    if _strip_found(marked_prompt, occurrences, markers) != prompt:
        raise ValueError("cache diagnostic render differs from original prompt")
    if len(chars) != len(markers):
        raise ValueError("cache breakpoint was removed by the rendered template")
    tool_ends = _tool_ends(prompt, tools or [])
    tool_chars = _tool_boundaries_from(tool_ends, tool_controls or {})
    chars.extend(tool_chars)
    selected_tools = (selection or {}).get("write_tools", tool_controls or {})
    write_chars.update(
        n
        for n, _ in _tool_boundaries_from(
            tool_ends,
            {i: d for i, d in (tool_controls or {}).items() if i in selected_tools},
        )
    )
    points, endpoint_map = token_boundaries(
        prompt, chars, tokenizer, ids, return_map=True, reach_of=reach_of
    )
    if selection is None:
        return points
    if tool_chars and selection.get("protocol") != "openai":
        # The end of the tool list is the longest prefix that different sessions of one client share
        # (the system text after it carries per-session fields such as Claude Code's billing-header
        # hash), so it is always a checkpoint, whether or not the client marked it.
        write_chars.add(max(n for n, _ in tool_chars))
    writes = sorted({endpoint_map[n] for n in write_chars if n in endpoint_map})
    if selection.get("protocol") == "openai":
        lookup = {n for n, _ in writes}
        if selection.get("mode") == "implicit":
            lookup.update(
                endpoint_map[marker_chars[m]][0]
                for m in selection["eligible_markers"][-21:]
                if marker_chars[m] in endpoint_map
            )
        return {"points": points, "writes": writes, "lookup_points": sorted(lookup)}
    # Numerical seams stay stable when a moving breakpoint changes its lookup
    # window. Only requested endpoints incur a checkpoint clone/write.
    lookup = set()
    positions = sorted({n for n, _ in points})
    for n, _ in writes:
        index = positions.index(n)
        lookup.update(positions[max(0, index - 20) : index + 1])
    return {"points": points, "writes": writes, "lookup_points": sorted(lookup)}


def canonical_step_end(start: int, limit: int, step: int, boundaries=()) -> int:
    """Same absolute numerical spans for a cold request and a restored suffix."""
    end = min(limit, (start // step + 1) * step)
    idx = bisect_right(boundaries, start)
    if idx < len(boundaries):
        end = min(end, boundaries[idx])
    return end


def openai_plan(messages, options=None):
    """OpenAI explicit/implicit endpoints; old automatic APC stays the default."""
    options = options or {}
    mode = options.get("mode", "implicit")
    if mode not in ("explicit", "implicit"):
        raise ValueError("prompt_cache_options.mode must be explicit or implicit")
    marked = any(
        p.get("prompt_cache_breakpoint")
        for m in messages
        for p in (m.get("content") if isinstance(m.get("content"), list) else [])
        if isinstance(p, dict)
    )
    if not marked and not options.get("mode"):
        return None
    shadow = copy.deepcopy(messages)
    markers: dict[str, int] = {}
    writes: set[str] = set()
    eligible: list[str] = []
    head = None
    leading = True
    nonce = "YUNSHUOPENAICACHE" + uuid.uuid4().hex
    duration = options.get("ttl") or "30m"
    durations = {"30m": 1800, "24h": 86400, "in_memory": 300}
    if duration not in durations:
        raise ValueError(
            "prompt_cache_options.ttl must be 30m (legacy retention: in_memory or 24h)"
        )
    seconds = durations[duration]
    for message in shadow:
        content = message.get("content")
        last = None
        if isinstance(content, str) and content:
            marker = nonce + str(len(markers)) + "END"
            message["content"] = content + marker
            markers[marker] = seconds
            last = marker
        elif isinstance(content, list):
            for block in content:
                explicit = bool(block.get("prompt_cache_breakpoint"))
                if block.get("type") not in ("text", "input_text", "output_text"):
                    if explicit:
                        raise ValueError(
                            "OpenAI prompt_cache_breakpoint requires a text block"
                        )
                    continue
                marker = nonce + str(len(markers)) + "END"
                block["text"] = block.get("text", "") + marker
                markers[marker] = seconds
                last = marker
                if explicit:
                    writes.add(marker)
        if leading and message.get("role") in ("system", "developer"):
            head = last or head
        else:
            leading = False
        if last and message.get("role") in ("user", "tool", "system", "developer"):
            eligible.append(last)
    if mode == "implicit" and eligible:
        writes.add(eligible[-1])
        # Hybrid state cannot be sliced from the latest user endpoint back to
        # a system head. Keep the existing local APC head policy under budgets.
        if head and len(writes) < 4:
            writes.add(head)
    if len(writes) > 4:
        raise ValueError(
            "at most four prompt cache writes are supported (implicit uses one slot)"
        )
    return {
        "messages": shadow,
        "markers": markers,
        "tools": {},
        "write_markers": writes,
        "write_tools": set(),
        "eligible_markers": eligible,
        "protocol": "openai",
        "mode": mode,
        "points": [],
        "written": 0,
        "resolved": False,
    }


def image_token_wrappers(processor):
    """Declared processor delimiters around an expanded image (e.g. Gemma 4)."""
    tok = getattr(processor, "tokenizer", processor)
    image_id = getattr(
        processor, "image_token_id", getattr(tok, "image_token_id", None)
    )
    begin = getattr(processor, "boi_token", getattr(tok, "boi_token", None))
    end = getattr(processor, "eoi_token", getattr(tok, "eoi_token", None))
    if image_id is None or not begin or not end or not hasattr(tok, "encode"):
        return {}
    left = tuple(tok.encode(str(begin), add_special_tokens=False))
    right = tuple(tok.encode(str(end), add_special_tokens=False))
    return {int(image_id): (left, right)} if left and right else {}


def expanded_boundaries(plain, expanded, points, media_ids, media_wrappers=None):
    """Map verified processor repetitions without guessing placeholder lengths.

    Non-media tokens must be identical. A media run maps only its start and
    end; there is no checkpoint inside an encoded image/audio/video span.
    """
    mapping = {0: 0}
    i = j = 0
    while i < len(plain) and j < len(expanded):
        token = plain[i]
        wrapper = (media_wrappers or {}).get(token) if token in media_ids else None
        if wrapper and token != expanded[j]:
            left, right = wrapper
            if tuple(expanded[j : j + len(left)]) != tuple(left):
                raise ValueError("processor media begin delimiter differs")
            j += len(left)
            start = j
            while j < len(expanded) and expanded[j] == token:
                j += 1
            if j == start or tuple(expanded[j : j + len(right)]) != tuple(right):
                raise ValueError("processor media end delimiter differs")
            j += len(right)
            i += 1
            mapping[i] = j  # full encoded image, including its delimiters
            continue
        if token != expanded[j]:
            raise ValueError(
                "processor tokens differ outside a verified media expansion"
            )
        if token in media_ids:
            a = i
            while i < len(plain) and plain[i] == token:
                i += 1
            while j < len(expanded) and expanded[j] == token:
                j += 1
            # Endpoint only: the processor's actual run length is authoritative.
            mapping[i] = j
            if i == a:
                raise ValueError("empty processor media span")
        else:
            i += 1
            j += 1
            mapping[i] = j
    if i != len(plain) or j != len(expanded):
        raise ValueError("processor tokenization does not match the rendered template")
    if any(n not in mapping for n, _ in points):
        raise ValueError("cache breakpoint cuts a processor media span")
    return [(mapping[n], duration) for n, duration in points]


def trim_safe_shadow(value, markers):
    """Let a template trim the same trailing whitespace as the real prompt."""
    if isinstance(value, str):
        for marker in markers:
            if value.endswith(marker):
                before = value[: -len(marker)]
                text = before.rstrip()
                value = text + marker + before[len(text) :]
        return value
    if isinstance(value, list):
        return [trim_safe_shadow(v, markers) for v in value]
    if isinstance(value, dict):
        return {k: trim_safe_shadow(v, markers) for k, v in value.items()}
    return value


def align_prefill_plan(plan, alignment=64, *, maximum, minimum=0, floor=None):
    """Treat cache hints as upper bounds on reusable, complete recurrence blocks.

    Multiple hints in one block share one checkpoint with the longest requested
    retention. A hint shorter than one safe block simply writes no checkpoint;
    it must never make an otherwise valid chat fail.
    """

    if floor is None:

        def floor(n):
            return n // alignment * alignment

    def points(values):
        merged = {}
        for n, ttl in values:
            n = floor(min(n, maximum))
            if n > 0 and n >= minimum:
                merged[n] = max(ttl, merged.get(n, ttl))
        return sorted(merged.items())

    result = dict(plan)
    result["points"] = points(plan.get("points", []))
    result["writes"] = points(plan.get("writes", plan.get("points", [])))
    result["lookup_points"] = sorted(
        {
            floor(min(n, maximum))
            for n in plan.get("lookup_points", [n for n, _ in plan.get("points", [])])
            if floor(min(n, maximum)) > 0 and floor(min(n, maximum)) >= minimum
        }
    )
    return result
