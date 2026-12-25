"""Expectation language of ``http_case`` steps: data, evaluated by one function.

An expectation is a table with one subject and one operator:

    {status = 200}                      {status = [200, 201]}
    {json = "data.0.id", type = "str"}  {header = "content-type", contains = "json"}
    {json = "choices.*.message.role", contains = "assistant"}   # `*` collects a list
    {text = true, contains = "ok"}      {json = "error.message", matches = "^no such"}
    {json = "error", absent = true}

A subject takes one or more operators, all of which must hold. Subjects: ``status``, ``json`` (a dotted path into the parsed body), ``header``, ``text`` (the body decoded as text) and
``bytes`` (the raw body: ``{bytes = true, len_eq = 32044, starts_with = "RIFF"}``, for a binary answer such as a file). For a
streamed step the body is ``{"events": [<data: payloads>], "done": <saw [DONE]>}``. Operators are in ``OPS``; a
path with no operator must exist.
"""

from __future__ import annotations

import json
import re
from typing import Any, cast

MISSING = object()
_TYPES: dict[str, Any] = {
    "str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict,
    "number": (int, float), "null": type(None),
}  # fmt: skip


def _type(got, want) -> bool:
    if want == "int" and isinstance(got, bool):
        return False
    if want == "number" and isinstance(got, bool):
        return False
    return isinstance(got, _TYPES[want])


def _text(got) -> str:
    if (
        got is MISSING
    ):  # an absent field fails its expectation (FAIL), it must not crash the report (INFRA)
        return "<absent>"
    if isinstance(got, (bytes, bytearray)):
        return f"<{len(got)} bytes>"
    return got if isinstance(got, str) else json.dumps(got, sort_keys=True)


def _wav_ok(got, want) -> bool:
    """A 16-bit PCM WAV body judged by its header and samples: ``rate_gte``, ``seconds_between = [lo, hi]``, ``peak_gte`` (0..1 of full scale)."""
    import struct

    if (
        not isinstance(got, (bytes, bytearray))
        or got[:4] != b"RIFF"
        or got[8:12] != b"WAVE"
    ):
        return False
    pos, rate, ch, bits, data = 12, 0, 1, 16, b""
    while pos + 8 <= len(got):
        kind, size = got[pos : pos + 4], struct.unpack("<I", got[pos + 4 : pos + 8])[0]
        body = got[pos + 8 : pos + 8 + size]
        if kind == b"fmt ":
            _, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
        elif kind == b"data":
            data = bytes(body)
            break
        pos += 8 + size + (size & 1)
    if bits != 16 or rate <= 0 or not data:
        return False
    n = len(data) // 2
    samples = struct.unpack(f"<{n}h", data[: n * 2])
    seconds = n / ch / rate
    lo, hi = want.get("seconds_between", [0, float("inf")])
    peak = max(abs(x) for x in samples) / 32768.0
    return cast(
        "bool",
        rate >= want.get("rate_gte", 0)
        and lo <= seconds <= hi
        and peak >= want.get("peak_gte", 0.0),
    )


OPS = {
    "wav": lambda got, want: _wav_ok(got, want),
    "eq": lambda got, want: got == want,
    "ne": lambda got, want: got != want,
    "type": lambda got, want: _type(got, want),
    "nonempty": lambda got, want: bool(got) is bool(want) if got is not MISSING else False,
    "contains": lambda got, want: (want in got) if isinstance(got, (list, tuple, str, dict)) else False,
    "not_contains": lambda got, want: isinstance(got, (list, tuple, str, dict)) and want not in got,
    "matches": lambda got, want: isinstance(got, str) and re.search(want, got) is not None,
    "in": lambda got, want: got in want,
    "gt": lambda got, want: isinstance(got, (int, float)) and got > want,
    "gte": lambda got, want: isinstance(got, (int, float)) and got >= want,
    "lte": lambda got, want: isinstance(got, (int, float)) and got <= want,
    "len_gte": lambda got, want: hasattr(got, "__len__") and len(got) >= want,
    "len_eq": lambda got, want: hasattr(got, "__len__") and len(got) == want,
    "len_gt": lambda got, want: hasattr(got, "__len__") and len(got) > want,
    "starts_with": lambda got, want: isinstance(got, (bytes, str)) and got.startswith(want.encode() if isinstance(got, bytes) else want),
    "joined_contains": lambda got, want: isinstance(got, list) and want in "".join(map(_text, got)),
    "absent": lambda got, want: (got is MISSING) is bool(want),
    "joined_matches": lambda got, want: isinstance(got, list)
    and re.search(want, "".join(map(_text, got))) is not None,
    "json_valid": lambda got, want: _json_valid(got, want),
    "all_null": lambda got, want: isinstance(got, list) and all(x is None for x in got) is bool(want),
    "null_except_last": lambda got, want: isinstance(got, list) and bool(got)
    and (all(x is None for x in got[:-1]) and got[-1] is not None) is bool(want),
    "each_has": lambda got, want: isinstance(got, list) and bool(got) and all(isinstance(x, dict) and all(k in x for k in want) for x in got),
    "increasing": lambda got, want: isinstance(got, list) and len(got) > 1 and (all(a < b for a, b in zip(got, got[1:], strict=False)) is bool(want)),
    "nondecreasing": lambda got, want: isinstance(got, list) and len(got) > 1 and (all(a <= b for a, b in zip(got, got[1:], strict=False)) is bool(want)),
    "all_gt": lambda got, want: isinstance(got, list) and bool(got) and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > want for x in got),
    "all_eq": lambda got, want: isinstance(got, list) and bool(got) and all(x == want for x in got),
    "joined_eq": lambda got, want: isinstance(got, list) and "".join(map(_text, got)) == want,
    "all_lte": lambda got, want: isinstance(got, list) and bool(got) and all(isinstance(x, (int, float)) and not isinstance(x, bool) and x <= want for x in got),
    "joined_len_gte": lambda got, want: isinstance(got, list) and len("".join(map(_text, got))) >= want,
    "joined_nonempty": lambda got, want: isinstance(got, list) and bool("".join(map(_text, got)).strip()) is bool(want),
    "unique": lambda got, want: isinstance(got, list) and bool(got) and (len(set(map(_text, got))) == len(got)) is bool(want),
    "same_len": lambda got, want: isinstance(got, list) and bool(got) and all(hasattr(x, "__len__") for x in got) and (len({len(x) for x in got}) == 1) is bool(want),
    "keys_eq": lambda got, want: isinstance(got, dict) and isinstance(want, list) and sorted(got) == sorted(want),
    "all_nonempty": lambda got, want: isinstance(got, list) and bool(got) and all(isinstance(x, str) and bool(x.strip()) for x in got) is bool(want),
    "distinct_ratio_gte": lambda got, want: isinstance(got, str) and (lambda w: len(w) < 8 or len(set(w)) / len(w) >= want)(re.findall(r"\w+", got.casefold())),
    "distinct_words_gte": lambda got, want: isinstance(got, str) and len(set(re.findall(r"\w+", got.casefold()))) >= want,
}  # fmt: skip
SUBJECTS = (
    "status",
    "json",
    "header",
    "text",
    "bytes",
    "log",
    "jsonl",
)  # log: the server log file of the session (engagement lines); jsonl: a path into the body read as one JSON document per line (a Batch output file)
# field arithmetic: a value against another path of the same body (two json paths, a difference, a ratio)
PATH_OPS = ("gte_path", "lte_path", "eq_path")
ARITH = (*PATH_OPS, "eq_diff", "ratio_between")


def lookup(doc: Any, path: str) -> Any:
    """Dotted path into dicts and lists (`a.0.b`); `*` maps over a list and collects what exists, `?key=value` keeps the list items whose key equals the value; MISSING if absent."""
    cur = [doc]
    star = False
    for part in path.split(".") if path else []:
        nxt = []
        for node in cur:
            if part == "*":
                star = True
                if isinstance(node, list):
                    nxt.extend(node)
            elif (
                part.startswith("?") and "=" in part
            ):  # `?type=text`: the list items whose key equals the value (events of one type)
                star = True
                key, _, val = part[1:].partition("=")
                if isinstance(node, list):
                    nxt.extend(
                        x
                        for x in node
                        if isinstance(x, dict) and str(x.get(key)) == val
                    )
            elif isinstance(node, dict) and part in node:
                nxt.append(node[part])
            elif (
                isinstance(node, list)
                and part.lstrip("-").isdigit()
                and -len(node) <= int(part) < len(node)
            ):
                nxt.append(node[int(part)])
            elif not star:
                return MISSING
        cur = nxt
    return cur if star else cur[0]


def validate(exp: dict, where: str) -> None:
    """Reject a malformed expectation when the spec is loaded, so a typo fails the guard, not a run."""
    subjects = [s for s in SUBJECTS if s in exp]
    if len(subjects) != 1:
        raise ValueError(
            f"{where}: an expectation has exactly one subject of {SUBJECTS}: {exp}"
        )
    ops = [k for k in exp if k in OPS]
    arith = [k for k in ARITH if k in exp]
    extra = (
        set(exp)
        - set(ops)
        - set(SUBJECTS)
        - {"eq_sum", "joined_eq_path", "when", "over", *ARITH}
    )
    if "when" in exp:
        validate(exp["when"], f"{where} when")
        if "when" in exp["when"]:
            raise ValueError(f"{where}: when does not nest")
    if "eq_sum" in exp and not (isinstance(exp["eq_sum"], list) and exp["eq_sum"]):
        raise ValueError(f"{where}: eq_sum is a non-empty list of json paths")
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)} in {exp}")
    if subjects[0] == "status" and (ops or arith):
        raise ValueError(f"{where}: status takes a number or a list, not an operator")
    for k in PATH_OPS:
        if k in exp and not (isinstance(exp[k], str) and exp[k]):
            raise ValueError(f"{where}: {k} is the json path to compare with")
    if "eq_diff" in exp and not (
        isinstance(exp["eq_diff"], list)
        and len(exp["eq_diff"]) == 2
        and all(isinstance(q, str) and q for q in exp["eq_diff"])
    ):
        raise ValueError(
            f"{where}: eq_diff is two json paths [a, b]: the subject equals a - b"
        )
    if "ratio_between" in exp:
        rng = exp["ratio_between"]
        if not (
            isinstance(rng, list)
            and len(rng) == 2
            and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in rng
            )
        ):
            raise ValueError(f"{where}: ratio_between is [lo, hi]")
        if not 0 <= rng[0] <= rng[1]:
            raise ValueError(f"{where}: ratio_between needs 0 <= lo <= hi")
        if not (isinstance(exp.get("over"), str) and exp["over"]):
            raise ValueError(
                f"{where}: ratio_between divides the subject by the json path named in over"
            )
    if "over" in exp and "ratio_between" not in exp:
        raise ValueError(f"{where}: over is only the divisor of ratio_between")
    if "type" in exp and exp["type"] not in _TYPES:
        raise ValueError(f"{where}: unknown type {exp['type']!r}")
    if "distinct_words_gte" in exp:
        n = exp["distinct_words_gte"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"{where}: distinct_words_gte is a count of at least 1")
    if "matches" in exp:
        try:
            re.compile(exp["matches"])
        except re.error as exc:
            raise ValueError(f"{where}: bad regular expression: {exc}") from exc


def _json_valid(got: Any, schema: dict) -> bool:
    """``got`` (a value, a JSON text, or the pieces of one as a stream sends them) is valid against ``schema``."""
    from .executors.quality_eval import schema_problems

    if isinstance(got, list):
        got = _pieces(got)
    if isinstance(got, str):
        try:
            got = json.loads(got)
        except ValueError:
            return False
    return not schema_problems(got, schema)


def _pieces(v) -> str:
    return "".join(x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _arith(exp: dict, got: Any, body: Any, label: str) -> str | None:
    """The field arithmetic operators: each returns a sentence when it does not hold."""
    if got is MISSING:
        return f"{label} is absent"
    for k in PATH_OPS:
        if k not in exp:
            continue
        other = lookup(body, exp[k])
        if other is MISSING:
            return f"{label} is compared with {exp[k]}, which is absent"
        if k == "eq_path":
            if got != other:
                return f"{label} = {_text(got)[:60]!r} is not {exp[k]} = {_text(other)[:60]!r}"
        elif not (_num(got) and _num(other)):
            return f"{label} and {exp[k]} must both be numbers"
        elif (k == "gte_path" and got < other) or (k == "lte_path" and got > other):
            op = ">=" if k == "gte_path" else "<="
            return f"{label} = {got} is not {op} {exp[k]} = {other}"
    if "eq_diff" in exp:
        a, b = (lookup(body, q) for q in exp["eq_diff"])
        if not (_num(got) and _num(a) and _num(b)):
            return (
                f"{label} and {exp['eq_diff']} must all be numbers present in the body"
            )
        if got != a - b:
            return f"{label} = {got} is not {exp['eq_diff'][0]} - {exp['eq_diff'][1]} = {a - b}"
    if "ratio_between" in exp:
        lo, hi = exp["ratio_between"]
        d = lookup(body, exp["over"])
        if not (_num(got) and _num(d)) or d == 0:
            return f"{label} / {exp['over']} is undefined: the divisor is not a non-zero number"
        ratio = got / d
        if not lo <= ratio <= hi:
            return f"{label} / {exp['over']} = {ratio:.4g} is outside [{lo}, {hi}]"
    return None


def _streamed_text(body: Any, got: Any) -> str:
    """For a streamed step whose path matched nothing, the text the model did stream (the reason a citation / tool path is empty)."""
    if (
        got != []
        or not isinstance(body, dict)
        or not isinstance(body.get("events"), list)
    ):
        return ""
    parts = []
    for ev in body["events"]:
        d = ev.get("delta") if isinstance(ev, dict) else None
        if isinstance(d, dict) and isinstance(d.get("text"), str):
            parts.append(d["text"])
    return f"; streamed text: {''.join(parts)[:160]!r}" if parts else ""


def check(
    exp: dict,
    status: int,
    headers: dict[str, str],
    body: Any,
    text: str,
    raw: bytes | None = None,
) -> str | None:
    """None when the expectation holds, else one sentence saying what was found."""
    if (
        "when" in exp
    ):  # a conditional expectation: it applies only when its `when` expectation holds
        if check(exp["when"], status, headers, body, text, raw) is not None:
            return None
        exp = {k: v for k, v in exp.items() if k != "when"}
    if "status" in exp:
        want = exp["status"] if isinstance(exp["status"], list) else [exp["status"]]
        if status in want:
            return None
        return f"status {status}, expected {want}" + (
            f" (body: {text[:160]})" if text else ""
        )
    if "header" in exp:
        got = {k.lower(): v for k, v in headers.items()}.get(
            exp["header"].lower(), MISSING
        )
        label = f"header {exp['header']}"
    elif "text" in exp:
        got, label = text, "body text"
    elif "bytes" in exp:
        got, label = (MISSING if raw is None else raw), "body bytes"
    elif "log" in exp:
        got, label = (
            text,
            "server log",
        )  # the caller passes the log file's text for a log expectation
    elif "jsonl" in exp:
        label = f"jsonl {exp['jsonl']}"
        try:
            rows = [
                json.loads(line) for line in (text or "").splitlines() if line.strip()
            ]
        except ValueError:
            return f"{label}: the body is not one JSON document per line"
        got = lookup(rows, exp["jsonl"])
    else:
        got = lookup(body, exp["json"])
        label = f"json {exp['json']}"
    ops = [k for k in exp if k in OPS]
    if (
        "eq_sum" in exp
    ):  # the value equals the sum of the numbers at the given paths of the same body
        parts = [lookup(body, q) for q in exp["eq_sum"]]
        if any(
            not isinstance(v, (int, float)) or isinstance(v, bool) for v in parts
        ) or got != sum(parts):
            return f"{label} = {_text(got)[:60]!r} is not the sum of {exp['eq_sum']} = {parts}"
    if (
        "joined_eq_path" in exp
    ):  # the text pieces at this path joined equal the pieces at another path of the same body
        other = lookup(body, exp["joined_eq_path"])
        if other is MISSING or got is MISSING or _pieces(got) != _pieces(other):
            return f"{label} joined is not the text joined from {exp['joined_eq_path']}"
    arith_msg = _arith(exp, got, body, label) if any(k in exp for k in ARITH) else None
    if arith_msg:
        return arith_msg
    if (
        not ops
        and "eq_sum" not in exp
        and "joined_eq_path" not in exp
        and not any(k in exp for k in ARITH)
    ):
        return None if got is not MISSING else f"{label} is absent"
    if not ops:
        return None
    for op in ops:
        if op == "absent":
            if not OPS[op](got, exp[op]):
                return f"{label} is {'present' if exp[op] else 'absent'}, expected the opposite"
        elif got is MISSING:
            return (
                None if op == "nonempty" and exp[op] is False else f"{label} is absent"
            )
        elif not OPS[op](got, exp[op]):
            shown = _text(got)[:120]
            if (
                "log" in exp and isinstance(got, str)
            ):  # the head of a server log is a banner: show the lines the expectation is about
                words = re.findall(r"[A-Za-z]{4,}", str(exp[op]))
                lines = [
                    ln.strip()[:200]
                    for ln in got.splitlines()
                    if any(w.lower() in ln.lower() for w in words)
                ][:4]
                shown = " | ".join(lines) if lines else shown
            return f"{label} = {shown!r} fails {op} {exp[op]!r}" + _streamed_text(
                body, got
            )
    return None
