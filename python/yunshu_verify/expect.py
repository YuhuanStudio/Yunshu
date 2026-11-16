"""Expectation language of ``http_case`` steps: data, evaluated by one function.

An expectation is a table with one subject and one operator:

    {status = 200}                      {status = [200, 201]}
    {json = "data.0.id", type = "str"}  {header = "content-type", contains = "json"}
    {json = "choices.*.message.role", contains = "assistant"}   # `*` collects a list
    {text = true, contains = "ok"}      {json = "error.message", matches = "^no such"}
    {json = "error", absent = true}

A subject takes one or more operators, all of which must hold. Subjects: ``status``, ``json`` (a dotted path into the parsed body), ``header``, ``text`` (the raw body). For a
streamed step the body is ``{"events": [<data: payloads>], "done": <saw [DONE]>}``. Operators are in ``OPS``; a
path with no operator must exist.
"""

from __future__ import annotations

import json
import re
from typing import Any

MISSING = object()
_TYPES = {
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
    if got is MISSING:  # an absent field fails its expectation (FAIL), it must not crash the report (INFRA)
        return "<absent>"
    return got if isinstance(got, str) else json.dumps(got, sort_keys=True)


OPS = {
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
    "joined_contains": lambda got, want: isinstance(got, list) and want in "".join(map(_text, got)),
    "absent": lambda got, want: (got is MISSING) is bool(want),
    "joined_matches": lambda got, want: isinstance(got, list)
    and re.search(want, "".join(map(_text, got))) is not None,
    "all_null": lambda got, want: isinstance(got, list) and all(x is None for x in got) is bool(want),
    "null_except_last": lambda got, want: isinstance(got, list) and bool(got)
    and (all(x is None for x in got[:-1]) and got[-1] is not None) is bool(want),
    "each_has": lambda got, want: isinstance(got, list) and bool(got) and all(isinstance(x, dict) and all(k in x for k in want) for x in got),
    "increasing": lambda got, want: isinstance(got, list) and len(got) > 1 and (all(a < b for a, b in zip(got, got[1:], strict=False)) is bool(want)),
    "joined_nonempty": lambda got, want: isinstance(got, list) and bool("".join(map(_text, got)).strip()) is bool(want),
    "distinct_words_gte": lambda got, want: isinstance(got, str) and len(set(re.findall(r"\w+", got.casefold()))) >= want,
}  # fmt: skip
SUBJECTS = ("status", "json", "header", "text")


def lookup(doc: Any, path: str) -> Any:
    """Dotted path into dicts and lists (`a.0.b`); `*` maps over a list and collects what exists; MISSING if absent."""
    cur = [doc]
    star = False
    for part in path.split(".") if path else []:
        nxt = []
        for node in cur:
            if part == "*":
                star = True
                if isinstance(node, list):
                    nxt.extend(node)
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
    extra = set(exp) - set(ops) - set(SUBJECTS) - {"eq_sum", "joined_eq_path", "when"}
    if "when" in exp:
        validate(exp["when"], f"{where} when")
        if "when" in exp["when"]:
            raise ValueError(f"{where}: when does not nest")
    if "eq_sum" in exp and not (isinstance(exp["eq_sum"], list) and exp["eq_sum"]):
        raise ValueError(f"{where}: eq_sum is a non-empty list of json paths")
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)} in {exp}")
    if subjects[0] == "status" and ops:
        raise ValueError(f"{where}: status takes a number or a list, not an operator")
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


def _pieces(v) -> str:
    return "".join(x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str))


def check(
    exp: dict, status: int, headers: dict[str, str], body: Any, text: str
) -> str | None:
    """None when the expectation holds, else one sentence saying what was found."""
    if (
        "when" in exp
    ):  # a conditional expectation: it applies only when its `when` expectation holds
        if check(exp["when"], status, headers, body, text) is not None:
            return None
        exp = {k: v for k, v in exp.items() if k != "when"}
    if "status" in exp:
        want = exp["status"] if isinstance(exp["status"], list) else [exp["status"]]
        return None if status in want else f"status {status}, expected {want}"
    if "header" in exp:
        got = {k.lower(): v for k, v in headers.items()}.get(
            exp["header"].lower(), MISSING
        )
        label = f"header {exp['header']}"
    elif "text" in exp:
        got, label = text, "body text"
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
    if not ops and "eq_sum" not in exp and "joined_eq_path" not in exp:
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
            return f"{label} = {_text(got)[:120]!r} fails {op} {exp[op]!r}"
    return None
