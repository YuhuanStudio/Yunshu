"""A cell that asserts an exact output-token count must say so (``max_tokens_exact = true``): for a model with the catalog trait ``reasoning_cannot_disable`` the session adds the model's
reasoning length to every output-token limit, and an exact count (a 1-token logprob, ``max_tokens = 0``, ``ignore_eos``, a cancel bound) would silently change. The executors whose claim is
a token count (``reasoning_budget.EXACT_KINDS``) never scale and need no flag."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import reasoning_budget as rb  # noqa: E402
from yunshu_verify import spec  # noqa: E402

LIMITS = re.compile(
    r'"(?:max_tokens|max_output_tokens|max_completion_tokens|num_predict)": (\d+)'
)
COUNT_PATH = re.compile(r"(usage\.(completion|output)_tokens|eval_count)$")
CUT = {"length", "max_tokens", "max_output_tokens"}
CMP = ("eq", "lte", "lt", "in", "len_eq")


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def exact_reasons(params: dict) -> list[str]:
    """Why a cell's spec depends on an exact output-token count; empty when it does not."""
    why = []
    for d in walk(params):
        j = d.get("json")
        if not isinstance(j, str):
            continue
        if COUNT_PATH.search(j) and any(k in d for k in CMP):
            why.append(f"asserts {j} {[k for k in CMP if k in d]}")
        wanted = {str(x) for x in [d.get("eq"), *(d.get("in") or [])] if x is not None}
        if (
            re.search(r"(finish_reason|stop_reason|done_reason)$", j)
            and wanted
            and wanted <= CUT
        ):
            why.append(f"asserts {j} is a cut-off")
    text = json.dumps(params)
    if "ignore_eos" in text or '"min_tokens"' in text:
        why.append("forces the generated length (ignore_eos / min_tokens)")
    if any(int(n) <= 2 for n in LIMITS.findall(text)):
        why.append("a 0 - 2 token limit (a logprob / validation case)")
    return why


def test_every_cell_that_asserts_an_exact_token_count_says_so():
    missing = {}
    for c in spec.load_cells():
        if c.kind in rb.EXACT_KINDS or c.params.get("max_tokens_exact"):
            continue
        if why := exact_reasons(c.params):
            missing[c.id] = why
    assert not missing, (
        f"set `max_tokens_exact = true` on these cells (or drop the assertion): {missing}"
    )


def test_the_guard_sees_each_kind_of_exact_assertion():
    assert exact_reasons(
        {"steps": [{"expect": [{"json": "usage.completion_tokens", "eq": 0}]}]}
    )
    assert exact_reasons(
        {"steps": [{"expect": [{"json": "usage.completion_tokens", "lte": "${free}"}]}]}
    )
    assert exact_reasons(
        {"steps": [{"expect": [{"json": "choices.0.finish_reason", "eq": "length"}]}]}
    )
    assert exact_reasons({"steps": [{"json": {"max_tokens": 1}}]})
    assert exact_reasons({"steps": [{"json": {"ignore_eos": True, "max_tokens": 48}}]})
    assert not exact_reasons(
        {
            "steps": [
                {
                    "json": {"max_tokens": 24},
                    "expect": [
                        {"json": "choices.0.finish_reason", "in": ["stop", "length"]},
                        {"json": "usage.completion_tokens", "gte": 1},
                    ],
                }
            ]
        }
    )


def test_the_flagged_cells_exist_and_are_booleans():
    flagged = [c for c in spec.load_cells() if "max_tokens_exact" in c.params]
    assert len(flagged) >= 10 and all(
        c.params["max_tokens_exact"] is True for c in flagged
    )
