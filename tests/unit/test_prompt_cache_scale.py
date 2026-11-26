"""Cache-plan boundary resolution scales with the prompt, not with markers x prompt or tools x braces."""

import json

import pytest

from yunshu_engine import prompt_caching as pc


class _Off(tuple):
    visits = 0

    def __iter__(self):
        type(self).visits += 1
        return super().__iter__()


class _Raw:
    """A fast tokenizer with one token per 4 characters."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        n = (len(text) + 3) // 4
        offs = [_Off((i * 4, min(len(text), i * 4 + 4))) for i in range(n)]
        return {"input_ids": list(range(n)), "offset_mapping": offs}


def _plan(markers: int, chars: int = 40000):
    unit = chars // markers
    names = [f"YUNSHUCACHEabcdef{i}END" for i in range(markers)]
    plain = "".join(("x" * (unit - 1)) for _ in names)
    marked = "".join(("x" * (unit - 1)) + m for m in names)
    return plain, marked, {m: 300 for m in names}


def test_token_boundaries_cost_does_not_grow_with_marker_count():
    work = []
    for m in (4, 16, 64):
        plain = "x" * 40000
        raw = _Raw()
        ids = list(range((len(plain) + 3) // 4))
        tok = type("T", (), {"_tokenizer": raw})()
        _Off.visits = 0
        points = pc.token_boundaries(
            plain, [(len(plain) * (i + 1) // (m + 1), 300) for i in range(m)], tok, ids
        )
        assert len(points) == m
        work.append(_Off.visits)
    assert (
        work[0] == work[1] == work[2]
    )  # one pass over the offsets, whatever the marker count


class _CountingStr(str):
    scanned = 0

    def find(self, sub, start=0, end=None):
        at = super().find(sub, start, len(self) if end is None else end)
        type(self).scanned += (at if at >= 0 else len(self)) - start
        return at

    def count(self, sub, *a):
        type(self).scanned += len(self)
        return super().count(sub, *a)

    def replace(self, *a):
        type(self).scanned += len(self)
        return super().replace(*a)


@pytest.mark.parametrize("markers", [4, 16, 64])
def test_rendered_boundaries_scan_the_text_a_constant_number_of_times(markers):
    plain, marked, table = _plan(markers)
    tok = type("T", (), {"_tokenizer": _Raw()})()
    ids = list(range((len(plain) + 3) // 4))
    _CountingStr.scanned = 0
    points = pc.rendered_boundaries(plain, _CountingStr(marked), table, tok, ids)
    assert len(points) == markers - 1 or len(points) == markers
    assert _CountingStr.scanned <= 3 * len(marked)


class _Decoder(json.JSONDecoder):
    calls = 0
    copied = 0
    prompt = None

    def raw_decode(self, s, idx=0):
        type(self).calls += 1
        if s is not type(self).prompt:
            type(self).copied += len(s)
        return super().raw_decode(s, idx)


def _decoder_patch(monkeypatch, prompt):
    _Decoder.calls = _Decoder.copied = 0
    _Decoder.prompt = prompt

    class _Json:
        JSONDecoder = _Decoder
        dumps = staticmethod(json.dumps)

    monkeypatch.setattr(pc, "json", _Json)


def _code_prompt(braces: int) -> str:
    # a template that does not render tools as JSON: every '{' is code, not a definition
    return "".join("def f%d(): { x: %d }\n" % (i, i) for i in range(braces))


@pytest.mark.parametrize("tools", [5, 20])
def test_tool_boundaries_decode_each_brace_once_without_copying(monkeypatch, tools):
    braces = 400
    prompt = _code_prompt(braces)
    _decoder_patch(monkeypatch, prompt)
    defs = [{"type": "function", "function": {"name": f"t{i}"}} for i in range(tools)]
    assert pc.tool_boundaries(prompt, defs, {}) == []
    assert _Decoder.copied == 0
    assert _Decoder.calls == braces  # not tools x braces


def test_rendered_boundaries_find_tools_once_for_both_passes(monkeypatch):
    braces = 300
    prompt = _code_prompt(braces)
    _decoder_patch(monkeypatch, prompt)
    marked = prompt + "YUNSHUCACHEabcdef0END"
    tok = type("T", (), {"_tokenizer": _Raw()})()
    ids = list(range((len(prompt) + 3) // 4))
    defs = [{"type": "function", "function": {"name": f"t{i}"}} for i in range(8)]
    pc.rendered_boundaries(
        prompt,
        marked,
        {"YUNSHUCACHEabcdef0END": 300},
        tok,
        ids,
        tools=defs,
        tool_controls={},
    )
    assert _Decoder.calls == braces


def test_tool_boundaries_keep_order_and_skip_nested_matches():
    a = {"name": "a", "parameters": {"type": "object"}}
    b = {"name": "b", "parameters": {"type": "object"}}
    prompt = f"x {json.dumps(b)} y {json.dumps(a)} z {json.dumps(b)} w"
    tools = [{"function": a}, {"function": b}]
    ends = pc.tool_boundaries(prompt, tools, {0: 1, 1: 2})
    assert ends == [
        (prompt.index(json.dumps(a)) + len(json.dumps(a)), 1),
        (prompt.rindex(json.dumps(b)) + len(json.dumps(b)), 2),
    ]
    with pytest.raises(ValueError, match="absent"):
        pc.tool_boundaries("none here", tools, {0: 1})
