"""tool_boundaries (one decode per brace) equals the original per-tool scan on random prompts."""

import json
import random

import pytest

from yunshu_engine.prompt_caching import tool_boundaries


def _original(prompt, tools, controls):
    decoder = json.JSONDecoder()
    found = {}
    cursor = 0
    for i, tool in enumerate(tools):
        for at in range(cursor, len(prompt)):
            if prompt[at] != "{":
                continue
            try:
                obj, n = decoder.raw_decode(prompt[at:])
            except ValueError:
                continue
            if obj == tool or obj == tool.get("function"):
                cursor = at + n
                if i in controls:
                    found[i] = (cursor, controls[i])
                break
        else:
            if i in controls:
                raise ValueError("absent")
    return list(found.values())


def _case(rng):
    tools = [
        {"type": "function", "function": {"name": f"t{i}", "parameters": {"k": i}}}
        for i in range(rng.randint(0, 5))
    ]
    junk = ["{", "}", "{ not json", '{"a": 1}', "text ", "\n", '{"name": "t0"}', "}{"]
    parts = []
    for _ in range(rng.randint(0, 25)):
        roll = rng.random()
        if roll < 0.3 and tools:
            t = rng.choice(tools)
            parts.append(json.dumps(t if rng.random() < 0.5 else t["function"]))
        else:
            parts.append(rng.choice(junk))
    controls = {i: 300 + i for i in range(len(tools)) if rng.random() < 0.6}
    return "".join(parts), tools, controls


@pytest.mark.parametrize("seed", range(300))
def test_matches_the_original_scan(seed):
    prompt, tools, controls = _case(random.Random(seed))
    try:
        expected = _original(prompt, tools, controls)
    except ValueError:
        with pytest.raises(ValueError):
            tool_boundaries(prompt, tools, controls)
        return
    assert tool_boundaries(prompt, tools, controls) == expected
