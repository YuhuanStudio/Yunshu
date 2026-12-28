#!/usr/bin/env python3
"""CPU-only sampled native/llguidance JSON differential and 40-tool mask timings.

Run from the worktree with PYTHONPATH=python and scripts/dev/cputest. Uses a byte
vocabulary for the differential and optionally a local HF tokenizer for timing;
never loads weights or downloads files. Results describe samples, not set equality.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper
from tests.support.tool_grammar_cases import (
    FAMILIES,
    WIRE,
    accepts,
    case,
    render,
    source,
)

from yunshu_engine import tool_call_grammar as tcg


def differential(seeds: int) -> dict:
    rows = []
    totals = {f: {"samples": 0, "differences": 0} for f in FAMILIES}
    tok = LLTokenizer(TokenizerWrapper(WIRE))
    scenarios = [(f"seed_{seed}", *case(seed)) for seed in range(seeds)]
    base = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city", "days"],
        "additionalProperties": False,
    }
    scenarios.extend(
        [
            (
                "bounds",
                {
                    **base,
                    "properties": {
                        "city": {"type": "string", "minLength": 2, "maxLength": 5},
                        "days": {"type": "integer", "minimum": 0, "maximum": 3},
                    },
                },
                {"city": "abc", "days": 1},
            ),
            (
                "open_properties",
                {**base, "additionalProperties": True},
                {"city": "abc", "days": 1},
            ),
            (
                "integer_enum",
                {
                    **base,
                    "properties": {
                        **base["properties"],
                        "days": {"type": "integer", "enum": [1, 2]},
                    },
                },
                {"city": "abc", "days": 1},
            ),
            (
                "array_bounds",
                {
                    **base,
                    "properties": {
                        **base["properties"],
                        "meta": {
                            "type": "object",
                            "properties": {
                                "tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                    "maxItems": 2,
                                }
                            },
                            "required": ["tags"],
                            "additionalProperties": False,
                        },
                    },
                },
                {"city": "abc", "days": 1, "meta": {"tags": ["a"]}},
            ),
        ]
    )
    for scenario, schema, args in scenarios:
        candidates = {
            "valid": args,
            "missing_required": {k: v for k, v in args.items() if k != "days"},
            "string_as_number": {**args, "city": 7},
            "number_as_string": {**args, "days": "7"},
            "extra_key": {**args, "extra": True},
            "null_string": {**args, "city": "null"},
            "native_quote_literal": {**args, "city": 'literal <|"|> data'},
            "reversed_keys": dict(reversed(list(args.items()))),
            "duplicate": args,
        }
        if scenario == "bounds":
            candidates.update(
                {
                    "too_short": {**args, "city": ""},
                    "too_long": {**args, "city": "toolong"},
                    "below_min": {**args, "days": -1},
                    "above_max": {**args, "days": 4},
                }
            )
        if scenario == "integer_enum":
            candidates["outside_enum"] = {**args, "days": 3}
        if scenario == "array_bounds":
            candidates.update(
                {
                    "empty_array": {**args, "meta": {"tags": []}},
                    "oversized_array": {**args, "meta": {"tags": ["a", "b", "c"]}},
                }
            )
        json_grammar = LLMatcher.grammar_from_json_schema(json.dumps(schema))
        for family in FAMILIES:
            native = LLMatcher.grammar_from_lark(source(family, schema))
            for label, values in candidates.items():
                raw = json.dumps(values, ensure_ascii=False)
                wire = render(family, values, duplicate=label == "duplicate")
                if label == "duplicate":
                    raw = raw.replace('"city":', '"city":"other","city":', 1)
                own = accepts(native, wire, tok)
                reference = accepts(json_grammar, raw, tok)
                totals[family]["samples"] += 1
                if own != reference:
                    totals[family]["differences"] += 1
                    rows.append(
                        {
                            "family": family,
                            "schema": scenario,
                            "case": label,
                            "native_accepts": own,
                            "llguidance_json_accepts": reference,
                            "arguments": raw,
                            "wire": wire,
                        }
                    )
    return {"totals": totals, "differences": rows}


def nested_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "meta": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {
                        "type": "object",
                        "properties": {
                            "enabled": {"type": "boolean"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["enabled"],
                        "additionalProperties": False,
                    },
                },
                "required": ["tags"],
                "additionalProperties": False,
            },
        },
        "required": ["city", "days"],
        "additionalProperties": False,
    }


def mask_timings(tokenizer_path: str | None) -> dict:
    schema = nested_schema()
    specs = [tcg.ToolSpec(f"tool_{i:02d}", schema) for i in range(40)]
    tok = LLTokenizer(TokenizerWrapper(WIRE))
    rows = {}
    for family in FAMILIES:
        runs = []
        for _ in range(2):
            start = time.perf_counter()
            lark = source(family, schema, specs=specs)
            built = time.perf_counter()
            grammar = tcg.ToolGrammar(
                lark,
                tok,
                start_id=-1,
                end_id=-1,
                think_end_id=None,
                forced=True,
                style=family,
            )
            compiled = time.perf_counter()
            guide = grammar.guide()
            mask = guide.mask()
            first = time.perf_counter()
            assert mask is not None
            mask2 = guide.mask()
            second = time.perf_counter()
            assert (mask == mask2).all()
            runs.append(
                {
                    "source_ms": (built - start) * 1000,
                    "compile_ms": (compiled - built) * 1000,
                    "guide_and_first_mask_ms": (first - compiled) * 1000,
                    "second_mask_ms": (second - first) * 1000,
                    "total_to_first_mask_ms": (first - start) * 1000,
                }
            )
        rows[family] = runs
    result = {
        "byte_vocab_size": tok.vocab_size,
        "tools": 40,
        "schema": schema,
        "families": rows,
    }
    if tokenizer_path:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        tools = [{"name": s.name, "parameters": s.parameters} for s in specs]
        runs = []
        for _ in range(2):
            start = time.perf_counter()
            grammar = tcg.compile_tool_grammar(
                tools, hf, len(hf), tool_choice="required"
            )
            compiled = time.perf_counter()
            assert grammar is not None
            guide = grammar.guide()
            mask = guide.mask()
            first = time.perf_counter()
            assert mask is not None
            mask2 = guide.mask()
            second = time.perf_counter()
            assert (mask == mask2).all()
            runs.append(
                {
                    "compile_including_token_table_ms": (compiled - start) * 1000,
                    "guide_and_first_mask_ms": (first - compiled) * 1000,
                    "second_mask_ms": (second - first) * 1000,
                    "total_to_first_mask_ms": (first - start) * 1000,
                }
            )
        prefix = (
            "<tool_call>\n<function=tool_00>\n<parameter=city>\nx\n</parameter>\n"
            "<parameter=days>\n1\n</parameter>\n<parameter=meta>\n"
            '{"tags": ["a"], "options": {"enabled":'
        )
        guide = grammar.guide()
        for token in hf.encode(prefix, add_special_tokens=False):
            assert guide.feed(token), "nested measurement prefix rejected"
        start = time.perf_counter()
        first_mask = guide.mask().copy()
        first = time.perf_counter()
        second_mask = guide.mask()
        second = time.perf_counter()
        assert (first_mask == second_mask).all()
        result["local_tokenizer"] = {
            "path": tokenizer_path,
            "vocab_size": len(hf),
            "runs": runs,
            "nested_value_mask_ms": [(first - start) * 1000, (second - first) * 1000],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument(
        "--tokenizer", help="local tokenizer directory, no weights loaded"
    )
    args = parser.parse_args()
    result = {
        "machine": platform.platform(),
        "llguidance_version": importlib.metadata.version("llguidance"),
        "timing_note": "single CPU wall-clock samples; approximate, not a performance guarantee",
        "seeds": args.seeds,
        "differential": differential(args.seeds),
        "mask_timings": mask_timings(args.tokenizer),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "totals": result["differential"]["totals"],
                "local_tokenizer": result["mask_timings"].get("local_tokenizer"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
