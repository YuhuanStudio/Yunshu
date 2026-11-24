"""``quality_eval``: the absolute answer quality of one build, one executor for four scoring rules.

A cell is data: a dataset (a named set read from a jsonl file, inline items, or the needle generator), the scoring
rule that judges one reply, and a threshold whose number comes with its source. The executor serves every item through
the gateway's ``/v1/chat/completions`` (temperature 0, thinking off unless the cell asks) and counts the correct ones.

Scoring rules (``scoring``):

* ``letter``: MMLU-Pro style multiple choice, the same prompt, reply extraction and seeded sample as the paired harness
  (``scripts/research/soak_mmlu_pro.py``, ``scripts/research/accuracy/paired_eval.py``), so the two agree on items.
* ``contains``: the reply contains the expected string (the needle retrieval of ``executors/needle.py``).
* ``json_schema``: the reply is one JSON document that validates against the item's schema (``response_format``
  ``json_schema``, strict). Validation uses the ``jsonschema`` package when importable, else a minimal validator.
* ``tool_args``: the reply has a tool call with the expected name whose arguments carry the expected values.

Fail-closed rules: an empty reply (no text and no tool call) is wrong; more empty replies than ``max_empty`` (default 0)
FAILs the cell whatever the accuracy; an accuracy below ``threshold.min_accuracy`` FAILs it. A dataset that cannot be
read or has no items is INFRA (the tool, not the product). Evidence is a summary and per-item verdicts (id, ok, and the
extracted letter for ``letter``); no reply text is stored.

    [cell.quality_mmlu_pro]
    kind = "quality_eval"
    scoring = "letter"
    dataset = {name = "mmlu_pro", paths = ["{datasets}/mmlu_pro/mmlu_pro_test.jsonl", "reference/omlx/omlx/eval/data/mmlu_pro_test.jsonl"], items = 100}
    threshold = {min_accuracy = 0.75, source = "measurement 2026-10-03: ..."}
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from .. import REPO_ROOT
from .. import paths as host_paths
from ..spec import Cell
from . import Ctx, Outcome, register
from . import _wire as w
from .identity import facts
from .needle import shelves

SCORINGS = ("letter", "contains", "json_schema", "tool_args")
MMLU_SEED = 20260930  # scripts/research/accuracy/paired_eval.py SEED: the same sample as the paired MMLU-Pro gate
# a threshold source names a model card (card:), a spec (spec:) or a measurement with its date (YYYY-MM-DD)
SOURCE_RE = re.compile(r"^(card|spec):\s*\S|\b\d{4}-\d{2}-\d{2}\b")
THINKING = ("off", "on")


def validate(cell: Cell) -> None:
    p = cell.params
    ds = p.get("dataset")
    if (
        not isinstance(ds, dict)
        or not isinstance(ds.get("name"), str)
        or not ds["name"]
    ):
        raise ValueError(
            "quality_eval needs `dataset` = {name = ...} with a path, inline items or a generator"
        )
    if p.get("scoring") not in SCORINGS:
        raise ValueError(f"quality_eval scoring must be one of {SCORINGS}")
    th = p.get("threshold")
    if not isinstance(th, dict):
        raise ValueError(
            "quality_eval needs `threshold` = {min_accuracy = ..., source = ...}"
        )
    acc = th.get("min_accuracy")
    if not isinstance(acc, (int, float)) or isinstance(acc, bool) or not 0 < acc <= 1:
        raise ValueError("threshold.min_accuracy must be a number in (0, 1]")
    src = th.get("source")
    if not isinstance(src, str) or not SOURCE_RE.search(src):
        raise ValueError(
            "threshold.source must name the number's source: a model card (card:...), a spec (spec:...) or a "
            "measurement with its date (YYYY-MM-DD)"
        )
    for name, own in (th.get("per_model") or {}).items():
        if not (
            isinstance(own, dict)
            and isinstance(own.get("min_accuracy"), (int, float))
            and not isinstance(own["min_accuracy"], bool)
            and 0 < own["min_accuracy"] <= th["min_accuracy"]
            and isinstance(own.get("source"), str)
            and SOURCE_RE.search(own["source"])
        ):
            raise ValueError(
                f"threshold.per_model[{name!r}] needs min_accuracy in (0, the cell's] and a dated source"
            )
    if p.get("thinking", "off") not in THINKING:
        raise ValueError(f"thinking must be one of {THINKING}")
    if "max_empty" in p and not (
        isinstance(p["max_empty"], int) and p["max_empty"] >= 0
    ):
        raise ValueError("max_empty must be an integer >= 0")
    if p["scoring"] == "tool_args" and not p.get("tools"):
        raise ValueError("tool_args scoring needs `tools`")
    if ds.get("generator") == "needle":
        if not (
            isinstance(ds.get("facts"), list)
            and ds["facts"]
            and all(isinstance(x, int) and x >= 50 for x in ds["facts"])
        ):
            raise ValueError(
                "the needle generator needs `facts`: a non-empty list of integers >= 50"
            )
    elif not (ds.get("paths") or ds.get("path") or isinstance(ds.get("items"), list)):
        raise ValueError(
            "the dataset needs `paths` (a jsonl file list), `path`, or inline `items`"
        )


# -- datasets ---------------------------------------------------------------------------------------------------------


def _main_checkout() -> Path:
    """The main checkout of this repository (a worktree's common git dir sits in it); reference data lives there."""
    out = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not out:
        return REPO_ROOT
    common = Path(out)
    if not common.is_absolute():
        common = REPO_ROOT / common
    return common.resolve().parent


def _find(paths: list[str]) -> Path:
    """The first readable file of ``paths``; relative paths are tried in this tree, then in the main checkout."""
    tried = []
    for raw in paths:
        p = Path(raw.replace("{datasets}", str(host_paths.DATASETS)))
        cands = [p] if p.is_absolute() else [REPO_ROOT / p, _main_checkout() / p]
        for c in cands:
            tried.append(str(c))
            if c.is_file():
                return c
    raise FileNotFoundError(f"dataset not found (tried {tried})")


def _mmlu_items(ds: dict) -> list[dict]:
    path = _find(ds.get("paths") or [ds["path"]])
    rows = [
        json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()
    ]
    random.Random(MMLU_SEED).shuffle(
        rows
    )  # the paired harness's order, so the first n items are its first n
    n = int(ds.get("items", len(rows)))
    return [
        {
            "id": f"{ds['name']}-{r['id']}",
            "question": r["question"],
            "choices": r["choices"],
            "labels": r["labels"],
            "answer": r["answer"],
        }
        for r in rows[:n]
    ]


def _needle_items(ds: dict) -> list[dict]:
    per = int(ds.get("items", 4))
    out = []
    for n in ds["facts"]:
        body = facts(n)
        for s in shelves(n, per):
            prompt = f"[session {uuid.uuid4().hex[:12]}] {body}\nQuestion: which ledger volume is on shelf {s}? Answer with just the number."
            out.append(
                {"id": f"ctx{n}/shelf{s}", "prompt": prompt, "expect": str(s * 7 + 3)}
            )
    return out


def load_items(cell: Cell) -> list[dict]:
    ds = cell.params["dataset"]
    if ds.get("generator") == "needle":
        items = _needle_items(ds)
    elif isinstance(ds.get("items"), list):
        items = [dict(x) for x in ds["items"]]
    else:
        items = _mmlu_items(ds)
    if not items:
        raise RuntimeError(f"dataset {ds['name']!r} has no items")
    return items


# -- prompts and scoring (pure; unit-tested) --------------------------------------------------------------------------


def prompt_letter(item: dict) -> str:
    """The paired harness's MMLU-Pro prompt (scripts/research/soak_mmlu_pro.py prompt_of)."""
    parts = [
        "Answer the following question. Answer with just the letter.\n",
        f"Question: {item['question']}\n",
    ]
    parts += [
        f"{lab}. {ch}" for lab, ch in zip(item["labels"], item["choices"], strict=False)
    ]
    parts.append("\nAnswer:")
    return "\n".join(parts)


def strip_think(text: str) -> str:
    if "<think>" not in text and "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_letter(resp: str, letters: list[str]) -> str:
    """The paired harness's answer extraction (scripts/research/soak_mmlu_pro.py extract)."""
    up = resp.strip().upper()
    pl = "".join(letters)
    m = re.findall(r"(?:answer\s*(?:is|:)\s*)([" + pl + r"])\b", up, re.IGNORECASE)
    if m:
        return cast("str", m[-1])
    m = re.findall(r"\b([" + pl + r"])\b", up)
    if m:
        return cast("str", m[-1])
    return up[:1] if up[:1] in letters else ""


def score_letter(content: str, item: dict) -> tuple[bool, str]:
    pred = extract_letter(strip_think(content), item["labels"])
    return pred == item["answer"], pred


def score_contains(content: str, item: dict) -> tuple[bool, str]:
    return str(item["expect"]) in content, ""


_PY_TYPES = {"string": str, "array": list, "object": dict, "boolean": bool}


def _type_ok(t: str, v) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "null":
        return v is None
    return isinstance(v, _PY_TYPES[t]) if t in _PY_TYPES else True


def minimal_schema_problems(value, schema: dict, path: str = "$") -> list[str]:
    """A small JSON-schema check used when the jsonschema package is absent: type, required, properties, items, enum,
    const and additionalProperties false. Messages name the path, never the value."""
    probs: list[str] = []
    t = schema.get("type")
    if t is not None and not (
        any(_type_ok(x, value) for x in t)
        if isinstance(t, list)
        else _type_ok(t, value)
    ):
        return [f"{path}: wrong type"]
    if "const" in schema and value != schema["const"]:
        probs.append(f"{path}: not the constant")
    if "enum" in schema and value not in schema["enum"]:
        probs.append(f"{path}: not in the enum")
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for k in schema.get("required") or []:
            if k not in value:
                probs.append(f"{path}: missing {k!r}")
        for k, v in value.items():
            if k in props:
                probs += minimal_schema_problems(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                probs.append(f"{path}: unexpected key")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value):
            probs += minimal_schema_problems(v, schema["items"], f"{path}[{i}]")
    return probs


def schema_problems(value, schema: dict) -> list[str]:
    try:
        import jsonschema  # noqa: PLC0415
    except ImportError:
        return minimal_schema_problems(value, schema)
    v = jsonschema.Draft202012Validator(schema)
    # a schema the validator refuses is the spec's bug, not the model's: it raises (INFRA)
    return [
        f"{getattr(e, 'json_path', '$')}: {e.validator} violated"
        for e in v.iter_errors(value)
    ]


def score_json(content: str, item: dict) -> tuple[bool, str]:
    try:
        value = json.loads(content)
    except ValueError:
        return False, "not one JSON document"
    probs = schema_problems(value, item["schema"])
    return (not probs), (probs[0][:80] if probs else "")


def _same(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return cast("bool", a == b)


def score_tool(tool_calls: list[dict], item: dict) -> tuple[bool, str]:
    names = [(tc.get("function") or {}).get("name") for tc in tool_calls]
    want = item["expect"]["name"]
    if want not in names:
        return False, f"no call named {want}"
    tc = tool_calls[names.index(want)]
    try:
        args = json.loads((tc.get("function") or {}).get("arguments") or "")
    except ValueError:
        return False, "arguments are not JSON"
    if not isinstance(args, dict):
        return False, "arguments are not an object"
    for k, v in (item["expect"].get("args") or {}).items():
        if k not in args or not _same(args[k], v):
            return False, f"argument {k} differs"
    return True, ""


SCORE: dict[str, Callable[..., Any]] = {
    "letter": score_letter,
    "contains": score_contains,
    "json_schema": score_json,
    "tool_args": score_tool,
}


def request_body(cell: Cell, item: dict, card: dict, extra: dict) -> dict:
    p = cell.params
    scoring = p["scoring"]
    if scoring == "letter":
        n = int(p.get("max_tokens", 8192 if p.get("thinking") == "on" else 64))
        return {
            "messages": w.messages(prompt_letter(item)),
            "max_tokens": w.budget(card, n),
            **extra,
        }
    if scoring == "contains":
        return {"messages": w.messages(item["prompt"]), "max_tokens": 24, **extra}
    if scoring == "json_schema":
        rf = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": item["schema"], "strict": True},
        }
        return {
            "messages": w.messages(item["prompt"]),
            "max_tokens": int(p.get("max_tokens", 256)),
            "response_format": rf,
            **extra,
        }
    return {
        "messages": w.messages(item["prompt"]),
        "max_tokens": int(p.get("max_tokens", 256)),
        "tools": p["tools"],
        "tool_choice": p.get("tool_choice", "auto"),
        **extra,
    }


def _reply(scoring: str, g: w.Gen, item: dict) -> tuple[bool, str, bool]:
    """(correct, short detail, empty) for one generation."""
    empty = not (g.content.strip() or g.tool_calls)
    if scoring == "tool_args":
        ok, why = score_tool(g.tool_calls, item)
    else:
        if empty:
            return False, "empty", True
        ok, why = SCORE[scoring](g.content, item)
    return ok, why, empty


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    card = w.card(ctx)
    if p["scoring"] == "tool_args" and not (
        (card.get("yunshu") or {}).get("tools") or {}
    ).get("supported"):
        return Outcome("N/A", ["card declares no tool support"])
    items = load_items(cell)
    extra = w.thinking_off(card) if p.get("thinking", "off") == "off" else {}
    rows, empties = [], 0
    for item in items:
        g = w.chat(ctx, request_body(cell, item, card, extra))
        ok, why, empty = _reply(p["scoring"], g, item)
        empties += empty
        row = {"id": item["id"], "ok": ok}
        if p["scoring"] == "letter":
            row["pred"] = why
        elif why:
            row["why"] = why[:80]
        rows.append(row)
    n, correct = len(rows), sum(r["ok"] for r in rows)
    acc = correct / n
    th = {
        **p["threshold"],
        **(p["threshold"].get("per_model") or {}).get(w.model_key(ctx), {}),
    }
    reasons = []
    if empties > int(p.get("max_empty", 0)):
        reasons.append(
            f"{empties} empty repl{'y' if empties == 1 else 'ies'} of {n} (allowed {int(p.get('max_empty', 0))})"
        )
    if acc + 1e-9 < float(th["min_accuracy"]):
        reasons.append(
            f"accuracy {acc:.3f} ({correct}/{n}) below the threshold {float(th['min_accuracy']):.3f} (source: {th['source']})"
        )
    summary = {
        "dataset": p["dataset"]["name"], "scoring": p["scoring"], "n": n, "correct": correct,
        "accuracy": round(acc, 4), "min_accuracy": float(th["min_accuracy"]), "threshold_source": th["source"],
        "empty": empties, "thinking": p.get("thinking", "off"), "items": rows,
    }  # fmt: skip
    return Outcome(
        "FAIL" if reasons else "PASS",
        reasons,
        metrics=[{"name": "accuracy", "value": round(acc, 4), "unit": "ratio"}],
        evidence=summary,
    )


register("quality_eval", run, validate)
