"""Capture dependencies, with frozen aliases for the records predating SPEC-156.

The baseline is a compatibility map, not a moving version counter: do not
regenerate it after editing a capture. Unchanged dependencies keep their old
names; changed dependencies get their own content identity. Main-suite changes
use a suffix so a sibling suite never inherits a main-plan invalidation.
"""

from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "qidentity_baseline.json"


@lru_cache(maxsize=128)
def _module(path: Path, stamp: tuple[int, int]) -> tuple[dict, list]:
    tree = ast.parse(path.read_bytes())
    nodes, shared = {}, []
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [
                n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)
            ]
        elif not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            shared.append(node)  # imports and executable module initialization
        for key in names:
            if key not in {"sha", "beside"}:
                nodes[key] = node
    return nodes, shared


def _source(name: str, roots: tuple[str, ...] | None = None) -> bytes:
    """Selected definitions and their local dependencies. No module (notably
    teacher) is imported while computing an identity. Cache only by file stamp,
    so an edit in the same process still invalidates its users."""
    path = HERE / f"{name}.py"
    info = path.stat()
    return _selected(path, (info.st_mtime_ns, info.st_size), roots)


@lru_cache(maxsize=256)
def _selected(
    path: Path, stamp: tuple[int, int], roots: tuple[str, ...] | None
) -> bytes:
    nodes, shared = _module(path, stamp)
    pending = list(nodes if roots is None else roots)
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen or key not in nodes:
            continue
        seen.add(key)
        pending.extend(n.id for n in ast.walk(nodes[key]) if isinstance(n, ast.Name))
    return json.dumps(
        [ast.dump(node, include_attributes=False) for node in shared]
        + [(k, ast.dump(nodes[k], include_attributes=False)) for k in sorted(seen)]
    ).encode()


def fingerprint(suite: str, *, teacher: bool = False, level: str = "change") -> str:
    """Hash only the plan, corpus and recorder used by this suite/role."""
    h = hashlib.sha256()

    def code(name, roots=None):
        h.update(name.encode() + b"\0" + _source(name, roots))

    def data(name):
        h.update(name.encode() + b"\0" + (HERE.parent / "data" / name).read_bytes())

    common = ("canonical", "Req", "Group", "TAIL")
    if suite == "main":
        code(
            "qplan",
            ("corpus", "canonical", "reference_group", "shard") if teacher else None,
        )
        data("quality_corpus.jsonl")
        if not teacher:
            # Main D/E also capture long texts behind a restore.
            code("qlong", ("behind_a_restore",))
            data("quality_long.jsonl")
            code("qlevel")
    elif suite in ("short", "busy"):
        code(
            "qplan",
            (*common, "SPEC_WIDTHS", "corpus")
            if suite == "busy"
            else (*common, "SPEC_WIDTHS"),
        )
        code("qask", ("corpus", "prompts") if teacher else None)
        data("quality_short.jsonl")
        if suite == "busy":
            code("qbusy")
            # qbusy installs this in place of qrun.give_up, so the text of qrun no longer says when the busy client leaves: hash the client itself.
            code("qleave")
            data("quality_corpus.jsonl")
    elif suite == "hand":
        code("qplan", (*common, "stable_cut", "corpus"))
        code("qhand")
        data("quality_corpus.jsonl")
    elif suite == "texts":
        code("qplan", common)
        code(
            "qlong",
            ("corpus", "TEACHERS")
            if teacher
            else (
                "corpus",
                "build",
                "TEACHERS",
                "SERVER",
                "GROUPS",
                "RECORDED",
                "PATH",
            ),
        )
        data("quality_long.jsonl")
    else:
        raise ValueError(f"unknown capture suite: {suite}")
    code("capture")
    if teacher:
        code("teacher")
        code("exactgdn")
        if suite == "texts":
            code("teacher_long")
    else:
        code("qhooks")
        code("qrun")
        code("qswitches")
        # The main long-spec verifier calls this short-suite helper too.
        if suite == "main":
            code("qask", ("wrong_draft",))
    return h.hexdigest()


@lru_cache(maxsize=1)
def baseline() -> dict:
    return json.loads(BASELINE.read_text())


def sha(suite: str, *, teacher: bool = False, level: str = "change") -> str:
    role = "teacher" if teacher else "arm"
    key = f"{suite}:{role}:{level}"
    current = fingerprint(suite, teacher=teacher, level=level)
    old = baseline()
    if current == old["fingerprints"][key]:
        legacy = f"main_{level}" if suite == "main" else suite
        return str(old["legacy"][legacy])
    return current[: 16 if suite == "main" else 12]


def main_suffix(level: str) -> str:
    value = sha("main", level=level)
    if value == baseline()["legacy"][f"main_{level}"]:
        return ""
    return f".main-{value}"


def stem(arm: Path) -> Path:
    """The shared arm identity, without its main-suite or tracing suffix."""
    name = arm.name.removesuffix(".ran").split(".main-", 1)[0]
    return arm.with_name(name)
