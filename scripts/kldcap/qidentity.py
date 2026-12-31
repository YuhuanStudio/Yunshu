"""Capture dependencies, with frozen aliases for the records predating SPEC-156.

The baseline is a compatibility map, not a moving version counter: do not
regenerate it after editing a capture. Unchanged dependencies keep their old
names; changed dependencies get their own content identity. Main-suite changes
use a suffix so a sibling suite never inherits a main-plan invalidation.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "qidentity_baseline.json"
PROJECTION = HERE / "qidentity_projection.json"

# Entry points whose local dependencies can change recorded numbers. Mixed
# modules deliberately omit their readers, checks and presentation helpers.
CAPTURE_ROOTS = {
    "qplan": (
        "corpus",
        "canonical",
        "build",
        "reference_group",
        "shard",
        "GROUPS",
        "CHUNK_VARIANT",
    ),
    "qask": (
        "corpus",
        "prompts",
        "build",
        "SETTINGS",
        "GROUPS",
        "RECORDED",
        "TEACHERS",
    ),
    "qbusy": ("build", "fills", "given_up", "SETTINGS", "SERVER", "GROUPS", "RECORDED"),
    "qhand": ("phases", "Phase", "SERVER", "GROUPS", "RECORDED", "SLOW_WRITE"),
    "qrun": (
        "run_group",
        "fill_cache",
        "give_up",
        "request_body",
        "SETTINGS_A",
        "SETTINGS_B",
        "SETTINGS_C",
        "SETTINGS_D",
        "SETTINGS_E",
        "SETTINGS_REF",
    ),
    "capture": (
        "top_k",
        "upcast_attention",
        "exact_gdn",
        "detect_arch",
        "tokenizer_dir",
        "flashnext_head",
    ),
}
NON_CAPTURE = {
    "qrun": {"ask", "outputs", "long_cell_check", "note_cells"},
    "qhooks": {"serve_main"},
}
METADATA_METHODS = {"note", "note_counters", "note_switches"}


class _CaptureCode(ast.NodeTransformer):
    def visit_ClassDef(self, node):
        if node.name == "Recorder":
            node.body = [
                n for n in node.body if getattr(n, "name", "") not in METADATA_METHODS
            ]
        return self.generic_visit(node)

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
        return node


def _capture_source(name: str, roots: tuple[str, ...] | None = None) -> bytes:
    """Read selected definitions without importing MLX or teacher side effects.

    File stamps invalidate the parse cache even for edits in this process.
    """
    path = HERE / f"{name}.py"
    info = path.stat()
    return _capture_selected(path, (info.st_mtime_ns, info.st_size), roots)


@lru_cache(maxsize=256)
def _capture_selected(
    path: Path, stamp: tuple[int, int], roots: tuple[str, ...] | None
) -> bytes:
    nodes, shared = _module(path, stamp)
    nodes = {
        key: _CaptureCode().visit(copy.deepcopy(node))
        for key, node in nodes.items()
        if key not in NON_CAPTURE.get(path.stem, set())
    }
    pending = list(roots if roots is not None else CAPTURE_ROOTS.get(path.stem, nodes))
    seen, names = set(), set()
    while pending:
        key = pending.pop()
        if key in seen or key not in nodes:
            continue
        seen.add(key)
        used = {n.id for n in ast.walk(nodes[key]) if isinstance(n, ast.Name)}
        names.update(used)
        pending.extend(used)
    imports = []
    for node in shared:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            aliases = [
                a for a in node.names if (a.asname or a.name.split(".")[0]) in names
            ]
            if aliases or (
                isinstance(node, ast.ImportFrom) and node.module == "__future__"
            ):
                selected = copy.copy(node)
                selected.names = aliases or node.names
                imports.append(ast.dump(selected, include_attributes=False))
    return json.dumps(
        imports
        + [(k, ast.dump(nodes[k], include_attributes=False)) for k in sorted(seen)]
    ).encode()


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


def fingerprint(suite: str, *, teacher: bool = False, level: str = "change") -> str:
    """Hash only the plan, corpus and recorder used by this suite/role."""
    h = hashlib.sha256()

    def code(name, roots=None):
        h.update(name.encode() + b"\0" + _capture_source(name, roots))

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
    code(
        "capture",
        ("top_k", "upcast_attention", "exact_gdn", "detect_arch", "tokenizer_dir")
        if teacher
        else None,
    )
    # The older reference arm installs this recurrence as well as the teacher.
    code("exactgdn")
    if teacher:
        code("teacher")
        # Teacher.capture uses these reductions too; engine installation hooks do not.
        code("qhooks", ("topk_rows",))
        if suite == "texts":
            code("teacher_long")
    else:
        code("qhooks")
        code("qrun")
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
    aliases = projection().get(key, {})
    if current in aliases:
        return str(aliases[current])
    old = baseline()
    if current == old["fingerprints"][key]:
        legacy = f"main_{level}" if suite == "main" else suite
        return str(old["legacy"][legacy])
    return current[: 16 if suite == "main" else 12]


@lru_cache(maxsize=1)
def projection() -> dict:
    """Immutable migration aliases; never regenerated after a capture edit."""
    return json.loads(PROJECTION.read_text())


def main_suffix(level: str) -> str:
    value = sha("main", level=level)
    if value == baseline()["legacy"][f"main_{level}"]:
        return ""
    return f".main-{value}"


def stem(arm: Path) -> Path:
    """The shared arm identity, without its main-suite or tracing suffix."""
    name = arm.name.removesuffix(".ran").split(".main-", 1)[0]
    return arm.with_name(name)
