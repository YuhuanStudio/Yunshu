"""Map manifest items to test specs or written exclusions; fail on anything unmapped.

Statuses, best first: ``mapped`` (a spec covers it), ``excluded`` (written exclusion or the source marks it
na / a documented gap), ``legacy`` (only an old tool covers it today), ``baseline`` (unmapped, recorded in the
shrink-only baseline), ``unmapped`` (new and uncovered: a violation).
"""

from __future__ import annotations

import datetime
import functools
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import PACKAGE_DIR, REPO_ROOT
from .items import Item, glob_to_regex
from .spec import LEVELS, SPEC_DIR, Cell, load_cells

Spec = Cell  # a spec is a cell


def load_specs(directory=SPEC_DIR) -> list[Cell]:
    return load_cells(directory)


EXCLUSIONS = PACKAGE_DIR / "exclusions.toml"
BASELINE = PACKAGE_DIR / "baseline.json"
PARITY = PACKAGE_DIR / "parity.toml"

EXCLUSION_KINDS = {
    "na-by-design",
    "plumbing",
    "external",
    "unimplemented-gap",
    "legacy-exempt",
    "unit-tested",  # a named unit test asserts the item's behavior (`tests = ["tests/unit/test_x.py::test_name"]`); the test must exist
}
# Settings in these categories change serving behaviour: they need an engaged-level cell, not just the contract.
BEHAVIOUR_CATEGORIES = (
    "speculative",
    "engine",
    "cache",
    "kernels",
    "text-engine",
    "memory",
)
REQUIRED = {"cli": "L0", "legacy": "L0", "kernel": "L2"}


def required_level(item: Item) -> str:
    if item.id.startswith("ui:api/"):
        return "L0"  # a client function's contract: parsing and request shape
    if item.kind == "setting" and item.detail.split("/", 1)[0] in BEHAVIOUR_CATEGORIES:
        return "L1"
    if item.kind == "setting":
        return "L0"
    return REQUIRED.get(item.kind, "L1")


@dataclass(frozen=True)
class Exclusion:
    pattern: str
    kind: str
    reason: str
    owner: str
    expires: datetime.date
    tests: tuple[str, ...] = ()


def load_exclusions(path: Path = EXCLUSIONS) -> list[Exclusion]:
    if not path.exists():
        return []
    out = []
    for e in tomllib.loads(path.read_text(encoding="utf-8")).get("exclude", []):
        for k in ("id", "kind", "reason", "owner", "expires"):
            if k not in e:
                raise ValueError(f"exclusion {e.get('id', e)} lacks {k}")
        out.append(
            Exclusion(
                e["id"],
                e["kind"],
                e["reason"],
                e["owner"],
                e["expires"],
                tuple(e.get("tests", ())),
            )
        )
    return out


@dataclass(frozen=True)
class Parity:
    """One row of the migration table: an old check (a glob over ``legacy:`` ids without the prefix) and where it went.
    ``map`` = the new cells assert everything the old check did (the old check counts as migrated); ``unit`` = a named unit test
    asserts everything the old check did (``tests = ["tests/unit/test_x.py::test_name"]``; the test must exist, and a test that cannot fail is
    not a migration); ``command`` = a `yunshu-verify` command is the replacement (``command = "yunshu-verify gate --stages install"``; its
    subcommand must exist); ``partial`` = the new
    cells cover its routes but not all of its assertions (``gap`` says which; not migrated); ``keep`` = a real feature whose cell is still to be written (``reason`` names it and what it needs; not migrated);
    ``phase`` = it belongs to a later product phase (image generation second wave, video last): not a gap, not migrated."""

    legacy: str
    grade: str
    cells: tuple[str, ...] = ()
    note: str = ""
    refs: tuple[
        str, ...
    ] = ()  # `unit`: test node ids (path::name); `command`: the yunshu-verify command line that replaces the check


def load_parity(path: Path = PARITY) -> list[Parity]:
    if not path.exists():
        return []
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    out = []
    for grade, key in (
        ("map", "note"),
        ("partial", "gap"),
        ("keep", "reason"),
        ("phase", "reason"),
        ("unit", "note"),
        ("command", "note"),
    ):
        for row in doc.get(grade, []):
            if "legacy" not in row or not row.get(key):
                raise ValueError(
                    f"parity {grade} row {row.get('legacy', row)} needs legacy and {key}"
                )
            refs: tuple[str, ...] = ()
            if grade == "unit":
                if not row.get("tests"):
                    raise ValueError(f"parity unit row {row['legacy']} needs tests")
                refs = tuple(row["tests"])
            elif grade == "command":
                if not row.get("command"):
                    raise ValueError(
                        f"parity command row {row['legacy']} needs command"
                    )
                refs = (row["command"],)
            elif grade not in ("keep", "phase") and not row.get("cells"):
                raise ValueError(f"parity {grade} row {row['legacy']} needs cells")
            out.append(
                Parity(
                    row["legacy"], grade, tuple(row.get("cells", ())), row[key], refs
                )
            )
    return out


@functools.lru_cache(maxsize=4096)
def _function_names(path: str, mtime_ns: int) -> frozenset[str] | str:
    """The function names defined in a test file (or its SyntaxError text), parsed once per file version: the coverage evaluation asks
    about every referenced test and parsed the same file again for each (1227 parses = 6 s of every verify test that evaluates coverage)."""
    import ast

    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return str(exc)
    return frozenset(
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    )


def unit_test_problem(ref: str) -> str | None:
    """None when ``tests/unit/test_x.py::test_name`` (or ``::Class::test_name``) names a test function that exists in the repo."""
    path, _, name = ref.partition("::")
    f = REPO_ROOT / path
    if not path.startswith("tests/") or not f.is_file() or not name:
        return f"{ref}: not an existing tests/ file with a ::test name"
    wanted = name.split("::")[-1]
    names = _function_names(str(f), f.stat().st_mtime_ns)
    if isinstance(names, str):
        return f"{ref}: {names}"
    if wanted not in names:
        return f"{ref}: no function {wanted} in {path}"
    return None


def command_problem(cmd: str) -> str | None:
    """None when ``yunshu-verify <subcommand> ...`` names a subcommand the CLI defines."""
    import re

    parts = cmd.split()
    if len(parts) < 2 or parts[0] not in ("yunshu-verify", "scripts/dev/yunshu-verify"):
        return f"{cmd!r}: a command row starts with `yunshu-verify <subcommand>`"
    known = set(
        re.findall(
            r'sub\.add_parser\(\s*"([\w-]+)"',
            (PACKAGE_DIR / "cli_parser.py").read_text(encoding="utf-8"),
        )
    )
    if parts[1] not in known:
        return f"{cmd!r}: no subcommand {parts[1]!r} (have {sorted(known)})"
    return None


def load_baseline(path: Path = BASELINE) -> list[str]:
    return json.loads(path.read_text())["ids"] if path.exists() else []


def selects(spec: Spec, item: Item) -> bool:
    """A spec's `where` / `where_not` narrow what its `covers` patterns match, by item facet."""
    facets = dict(item.facets)
    if any(facets.get(f) not in vals for f, vals in spec.where):
        return False
    return not any(facets.get(f) in vals for f, vals in spec.where_not)


def items_of(spec: Spec, items: dict[str, Item]) -> list[Item]:
    """The manifest items a spec covers, in manifest order (executors that generate their checks from them use this)."""
    rxs = [glob_to_regex(p) for p in spec.covers]
    return [
        it
        for i, it in items.items()
        if any(rx.match(i) for rx in rxs) and selects(spec, it)
    ]


@dataclass
class Report:
    status: dict[str, str] = field(default_factory=dict)  # item id -> status
    via: dict[str, str] = field(
        default_factory=dict
    )  # item id -> spec id / exclusion kind / legacy id
    cells: dict[str, list[str]] = field(
        default_factory=dict
    )  # item id -> every spec (cell) id that covers it
    problems: list[str] = field(default_factory=list)
    parity: dict[str, Parity] = field(
        default_factory=dict
    )  # legacy item id -> its row of the migration table

    def by_kind(self, items: dict[str, Item]) -> dict[str, dict[str, int]]:
        table: dict[str, dict[str, int]] = {}
        for i, st in self.status.items():
            row = table.setdefault(items[i].kind, {})
            row[st] = row.get(st, 0) + 1
        return table


def evaluate(
    items: dict[str, Item],
    specs: list[Spec],
    exclusions: list[Exclusion],
    baseline: list[str],
    today: datetime.date | None = None,
    parity: list[Parity] | None = None,
) -> Report:
    today = today or datetime.date.today()
    rep = Report()
    ids = list(items)

    def matches(pattern: str) -> list[str]:
        rx = glob_to_regex(pattern)
        return [i for i in ids if rx.match(i)]

    spec_of: dict[str, list[Spec]] = {}
    for s in specs:
        hit = False
        for pat in s.covers:
            for i in matches(pat):
                if not selects(s, items[i]):
                    continue
                hit = True
                spec_of.setdefault(i, []).append(s)
        if not hit:
            rep.problems.append(
                f"stale spec {s.id} ({s.file}): covers {list(s.covers)} match no manifest item"
            )

    excl_of: dict[str, Exclusion] = {}
    for e in exclusions:
        if e.kind not in EXCLUSION_KINDS:
            rep.problems.append(f"exclusion {e.pattern}: unknown kind {e.kind!r}")
        if len(e.reason.split()) < 4:
            rep.problems.append(f"exclusion {e.pattern}: reason needs a real sentence")
        if not e.owner:
            rep.problems.append(f"exclusion {e.pattern}: owner is required")
        if e.kind == "unit-tested" and not e.tests:
            rep.problems.append(
                f"exclusion {e.pattern}: kind unit-tested needs tests = [...]"
            )
        for ref in e.tests:
            bad = unit_test_problem(ref)
            if bad:
                rep.problems.append(f"exclusion {e.pattern}: {bad}")
        if e.expires < today:
            rep.problems.append(
                f"exclusion {e.pattern}: expired {e.expires}; test it or renew with a new decision"
            )
        pat_hit = matches(e.pattern)
        if not pat_hit:
            rep.problems.append(
                f"stale exclusion {e.pattern}: matches no manifest item"
            )
        for i in pat_hit:
            excl_of.setdefault(i, e)

    spec_ids = {s.id for s in specs}
    par_of: dict[str, Parity] = {}
    for row in parity or []:
        row_hit = [i for i in matches("legacy:" + row.legacy)]
        if not row_hit:
            rep.problems.append(
                f"stale parity row {row.legacy}: matches no legacy item"
            )
        for c in row.cells:
            if c not in spec_ids:
                rep.problems.append(f"parity row {row.legacy}: cell {c} does not exist")
        for ref in row.refs:
            bad = (
                unit_test_problem(ref) if row.grade == "unit" else command_problem(ref)
            )
            if bad:
                rep.problems.append(f"parity row {row.legacy}: {bad}")
        for i in row_hit:
            if i in par_of:
                rep.problems.append(
                    f"{i}: two parity rows ({par_of[i].legacy}, {row.legacy})"
                )
            par_of[i] = row

    base = set(baseline)
    for i, item in items.items():
        for ref in item.legacy_cover:
            if ref not in items:
                rep.problems.append(f"{i}: legacy cover {ref} is not a legacy item")
        if i in spec_of:
            best = max(spec_of[i], key=lambda s: LEVELS[s.level])
            need = required_level(item)
            if LEVELS[best.level] < LEVELS[need]:
                rep.problems.append(
                    f"{i}: spec {best.id} is {best.level}, the item needs {need}"
                )
            rep.status[i], rep.via[i] = "mapped", best.id
            rep.cells[i] = sorted({s.id for s in spec_of[i]})
        elif i in par_of and par_of[i].grade in ("map", "unit", "command"):
            row = par_of[i]
            rep.status[i], rep.via[i] = "mapped", (row.cells or row.refs)[0]
            rep.cells[i] = list(row.cells)
        elif i in excl_of:
            rep.status[i], rep.via[i] = "excluded", excl_of[i].kind
        elif item.auto_exclusion:
            rep.status[i], rep.via[i] = "excluded", item.auto_exclusion[0]
        elif item.legacy_cover:
            rep.status[i], rep.via[i] = "legacy", item.legacy_cover[0]
        elif i in base:
            rep.status[i] = "baseline"
        else:
            rep.status[i] = "unmapped"
            rep.problems.append(f"unmapped: {i}  ({item.source})")

    rep.parity = par_of
    for b in sorted(base):
        if b not in items:
            rep.problems.append(
                f"baseline entry {b} is gone from the manifest: run `coverage --shrink-baseline`"
            )
        elif rep.status[b] != "baseline":
            rep.problems.append(
                f"baseline entry {b} is now {rep.status[b]}: run `coverage --shrink-baseline`"
            )
    return rep


def evaluate_repo(items: dict[str, Item]) -> Report:
    """The guard as the repository declares it: shipped specs, exclusions, baseline and migration table."""
    return evaluate(
        items, load_specs(), load_exclusions(), load_baseline(), parity=load_parity()
    )


def initial_baseline(items: dict[str, Item], rep: Report) -> list[str]:
    return sorted(i for i, s in rep.status.items() if s == "unmapped")


def shrunk_baseline(rep: Report, baseline: list[str]) -> list[str]:
    """The baseline minus entries that no longer need it. It never gains an entry."""
    return sorted(b for b in baseline if rep.status.get(b) in ("baseline", "unmapped"))


def write_baseline(ids: list[str], path: Path = BASELINE) -> None:
    doc = {
        "_doc": "Unmapped manifest items known at the time the guard was introduced. Shrink-only: "
        "`yunshu-verify coverage --shrink-baseline` removes entries that are now mapped or gone; nothing adds to it.",
        "ids": ids,
    }
    path.write_text(json.dumps(doc, indent=1) + "\n")
