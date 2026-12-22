"""Did the captures run the change? The candidate's changed engine code, held against the lines and counters its capture servers recorded.

A quality verdict over captures that never entered the change says nothing about it (SPEC-67: 13 of 13 paths PASS, 12 bit-identical, while both
of its new counters read 0). The rule:

1. A change that adds engagement counters must move at least one of them. All zero: not shown to run.
2. Every changed BLOCK of engine code must have run in a scored request group: a block is the changed statements of one suite (a function's
   body, one branch of an ``if``, a loop's body), and it ran when any of its changed statements did. Counters are not needed for this, so it is
   also the rule for a change that adds none. Suites that only leave or report (raise, bare return, log, a fallback record) and ``except``
   handlers are listed but not required.
3. A changed module or class constant (a tuning value, a kernel source, a registered setting) ran when a function that names it ran.
4. A changed file that is not Python cannot be traced: it counts as run only when a scored path differs from the base.
5. A block the gate's requests cannot reach (another modality, an eviction under pressure) is not a PASS either, unless the author names the test
   that does: ``--covered-elsewhere FUNCTION=tests/unit/test_x.py``; the file must exist in the candidate and mention the function. It is printed
   and stored with the verdict.

Statements are compared by their syntax tree, so comments, docstrings, formatting and a moved function are not changes. CPU only."""

from __future__ import annotations

import ast
import fnmatch
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ENGINE = ("yunshu_engine", "yunshu_kv")
OTHER = ("yunshu_gateway", "yunshu_cli", "yunshu_control")
COUNTING = ("count", "timed", "cheap")
REPORTING = {"debug", "info", "warning", "error", "exception", "record", "log"}
FN = (ast.FunctionDef, ast.AsyncFunctionDef)


# ---- one file ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Unit:
    """Changed code that must run together: ``lines`` holds the changed statements' line ranges in the candidate's file."""

    file: str
    where: str  # qualified function name, or "<module>"
    what: str  # "block", "removed", "signature", "constant", "data file"
    lines: list[tuple[int, int]] = field(default_factory=list)
    names: tuple[str, ...] = ()
    required: bool = True
    ran_in: tuple[str, ...] = ()
    elsewhere: str = ""

    @property
    def ran(self) -> bool:
        return bool(self.ran_in)

    def label(self) -> str:
        at = f":{self.lines[0][0]}" if self.lines else ""
        name = ", ".join(self.names) if self.names else self.where
        return f"{self.file}{at} {name} ({self.what})"


def _dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _is_doc(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


def _header(node: ast.stmt) -> tuple[str, int, int]:
    """A statement's own part: all of a simple one, the head of a compound one (its suites are compared on their own)."""
    if not hasattr(node, "body") and not isinstance(node, ast.Match):
        return _dump(node), node.lineno, node.end_lineno or node.lineno
    parts, end = [type(node).__name__], node.lineno
    for name, value in ast.iter_fields(node):
        if name in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, ast.AST):
                parts.append(_dump(v))
                end = max(end, getattr(v, "end_lineno", None) or end)
            else:
                parts.append(repr(v))
    return "|".join(parts), node.lineno, end


def _suites(node: ast.stmt) -> Iterator[tuple[list[ast.stmt], bool]]:
    """The statement lists inside a compound statement, and whether each is an exception handler's."""
    for name in ("body", "orelse", "finalbody"):
        got = getattr(node, name, None)
        if got:
            yield got, False
    for h in getattr(node, "handlers", []) or []:
        yield h.body, True
    for c in getattr(node, "cases", []) or []:
        yield c.body, False


def _reports_only(suite: list[ast.stmt]) -> bool:
    """A suite that leaves or reports and does nothing else."""
    for s in suite:
        if isinstance(s, (ast.Raise, ast.Pass, ast.Continue, ast.Break)):
            continue
        if isinstance(s, ast.Return) and (
            s.value is None
            or isinstance(s.value, (ast.Constant, ast.Name))
            or (
                isinstance(s.value, ast.Tuple)
                and all(isinstance(e, ast.Constant) for e in s.value.elts)
            )
        ):
            continue
        if (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and isinstance(s.value.func, ast.Attribute)
            and s.value.func.attr in REPORTING
        ):
            continue
        if _is_doc(s):
            continue
        return False
    return True


def _statements(suite: list[ast.stmt]) -> Iterator[ast.stmt]:
    for s in suite:
        if isinstance(s, (*FN, ast.ClassDef)) or _is_doc(s):
            continue
        yield s
        for inner, _ in _suites(s):
            yield from _statements(inner)


SKIP = (ast.Try, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.Pass)


def _changed_blocks(
    suite: list[ast.stmt], left: Counter, handler: bool, out: list
) -> None:
    """Append ``(line ranges, required)`` of every suite holding statements the base function does not have; ``left`` counts the base's
    statements still unmatched."""
    mine = []
    for s in suite:
        if isinstance(s, (*FN, ast.ClassDef)) or _is_doc(s):
            continue
        key, a, b = _header(s)
        if left[key] > 0:
            left[key] -= 1
        elif not isinstance(s, SKIP):
            mine.append((s, a, b))
        for inner, h in _suites(s):
            _changed_blocks(inner, left, handler or h, out)
    if mine:
        out.append(
            (
                [(a, b) for _, a, b in mine],
                not handler and not _reports_only([s for s, _, _ in mine]),
            )
        )


@dataclass
class Module:
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    constants: dict[str, str]  # name (or setting) -> its statement's tree
    where: dict[str, tuple[int, int]]

    @classmethod
    def parse(cls, src: str) -> Module:
        out = cls({}, {}, {})
        out._visit(ast.parse(src).body, [], False)
        return out

    def _visit(self, body: list[ast.stmt], qual: list[str], inside_fn: bool) -> None:
        for s in body:
            if isinstance(s, FN):
                name = ".".join([*qual, s.name])
                while name in self.functions:  # an overload or a redefinition
                    name += "'"
                self.functions[name] = s
                self._visit(s.body, [*qual, s.name], True)
            elif isinstance(s, ast.ClassDef):
                self._visit(s.body, [*qual, s.name], inside_fn)
            elif inside_fn:
                for inner, _ in _suites(
                    s
                ):  # functions defined under an if / with / try
                    self._visit(inner, qual, True)
            else:
                self._constant(s)
                for inner, _ in _suites(s):
                    self._visit(inner, qual, False)

    def _constant(self, s: ast.stmt) -> None:
        names: list[str] = []
        if isinstance(s, ast.Assign):
            names = [
                n.id for t in s.targets for n in ast.walk(t) if isinstance(n, ast.Name)
            ]
        elif isinstance(s, (ast.AnnAssign, ast.AugAssign)) and isinstance(
            s.target, ast.Name
        ):
            names = [s.target.id]
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            first = s.value.args[:1]
            if first and isinstance(first[0], ast.Constant):
                names = [str(first[0].value)]
        for n in names:
            if n.startswith("__"):
                continue
            self.constants[n] = self.constants.get(n, "") + _dump(s)
            self.where[n] = (s.lineno, s.end_lineno or s.lineno)


def _body_range(fn) -> tuple[int, int]:
    body = [s for s in fn.body if not _is_doc(s)] or fn.body
    return body[0].lineno, fn.end_lineno or body[-1].lineno


def _head(fn) -> str:
    return _dump(fn.args) + "|".join(_dump(d) for d in fn.decorator_list)


def _own_statements(fn) -> Counter:
    return Counter(
        _header(s)[0] for s in _statements(fn.body) if not isinstance(s, SKIP)
    )


def compare(file: str, old: str | None, new: str, moved: set[str]) -> list[Unit]:
    """The changed units of one Python file; ``moved``: bodies of functions the base has anywhere (a move is not a change)."""
    mine = Module.parse(new)
    base = Module.parse(old) if old is not None else Module({}, {}, {})
    units: list[Unit] = []
    for name, fn in mine.functions.items():
        was = base.functions.get(name)
        if was is None and _dump(ast.Module(fn.body, [])) in moved:
            continue
        left = _own_statements(was) if was is not None else Counter()
        blocks: list = []
        _changed_blocks(fn.body, left, False, blocks)
        for lines, required in blocks:
            units.append(Unit(file, name, "block", lines, required=required))
        if was is None or blocks:
            continue
        if +left:
            units.append(Unit(file, name, "removed", [_body_range(fn)]))
        elif _head(fn) != _head(was):
            units.append(Unit(file, name, "signature", [_body_range(fn)]))
    for name, tree in mine.constants.items():
        if base.constants.get(name) != tree:
            units.append(
                Unit(file, "<module>", "constant", [mine.where[name]], (name,))
            )
    return units


def counters(src: str) -> set[str]:
    """The engagement counter names a file can move (``prefix*`` for a name built at run time)."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        f = node.func
        owner = getattr(getattr(f, "value", None), "id", "")
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name not in COUNTING or (
            isinstance(f, ast.Attribute) and not owner.endswith("engagement")
        ):
            continue
        for a in (
            (node.args[0].body, node.args[0].orelse)
            if isinstance(node.args[0], ast.IfExp)
            else (node.args[0],)
        ):
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                out.add(a.value)
            elif isinstance(a, ast.JoinedStr) and a.values:
                head = a.values[0]
                if isinstance(head, ast.Constant) and isinstance(head.value, str):
                    out.add(f"{head.value}*")
    return out


# ---- two trees ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Change:
    units: list[Unit]
    new_counters: set[str]
    touched_counters: set[str]
    other_files: list[str]  # changed files outside the engine packages


def _files(tree: Path, packages: tuple[str, ...]) -> dict[str, Path]:
    root = Path(tree) / "python"
    return {
        str(p.relative_to(root)): p
        for pkg in packages
        for p in (root / pkg).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
    }


def change_between(base: Path, cand: Path) -> Change:
    old, new = _files(base, ENGINE), _files(cand, ENGINE)
    differs = [
        f
        for f in sorted(new)
        if f not in old or old[f].read_bytes() != new[f].read_bytes()
    ]
    gone = [f for f in sorted(old) if f not in new]
    moved: set[str] = set()
    for f in {*differs, *gone} & set(old):
        if f.endswith(".py"):
            m = Module.parse(old[f].read_text())
            moved |= {_dump(ast.Module(fn.body, [])) for fn in m.functions.values()}
    units: list[Unit] = []
    before: set[str] = set()
    after: set[str] = set()
    touched: set[str] = set()
    for f in old:
        if f.endswith(".py"):
            before |= counters(old[f].read_text())
    for f in differs:
        if not f.endswith(".py"):
            units.append(Unit(f, "<file>", "data file"))
            continue
        src = new[f].read_text()
        got = compare(f, old[f].read_text() if f in old else None, src, moved)
        units += got
        names = counters(src)
        after |= names
        fns = Module.parse(src).functions
        for u in got:
            if u.where in fns:
                touched |= counters(ast.unparse(fns[u.where]))
    a, b = _files(base, OTHER), _files(cand, OTHER)
    other = [
        f
        for f in sorted({*a, *b})
        if f not in a or f not in b or a[f].read_bytes() != b[f].read_bytes()
    ]
    return Change(units, after - before, (touched & before), other)


# ---- the captures ------------------------------------------------------------------------------------------------------------------


@dataclass
class Ran:
    """What the capture servers of one arm ran, scored request groups only."""

    lines: dict[str, dict[str, set[int]]]  # phase -> file -> lines
    counters: Counter

    @classmethod
    def read(cls, arm_dir: Path) -> Ran | None:
        import json

        docs = [
            json.loads(f.read_text()) for f in sorted(Path(arm_dir).glob("*/_ran.json"))
        ]
        if not docs:
            return None
        lines: dict[str, dict[str, set[int]]] = {}
        counts: Counter = Counter()
        for doc in docs:
            for phase, got in doc.items():
                if phase == "load" or not isinstance(got, dict) or "lines" not in got:
                    continue
                # "load" (ran.py): no scored request belongs to it
                for f, v in got["lines"].items():
                    lines.setdefault(phase, {}).setdefault(f, set()).update(v)
                counts.update(got["counters"])
        return cls(lines, counts)

    def phases(self, file: str, ranges: list[tuple[int, int]]) -> tuple[str, ...]:
        return tuple(
            sorted(
                p
                for p, files in self.lines.items()
                if any(a <= n <= b for n in files.get(file, ()) for a, b in ranges)
            )
        )

    def counted(self, name: str) -> int:
        if name.endswith("*"):
            return sum(n for k, n in self.counters.items() if k.startswith(name[:-1]))
        return self.counters[name]


def _mentions(fn, names: set[str]) -> set[str]:
    out = set()
    for n in ast.walk(fn):
        got = (
            n.id
            if isinstance(n, ast.Name)
            else n.attr
            if isinstance(n, ast.Attribute)
            else n.value
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            else None
        )
        if got in names:
            out.add(got)
    return out


def _settle_constants(units: list[Unit], cand: Path, ran: Ran) -> None:
    """A constant ran where a function naming it ran; a constant built from it (``B = f(A)``) passes that on."""
    want = {n: u for u in units if u.what == "constant" for n in u.names}
    if not want:
        return
    parsed = {
        f: Module.parse(p.read_text())
        for f, p in _files(cand, ENGINE).items()
        if f.endswith(".py")
    }
    alias = {n: {n} for n in want}  # constant -> the names that carry it
    for _ in range(4):
        for m in parsed.values():
            for name, tree in m.constants.items():
                for carried in alias.values():
                    if name not in carried and any(f"'{c}'" in tree for c in carried):
                        carried.add(name)
    wanted = {c: n for n, carried in alias.items() for c in carried}
    hits: dict[str, set[str]] = {n: set() for n in want}
    for f, m in parsed.items():
        for fn in m.functions.values():
            got = _mentions(fn, set(wanted))
            if got:
                phases = ran.phases(f, [_body_range(fn)])
                for c in got:
                    for n, carried in alias.items():
                        if c in carried:
                            hits[n].update(phases)
    for n, u in want.items():
        u.ran_in = tuple(sorted(hits[n]))


@dataclass
class Evidence:
    ok: bool
    reasons: list[str]
    change: Change
    counts: dict[str, int]
    missing: list[Unit]

    def doc(self) -> dict:
        req = [u for u in self.change.units if u.required]
        return dict(
            ok=self.ok,
            reasons=self.reasons,
            new_counters={n: self.counts[n] for n in sorted(self.change.new_counters)},
            touched_counters={
                n: self.counts[n] for n in sorted(self.change.touched_counters)
            },
            blocks=len(req),
            blocks_ran=sum(u.ran for u in req),
            not_run=[u.label() for u in self.missing],
            covered_elsewhere={u.label(): u.elsewhere for u in req if u.elsewhere},
            optional_not_run=[
                u.label() for u in self.change.units if not u.required and not u.ran
            ],
            outside_the_engine=self.change.other_files,
        )


class WaiverError(ValueError):
    pass


def parse_elsewhere(items: list[str], cand: Path) -> dict[str, str]:
    """``FUNCTION=path`` -> {pattern: path}; the file must exist in the candidate and mention the function it stands for."""
    out = {}
    for item in items:
        pattern, sep, path = item.partition("=")
        f = Path(cand) / path
        if not sep or not pattern or not f.is_file():
            raise WaiverError(
                f"--covered-elsewhere {item!r}: want FUNCTION=path of a test file in the candidate"
            )
        name = pattern.split(":")[-1].split(".")[-1]
        if not name.strip("*") or name not in f.read_text():
            raise WaiverError(
                f"--covered-elsewhere {item!r}: {path} never mentions {name!r}"
            )
        out[pattern] = path
    return out


def judge(
    base: Path,
    cand: Path,
    arm_dir: Path,
    *,
    records_differ: bool,
    elsewhere: dict[str, str] | None = None,
    settings: tuple[str, ...] = (),
) -> Evidence:
    """Whether the candidate's captures ran its change (the rule in the module docstring). ``settings``: settings the candidate arm alone
    turns on (``--cand-env``), judged like changed constants."""
    change = change_between(base, cand)
    for s in settings:
        change.units.append(Unit("settings", "<module>", "constant", [], (s,)))
    ran = Ran.read(arm_dir)
    if ran is None:
        return Evidence(
            False,
            ["the candidate's captures recorded no executed lines"],
            change,
            Counter(),
            [u for u in change.units if u.required],
        )
    for u in change.units:
        if u.what == "data file":
            u.ran_in = ("records differ",) if records_differ else ()
        elif u.what != "constant":
            u.ran_in = ran.phases(u.file, u.lines)
    _settle_constants(change.units, cand, ran)
    for u in change.units:
        if u.ran or not u.required:
            continue
        name = ", ".join(u.names) or u.where
        for pattern, path in (elsewhere or {}).items():
            if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(
                f"{Path(u.file).stem}:{name}", pattern
            ):
                u.elsewhere = path
    counts = {
        n: ran.counted(n) for n in {*change.new_counters, *change.touched_counters}
    }
    missing = [u for u in change.units if u.required and not u.ran and not u.elsewhere]
    reasons = []
    if not change.units:
        reasons.append("the candidate changes no engine code: nothing to judge")
    if change.new_counters and not any(counts[n] for n in change.new_counters):
        reasons.append(
            "the change did not run: every counter it adds is 0 ("
            + ", ".join(sorted(change.new_counters))
            + ")"
        )
    if missing:
        required = sum(u.required for u in change.units)
        reasons.append(
            f"{len(missing)} of {required} changed blocks never ran in a scored request"
        )
    return Evidence(not reasons, reasons, change, counts, missing)


def lines_of(e: Evidence, limit: int = 40) -> list[str]:
    """The report's lines."""
    d = e.doc()
    out = [
        f"change: {d['blocks_ran']} of {d['blocks']} changed engine blocks ran in the captures"
        + (
            f", {len(d['covered_elsewhere'])} covered elsewhere"
            if d["covered_elsewhere"]
            else ""
        )
        + (
            f"; {len(d['outside_the_engine'])} changed files outside the engine are not judged here"
            if d["outside_the_engine"]
            else ""
        )
    ]
    for title, key in (
        ("counters it adds", "new_counters"),
        ("counters it touches", "touched_counters"),
    ):
        if d[key]:
            out.append(f"{title}: " + "  ".join(f"{k}={v}" for k, v in d[key].items()))
    out += [f"  covered by {p}: {u}" for u, p in d["covered_elsewhere"].items()]
    out += [f"  never ran: {u}" for u in d["not_run"][:limit]]
    if len(d["not_run"]) > limit:
        out.append(
            f"  ... and {len(d['not_run']) - limit} more (all in the result file)"
        )
    if d["optional_not_run"]:
        out.append(
            f"  {len(d['optional_not_run'])} changed error / logging suites did not run (listed in the result file, not required)"
        )
    return out
