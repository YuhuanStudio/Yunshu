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
5. Some changes leave no line whose running would show them: statements put in another order or under another branch, a name imported from
   another module, a class's bases, another ``except`` type (or a new handler around old code), a function, constant or file taken away, a new
   module-level call. They are listed as "not judged", and a verdict that has one is not a PASS.
6. A block the gate's requests cannot reach (another modality, an eviction under pressure) is not a PASS either, unless the author names the test
   that does: ``--covered-elsewhere FUNCTION=tests/unit/test_x.py``; the file must exist in the candidate and mention the function. It is printed
   and stored with the verdict. The same goes for a change under 5, and for code that runs only while the server loads or warms up
   (installers, cached kernel builders, the bodies ``mx.compile`` traces once): the report says when a block ran only there.
7. A setting the candidate runs with and the base does not (``--cand-env``) is not a block: it is a name the engine reads, so it is judged by the
   counters that switch and the code that names it. It counts as taken when the code reading it ran in a scored request or while the server loaded;
   none of them ran: the reason names the setting and the value. When the candidate differs by its environment alone there are no changed blocks at
   all, and the report then names the counters the captures moved and those of the files they ran that none of them moved (rule 3 of SPEC-165:
   "351 of 412 changed blocks" was thirty merged changes read as one, so an environment-only difference was answered with a block count of 0).

Statements are compared by their syntax tree, so comments, docstrings, formatting and a moved function are not changes. CPU only."""

from __future__ import annotations

import ast
import fnmatch
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ENGINE = ("yunshu_engine", "yunshu_kv")
OTHER = (
    "yunshu_gateway",
    "yunshu_cli",
    "yunshu_console",
    "yunshu_client",
    "yunshu_control",
)
COUNTING = ("count", "timed", "cheap", "bump")
REPORTING = {"debug", "info", "warning", "error", "exception", "record", "log"}
FN = (ast.FunctionDef, ast.AsyncFunctionDef)


# ---- one file ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Unit:
    """Changed code that must run together: ``lines`` holds the changed statements' line ranges in the candidate's file."""

    file: str
    where: str  # qualified function name, or "<module>"
    what: str  # "block", "removed", "signature", "constant", "data file", "setting", and rule 5's "order", "import", "bases", "except", "module"
    lines: list[tuple[int, int]] = field(default_factory=list)
    names: tuple[str, ...] = ()
    required: bool = True
    traceable: bool = True  # False: executed lines cannot show it ("not judged")
    ran_in: tuple[str, ...] = ()
    ran_loading: bool = False
    elsewhere: str = ""
    value: str = ""  # a setting's value in the candidate, which the base does not have

    @property
    def setting(self) -> bool:
        """A setting the candidate runs with and the base does not: not a block of engine code (rule 7)."""
        return self.what == "setting"

    @property
    def ran(self) -> bool:
        return bool(self.ran_in)

    def label(self) -> str:
        at = f":{self.lines[0][0]}" if self.lines else ""
        name = ", ".join(self.names) if self.names else self.where
        more = ", ran only while loading or warming up" if self.ran_loading else ""
        return f"{self.file}{at} {name} ({self.what}{more})"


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


def _changed_suites(
    suite: list[ast.stmt], left: Counter, handler: bool, out: list
) -> None:
    """Append ``(changed statements with their line ranges, inside an except handler)`` of every suite holding statements the base function
    does not have; ``left`` counts the base's statements still unmatched."""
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
            _changed_suites(inner, left, handler or h, out)
    if mine:
        out.append((mine, handler))


def _required(mine: list, handler: bool, lost_a_result: bool) -> bool:
    """Error and reporting suites are not required, unless the function lost one of its results: then a new ``return`` is a changed one."""
    if lost_a_result and any(isinstance(s, ast.Return) for s, _, _ in mine):
        return True
    return not handler and not _reports_only([s for s, _, _ in mine])


def _sequence(suite: list[ast.stmt], depth: int = 0) -> Iterator[tuple[str, int]]:
    """A function's statements in order, each with how deep it is nested."""
    for s in suite:
        if isinstance(s, (*FN, ast.ClassDef)) or _is_doc(s):
            continue
        if not isinstance(s, SKIP):
            yield _header(s)[0], depth
        for inner, _ in _suites(s):
            # a try's own suites sit where the try does: wrapping code in one is judged by its handlers
            yield from _sequence(inner, depth + (not isinstance(s, ast.Try)))


def _reordered(old: list[tuple[str, int]], new: list[tuple[str, int]]) -> bool:
    """Whether the statements both versions have stand in another order, or under another number of branches."""
    a, b = Counter(k for k, _ in old), Counter(k for k, _ in new)
    common = sum((a & b).values())
    old = [x for x in old if x[0] in b]
    new = [x for x in new if x[0] in a]
    row = [0] * (len(new) + 1)  # the longest common subsequence
    for x in old:
        last = 0
        for j, y in enumerate(new, 1):
            last, row[j] = row[j], last + 1 if x == y else max(row[j], row[j - 1])
    return row[-1] < common


def _handlers(fn) -> list[tuple[str, ast.ExceptHandler, ast.Try]]:
    return [
        (_dump(h.type) if h.type else "", h, s)
        for s in _statements(fn.body)
        if isinstance(s, ast.Try)
        for h in s.handlers
    ]


def _handler_changes(was, fn) -> list[tuple[int, int]]:
    """Lines of the ``except`` clauses that catch something else than before: another type, one gone, or a new one around old code."""
    left = Counter(k for k, _, _ in _handlers(was))
    fresh = []
    for key, h, t in _handlers(fn):
        if left[key] > 0:
            left[key] -= 1
        else:
            fresh.append((h, t))
    if +left:  # an old handler is gone or has another type
        return [(h.lineno, h.lineno) for h, _ in fresh] or [_body_range(fn)]
    had = _own_statements(was)
    return [
        (h.lineno, h.lineno)
        for h, t in fresh
        if any(had[_header(s)[0]] for s in _statements(t.body))
    ]


@dataclass
class Module:
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    constants: dict[str, str]  # name (or setting) -> its statement's tree
    where: dict[str, tuple[int, int]]
    classes: dict[str, tuple[str, int]]  # its bases, keywords and decorators; its line
    imports: dict[
        tuple[str, str], tuple[str, int]
    ]  # (scope, bound name) -> source, line
    calls: list[tuple[str, int, int]]  # module-level statements that bind nothing

    @classmethod
    def empty(cls) -> Module:
        return cls({}, {}, {}, {}, {}, [])

    @classmethod
    def parse(cls, src: str, file: str = "") -> Module:
        out = cls.empty()
        tree = ast.parse(src)
        out._visit(tree.body, [], False)
        out._imports(tree, "<module>", file.split("/")[:-1])
        return out

    def _imports(self, node: ast.AST, scope: str, package: list[str]) -> None:
        for n in ast.iter_child_nodes(node):
            if isinstance(n, ast.Import):
                for a in n.names:
                    name = a.asname or a.name.split(".")[0]
                    self.imports[scope, name] = (a.name if a.asname else name, n.lineno)
            elif isinstance(n, ast.ImportFrom):
                up = package[: len(package) - n.level + 1] if n.level else []
                module = ".".join([*up, *([n.module] if n.module else [])])
                for a in n.names:
                    self.imports[scope, a.asname or a.name] = (
                        f"{module}.{a.name}",
                        n.lineno,
                    )
            elif isinstance(n, (*FN, ast.ClassDef)):
                inner = n.name if scope == "<module>" else f"{scope}.{n.name}"
                self._imports(n, inner, package)
            else:
                self._imports(n, scope, package)

    def _visit(self, body: list[ast.stmt], qual: list[str], inside_fn: bool) -> None:
        for s in body:
            if isinstance(s, FN):
                name = ".".join([*qual, s.name])
                while name in self.functions:  # an overload or a redefinition
                    name += "'"
                self.functions[name] = s
                self._visit(s.body, [*qual, s.name], True)
            elif isinstance(s, ast.ClassDef):
                parts = [*s.bases, *s.keywords, *s.decorator_list]
                self.classes[".".join([*qual, s.name])] = (
                    "|".join(map(_dump, parts)),
                    s.lineno,
                )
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
        if not names and not _is_doc(s) and not isinstance(s, SKIP):
            self.calls.append(_header(s))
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


@dataclass
class Elsewhere:
    """What the two trees hold outside one file: code that only moved is not a change."""

    old_bodies: set[str] = field(default_factory=set)  # function bodies of the base
    new_bodies: set[str] = field(default_factory=set)  # ... of the candidate
    arrived: set[str] = field(
        default_factory=set
    )  # names only the candidate defines, as ``Class.name`` or ``name``


def _tail(name: str) -> str:
    return ".".join(name.split(".")[-2:])


def _body(fn) -> str:
    return _dump(ast.Module([s for s in fn.body if not _is_doc(s)], []))


def _compare_function(file: str, name: str, was, fn) -> list[Unit]:
    left = _own_statements(was) if was is not None else Counter()
    suites: list = []
    _changed_suites(fn.body, left, False, suites)
    left = +left
    lost = any(k.startswith("Return(") for k in left)
    units = [
        Unit(
            file,
            name,
            "block",
            [(a, b) for _, a, b in mine],
            required=_required(mine, handler, lost),
        )
        for mine, handler in suites
    ]
    if was is None:
        return units
    if left and not suites:
        units.append(Unit(file, name, "removed", [_body_range(fn)]))
    elif not suites and _head(fn) != _head(was):
        units.append(Unit(file, name, "signature", [_body_range(fn)]))
    if _reordered(list(_sequence(was.body)), list(_sequence(fn.body))):
        units.append(Unit(file, name, "order", [_body_range(fn)], traceable=False))
    caught = _handler_changes(was, fn)
    if caught:
        units.append(Unit(file, name, "except", caught, traceable=False))
    return units


def compare(
    file: str, old: str | None, new: str | None, other: Elsewhere
) -> list[Unit]:
    """The changed units of one Python file (None: the tree does not have it)."""
    mine = Module.parse(new, file) if new is not None else Module.empty()
    base = Module.parse(old, file) if old is not None else Module.empty()
    units: list[Unit] = []

    def unseen(where: str, what: str, line: int, *names: str) -> None:
        at = [(line, line)] if line else []
        units.append(Unit(file, where, what, at, names, traceable=False))

    for name, fn in mine.functions.items():
        was = base.functions.get(name)
        if was is None and _body(fn) in other.old_bodies:
            continue
        units += _compare_function(file, name, was, fn)
    for name, tree in mine.constants.items():
        if base.constants.get(name) != tree:
            units.append(
                Unit(file, "<module>", "constant", [mine.where[name]], (name,))
            )
    for (scope, name), (source, line) in mine.imports.items():
        if base.imports.get((scope, name), (source, 0))[0] != source:
            unseen(scope, "import", line, name)
    for name, (bases, line) in mine.classes.items():
        if name in base.classes and base.classes[name][0] != bases:
            unseen(name, "bases", line)
    known = Counter(k for k, _, _ in base.calls)
    for key, a, _ in mine.calls:
        known[key] -= 1
        if known[key] < 0:
            unseen("<module>", "module", a)
    if old is not None and new is None:
        gone = {
            *(
                n
                for n, fn in base.functions.items()
                if _body(fn) not in other.new_bodies
            ),
            *base.constants,
        }
        if any(_tail(n) not in other.arrived for n in gone):
            unseen("<file>", "removed", 0)
        return units
    no_class = [n for n in base.classes if n not in mine.classes]
    for name in no_class:
        if _tail(name) not in other.arrived:
            unseen(name, "removed", 0)
    for name, fn in base.functions.items():
        if (
            name not in mine.functions
            and not any(name.startswith(f"{c}.") for c in no_class)
            and _body(fn) not in other.new_bodies
            and _tail(name) not in other.arrived
        ):
            unseen(name, "removed", 0)
    for name in base.constants:
        if name not in mine.constants and name not in other.arrived:
            unseen("<module>", "removed", 0, name)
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
    other = Elsewhere()
    had: set[str] = set()
    has: set[str] = set()
    for f in {*differs, *gone}:
        if not f.endswith(".py"):
            continue
        for files, bodies, names in (
            (old, other.old_bodies, had),
            (new, other.new_bodies, has),
        ):
            if f in files:
                m = Module.parse(files[f].read_text(), f)
                bodies |= {_body(fn) for fn in m.functions.values()}
                names |= {_tail(n) for n in (*m.functions, *m.classes)} | {*m.constants}
    other.arrived = has - had
    units: list[Unit] = []
    before: set[str] = set()
    after: set[str] = set()
    touched: set[str] = set()
    for f in old:
        if f.endswith(".py"):
            before |= counters(old[f].read_text())
    for f in gone:
        if f.endswith(".py"):
            units += compare(f, old[f].read_text(), None, other)
        else:
            units.append(Unit(f, "<file>", "removed", traceable=False))
    for f in differs:
        if not f.endswith(".py"):
            units.append(Unit(f, "<file>", "data file"))
            continue
        src = new[f].read_text()
        got = compare(f, old[f].read_text() if f in old else None, src, other)
        units += got
        names = counters(src)
        after |= names
        fns = Module.parse(src).functions
        for u in got:
            if u.where in fns:
                touched |= counters(ast.unparse(fns[u.where]))
    a, b = _files(base, OTHER), _files(cand, OTHER)
    outside = [
        f
        for f in sorted({*a, *b})
        if f not in a or f not in b or a[f].read_bytes() != b[f].read_bytes()
    ]
    # Gateway/load-time changes need their own tests too; a logits capture is
    # not evidence for them. Keep outside_the_engine as a report annotation.
    for f in outside:
        if f.endswith(".py"):
            units += compare(
                f,
                a[f].read_text() if f in a else None,
                b[f].read_text() if f in b else None,
                other,
            )
        else:
            units.append(Unit(f, "<file>", "data file", traceable=False))
    return Change(units, after - before, (touched & before), outside)


# ---- the captures ------------------------------------------------------------------------------------------------------------------


@dataclass
class Ran:
    """What the capture servers of one arm ran, scored request groups only."""

    lines: dict[str, dict[str, set[int]]]  # phase -> file -> lines
    counters: Counter
    loading: dict[str, set[int]] = field(default_factory=dict)  # file -> lines

    @classmethod
    def read(cls, *arm_dirs: Path) -> Ran | None:
        import json

        docs = [
            json.loads(f.read_text())
            for d in arm_dirs
            for f in sorted(Path(d).glob("*/_ran.json"))
        ]
        if not docs:
            return None
        lines: dict[str, dict[str, set[int]]] = {}
        counts: Counter = Counter()
        loading: dict[str, set[int]] = {}
        for doc in docs:
            for phase, got in doc.items():
                # gpuq stamps its device fields into every dict of a finished job's JSON, at every depth
                if not isinstance(got, dict) or "lines" not in got:
                    continue
                # "load" (ran.py): no scored request belongs to it
                into = loading if phase == "load" else lines.setdefault(phase, {})
                for f, v in got["lines"].items():
                    if isinstance(v, list):
                        into.setdefault(f, set()).update(v)
                if phase != "load":
                    counts.update(
                        {k: n for k, n in got["counters"].items() if isinstance(n, int)}
                    )
        return cls(lines, counts, loading)

    def while_loading(self, file: str, ranges: list[tuple[int, int]]) -> bool:
        return any(a <= n <= b for n in self.loading.get(file, ()) for a, b in ranges)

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
    """A constant ran where a function naming it ran; a constant built from it (``B = f(A)``) passes that on. A setting (rule 7) is read where
    the run is built, so the code that reads it counts while loading too."""
    want = {n: u for u in units if u.what in ("constant", "setting") for n in u.names}
    if not want:
        return
    parsed = {
        f: Module.parse(p.read_text())
        for f, p in _files(cand, (*ENGINE, *OTHER)).items()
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
                at = [_body_range(fn)]
                phases = ran.phases(f, at)
                # "load" is ran.py's own phase name: no scored request belongs to it
                load = bool(ran.while_loading(f, at))
                for c in got:
                    for n, carried in alias.items():
                        if c in carried:
                            hits[n].update(phases)
                            if load and want[n].setting:
                                hits[n].add("load")
    for n, u in want.items():
        u.ran_in = tuple(sorted(hits[n]))


@dataclass
class Evidence:
    ok: bool
    reasons: list[str]
    change: Change
    counts: dict[str, int]
    missing: list[Unit]  # required blocks that never ran
    unjudged: list[Unit]  # changes executed lines cannot show
    moved: dict[str, int] = field(
        default_factory=dict
    )  # engagement counters the captures moved
    idle: list[str] = field(
        default_factory=list
    )  # of the files they ran, counters none moved

    @property
    def settings(self) -> dict[str, str]:
        """What the candidate runs with and the base does not (rule 7)."""
        return {", ".join(u.names): u.value for u in self.change.units if u.setting}

    @property
    def not_taken(self) -> dict[str, str]:
        """Switched settings the captures did not take (`_not_taken`)."""
        return _not_taken(self.change.units)

    def doc(self) -> dict:
        req = [
            u for u in self.change.units if u.required and u.traceable and not u.setting
        ]
        return dict(
            ok=self.ok,
            reasons=self.reasons,
            new_counters={n: self.counts[n] for n in sorted(self.change.new_counters)},
            touched_counters={
                n: self.counts[n] for n in sorted(self.change.touched_counters)
            },
            settings=self.settings,
            not_taken=self.not_taken,
            moved={k: v for k, v in sorted(self.moved.items()) if v},
            idle=list(self.idle),
            blocks=len(req),
            blocks_ran=sum(u.ran for u in req),
            not_run=[u.label() for u in self.missing],
            not_judged=[u.label() for u in self.unjudged],
            covered_elsewhere={
                u.label(): u.elsewhere for u in self.change.units if u.elsewhere
            },
            optional_not_run=[
                u.label() for u in self.change.units if not u.required and not u.ran
            ],
            outside_the_engine=self.change.other_files,
        )


class WaiverError(ValueError):
    pass


def _defines(cand: Path, module: str, name: str) -> bool:
    for f, p in _files(cand, ENGINE).items():
        if f.endswith(".py") and Path(f).stem == module:
            m = Module.parse(p.read_text())
            if name in m.constants or any(
                n.split(".")[-1] == name for n in (*m.functions, *m.classes)
            ):
                return True
    return False


def apply_test_evidence(evidence: Evidence, covered: dict[str, str]) -> None:
    """Discharge only the exact units exercised by successful registered tests.

    Other reasons (including idle engagement counters) survive unchanged.
    """
    for unit in evidence.change.units:
        if unit.label() in covered:
            unit.elsewhere = covered[unit.label()]
    evidence.missing[:] = [u for u in evidence.missing if not u.elsewhere]
    evidence.unjudged[:] = [u for u in evidence.unjudged if not u.elsewhere]
    evidence.reasons[:] = [
        r
        for r in evidence.reasons
        if not (
            "changed blocks never ran in a scored request" in r
            or "changes cannot be judged from the lines that ran" in r
        )
    ]
    if evidence.missing:
        evidence.reasons.append(
            f"{len(evidence.missing)} changed blocks still need executed test evidence"
        )
    if evidence.unjudged:
        evidence.reasons.append(
            f"{len(evidence.unjudged)} changes still cannot be judged from the lines that ran"
        )
    evidence.ok = not evidence.reasons


def parse_elsewhere(items: list[str], cand: Path) -> dict[str, str]:
    """``FUNCTION=path`` -> {pattern: path}; the file must exist in the candidate and mention what it stands for. A test cannot mention code
    that is gone: ``module:name`` of something the candidate no longer defines is held to the module's name."""
    out = {}
    for item in items:
        pattern, sep, path = item.partition("=")
        f = Path(cand) / path
        if not sep or not pattern or not f.is_file():
            raise WaiverError(
                f"--covered-elsewhere {item!r}: want FUNCTION=path of a test file in the candidate"
            )
        module, _, qual = pattern.rpartition(":")
        name = qual.split(".")[-1]
        if module.strip("*") and name.strip("*") and not _defines(cand, module, name):
            name = module
        if not name.strip("*") or name not in f.read_text():
            raise WaiverError(
                f"--covered-elsewhere {item!r}: {path} never mentions {name!r}"
            )
        out[pattern] = path
    return out


def _not_taken(units: list[Unit]) -> dict[str, str]:
    """Switched settings (rule 7) that no scored request and no load named and no test stands for: key -> the value the candidate runs with."""
    return {
        ", ".join(u.names): u.value
        for u in units
        if u.setting and not u.ran and not u.elsewhere
    }


def _not_moved(known: set[str], moved: Counter) -> list[str]:
    """Counters of ``known`` that nothing moved (``prefix*`` for a name built at run time)."""
    return sorted(
        k
        for k in known
        if not (
            any(t.startswith(k[:-1]) for t in moved) if k.endswith("*") else k in moved
        )
    )


def judge(
    base: Path,
    cand: Path,
    arm_dirs: Path | list[Path],
    *,
    records_differ: bool,
    elsewhere: dict[str, str] | None = None,
    settings: tuple[tuple[str, str], ...] = (),
) -> Evidence:
    """Whether the candidate's captures ran its change (the rule in the module docstring). ``settings``: the (key, value) of every setting the
    candidate arm runs with and the base does not (``--cand-env``); rule 7 judges those, not as blocks."""
    change = change_between(base, cand)
    alone = (
        not change.units
    )  # the candidate differs by its environment alone: no engine code changed
    for key, value in settings:
        change.units.append(
            Unit("settings", "<module>", "setting", [], (key,), value=value)
        )
    ran = Ran.read(*(arm_dirs if isinstance(arm_dirs, list) else [arm_dirs]))
    if ran is None:
        return Evidence(
            False,
            ["the candidate's captures recorded no executed lines"],
            change,
            Counter(),
            [u for u in change.units if u.required and u.traceable and not u.setting],
            [u for u in change.units if not u.traceable],
        )
    for u in change.units:
        if not u.traceable or u.setting:
            continue
        if u.what == "data file":
            u.ran_in = ("records differ",) if records_differ else ()
        elif u.what != "constant":
            u.ran_in = ran.phases(u.file, u.lines)
            u.ran_loading = not u.ran and ran.while_loading(u.file, u.lines)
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
    missing = [
        u
        for u in change.units
        if u.traceable
        and u.required
        and not u.ran
        and not u.elsewhere
        and not u.setting
    ]
    unjudged = [u for u in change.units if not u.traceable and not u.elsewhere]
    moved = Counter({k: n for k, n in ran.counters.items() if n})
    idle: list[str] = []
    if alone:  # rule 7: an environment-only difference is named by the counters and the settings, not by blocks
        known: set[str] = set()
        for name in {f for got in ran.lines.values() for f in got} | set(ran.loading):
            f = cand / "python" / name
            if f.is_file():
                known |= counters(f.read_text())
        idle = _not_moved(known, moved)
    reasons = []
    if not change.units:
        reasons.append("the candidate changes no engine code: nothing to judge")
    still = {n for n in change.new_counters if not counts[n]}
    if change.new_counters and still == change.new_counters:
        reasons.append(
            f"the change did not run: every counter it adds is 0 ({', '.join(sorted(still))})"
        )
    else:
        named = {n for n in still for p in elsewhere or {} if fnmatch.fnmatch(n, p)}
        if still - named:
            reasons.append(
                f"a part of the change did not run: counters it adds are 0 ({', '.join(sorted(still - named))}); name the test of each (--covered-elsewhere)"
            )
    if missing:
        required = sum(
            u.required and u.traceable and not u.setting for u in change.units
        )
        reasons.append(
            f"{len(missing)} of {required} changed blocks never ran in a scored request"
        )
    if unjudged:
        reasons.append(
            f"{len(unjudged)} changes cannot be judged from the lines that ran: name the test of each (--covered-elsewhere)"
        )
    if dead := _not_taken(change.units):
        reasons.append(
            "the candidate differs from the base by its environment alone and the captures did not take it: "
            + ", ".join(f"{k}={v}" for k, v in dead.items())
            + "; name the test of each (--covered-elsewhere)"
        )
    return Evidence(
        not reasons, reasons, change, counts, missing, unjudged, dict(moved), idle
    )


def ways(arm_dirs: list[Path], tree: Path, limit: int = 14) -> list[str]:
    """Which ways through the cache, the drafts and the kernels the cells really took: the engagement counters each request group moved, and those the engine files the
    captures ran have but no cell moved. A green cell says nothing about a way that is not in its line."""
    from kldcap import ran as ran_

    moved: dict[str, Counter] = {}
    files: set[str] = set()
    for d in arm_dirs:
        for f in sorted(d.glob(f"*/{ran_.FILE}")):
            for group, got in ran_.load(f).items():
                if group == ran_.LOAD:
                    continue
                files |= set(got["lines"])
                moved.setdefault(group, Counter()).update(got["counters"])
    if not moved:
        return ["ways entered: not recorded by these captures"]
    known: set[str] = set()
    for name in files:
        f = tree / "python" / name
        if f.is_file():
            known |= counters(f.read_text())
    out = ["ways entered, by request group (engagement counters):"]
    for group, got in moved.items():
        out.append(
            f"  {group:12} "
            + ("  ".join(f"{k}={n}" for k, n in sorted(got.items()) if n) or "none")
        )
    took = {k for got in moved.values() for k, n in got.items() if n}
    never = sorted(
        k
        for k in known
        if not (
            any(t.startswith(k[:-1]) for t in took) if k.endswith("*") else k in took
        )
    )
    if never:
        out.append(
            f"  NOT ENTERED by any cell ({len(never)} counters of the files they ran): "
            + ", ".join(never[:limit])
            + (" ..." if len(never) > limit else "")
        )
    return out


def lines_of(e: Evidence, limit: int = 40) -> list[str]:
    """The report's lines."""
    d = e.doc()
    if not d["blocks"]:
        out = [
            "change: the candidate changes no engine code: the settings it switches and the counters that move are the evidence (rule 7)"
        ]
    else:
        scope = "serving" if d["outside_the_engine"] else "engine"
        out = [
            f"change: {d['blocks_ran']} of {d['blocks']} changed {scope} blocks ran in the captures"
            + (
                f", {len(d['covered_elsewhere'])} covered elsewhere"
                if d["covered_elsewhere"]
                else ""
            )
            + (
                f"; {len(d['outside_the_engine'])} changed files outside the engine are included"
                if d["outside_the_engine"]
                else ""
            )
        ]
    if d["settings"]:
        out.append(
            "settings the candidate runs with and the base does not: "
            + "  ".join(f"{k}={v}" for k, v in d["settings"].items())
        )
        if d["not_taken"]:
            out.append(
                "  switched, and no scored request and no load took it: "
                + ", ".join(f"{k}={v}" for k, v in d["not_taken"].items())
            )
    if d["moved"]:
        out.append(
            "counters the captures moved: "
            + "  ".join(f"{k}={v}" for k, v in d["moved"].items())
        )
        if d["idle"]:
            out.append(
                f"  {len(d['idle'])} counter{'s' if len(d['idle']) != 1 else ''} of the files they ran that none of them moved: "
                + "  ".join(d["idle"][:limit])
                + (
                    f"  ... and {len(d['idle']) - limit} more"
                    if len(d["idle"]) > limit
                    else ""
                )
            )
    if not d["new_counters"] and not d["touched_counters"] and not d["moved"]:
        out.append(
            "no counter in the change"
            + ("" if d["blocks"] else " and none in the captures")
            + ": judged by the lines that ran only"
        )
    for title, key in (
        ("counters it adds", "new_counters"),
        ("counters it touches", "touched_counters"),
    ):
        if d[key]:
            out.append(f"{title}: " + "  ".join(f"{k}={v}" for k, v in d[key].items()))
    out += [f"  covered by {p}: {u}" for u, p in d["covered_elsewhere"].items()]
    for title, key in (("not judged", "not_judged"), ("never ran", "not_run")):
        out += [f"  {title}: {u}" for u in d[key][:limit]]
        if len(d[key]) > limit:
            out.append(f"  ... and {len(d[key]) - limit} more (all in the result file)")
    if d["optional_not_run"]:
        out.append(
            f"  {len(d['optional_not_run'])} changed error / logging suites did not run (listed in the result file, not required)"
        )
    return out
