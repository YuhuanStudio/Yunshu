"""Conservative AST census of repository test-server launch boundaries (never imports MLX)."""

from __future__ import annotations

import ast
import re
from pathlib import Path


def launches(source: str) -> list[tuple[int, str, bool]]:
    """(line, kind, protected) for commands and in-process gateway/CLI entries.

    Resolve command/env variables, attributes and command-builder functions, so a
    command hidden behind ``self.command()`` has the same obligation as a literal.
    """
    if not any(word in source for word in ("yunshu", "YUNSHU")):
        return []
    tree = ast.parse(source)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}

    def owner(node):
        node = parents.get(node)
        while node is not None and not isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            node = parents.get(node)
        return node

    definitions = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            ):
                targets = (
                    target.elts
                    if isinstance(target, (ast.Tuple, ast.List))
                    else [target]
                )
                for item in targets:
                    definitions.setdefault(
                        (id(owner(node)), ast.unparse(item)), []
                    ).append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault((id(owner(node)), node.name), []).append(node)

    def expand(node, command=False):
        pending = [node] if node is not None else []
        seen = set()
        out = []
        while pending:
            current = pending.pop()
            nodes = ast.walk(current)
            if command:
                if isinstance(current, (ast.List, ast.Tuple)):
                    out.extend(
                        n for n in ast.walk(current) if isinstance(n, ast.Constant)
                    )
                    pending.extend(
                        item.value
                        for item in current.elts
                        if isinstance(item, ast.Starred)
                    )
                    if current.elts:
                        pending.append(current.elts[0])
                    continue
                if isinstance(current, ast.Call):
                    out.extend(
                        n for n in ast.walk(current) if isinstance(n, ast.Constant)
                    )
                    nodes = [current]
                    if ast.unparse(current.func).endswith(
                        (".build_launch", ".launch", ".pinned_yunshu_cmd")
                    ):
                        out.append(ast.Constant(value="serve"))
                        if current.args:
                            pending.append(current.args[0])
                elif isinstance(current, ast.Attribute):
                    nodes = [current]
                    if current.attr == "cmd":
                        pending.append(current.value)
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pending.extend(
                    ret.value
                    for ret in ast.walk(current)
                    if isinstance(ret, ast.Return) and ret.value is not None
                )
                continue
            for n in nodes:
                out.append(n)
                key = ast.unparse(n) if isinstance(n, (ast.Name, ast.Attribute)) else ""
                if isinstance(n, ast.Call):
                    key = ast.unparse(n.func)
                if not key:
                    continue
                if command and re.search(
                    r"(?:^|[._])yunshu(?:_bin|_module)?$", key, re.I
                ):
                    out.append(ast.Constant(value="yunshu"))
                scope = owner(n)
                choices = []
                if key.startswith("self."):
                    # Instance attributes and command methods can be set in __init__.
                    for (_, name), values in definitions.items():
                        if name in (key, key.removeprefix("self.")):
                            choices.extend(values)
                else:
                    while scope is not None:
                        choices = definitions.get((id(scope), key), [])
                        if choices:
                            break
                        scope = owner(scope)
                for value in choices:
                    if value is not None and id(value) not in seen:
                        seen.add(id(value))
                        pending.append(value)
        return out

    def isolated_env(node):
        nodes = expand(node)
        helper = any(
            isinstance(n, ast.Call)
            and ast.unparse(n.func)
            in (
                "server_env",
                "hermetic.server_env",
                "_hermetic.server_env",
                "scrub",
                "hermetic.scrub",
                "_hermetic.scrub",
            )
            for n in nodes
        )

        def inherited_mapping(n):
            if not isinstance(n, ast.Attribute) or ast.unparse(n) != "os.environ":
                return False
            parent = parents.get(n)
            if (
                isinstance(parent, ast.Subscript)
                or isinstance(parent, ast.Attribute)
                and parent.attr == "get"
            ):
                return False
            if isinstance(parent, ast.Call):
                # Scalar configuration readers (e.g. HOME path selection) do not
                # copy the mapping into the server environment.
                candidates = definitions.get((id(tree), ast.unparse(parent.func)), [])
                if candidates and all(
                    isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and fn.returns is not None
                    and ast.unparse(fn.returns) in ("Path", "str", "int", "bool")
                    for fn in candidates
                ):
                    return False
            if isinstance(parent, ast.Call) and ast.unparse(parent.func).endswith(
                ".build_launch"
            ):
                # The launch registry delegates environment construction to scrub;
                # its hostile-input behaviour is exercised by the fake-process tests.
                return False
            if isinstance(parent, ast.keyword) and parent.arg == "base":
                call = parents.get(parent)
                if isinstance(call, ast.Call) and ast.unparse(call.func).endswith(
                    "scrub"
                ):
                    return False
            return True

        inherited = any(inherited_mapping(n) for n in nodes)
        return helper and not inherited

    def in_place_before(node):
        scope = parents[node]
        while not isinstance(
            scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            scope = parents[scope]

        # Don't accept a scrub hidden inside an unrelated sibling function.
        def walk_scope(n):
            if (
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n is not scope
            ):
                return
            yield n
            for child in ast.iter_child_nodes(n):
                yield from walk_scope(child)

        return any(
            isinstance(n, ast.Call)
            and n.lineno < node.lineno
            and ast.unparse(n.func) in ("scrub", "hermetic.scrub", "_hermetic.scrub")
            and any(
                k.arg == "in_place"
                and isinstance(k.value, ast.Constant)
                and k.value.value is True
                for k in n.keywords
            )
            for n in walk_scope(scope)
        )

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if (
                func
                in (
                    "subprocess.Popen",
                    "subprocess.run",
                    "subprocess.check_call",
                    "subprocess.check_output",
                    "Popen",
                    "asyncio.create_subprocess_exec",
                    "os.execvpe",
                    "os.execve",
                    "os.execvp",
                    "os.system",
                )
                and node.args
            ):
                command = (
                    node.args[1]
                    if func.startswith("os.execv") and len(node.args) > 1
                    else node.args[0]
                )
                if (
                    isinstance(command, (ast.List, ast.Tuple))
                    and command.elts
                    and isinstance(command.elts[0], ast.Constant)
                ):
                    direct = " ".join(
                        n.value
                        for n in ast.walk(command)
                        if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    )
                    if "serve" not in direct and "yunshu_gateway.main" not in direct:
                        continue
                nodes = expand(command, command=True)
                literals = " ".join(
                    n.value
                    for n in nodes
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
                if (
                    ("yunshu_cli" in literals and "serve" in literals)
                    or "yunshu_gateway.main" in literals
                    or ("serve" in literals and re.search(r"\byunshu\b", literals))
                ):
                    env = next((k.value for k in node.keywords if k.arg == "env"), None)
                    if func in ("os.execvpe", "os.execve") and len(node.args) > 2:
                        env = node.args[2]
                    found.append((node.lineno, "process", isolated_env(env)))
            elif (
                func in ("uvicorn.run", "uvicorn.Server") and "yunshu_gateway" in source
            ) or (
                func == "runpy.run_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "yunshu_cli"
            ):
                found.append((node.lineno, "in-process", in_place_before(node)))
        elif (
            (
                isinstance(node, ast.Import)
                and "uvicorn" in source
                and any(a.name.startswith("yunshu_gateway") for a in node.names)
            )
            or isinstance(node, ast.ImportFrom)
            and (
                node.module == "yunshu_cli"
                and any(
                    a.name == "main"
                    or a.name == "app"
                    and any(
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == (a.asname or a.name)
                        for call in ast.walk(tree)
                    )
                    for a in node.names
                )
                or (node.module or "").startswith("yunshu_gateway")
                and "uvicorn" in source
            )
        ):
            found.append((node.lineno, "in-process", in_place_before(node)))
    return sorted(set(found))


def census(root: Path):
    for directory in ("scripts", "python/yunshu_verify"):
        for path in sorted((root / directory).rglob("*")):
            if not path.is_file():
                continue
            if path.suffix == ".py" or (
                not path.suffix
                and path.read_bytes().startswith(b"#!/usr/bin/env python")
            ):
                for line, kind, protected in launches(path.read_text()):
                    yield str(path.relative_to(root)), line, kind, protected
            elif path.suffix == ".sh":
                # Backslash continuations belong to a single launch command.
                for line, command in enumerate(
                    path.read_text().replace("\\\n", " ").splitlines(), 1
                ):
                    if command.lstrip().startswith("#"):
                        continue
                    if re.search(
                        r"-m\s+yunshu_cli\s+serve|uvicorn.*yunshu_gateway", command
                    ):
                        yield (
                            str(path.relative_to(root)),
                            line,
                            "shell",
                            "-m yunshu_verify.hermetic" in command,
                        )
