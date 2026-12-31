#!/usr/bin/env python3
"""Execution-aware candidate for gpu_guard.py; the lead installs this hook.

Parse shell words before judging the executable and its Python program. File
arguments, quoted prose and passive heredoc bodies cannot turn a read into a GPU
start. Substitutions, pipelines, shell programs and Python stdin are executable.
Stdlib only: the installed hook runs under the system Python.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import PurePosixPath

GPU_REASON = (
    "GPU work must go through gpuq (scripts/dev/gpuq submit/run ...): a direct "
    "MLX / server / benchmark run shares the GPU with whatever gpuq is timing. "
    "Wrap the command in `gpuq run --label ... -- <cmd>`."
)
XDIST_REASON = (
    "pytest -n (xdist) on the M5 must go through gpuq or the M3 "
    "(scripts/dev/m3run): its workers hold 6-14 GB each. Run it serially, or "
    "`gpuq submit -- ...` / `m3run -- ...`."
)
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
PYTHON = re.compile(r"python[\d.]*$")
SCRIPT = re.compile(
    r"(?:^|/)scripts/(?:research|realmodel|bench)/.*\.py$"
    r"|(?:^|/)(?:memory_ab|soak_\w+|probe_\w+|bench_\w+)\.py$"
    r"|(?:^|/)scripts/verify/verify_\w+\.py$|(?:^|/)scripts/regression\.py$"
)
GPU_MODULE = re.compile(r"(?:mlx|mlx_lm|mlx_vlm)(?:\.|$)")
SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
STDIN_FILE = "\0file:"


def _substitution(text: str, start: int, closing: str) -> tuple[str, int]:
    """Read a balanced $(...) / <(...) or a backtick program, respecting quotes."""
    depth, quote, i = 1, "", start
    while i < len(text):
        c = text[i]
        if c == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if c == quote:
                quote = ""
        elif c == closing:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        elif c in "\"'" and closing != "`":
            quote = c
        elif c == "(" and closing == ")":
            depth += 1
        i += 1
    return text[start:], i


def _lex(command: str) -> tuple[list[tuple[str, str]], dict[int, str], list[str]]:
    """Shell words, stdin bodies by delimiter-token index, and executed substitutions.

    Quotes are removed only after distinguishing word text from shell operators.
    Heredoc bodies are consumed at the next newline, never split into commands.
    """
    tokens, bodies, nested, pending = [], {}, [], []
    word, started, quoted, quote, i = "", False, False, "", 0

    def flush():
        nonlocal word, started, quoted
        if started:
            tokens.append(("word", word))
            if (
                len(tokens) >= 2
                and tokens[-2][0] == "op"
                and tokens[-2][1] in {"<<", "<<-"}
            ):
                pending.append(
                    (len(tokens) - 1, word, tokens[-2][1] == "<<-", not quoted)
                )
            word, started, quoted = "", False, False

    while i < len(command):
        c = command[i]
        if c == "\\" and quote != "'":
            if i + 1 < len(command):
                if command[i + 1] != "\n":
                    word += command[i + 1]
                    started = True
                i += 2
                continue
        if quote == "'":
            if c == "'":
                quote = ""
            else:
                word += c
            i += 1
            continue
        if command.startswith("$(", i) or (
            not quote and command[i : i + 2] in {"<(", ">("}
        ):
            body, i = _substitution(command, i + 2, ")")
            nested.append(body)
            word += "$(...)"
            started = True
            continue
        if c == "`":
            body, i = _substitution(command, i + 1, "`")
            nested.append(body)
            word += "$(...)"
            started = True
            continue
        if quote == '"':
            if c == '"':
                quote = ""
            else:
                word += c
            i += 1
            continue
        if c in "\"'":
            quote, quoted, started = c, True, True
        elif c in " \t\r":
            flush()
        elif c == "#" and not started:
            i = command.find("\n", i)
            if i < 0:
                break
            continue
        elif c in ";&|()<>\n":
            flush()
            op = c
            for candidate in ("<<-", "<<<", "&&", "||", "<<", ">>", ">&", "<&", ";;"):
                if command.startswith(candidate, i):
                    op = candidate
                    break
            tokens.append(("op", op))
            i += len(op)
            if c == "\n" and pending:
                for index, delimiter, tabs, expands in pending:
                    lines = []
                    while i < len(command):
                        end = command.find("\n", i)
                        end = len(command) if end < 0 else end + 1
                        line = command[i:end]
                        i = end
                        line = line.lstrip("\t") if tabs else line
                        if line.rstrip("\n") == delimiter:
                            break
                        lines.append(line)
                    body = "".join(lines)
                    bodies[index] = body
                    if expands:
                        # Quotes in an unquoted heredoc are text, not shell quoting.
                        j = 0
                        while j < len(body):
                            if body[j] == "\\":
                                j += 2
                            elif body.startswith("$(", j) or body[j] == "`":
                                backtick = body[j] == "`"
                                run, j = _substitution(
                                    body,
                                    j + (1 if backtick else 2),
                                    "`" if backtick else ")",
                                )
                                nested.append(run)
                            else:
                                j += 1
                pending.clear()
            continue
        else:
            word += c
            started = True
        i += 1
    flush()
    return tokens, bodies, nested


def _programs(command: str):
    tokens, bodies, nested = _lex(command)
    argv, stdin = [], ""
    skip = False
    for i, (kind, text) in enumerate(tokens):
        if i in bodies:
            stdin = bodies[i]
        if kind == "op":
            if text in {";", "\n", "&", "&&", "||", "|", "(", ")", ";;"}:
                piped = ""
                if argv:
                    yield argv, stdin
                    source = _unwrap(argv)
                    if text == "|" and source:
                        if source[0] == "cat":
                            piped = stdin
                        elif source[0] == "echo":
                            piped = " ".join(source[1:]) + "\n"
                        elif source[0] == "printf" and len(source) > 1:
                            piped = (
                                source[1]
                                .replace("%s", " ".join(source[2:]))
                                .replace("\\n", "\n")
                            )
                argv, stdin = [], piped
            else:
                # A leading 2 in 2>/path is an fd, not an executable.
                if argv and argv[-1].isdigit():
                    argv.pop()
                skip = True
            continue
        if skip:
            if i > 0 and tokens[i - 1][1] == "<<<":
                stdin = text
            elif i > 0 and tokens[i - 1][1] == "<":
                stdin = STDIN_FILE + text
            skip = False
        else:
            argv.append(text)
    if argv:
        yield argv, stdin
    for run in nested:
        yield from _programs(run)


def _unwrap(argv: list[str]) -> list[str]:
    """Only wrappers that execute the remaining argv; ordinary arguments stay data."""
    args = list(argv)
    while args:
        exe = PurePosixPath(args[0]).name
        if ASSIGN.match(args[0]) or exe in {
            "exec",
            "command",
            "builtin",
            "then",
            "do",
            "else",
            "!",
            "if",
            "elif",
            "while",
            "until",
            "coproc",
            "{",
        }:
            args = args[1:]
        elif exe in {"caffeinate", "stdbuf", "setsid", "arch"}:
            # their other flags take no value (stdbuf's is attached: -oL)
            args = args[1:]
            while args and args[0].startswith("-"):
                option, args = args[0], args[1:]
                if exe == "caffeinate" and option in {"-t", "-w"}:
                    args = args[1:]
        elif exe in {
            "env",
            "sudo",
            "nice",
            "nohup",
            "time",
            "timeout",
            "gtimeout",
            "cputest",
        }:
            args = args[1:]
            while args and args[0].startswith("-"):
                option, args = args[0], args[1:]
                if (
                    option
                    in {
                        "-u",
                        "-C",
                        "-n",
                        "--unset",
                        "--chdir",
                        "--user",
                        "--adjustment",
                        "-s",
                        "-k",
                    }
                    and args
                ):
                    args = args[1:]
            if exe in {"timeout", "gtimeout"} and args:
                args = args[1:]
        elif exe == "uv" and len(args) > 1 and args[1] == "run":
            args = args[2:]
            while args and args[0].startswith("-"):
                option, args = args[0], args[1:]
                if (
                    option
                    in {
                        "--directory",
                        "--project",
                        "--python",
                        "--with",
                        "--extra",
                        "--group",
                    }
                    and args
                ):
                    args = args[1:]
        else:
            break
    return args


def _python(argv: list[str], stdin: str) -> tuple[str, str, list[str]]:
    args = argv[1:]
    while args:
        a, args = args[0], args[1:]
        if a in {"-c", "-m"}:
            return (
                "code" if a == "-c" else "module",
                args[0] if args else "",
                args[1:],
            )
        if a.startswith("-c") or a.startswith("-m"):
            return ("code" if a.startswith("-c") else "module", a[2:], args)
        if a == "-":
            break
        if a in {"-W", "-X", "--check-hash-based-pycs"} and args:
            args = args[1:]
        elif not a.startswith("-"):
            return "script", a, args
    if stdin.startswith(STDIN_FILE):
        return "script", stdin[len(STDIN_FILE) :], []
    return "code", stdin, []


def _gpu_code(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False  # a Python program that cannot parse cannot start the GPU
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            GPU_MODULE.match(n.name) for n in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and GPU_MODULE.match(node.module or ""):
            return True
        if isinstance(node, ast.Call) and isinstance(
            node.func, (ast.Name, ast.Attribute)
        ):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if (
                name in {"__import__", "import_module"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                if GPU_MODULE.match(str(node.args[0].value)):
                    return True
            if (
                name in {"exec", "eval"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                if _gpu_code(node.args[0].value):
                    return True
            if (
                name in {"run_path", "run_module"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                target = node.args[0].value
                if _judge(
                    ["python", *(["-m"] if name == "run_module" else []), target], ""
                ):
                    return True
            if (
                name in {"run", "Popen", "call", "check_call", "check_output", "system"}
                and node.args
            ):
                try:
                    program = ast.literal_eval(node.args[0])
                except (ValueError, TypeError):
                    continue
                if isinstance(program, str) and verdict(program):
                    return True
                if (
                    isinstance(program, (list, tuple))
                    and all(isinstance(x, str) for x in program)
                    and _judge(list(program), "")
                ):
                    return True
    return False


def _xdist(args: list[str]) -> bool:
    for i, arg in enumerate(args):
        if arg in {"--dist", "--numprocesses"} or arg.startswith(
            ("--dist=", "--numprocesses=")
        ):
            return True
        if arg == "-n" and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith("-n"):
            value = arg[2:].lstrip("=")
        else:
            continue
        if value in {"auto", "logical"} or (value.isdigit() and int(value) > 1):
            return True
    return False


def _judge(argv: list[str], stdin: str) -> str | None:
    args = _unwrap(argv)
    if not args:
        return None
    exe = PurePosixPath(args[0]).name
    if exe in {"gpuq", "m3run"}:
        return None
    if exe in {"pkill", "killall"}:
        return "pkill / killall are not allowed: they can hit processes this session did not start. Find your own process's PID and use `kill <pid>`."
    if exe == "git":
        rest = args[1:]
        configs = {}
        while len(rest) > 1 and rest[0] in {"-C", "-c"}:
            if rest[0] == "-c" and "=" in rest[1]:
                key, value = rest[1].split("=", 1)
                configs[key] = value
            rest = rest[2:]
        if rest:
            alias = configs.get("alias." + rest[0], "")
            if alias.startswith("!"):
                return verdict(alias[1:])
            editor = configs.get("core.editor", "")
            if editor and rest[0] in {"commit", "tag", "rebase"}:
                if reason := verdict(editor):
                    return reason
        if rest[:1] == ["stash"] and rest[1:2] not in (["list"], ["show"]):
            return "git stash is not allowed in this repo's worktrees (shared trees: a stash captures other workers' files). Commit your own paths instead."
        if rest[:2] == ["bisect", "run"]:
            return _judge(rest[2:], "")
        return None
    if exe in SHELLS:
        for i, arg in enumerate(args[1:], 1):
            if arg.startswith("-") and "c" in arg[1:]:
                return verdict(args[i + 1]) if i + 1 < len(args) else None
        if stdin.startswith(STDIN_FILE):
            return GPU_REASON if SCRIPT.search(stdin[len(STDIN_FILE) :]) else None
        return verdict(stdin) if stdin else None
    if exe == "ssh":
        rest = args[1:]
        while rest and rest[0].startswith("-"):
            option, rest = rest[0], rest[1:]
            if (
                option
                in {
                    "-i",
                    "-p",
                    "-l",
                    "-o",
                    "-F",
                    "-J",
                    "-S",
                    "-b",
                    "-D",
                    "-L",
                    "-R",
                    "-W",
                }
                and rest
            ):
                rest = rest[1:]
        return verdict(" ".join(rest[1:])) if len(rest) > 1 else None
    if exe == "eval":
        return verdict(" ".join(args[1:]))
    if exe == "xargs":
        rest = args[1:]
        while rest and rest[0].startswith("-"):
            option, rest = rest[0], rest[1:]
            if option in {"-n", "-P", "-I", "-L", "-s", "-d"} and rest:
                rest = rest[1:]
        return _judge(rest, "")
    if exe == "find":
        for option in ("-exec", "-execdir"):
            if option in args:
                return _judge(args[args.index(option) + 1 :], "")
    if "--help" in args[1:]:
        return None
    if exe in {"pytest", "py.test"}:
        return XDIST_REASON if _xdist(args[1:]) else None
    if PYTHON.fullmatch(exe):
        kind, target, tail = _python(args, stdin)
        if kind == "code":
            return GPU_REASON if _gpu_code(target) else None
        if kind == "module":
            if target in {"pytest", "py.test"}:
                return XDIST_REASON if _xdist(tail) else None
            if target in {"py_compile", "ruff", "mypy"}:
                return None
            if re.match(r"mlx_(?:lm|vlm)(?:\.(?:generate|server)|$)", target):
                return GPU_REASON
            if target in {"yunshu_cli", "yunshu_cli.__main__"} and tail[:1] == [
                "serve"
            ]:
                return GPU_REASON
            if target.startswith("rapid_mlx"):
                return GPU_REASON
            return None
        script = PurePosixPath(target).name
        if script in {"gpuq.py", "gpuq", "m3run", "gapboard.py", "fullcmp_run.py"}:
            return None
        if script == "gaptable.py" and tail[:1] == ["summary"]:
            return None
        return GPU_REASON if SCRIPT.search(target) else None
    if exe == "yunshu" and args[1:2] == ["serve"]:
        return GPU_REASON
    if re.match(r"(?:rapid_mlx|mlx_lm|mlx_vlm)(?:\.\w+)*$", exe):
        return GPU_REASON
    return GPU_REASON if SCRIPT.search(args[0]) else None


def verdict(command: str) -> str | None:
    for argv, stdin in _programs(command):
        reason = _judge(argv, stdin)
        if reason:
            return reason
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    if data.get("tool_name") != "Bash":
        return 0
    reason = verdict((data.get("tool_input") or {}).get("command") or "")
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
