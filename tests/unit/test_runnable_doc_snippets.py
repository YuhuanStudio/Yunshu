"""Shell snippets marked ``runnable`` in the user-facing docs name real commands, flags and options.

A fenced ``sh`` / ``bash`` block whose info string carries ``runnable`` is parsed command by command and
resolved against the installed ``yunshu`` command tree: global options come before the command, every
subcommand exists, every flag belongs to the command it follows and takes (or does not take) a value as
declared, and ``--help`` of each resolved command runs. A block with a ``yunshu`` command that is neither
``runnable`` nor ``nocheck`` fails, so a new snippet cannot skip the check. The README language versions
also have to carry the same links, settings and image set, section by section.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from yunshu_cli import app

ROOT = Path(__file__).resolve().parents[2]
README_FILES = ("README.md", "README.zh-CN.md", "README.zh-TW.md")
DOC_FILES = README_FILES + (
    "docs/README.md",
    "docs/CONSOLE.md",
    "frontend/docs/guides/cli.mdx",
    "frontend/docs/guides/clients.mdx",
    "frontend/docs/guides/troubleshooting.mdx",
)
SHELL_LANGS = {"sh", "bash", "shell", "console"}
FENCE = re.compile(r"^```(\w*)([^\n]*)\n(.*?)^```", re.S | re.M)
SEPARATORS = {"|", "||", "&&", ";", "&", "(", ")"}
REDIRECTS = {">", ">>", "<", "2>", "2>>"}


def shell_blocks(path: Path):
    """Yield (language, flags, body) for every fenced block."""
    for m in FENCE.finditer(path.read_text(encoding="utf-8")):
        yield m.group(1), m.group(2).split(), m.group(3)


def logical_lines(body: str):
    return body.replace("\\\n", " ").splitlines()


def commands_in(line: str):
    """The argv lists of every ``yunshu`` command on a shell line (pipes, && and redirects split them)."""
    line = re.sub(
        r"<[^<>\s]+>", "PLACEHOLDER", line
    )  # <model> is documentation, not a redirect
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = "#"
    try:
        tokens = list(lex)
    except ValueError:
        return []
    segments, current, skip = [], [], False
    for tok in tokens:
        if skip:
            skip = False
        elif tok in REDIRECTS:
            skip = True
        elif tok in SEPARATORS:
            segments.append(current)
            current = []
        else:
            current.append(tok)
    segments.append(current)
    out = []
    for seg in segments:
        while seg and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*=.*", seg[0]):
            seg = seg[1:]  # VAR=value prefix
        if seg[:2] == ["uv", "run"]:
            seg = seg[2:]
        if seg and seg[0] == "yunshu":
            out.append(seg)
    return out


def _options(command) -> dict:
    """option string -> takes_value, for one click command (duck-typed: typer vendors its own click)."""
    table = {"--help": False}
    for param in command.params:
        if getattr(param, "param_type_name", "") != "option":
            continue
        flag = bool(getattr(param, "is_flag", False)) or bool(
            getattr(param, "count", False)
        )
        for opt in param.opts:
            table[opt] = not flag
        for opt in getattr(param, "secondary_opts", []):
            table[opt] = False
    return table


def resolve(argv: list[str]):
    """Walk argv through the command tree; return the command path. Raise AssertionError on a bad command or flag."""
    command, path, i = get_command(app), [], 1
    root_options = _options(command)
    shown = " ".join(argv)
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok.startswith("-"):
            name, eq, _ = tok.partition("=")
            # --json / --url (the root options) are accepted anywhere on the command line.
            options = {**root_options, **_options(command)}
            assert name in options, (
                f"`{shown}`: `{name}` is not an option of `{' '.join(['yunshu', *path])}` or a global option"
            )
            if options[name] and not eq:
                i += 1  # its value
        else:
            subs = getattr(command, "commands", None)
            if subs is not None and tok in subs:
                command = subs[tok]
                path.append(tok)
            elif subs is not None and not any(
                getattr(p, "param_type_name", "") == "argument" for p in command.params
            ):
                raise AssertionError(
                    f"`{shown}`: unknown command `{tok}` after `{' '.join(['yunshu', *path])}`"
                )
        i += 1
    return tuple(path)


def _runnable_commands():
    seen = []
    for name in DOC_FILES:
        for lang, flags, body in shell_blocks(ROOT / name):
            if lang in SHELL_LANGS and "runnable" in flags:
                for line in logical_lines(body):
                    for argv in commands_in(line):
                        seen.append((name, " ".join(argv), argv))
    return seen


RUNNABLE = _runnable_commands()


def test_runnable_snippets_exist_in_the_documented_files():
    files = {name for name, _, _ in RUNNABLE}
    assert set(README_FILES) <= files
    assert {
        "frontend/docs/guides/cli.mdx",
        "frontend/docs/guides/clients.mdx",
        "frontend/docs/guides/troubleshooting.mdx",
    } <= files


@pytest.mark.parametrize(
    "name,line,argv",
    RUNNABLE,
    ids=lambda v: v if isinstance(v, str) and " " in v else None,
)
def test_runnable_command_resolves(name, line, argv):
    resolve(argv)


def test_resolve_rejects_unknown_command_and_flag_and_accepts_global_options_anywhere():
    with pytest.raises(AssertionError, match="unknown command"):
        resolve(["yunshu", "models", "nonexistent"])
    with pytest.raises(AssertionError, match="not an option"):
        resolve(["yunshu", "serve", "--no-such-flag"])
    assert resolve(["yunshu", "models", "list", "--json"]) == ("models", "list")
    assert resolve(["yunshu", "status", "--json", "--url", "http://x"]) == ("status",)
    assert resolve(["yunshu", "--json", "models", "list", "--url", "http://x"]) == (
        "models",
        "list",
    )
    assert resolve(["yunshu", "launch", "claude", "--dry-run", "-m", "m"]) == (
        "launch",
    )
    assert resolve(["yunshu", "pull", "org/name", "--dir=/x"]) == ("pull",)


def test_commands_in_splits_pipes_redirects_comments_and_placeholders():
    assert commands_in("yunshu completion zsh > ~/.zfunc/_yunshu  # comment") == [
        ["yunshu", "completion", "zsh"]
    ]
    assert commands_in("yunshu doctor -m <model> && yunshu status") == [
        ["yunshu", "doctor", "-m", "PLACEHOLDER"],
        ["yunshu", "status"],
    ]
    assert commands_in("YUNSHU_X=1 uv run yunshu config") == [["yunshu", "config"]]
    assert commands_in("curl http://127.0.0.1:8000/health") == []


def test_every_yunshu_snippet_is_marked_runnable_or_nocheck():
    unmarked = []
    for name in DOC_FILES:
        for lang, flags, body in shell_blocks(ROOT / name):
            if lang not in SHELL_LANGS or {"runnable", "nocheck"} & set(flags):
                continue
            if any(commands_in(line) for line in logical_lines(body)):
                unmarked.append(f"{name}: {body.strip().splitlines()[0]}")
    assert not unmarked, (
        "mark these blocks `runnable` (checked) or `nocheck` (illustrative): "
        + "; ".join(unmarked)
    )


def test_help_of_every_documented_command_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = {resolve(argv) for _, _, argv in RUNNABLE}
    assert paths
    runner = CliRunner()
    for path in sorted(paths):
        result = runner.invoke(app, [*path, "--help"])
        assert result.exit_code == 0, (
            f"yunshu {' '.join(path)} --help exited {result.exit_code}: {result.output[-300:]}"
        )


# ── images and language versions ──


def _images(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    refs = set(re.findall(r'(?:src|srcset)="([^"]+)"', text))
    refs |= set(re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text))
    return {r for r in refs if not r.startswith(("http://", "https://", "data:"))}


@pytest.mark.parametrize("name", DOC_FILES)
def test_referenced_images_exist(name):
    path = ROOT / name
    for ref in _images(path):
        assert (path.parent / ref.split("#")[0]).is_file(), (
            f"{name}: missing image {ref}"
        )


def test_readme_screenshot_sets_match_across_languages():
    def norm(name):
        return {
            re.sub(r"/(console|readme)/(en|zh-CN|zh-TW)/", r"/\1/L/", r)
            for r in _images(ROOT / name)
        }

    assert norm(README_FILES[0]) == norm(README_FILES[1]) == norm(README_FILES[2])
    # each language links its own screenshots
    for name, lang in zip(README_FILES, ("en", "zh-CN", "zh-TW"), strict=False):
        assert all(
            f"/{lang}/" in r
            for r in _images(ROOT / name)
            if re.search("/(console|readme)/", r)
        ), name


def _sections(path: Path) -> list[str]:
    parts, current = [], []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if re.match(r"#{2,3} ", line) and current:
            parts.append("".join(current))
            current = []
        current.append(line)
    parts.append("".join(current))
    return parts


def _facts(section: str) -> tuple[set[str], set[str], int, int]:
    links = {
        # a translated page counts as the same link as the English one
        re.sub(
            r"\.zh-(?:CN|TW)(?=\.mdx?(?:#|$))",
            "",
            re.sub(r"/console/(en|zh-CN|zh-TW)/", "/console/L/", m),
        )
        for m in re.findall(r"\]\(([^)]+)\)", section)
        if not m.startswith(("README", "#"))
    }
    settings = set(re.findall(r"YUNSHU_[A-Z][A-Z_0-9]+", section))
    rows = len(re.findall(r"^\|", section, re.M))
    bullets = len(re.findall(r"^- ", section, re.M))
    return links, settings, rows, bullets


def test_readme_languages_carry_the_same_links_settings_rows_and_bullets():
    reference = [_facts(s) for s in _sections(ROOT / README_FILES[0])]
    for name in README_FILES[1:]:
        other = [_facts(s) for s in _sections(ROOT / name)]
        assert len(other) == len(reference), name
        for i, (a, b) in enumerate(zip(reference, other, strict=False)):
            assert a == b, (
                f"{name}: section {i} differs from README.md (links, settings, table rows, bullets): {a} vs {b}"
            )


def test_docs_use_model_not_the_hidden_models_alias():
    """`yunshu models` is hidden from --help (it duplicates `model`); the docs name the command users see."""
    hits = [
        f"{name}: {line.strip()}"
        for name in DOC_FILES
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
        if re.search(r"\byunshu models\b", line)
    ]
    assert not hits, hits
