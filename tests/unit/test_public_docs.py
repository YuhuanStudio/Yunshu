"""Public quickstarts must link to files and describe the installed CLI surface."""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from typer.main import get_command

from yunshu_cli import app
from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]
READMES = [ROOT / name for name in ("README.md", "README.zh-CN.md", "README.zh-TW.md")]


@pytest.mark.parametrize(
    "path",
    READMES
    + [
        ROOT / name
        for name in (
            "CONTRIBUTING.md",
            "SECURITY.md",
            "RELEASING.md",
            "docs/README.md",
            "docs/ROADMAP.md",
            "docs/guides/HARDWARE_VALIDATION.md",
            "docs/guides/MODEL_SUPPORT.md",
        )
    ],
    ids=lambda p: p.name,
)
def test_public_doc_local_links_resolve(path):
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        url = urlsplit(target)
        if url.scheme or not url.path:
            continue
        linked = path.parent / unquote(url.path)
        assert linked.exists(), f"{path.name}: broken link {target}"
        if url.fragment and linked.suffix == ".md":
            headings = re.findall(r"^#{1,6} (.+)$", linked.read_text(), re.MULTILINE)
            anchors = {
                re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings
            }
            assert url.fragment in anchors, f"{path.name}: missing anchor {target}"


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_readme_commands_and_flags_exist(path):
    cli = get_command(app)
    text = path.read_text()
    commands = re.findall(r"`(yunshu [^`\n]+)`", text)
    commands += re.findall(r"^(?:uv run )?(yunshu .+)$", text, re.MULTILINE)
    assert commands
    for example in commands:
        args = shlex.split(example)
        command = cli
        position = 1
        while hasattr(command, "commands") and position < len(args):
            part = args[position]
            if part.startswith("-"):
                break
            positional = any(p.param_type_name == "argument" for p in command.params)
            if part not in command.commands and positional:
                break  # e.g. `yunshu launch claude`: the group's own TOOL argument
            assert part in command.commands, f"Unknown command in {example}"
            command = command.commands[part]
            position += 1
        options = {opt for p in command.params for opt in getattr(p, "opts", [])}
        for arg in args[position:]:
            if arg.startswith("-"):
                assert arg.split("=", 1)[0] in options, f"Unknown flag in {example}"


@pytest.mark.parametrize("path", READMES, ids=lambda p: p.name)
def test_readme_settings_and_install_extras_exist(path):
    text = path.read_text()
    for name in re.findall(r"YUNSHU_[A-Z][A-Z_0-9]+", text):
        assert name in settings.REGISTRY, f"{path.name}: removed setting {name}"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for extra in re.findall(r"yunshu\[([^\]]+)\]", text):
        assert extra in project["optional-dependencies"]


def test_translated_performance_numbers_match_english():
    def numbers(path):
        tables = re.findall(r"(?:^\|.*\n)+", path.read_text(), re.MULTILINE)
        perf = [t for t in tables if "Best competitor decode tok/s" in t]
        assert len(perf) == 1, f"{path.name}: expected one performance table"
        return re.findall(r"\d+(?:\.\d+)?", perf[0])

    reference = numbers(READMES[0])
    assert reference
    for path in READMES[1:]:
        assert numbers(path) == reference, f"{path.name}: measurement drift"


def test_unreleased_changelog_has_release_notes_structure():
    text = (ROOT / "CHANGELOG.md").read_text()
    section = text.split("## [Unreleased]\n", 1)[1].split("\n## [", 1)[0]
    required = [
        "Highlights",
        "Upgrade notes / breaking changes",
        "Performance",
        "Added",
        "Changed",
        "Fixed",
        "Security",
    ]
    headings = re.findall(r"^### (.+)$", section, re.MULTILINE)
    assert headings == required
    highlights = section.split("### Highlights\n", 1)[1].split("\n### ", 1)[0]
    count = len(re.findall(r"^- ", highlights, re.MULTILINE))
    assert count == 0 or 3 <= count <= 6  # A freshly cut next-release draft is empty.
    assert "| Machine | Model / mode | Metric / workload | Before → after |" in section
    assert "https://github.com/YuhuanStudio/Yunshu/compare/" in section


PUBLIC_DOCS = sorted(
    [ROOT / n for n in ("CONTRIBUTING.md", "RELEASING.md", "SECURITY.md", "AGENTS.md")]
    + list((ROOT / "docs").glob("*.md"))
    + list((ROOT / "docs/guides").glob("*.md"))
)


def _data(path):
    """Text of a fixture or doc the test feeds to the code under test (a data read, not a source scan)."""
    return path.read_text()


@pytest.mark.parametrize("path", READMES + PUBLIC_DOCS, ids=lambda p: p.name)
def test_code_block_yunshu_commands_exist(path):
    """Every `yunshu ...` line inside a fenced block names a real command and flags."""
    cli = get_command(app)
    for block in re.findall(
        r"```(?:bash|sh|shell|console)?(?: [^\n]*)?\n(.*?)```", _data(path), re.S
    ):
        for line in block.splitlines():
            m = re.match(r"^\s*(?:\$ )?(?:uv run )?(yunshu(?: [^#|>&;\\]+)?)", line)
            if not m or "<" in m.group(1) and "yunshu serve" in m.group(1):
                continue
            try:
                args = [a for a in shlex.split(m.group(1)) if a != "--json"]
            except ValueError:
                continue
            command, position = cli, 1
            while hasattr(command, "commands") and position < len(args):
                part = args[position]
                if part.startswith("-"):
                    break
                if part not in command.commands:
                    assert any(
                        p.param_type_name == "argument" for p in command.params
                    ), f"{path.name}: unknown command in `{line.strip()}`"
                    break
                command = command.commands[part]
                position += 1
            options = {o for p in command.params for o in getattr(p, "opts", [])}
            options |= {"--help", "--version", "-V", "--json", "-u", "--url"}
            for arg in args[position:]:
                if arg.startswith("-"):
                    assert arg.split("=", 1)[0] in options, (
                        f"{path.name}: unknown flag in `{line.strip()}`"
                    )
