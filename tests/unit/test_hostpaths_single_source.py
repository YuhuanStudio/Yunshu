"""scripts/dev, release, verify, kldcap and vendor name no machine path (volume, home, helper address): the one place is
python/yunshu_verify/paths.py (python scripts import it, shell scripts eval its --sh output).

The same holds for what a reader outside the repository is given: the public docs and the setting texts name no
machine path and no internal work item either, because a label nobody can open says nothing."""

from __future__ import annotations

import contextlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# scripts/research is one-off history
SCRIPT_DIRS = (
    "scripts/dev",
    "scripts/release",
    "scripts/verify",
    "scripts/kldcap",
    "scripts/vendor",
)
LITERAL = re.compile(r"/Users/[a-z]|/Volumes/|192\.168\.")


def _scripts():
    for d in SCRIPT_DIRS:
        for p in sorted((REPO / d).rglob("*")):
            if (
                p.is_file()
                and p.suffix not in {".pyc", ".json"}
                and "__pycache__" not in p.parts
            ):
                yield p


def test_no_machine_path_literals_in_dev_and_release_scripts():
    bad = []
    for p in _scripts():
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if LITERAL.search(line):
                bad.append(f"{p.relative_to(REPO)}:{n}: {line.strip()[:100]}")
    assert not bad, "machine path outside python/yunshu_verify/paths.py:\n" + "\n".join(
        bad
    )


def test_no_machine_path_literals_in_the_shipped_python_packages():
    """python/ (the engine, gateway, verify tool, console) names no volume, home or helper address either: only paths.py does (MS-152)."""
    # generic examples (/Volumes/NAME, private IP ranges) are fine
    this_machine = re.compile(
        r"/Users/(?!me\b|you\b|someone\b|x\b)[a-z]+/|/Volumes/(?:P5Plus|Micron)"
    )
    bad = []
    for p in sorted((REPO / "python").rglob("*.py")):
        if p.name == "paths.py" and p.parent.name == "yunshu_verify":
            continue
        for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if this_machine.search(line):
                bad.append(f"{p.relative_to(REPO)}:{n}: {line.strip()[:100]}")
    assert not bad, "machine path outside python/yunshu_verify/paths.py:\n" + "\n".join(
        bad
    )


def test_paths_sh_exports_every_value_shell_scripts_read():
    out = subprocess.run(
        [sys.executable, str(REPO / "python/yunshu_verify/paths.py"), "--sh"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    exported = set(re.findall(r"^export (\w+)=", out, re.M))
    used = set()
    for p in _scripts():
        if p.suffix == ".py":
            continue
        with contextlib.suppress(UnicodeDecodeError):
            used |= set(re.findall(r"\$\{?(YVP_\w+)", p.read_text()))
    assert used, "no shell script reads the paths.py exports any more"
    assert not used - exported, used - exported


def test_verify_package_names_no_machine_path_outside_paths_py():
    bad = []
    for p in sorted((REPO / "python/yunshu_verify").rglob("*")):
        if p.is_file() and p.suffix in {".py", ".toml"} and p.name != "paths.py":
            for n, line in enumerate(p.read_text().splitlines(), 1):
                if LITERAL.search(line):
                    bad.append(f"{p.relative_to(REPO)}:{n}")
    assert not bad, bad


def test_frontend_scripts_and_unit_conftest_name_no_machine_path():
    """MS-152: the frontend motion/brand helpers and the unit conftest take machine paths from env / paths.py."""
    bad = []
    for rel in (
        "frontend/scripts/motion/evidence.mjs",
        "frontend/browser/brand.spec.ts",
        "tests/unit/conftest.py",
    ):
        for n, line in enumerate((REPO / rel).read_text().splitlines(), 1):
            if LITERAL.search(line):
                bad.append(f"{rel}:{n}")
    assert not bad, bad


# what a reader outside gets: the top-level docs, the guides, the console's own docs pages, the README, the
# changelog and the setting texts (docs/archive and docs/reports are internal notes and keep their labels).
# Every setting text reaches a reader through frontend/docs/guides/configuration.mdx, which is generated from them.
PUBLIC_TEXT = (
    sorted(str(p.relative_to(REPO)) for p in REPO.glob("docs/*.md"))
    + sorted(str(p.relative_to(REPO)) for p in (REPO / "docs/guides").rglob("*.md"))
    + sorted(str(p.relative_to(REPO)) for p in REPO.glob("README*"))
    + sorted(str(p.relative_to(REPO)) for p in (REPO / "frontend/docs").rglob("*.mdx"))
    + ["CHANGELOG.md", "python/yunshu_engine/settings.py"]
)
# a work item of this repository's own development: a label, or the directory the records live in
WORK_ITEM = re.compile(r"READY-[A-Z0-9]+|SPEC-[0-9]+|\brsi/")
# a machine path, as in the shipped packages: a generic example (/Users/me, /Volumes/NAME) is not one
PUBLIC_LITERAL = re.compile(
    r"/Users/(?!me\b|you\b|someone\b|x\b)[a-z]+/|/Volumes/(?!(?:NAME|YOUR_DISK)\b)"
    r"[A-Za-z0-9_.-]+|192\.168\.[0-9]"
)


def test_public_text_names_no_internal_label_and_no_machine_path():
    bad = []
    for rel in PUBLIC_TEXT:
        for n, line in enumerate((REPO / rel).read_text().splitlines(), 1):
            for pattern, what in (
                (WORK_ITEM, "internal label"),
                (PUBLIC_LITERAL, "machine path"),
            ):
                if pattern.search(line):
                    bad.append(f"{rel}:{n}: {what}: {line.strip()[:100]}")
    assert not bad, "public text names a label or a machine path:\n" + "\n".join(bad)


def _research_files_with_literals() -> set[str]:
    out = set()
    # a gitignored local file (scripts/research/local.env holds this machine's paths by design) is not committed code
    ignored = set(
        subprocess.run(
            [
                "git",
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "scripts/research",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
    )
    for p in sorted((REPO / "scripts/research").rglob("*")):
        if str(p.relative_to(REPO)) in ignored:
            continue
        if (
            not p.is_file()
            or p.suffix in {".pyc", ".json", ".md", ".txt"}
            or "__pycache__" in p.parts
        ):
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        if LITERAL.search(text):
            out.add(str(p.relative_to(REPO)))
    return out


def test_research_scripts_the_verify_tool_and_dev_scripts_invoke_name_no_machine_path():
    """MS-152: a research script that yunshu_verify, scripts/dev, scripts/verify or scripts/release names by path is part of the verification
    flow (quality evals, fullcmp, m3sweep jobs) and takes machine paths from paths.py. No research script names one at all (next test)."""
    ref = re.compile(r"scripts/research/[A-Za-z0-9_./-]+")
    used = set()
    for d in (
        "python/yunshu_verify",
        "scripts/dev",
        "scripts/verify",
        "scripts/release",
    ):
        for p in (REPO / d).rglob("*"):
            if (
                p.is_file()
                and p.suffix in {".py", ".sh", ".toml", ""}
                and "__pycache__" not in p.parts
            ):
                with contextlib.suppress(UnicodeDecodeError):
                    used |= {m.rstrip(".,)") for m in ref.findall(p.read_text())}
    dirty = _research_files_with_literals()
    assert not (used & dirty), sorted(used & dirty)


def test_research_scripts_name_no_machine_path():
    """MS-152: no research script spells a volume, home or helper address (the 183 files of 11-28 were routed through paths.py)."""
    assert not _research_files_with_literals(), sorted(_research_files_with_literals())
