"""``yunshu install imagegen``: add mflux, which the ``imagegen`` extra cannot name, to the running environment."""

from __future__ import annotations

import shutil
import subprocess
import sys
from importlib import metadata

import typer

from yunshu_common.extras import AFTER_IMAGEGEN, MFLUX, install_hint

from ._output import console, fail

WANTED = MFLUX.partition("==")[2]


def _installed(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def missing_requirements(requires: list[str] | None = None) -> list[str]:
    """Requirements of the ``imagegen`` extra (mflux itself aside) that this environment does not satisfy."""
    from packaging.requirements import Requirement

    missing = []
    for line in metadata.requires("yunshu") or [] if requires is None else requires:
        need = Requirement(line)
        if not need.marker or not need.marker.evaluate({"extra": "imagegen"}):
            continue
        if need.marker.evaluate({"extra": ""}) or need.name.lower() == "mflux":
            continue
        have = _installed(need.name)
        if have is None or not need.specifier.contains(have, prereleases=True):
            missing.append(f"{need.name}{need.specifier}")
    return missing


def installer() -> list[str] | None:
    """The command that adds a package to the environment this program runs in: uv (a ``uv tool`` environment has
    no pip), else the environment's own pip (pip and Homebrew installs)."""
    if uv := shutil.which("uv"):
        return [uv, "pip", "install", "--no-config", "--python", sys.executable]
    from importlib.util import find_spec

    return [sys.executable, "-m", "pip", "install"] if find_spec("pip") else None


def model_classes() -> list[str]:
    from yunshu_engine.arch.formats.picture_families import FAMILIES

    return sorted(
        {
            path
            for family in FAMILIES.values()
            for path in (family.model_class, family.reference_model_class)
            if path
        }
    )


def verify(classes: list[str]) -> str | None:
    """Import every picture model class in a fresh interpreter; the error's last line when one does not load."""
    code = "import importlib\n" + "".join(
        f"getattr(importlib.import_module({module!r}), {name!r})\n"
        for module, _, name in (path.rpartition(".") for path in classes)
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if done.returncode == 0:
        return None
    return (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]


def install(
    what: str = typer.Argument(..., help="What to add: imagegen (image generation)."),
) -> None:
    """Add a part of Yunshu that a package extra cannot bring by itself."""
    if what != "imagegen":
        fail(f"Unknown part {what!r}: the only one is imagegen.", code=2)
    if missing := missing_requirements():
        first = install_hint("imagegen").replace(f", then `{AFTER_IMAGEGEN}`", "")
        fail(
            f"Install the imagegen extra first: {first}. Missing: {', '.join(missing)}.",
            code=2,
        )
    if _installed("mflux") != WANTED:
        command = installer()
        if command is None:
            fail(
                f"Neither uv nor pip can add packages here. Install {MFLUX} without its dependencies "
                f"into {sys.prefix}.",
                code=1,
            )
        console.print(
            f"Installing {MFLUX} into {sys.prefix} (without its dependencies)"
        )
        if subprocess.run([*command, "--no-deps", MFLUX]).returncode:
            fail(f"{MFLUX} was not installed; the output above says why.", code=1)
    if error := verify(model_classes()):
        fail(f"mflux is installed but a picture model does not load: {error}", code=1)
    console.print(
        "[green]Image generation is ready.[/] An upgrade of Yunshu may remove mflux: "
        f"`yunshu doctor` says so, and `{AFTER_IMAGEGEN}` adds it again.",
        soft_wrap=True,
    )
