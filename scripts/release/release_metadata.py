"""Published metadata that installs what was tested.

    python scripts/release/release_metadata.py pin                      # rewrite pyproject.toml in the build checkout
    python scripts/release/release_metadata.py constraints              # the same exact versions as an installer constraints file
    python scripts/release/release_metadata.py verify --python VENV_PY  # an installed environment against uv.lock

``pin`` makes mlx-vlm, mlx-lm and mlx-audio exact (``==`` the uv.lock version, and mlx-audio beside every mlx-vlm extra,
which pulls it in): these are the packages Yunshu patches (vendor.json). mlx is already exact in pyproject.toml.

``verify`` compares what a fresh resolve installed with uv.lock for the whole MLX stack, mlx included. It fails closed: a
missing package or any other version is a problem, never a warning.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PINNED = ("mlx-lm", "mlx-vlm", "mlx-audio")
VERIFIED = ("mlx", *PINNED)


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_versions(lock_text: str) -> dict[str, str]:
    """name -> version of every package in uv.lock."""
    return {
        norm(p["name"]): p["version"]
        for p in tomllib.loads(lock_text)["package"]
        if "version" in p
    }


def release_pyproject(text: str, pins: dict[str, str]) -> str:
    """pyproject.toml text whose requirements for each name read ``==version``; extras and markers are kept."""
    for name, version in pins.items():
        pat = re.compile(
            rf'"({re.escape(name)})((?:\[[^\]]*\])?)\s*(?:[<>=!~][^";]*)?(;[^"]*)?"',
            re.I,
        )
        text = pat.sub(lambda m, v=version: f'"{m[1]}{m[2]}=={v}{m[3] or ""}"', text)
    return text


def pin_transitive(text: str, anchor: str, name: str, version: str) -> str:
    """Add ``name==version`` beside every ``anchor`` requirement, for a package ``anchor`` pulls in."""
    return re.sub(
        rf'(?m)^(\s+)("{re.escape(anchor)}==[^"\n]*",)\n(?!\s+"{re.escape(name)}==)',
        rf'\1\2\n\1"{name}=={version}",\n',
        text,
    )


def without_mflux(text: str) -> str:
    """The published ``imagegen`` extra holds mflux's requirements and not mflux (yunshu_common/extras.py)."""
    out, n = re.subn(r'(?m)^[ \t]+"mflux[=<>~!][^"\n]*",\n', "", text)
    if n != 1:
        raise ValueError(f"expected one mflux requirement to leave out, found {n}")
    return out


def pinned_pyproject(text: str, lock_text: str) -> str:
    lock = lock_versions(lock_text)
    missing = [n for n in PINNED if n not in lock]
    if missing:
        raise ValueError(f"uv.lock has no version for {missing}")
    out = release_pyproject(text, {n: lock[n] for n in PINNED})
    out = pin_transitive(out, "mlx-vlm", "mlx-audio", lock["mlx-audio"])
    out = without_mflux(out)
    tomllib.loads(out)
    return out


def constraints(lock_text: str) -> str:
    """The published requirements' exact versions, for an install of an unpinned local build (the release gate)."""
    lock = lock_versions(lock_text)
    missing = [n for n in VERIFIED if n not in lock]
    if missing:
        raise ValueError(f"uv.lock has no version for {missing}")
    return "".join(f"{n}=={lock[n]}\n" for n in VERIFIED)


def version_problems(installed: dict[str, str | None], lock_text: str) -> list[str]:
    lock = lock_versions(lock_text)
    problems = []
    for name in VERIFIED:
        want, got = lock.get(name), installed.get(name)
        if want is None or got != want:
            problems.append(
                f"{name}: tested {want or 'no version in uv.lock'}, installed {got or 'nothing'}"
            )
    return problems


def installed_versions(python: str) -> dict[str, str | None]:
    code = (
        "import importlib.metadata as m, json\n"
        f"names = {list(VERIFIED)!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try:\n"
        "        out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError:\n"
        "        out[n] = None\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run(
        [python, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(r.stdout)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["pin", "constraints", "verify"])
    ap.add_argument("--python", help="interpreter of the environment to verify")
    a = ap.parse_args(argv)
    lock = (ROOT / "uv.lock").read_text()
    if a.cmd == "pin":
        path = ROOT / "pyproject.toml"
        path.write_text(pinned_pyproject(path.read_text(), lock))
        print("pinned " + ", ".join(PINNED))
        return 0
    if a.cmd == "constraints":
        sys.stdout.write(constraints(lock))
        return 0
    if not a.python:
        ap.error("verify needs --python")
    problems = version_problems(installed_versions(a.python), lock)
    print("\n".join(problems) or "installed versions match uv.lock")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
