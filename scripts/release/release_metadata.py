"""Published metadata that installs what was tested.

    python scripts/release/release_metadata.py pin                      # rewrite pyproject.toml in the build checkout
    python scripts/release/release_metadata.py verify --python VENV_PY  # an installed environment against uv.lock

``pin`` makes mlx-vlm, mlx-lm and mlx-audio exact (``==`` the uv.lock version, and mlx-audio beside every mlx-vlm extra,
which pulls it in): these are the packages Yunshu patches (vendor.json). mlx keeps its range: it is a git pin in the
tree, so its published requirement is a separate decision (RELEASING.md).

``verify`` compares what a fresh resolve installed with uv.lock for the whole MLX stack, mlx included. It fails closed: a
missing package or any other version is a problem, never a warning.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/release"))
sys.path.insert(0, str(ROOT / "python"))

from pinned_wheels import lock_versions, pin_transitive, release_pyproject  # noqa: E402

PINNED = ("mlx-lm", "mlx-vlm", "mlx-audio")
VERIFIED = ("mlx", *PINNED)


def pinned_pyproject(text: str, lock_text: str) -> str:
    lock = lock_versions(lock_text)
    missing = [n for n in PINNED if n not in lock]
    if missing:
        raise ValueError(f"uv.lock has no version for {missing}")
    pins = {n: [(lock[n], None)] for n in PINNED}
    out = release_pyproject(text, pins, drop_sources=set())
    out = pin_transitive(out, "mlx-vlm", pins, ["mlx-audio"])
    tomllib.loads(out)
    return out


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
    ap.add_argument("cmd", choices=["pin", "verify"])
    ap.add_argument("--python", help="interpreter of the environment to verify")
    a = ap.parse_args(argv)
    lock = (ROOT / "uv.lock").read_text()
    if a.cmd == "pin":
        path = ROOT / "pyproject.toml"
        path.write_text(pinned_pyproject(path.read_text(), lock))
        print("pinned " + ", ".join(PINNED))
        return 0
    if not a.python:
        ap.error("verify needs --python")
    problems = version_problems(installed_versions(a.python), lock)
    print("\n".join(problems) or "installed versions match uv.lock")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
