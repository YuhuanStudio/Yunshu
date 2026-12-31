"""Every published extra installs from the built wheel's metadata alone.

    python scripts/release/extras_check.py dist/yunshu-X.whl --python 3.14

Each extra gets an empty environment of its own, outside the repository and with ``--no-config``, so no
``tool.uv`` override or source can make a requirement resolve that would not resolve for a user. The ``imagegen``
environment then runs ``yunshu install imagegen``. Any extra that does not install fails the check.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path


def extras(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        return Parser().parsestr(z.read(name).decode()).get_all("Provides-Extra") or []


def steps(wheel: Path, extra: str, venv: Path, python: str) -> list[list[str]]:
    """The commands for one extra ('' = no extra), in the order a user would run them."""
    target = f"yunshu{f'[{extra}]' if extra else ''} @ {wheel.resolve().as_uri()}"
    bin_ = venv / "bin"
    out = [
        ["uv", "venv", "-q", "--no-config", "--python", python, str(venv)],
        ["uv", "pip", "install", "-q", "--no-config", "--python", str(bin_ / "python")]
        + [target],
        [str(bin_ / "yunshu"), "--version"],
    ]
    if extra == "imagegen":
        out.append([str(bin_ / "yunshu"), "install", "imagegen"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wheel", type=Path)
    ap.add_argument("--python", default="3.14")
    ap.add_argument("--only", action="append", help="check only these extras")
    a = ap.parse_args(argv)
    wheel = a.wheel.resolve()
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env.pop("VIRTUAL_ENV", None)
        for extra in a.only or ["", *extras(wheel)]:
            label = extra or "(no extra)"
            for cmd in steps(wheel, extra, Path(tmp) / (extra or "base"), a.python):
                done = subprocess.run(
                    cmd, cwd=tmp, env=env, capture_output=True, text=True
                )
                if done.returncode:
                    print(f"FAIL {label}: {' '.join(cmd)}\n{done.stderr[-2000:]}")
                    failed.append(label)
                    break
            else:
                print(f"ok   {label}", flush=True)
    print("every extra installs" if not failed else f"NOT installable: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
