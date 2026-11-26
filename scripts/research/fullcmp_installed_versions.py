#!/usr/bin/env python3
"""Which competitor versions are installed on this host, and is any newer than the version the harness pins?

Read-only and local: it lists directory names (`splash-1.7.1`, `llama.cpp-b12651`, ...) and venv `*.dist-info` folders
under the competitor roots; it never runs a binary, never opens the network and never downloads. A release that exists
upstream but is not installed is NOT seen here (the direction run of 2026-11-26 said "newer releases not checked"): the
verdict names only installs. Output is JSON; exit 0 whether or not something newer is installed (it is a record).

    fullcmp_installed_versions.py [--root DIR ...]      default roots: the harness competitor roots
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_engines as be  # noqa: E402

# family -> (name regex over an install directory or dist-info folder, group 1 = the version)
INSTALL_PATTERNS = {
    "splash": r"^splash-(\d+(?:\.\d+)+)$",
    "tensorfold": r"^tensorfold-(\d+(?:\.\d+)+)$",
    "llama.cpp": r"^llama\.cpp-b(\d+)$",
    "omlx": r"^omlx-(\d+(?:\.\d+)+(?:rc\d+|\.dev\d+)?)$",
    "kapitsa": r"^kapitsa-(\d+(?:\.\d+)+)$",
    "ollama": r"^ollama-(\d+(?:\.\d+)+)$",
    "mlx-lm": r"^mlx[-_]lm-(\d+(?:\.\d+)+)(?:\.dist-info)?$",
    "mlx-vlm": r"^mlx[-_]vlm-(\d+(?:\.\d+)+)(?:\.dist-info)?$",
    "mlx": r"^mlx-(\d+(?:\.\d+)+)\.dist-info$",
}
# harness engine id (bench_engines.STATIC_VERSIONS key) -> family; an id of no family here is not a competitor install
PIN_FAMILIES = (
    (r"^(?:fn-)?splash-\d", "splash"),
    (r"^(?:fn-)?tf-\d", "tensorfold"),
    (r"^llama-cpp-b\d", "llama.cpp"),
    (r"^(?:fn-)?omlx-\d", "omlx"),
    (r"^kapitsa-", "kapitsa"),
    (r"^mlx-lm-server$", "mlx-lm"),
    (r"^mlx-vlm-server$", "mlx-vlm"),
)


def default_roots() -> list[Path]:
    roots = [be.ENVS, be.COMP, be.COMP2, be.COMP / "venvs", be.COMP2 / "venvs"]
    roots += sorted(be.COMP2.parent.glob("competitors-*"))
    return [r for r in dict.fromkeys(roots)]


def parse_version(text: str) -> tuple:
    """'1.7.1' -> (1, 7, 1); '0.7.3rc1' -> (0, 7, 3, -1, 1) (a release candidate sorts below its release);
    '0.7.4.dev1' -> (0, 7, 4, -2, 1); 'b12651' -> (12651,)."""
    text = text.lstrip("b")
    m = re.match(r"^(\d+(?:\.\d+)*)(?:(rc|\.dev)(\d+))?$", text)
    if not m:
        raise ValueError(f"unparseable version {text!r}")
    base = tuple(int(x) for x in m.group(1).split("."))
    if m.group(2) is None:
        return base
    return base + ((-1 if m.group(2) == "rc" else -2), int(m.group(3)))


def _padded(v: tuple) -> tuple:
    # (1, 7) < (1, 7, 1) must hold and (1, 7) == (1, 7, 0): pad the numeric head to 4 places
    head = [x for x in v]
    marker = ()
    for i, x in enumerate(head):
        if x < 0:
            head, marker = head[:i], tuple(head[i:])
            break
    head += [0] * (4 - len(head))
    return tuple(head) + (marker if marker else (0,))


def scan(roots: list[Path]) -> dict[str, list[dict]]:
    """{family: [{version, path}, ...]} from directory names one level (two for venvs/*/site-packages) below each root."""
    found: dict[str, dict[str, str]] = {}

    def see(name: str, path: Path) -> None:
        for family, pattern in INSTALL_PATTERNS.items():
            m = re.match(pattern, name)
            if m:
                found.setdefault(family, {}).setdefault(m.group(1), str(path))
                return

    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            see(child.name, child)
            for site in child.glob("lib/python*/site-packages"):
                for dist in site.glob("*.dist-info"):
                    see(dist.name, dist)
    return {
        fam: [
            {"version": v, "path": found[fam][v]}
            for v in sorted(found[fam], key=lambda x: _padded(parse_version(x)))
        ]
        for fam in sorted(found)
    }


def pinned(versions: dict) -> dict[str, str]:
    """{family: highest version the harness pins} from STATIC_VERSIONS (the audit compares header version == pin)."""
    best: dict[str, str] = {}
    for engine, (version, _sha) in versions.items():
        for pattern, family in PIN_FAMILIES:
            if re.match(pattern, engine):
                m = re.match(r"^b?(\d+(?:\.\d+)*(?:(?:rc|\.dev)\d+)?)", version)
                if not m:
                    break
                v = m.group(1)
                if family not in best or _padded(parse_version(v)) > _padded(
                    parse_version(best[family])
                ):
                    best[family] = v
                break
    return best


def newer_than_pinned(installed: dict, pins: dict) -> list[dict]:
    out = []
    for family, pin in sorted(pins.items()):
        for item in installed.get(family, []):
            if _padded(parse_version(item["version"])) > _padded(parse_version(pin)):
                out.append({"family": family, "pinned": pin, **item})
    return out


def report(roots: list[Path] | None = None) -> dict:
    roots = default_roots() if roots is None else roots
    installed = scan(roots)
    pins = pinned(be.STATIC_VERSIONS)
    return {
        "roots": [str(r) for r in roots],
        "installed": installed,
        "pinned_highest": pins,
        "newer_installed_than_pinned": newer_than_pinned(installed, pins),
        "scope": "installs on this host only; no network, nothing downloaded, no binary run",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", action="append", type=Path, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(report(a.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
