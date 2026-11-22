"""Build wheels for the upstream commits pyproject.toml pins, and release metadata that resolves to them.

PyPI carries no wheel for a pinned upstream commit and rejects direct-URL dependencies, so a release
builds each ``[tool.uv.sources]`` git pin into a wheel, writes ``wheels.json`` (name, version, rev, files,
sha256) and a flat ``index.html`` for ``--find-links``, and builds Yunshu itself from a staged tree whose
dependency specifiers read ``name==<built version>`` and whose uv sources are gone.

    python scripts/release/pinned_wheels.py build  --out DIR [--work DIR] [--only mlx]
    python scripts/release/pinned_wheels.py yunshu --out DIR          # sdist + wheel with pinned metadata
    python scripts/release/pinned_wheels.py check  --out DIR          # pins agree with the built wheels
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "wheels.json"

# macOS deployment targets one mlx pin is built for: NAX kernels exist only at >= 26.2, so the generic
# wheel (macosx_14_0) and the NAX wheel (macosx_26_0) share one version; pip takes the newest tag it can.
MLX_VARIANTS = (("14.0", "macosx_14_0_arm64"), ("26.2", "macosx_26_0_arm64"))


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load_pins(pyproject_text: str) -> dict[str, dict[str, str]]:
    """``[tool.uv.sources]`` entries that pin a git commit: normalized name -> {git, rev}."""
    sources = (
        tomllib.loads(pyproject_text).get("tool", {}).get("uv", {}).get("sources", {})
    )
    pins = {}
    for name, src in sources.items():
        if isinstance(src, dict) and "git" in src:
            if not re.fullmatch(r"[0-9a-f]{40}", src.get("rev", "")):
                raise ValueError(
                    f"{name}: a pin needs a full 40-character rev, got {src.get('rev')!r}"
                )
            pins[norm(name)] = {"git": src["git"], "rev": src["rev"]}
    return pins


def wheel_parts(filename: str) -> tuple[str, str, str]:
    """(normalized name, version, platform tag) of a wheel file name."""
    m = re.fullmatch(
        r"(?P<n>[^-]+)-(?P<v>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl",
        filename,
    )
    if not m:
        raise ValueError(f"not a wheel file name: {filename}")
    return norm(m["n"]), m["v"], m["plat"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def release_pyproject(text: str, built: dict[str, str]) -> str:
    """pyproject.toml text whose requirements for ``built`` (name -> version) are ``==version``.

    The git uv sources are removed: the sdist must carry plain index-resolvable metadata."""
    for name, version in built.items():
        pat = re.compile(
            rf'"({re.escape(name)})((?:\[[^\]]*\])?)\s*(?:[<>=!~][^";]*)?(;[^"]*)?"',
            re.I,
        )

        def sub(m: re.Match[str], version: str = version) -> str:
            return f'"{m[1]}{m[2]}=={version}{m[3] or ""}"'

        # Only inside dependency lists: a TOML string that is exactly a requirement for this name.
        text = pat.sub(sub, text)
    for name in built:
        text = re.sub(rf"(?m)^{re.escape(name)}\s*=\s*\{{ git = [^\n]*\}}\n", "", text)
    return text


def requirements_for(pyproject_text: str, name: str) -> list[str]:
    data = tomllib.loads(pyproject_text)["project"]
    reqs = list(data.get("dependencies", []))
    for extra in data.get("optional-dependencies", {}).values():
        reqs += extra
    return [r for r in reqs if norm(re.split(r"[\[<>=!~; ]", r, maxsplit=1)[0]) == name]


def check(pyproject_text: str, manifest: dict, files_present: set[str]) -> list[str]:
    """Problems (empty = the pins, the built wheels and the release requirements agree)."""
    problems = []
    pins = load_pins(pyproject_text)
    built = manifest.get("wheels", {})
    for name, pin in pins.items():
        entry = built.get(name)
        if not entry:
            problems.append(
                f"{name}: pinned at {pin['rev'][:8]} but no wheel was built"
            )
            continue
        if entry["rev"] != pin["rev"]:
            problems.append(
                f"{name}: built from {entry['rev'][:8]}, pyproject pins {pin['rev'][:8]}"
            )
        if not entry["files"]:
            problems.append(f"{name}: no wheel files")
        for f in entry["files"]:
            if f["name"] not in files_present:
                problems.append(f"{name}: {f['name']} is listed but missing")
            n, v, _ = wheel_parts(f["name"])
            if n != name or v != entry["version"]:
                problems.append(
                    f"{f['name']}: file name disagrees with version {entry['version']}"
                )
        local = entry["version"].partition("+")[2]
        if local and not pin["rev"].startswith(local):
            problems.append(
                f"{name}: version suffix +{local} is not a prefix of the pinned rev"
            )
    released = release_pyproject(
        pyproject_text, {n: e["version"] for n, e in built.items()}
    )
    for name, e in built.items():
        for r in requirements_for(released, name):
            if f"=={e['version']}" not in r:
                problems.append(
                    f"{name}: release requirement {r!r} does not pin {e['version']}"
                )
    return problems


def index_html(manifest: dict, base_url: str = "") -> str:
    rows = []
    for e in manifest["wheels"].values():
        for f in e["files"]:
            href = f"{base_url}{f['name']}#sha256={f['sha256']}"
            rows.append(f'<a href="{escape(href)}">{escape(f["name"])}</a><br>')
    return (
        "<!doctype html><title>Yunshu pinned wheels</title>\n" + "\n".join(rows) + "\n"
    )


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("+", " ".join(cmd), f"(cwd={cwd})", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_env(work: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("UV_CACHE_DIR", str(work / "uv-cache"))
    env.setdefault("TMPDIR", str(work / "tmp"))
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    return env


def build_pins(
    pyproject_text: str, out: Path, work: Path, only: set[str] | None
) -> dict:
    pins = load_pins(pyproject_text)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"wheels": {}}
    )
    for name, pin in pins.items():
        if only and name not in only:
            continue
        src = work / "src" / name
        env = build_env(work)
        if not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            run(["git", "clone", "--no-checkout", pin["git"], str(src)], work, env)
        run(["git", "fetch", "--quiet", "origin", pin["rev"]], src, env)
        variants = MLX_VARIANTS if name == "mlx" else (("", ""),)
        for target, tag in variants:
            run(["git", "checkout", "--quiet", "--force", pin["rev"]], src, env)
            run(["git", "clean", "-fdxq"], src, env)
            venv_env = dict(env)
            if target:
                venv_env["MACOSX_DEPLOYMENT_TARGET"] = target
                venv_env["CMAKE_ARGS"] = f"-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"
            tmp_out = work / "out" / name / (target or "any")
            shutil.rmtree(tmp_out, ignore_errors=True)
            run(
                ["uv", "build", "--wheel", "--python", "3.13", "-o", str(tmp_out)],
                src,
                venv_env,
            )
            for whl in tmp_out.glob("*.whl"):
                wanted = whl.name
                if tag and not wparts_tag_ok(whl.name, tag):
                    wanted = retag(whl, tag, tmp_out, venv_env)
                shutil.copy2(tmp_out / wanted, out / wanted)
                n, v, _ = wheel_parts(wanted)
                entry = manifest["wheels"].setdefault(
                    n, {"rev": pin["rev"], "version": v, "files": []}
                )
                if entry["rev"] != pin["rev"] or entry["version"] != v:
                    entry.update(rev=pin["rev"], version=v, files=[])
                entry["files"] = [f for f in entry["files"] if f["name"] != wanted]
                entry["files"].append(
                    {
                        "name": wanted,
                        "sha256": sha256(out / wanted),
                        "bytes": (out / wanted).stat().st_size,
                    }
                )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "index.html").write_text(index_html(manifest))
    return manifest


def wparts_tag_ok(filename: str, tag: str) -> bool:
    return wheel_parts(filename)[2] == tag


def retag(whl: Path, tag: str, directory: Path, env: dict[str, str]) -> str:
    """pip generates ``macosx_26_0``, never ``macosx_26_2``: relabel the platform tag."""
    run(
        ["uvx", "wheel", "tags", "--remove", "--platform-tag", tag, str(whl)],
        directory,
        env,
    )
    return next(
        p.name for p in directory.glob("*.whl") if wheel_parts(p.name)[2] == tag
    )


def build_yunshu(out: Path, work: Path) -> None:
    manifest = json.loads((out / MANIFEST).read_text())
    text = (ROOT / "pyproject.toml").read_text()
    problems = check(text, manifest, {p.name for p in out.glob("*.whl")})
    if problems:
        raise SystemExit("\n".join(problems))
    stage = work / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    tar = work / "tree.tar"
    subprocess.run(["git", "archive", "-o", str(tar), "HEAD"], cwd=ROOT, check=True)
    with tarfile.open(tar) as t:
        t.extractall(stage, filter="data")
    # Built, git-ignored console assets belong to the package (tree.tar carries tracked files only).
    static = ROOT / "python/yunshu_gateway/console_static"
    if static.is_dir():
        shutil.copytree(
            static, stage / "python/yunshu_gateway/console_static", dirs_exist_ok=True
        )
    built = {n: e["version"] for n, e in manifest["wheels"].items()}
    (stage / "pyproject.toml").write_text(release_pyproject(text, built))
    (stage / "uv.lock").unlink(missing_ok=True)
    run(["uv", "build", "--python", "3.13", "-o", str(out)], stage, build_env(work))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["build", "yunshu", "check"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--work", type=Path, default=Path("/Volumes/P5Plus/yunshu-build/pkg")
    )
    ap.add_argument("--only", action="append", default=None)
    a = ap.parse_args()
    text = (ROOT / "pyproject.toml").read_text()
    if a.cmd == "build":
        build_pins(text, a.out, a.work, {norm(n) for n in a.only} if a.only else None)
    elif a.cmd == "yunshu":
        build_yunshu(a.out, a.work)
    else:
        manifest = json.loads((a.out / MANIFEST).read_text())
        problems = check(text, manifest, {p.name for p in a.out.glob("*.whl")})
        print("\n".join(problems) or "ok")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
