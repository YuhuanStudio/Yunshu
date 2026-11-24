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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "wheels.json"

# macOS deployment targets one mlx pin is built for: NAX kernels exist only at >= 26.2, so the generic
# wheel (macosx_14_0) and the NAX wheel (macosx_26_0) share one version; pip takes the newest tag it can.
MLX_VARIANTS = (("14.0", "macosx_14_0_arm64"), ("26.2", "macosx_26_0_arm64"))
# The NAX wheel's binaries carry minos 26.2 (dyld refuses them on 26.0/26.1) and pip/uv cannot express a
# macosx_26_2 tag, so the tag alone would let 26.0/26.1 install a wheel that cannot import. The NAX wheel gets
# its own local version (+<sha>.nax) and the release requirement selects it with a Darwin-release marker
# (macOS 26.2 = Darwin 25.2); every other Mac gets the generic wheel.
NAX_SUFFIX = ".nax"
NAX_DARWIN_MIN = "25.2"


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


Alternatives = dict[str, list[tuple[str, str | None]]]


def manifest_pins(manifest: dict) -> Alternatives:
    """name -> [(version, marker)] the release requirement must offer for each built pin."""
    out: Alternatives = {}
    for name, e in manifest.get("wheels", {}).items():
        nax = e.get("nax")
        if nax:
            out[name] = [
                (e["version"], f"platform_release < '{nax['darwin_min']}'"),
                (nax["version"], f"platform_release >= '{nax['darwin_min']}'"),
            ]
        else:
            out[name] = [(e["version"], None)]
    return out


def lock_versions(lock_text: str) -> dict[str, str]:
    """name -> version of every package in uv.lock."""
    return {
        norm(p["name"]): p["version"]
        for p in tomllib.loads(lock_text)["package"]
        if "version" in p
    }


def tested_pins(
    vendor: dict, lock_text: str, built: set[str]
) -> dict[str, list[tuple[str, str | None]]]:
    """Exact versions the gate tested for every package vendor.json patches (the built pins excepted)."""
    names = {norm(e["package"]) for e in vendor["patches"]} - built
    lock = lock_versions(lock_text)
    missing = sorted(names - lock.keys())
    if missing:
        raise ValueError(f"uv.lock has no version for {missing}")
    return {n: [(lock[n], None)] for n in sorted(names)}


def release_pyproject(
    text: str, pins: Alternatives, drop_sources: set[str] | None = None
) -> str:
    """pyproject.toml text whose requirements for each name read ``==version`` (one string per alternative).

    A marker already on the requirement is kept (anded with the alternative's). The git uv sources of
    ``drop_sources`` are removed: the sdist must carry plain index-resolvable metadata."""
    for name, alts in pins.items():
        pat = re.compile(
            rf'"({re.escape(name)})((?:\[[^\]]*\])?)\s*(?:[<>=!~][^";]*)?(?:;\s*([^"]*))?"',
            re.I,
        )

        def sub(m: re.Match[str], alts: list[tuple[str, str | None]] = alts) -> str:
            parts = []
            for version, marker in alts:
                old = (m[3] or "").strip()
                conds = [
                    c for c in (f"({old})" if old and marker else old, marker) if c
                ]
                tail = f"; {' and '.join(conds)}" if conds else ""
                parts.append(f'"{m[1]}{m[2]}=={version}{tail}"')
            return ", ".join(parts)

        text = pat.sub(sub, text)
    for name in drop_sources if drop_sources is not None else set(pins):
        text = re.sub(rf"(?m)^{re.escape(name)}\s*=\s*\{{ git = [^\n]*\}}\n", "", text)
    return text


def pin_transitive(text: str, anchor: str, pins: Alternatives, names: list[str]) -> str:
    """Add ``name==version`` beside every ``anchor`` requirement of an extra, for packages ``anchor`` pulls in
    (mlx-vlm requires mlx-audio, so an unpinned install of the vision extra would resolve a newer one)."""
    for name in names:
        version = pins[name][0][0]
        text = re.sub(
            rf'(?m)^(\s+)("{re.escape(anchor)}==[^"\n]*",)\n(?!\s+"{re.escape(name)}==)',
            rf'\1\2\n\1"{name}=={version}",\n',
            text,
        )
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
            allowed = {entry["version"]} | {
                x["version"] for x in [entry.get("nax") or {}] if x
            }
            if n != name or v not in allowed:
                problems.append(
                    f"{f['name']}: file name disagrees with version {entry['version']}"
                )
        nax = entry.get("nax")
        if nax:
            if nax["version"] != entry["version"] + NAX_SUFFIX:
                problems.append(
                    f"{name}: nax version is not {entry['version']}{NAX_SUFFIX}"
                )
            if not any(
                wheel_parts(f["name"])[1] == nax["version"] for f in entry["files"]
            ):
                problems.append(f"{name}: no wheel carries the nax version")
        local = entry["version"].partition("+")[2]
        if local and not pin["rev"].startswith(local):
            problems.append(
                f"{name}: version suffix +{local} is not a prefix of the pinned rev"
            )
    released = release_pyproject(pyproject_text, manifest_pins(manifest))
    for name, alts in manifest_pins(manifest).items():
        reqs = requirements_for(released, name)
        for version, marker in alts:
            if not any(
                f"=={version}" in r and (not marker or marker in r) for r in reqs
            ):
                problems.append(
                    f"{name}: release requirements {reqs!r} do not pin {version} ({marker})"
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
                if target and float(target) >= 26.2:
                    wanted = relabel_version(
                        tmp_out / wanted, NAX_SUFFIX, tmp_out, venv_env
                    )
                shutil.copy2(tmp_out / wanted, out / wanted)
                n, v, _ = wheel_parts(wanted)
                is_nax = v.endswith(NAX_SUFFIX)
                base = v[: -len(NAX_SUFFIX)] if is_nax else v
                entry = manifest["wheels"].setdefault(
                    n, {"rev": pin["rev"], "version": base, "files": []}
                )
                if entry["rev"] != pin["rev"] or entry["version"] != base:
                    entry.clear()
                    entry.update(rev=pin["rev"], version=base, files=[])
                if is_nax:
                    entry["nax"] = {"version": v, "darwin_min": NAX_DARWIN_MIN}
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


def relabel_version(
    whl: Path, suffix: str, directory: Path, env: dict[str, str]
) -> str:
    """Append ``suffix`` to the wheel's version (file name, dist-info directory, METADATA); returns the new name."""
    name, version, _ = wheel_parts(whl.name)
    unpacked = directory / "relabel"
    shutil.rmtree(unpacked, ignore_errors=True)
    run(["uvx", "wheel", "unpack", "-d", str(unpacked), str(whl)], directory, env)
    root = next(p for p in unpacked.iterdir() if p.is_dir())
    old = next(root.glob("*.dist-info"))
    new = root / old.name.replace(version, version + suffix)
    old.rename(new)
    meta = new / "METADATA"
    meta.write_text(
        re.sub(
            r"(?m)^Version: .*$",
            f"Version: {version}{suffix}",
            meta.read_text(),
            count=1,
        )
    )
    whl.unlink()
    run(["uvx", "wheel", "pack", "-d", str(directory), str(root)], directory, env)
    return next(p.name for p in directory.glob("*.whl") if version + suffix in p.name)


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
    pins = manifest_pins(manifest)
    vendor = json.loads((ROOT / "vendor.json").read_text())
    pins.update(tested_pins(vendor, (ROOT / "uv.lock").read_text(), set(pins)))
    released = release_pyproject(text, pins, set(manifest["wheels"]))
    released = pin_transitive(released, "mlx-vlm", pins, ["mlx-audio"])
    (stage / "pyproject.toml").write_text(released)
    (stage / "uv.lock").unlink(missing_ok=True)
    run(["uv", "build", "--python", "3.13", "-o", str(out)], stage, build_env(work))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["build", "yunshu", "check"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--work", type=Path, default=host.BUILD_ROOT / "pkg"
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
