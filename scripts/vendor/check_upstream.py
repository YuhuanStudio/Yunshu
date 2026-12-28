"""Report what changed upstream for everything Yunshu copies or builds on.

Reads ``vendor.json`` (kinds: vendored, derived, inspired, patches; see
docs/guides/UPSTREAM_TRACKING.md) and, using the local clones under ``reference/``:

0. For each ``patches`` entry (an upstream symbol we monkeypatch): hash the
   symbol's source in the installed package and compare with the recorded
   ``source_sha256``. A change is reported loudly and exits 2: our patch was
   written against the recorded code and may now be wrong.
0b. For ``derived`` / ``inspired`` entries: upstream commits touching the
   upstream paths since the recorded base commit.

1. For each vendored file: did upstream change it since the commit we copied
   (diffstat + commit subjects), and how does our copy differ from the version
   we copied (so intended local changes are visible before a sync).
2. For each watched repo: commits touching the watched paths since our pinned
   point (the vendored commit, or the last fetch), and new files matching the
   globs that we have not vendored.
3. Installed vs latest PyPI version for the packages we depend on.

    python scripts/vendor/check_upstream.py            # fetch + report
    python scripts/vendor/check_upstream.py --no-fetch  # offline, current clones
    python scripts/vendor/check_upstream.py --update-hashes  # re-record patch hashes after review

Clones: ``$VENDOR_SCAN_DIR/<name>`` (default <build root>/upstream-scan) wins over
``reference/<name>``, which stays as a fallback. ``status: frozen`` entries are skipped; an active or
vendored entry without ``tests`` fails the self-checks. See docs/guides/VENDOR_SYNC.md.

Exit code 1 when anything is behind, so it can gate a periodic job.
"""

import argparse
import ast
import fnmatch
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import textwrap
import tokenize
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)


STATUSES = ("active", "frozen", "rewritten")


def scan_dir() -> Path:
    return Path(
        os.environ.get("VENDOR_SCAN_DIR") or host.UPSTREAM_SCAN
    )  # read at call time


def clone_dir(rel: str) -> Path:
    """``<scan dir>/<name>`` when that clone exists, else ``reference/<x>`` here or in the main checkout."""
    scanned = scan_dir() / Path(rel).name
    if (scanned / ".git").exists():
        return scanned
    here = ROOT / Path(rel).expanduser()
    if here.exists():
        return here
    common = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if common:
        alt = (ROOT / common).resolve().parent / rel
        if alt.exists():
            return alt
    return here


def git(clone: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(clone), *args], capture_output=True, text=True, check=False
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def upstream_ref(clone: Path) -> str:
    for ref in ("origin/main", "origin/master"):
        if git(clone, "rev-parse", "--verify", "-q", ref):
            return ref
    return "HEAD"


REGISTERED_KINDS = ("vendored", "derived", "inspired", "patches")
# A source file that credits another project in its first lines must be in vendor.json.
HEADER_RE = re.compile(
    r"^\s*#\s*Upstream\b|\b(ported|adapted|studied) from\b|^\s*(Inspired by|Vendored from)\b",
    re.IGNORECASE | re.MULTILINE,
)
HEADER_LINES = 25


def registered_paths(manifest: dict) -> set:
    return {e["path"] for k in REGISTERED_KINDS for e in manifest.get(k, [])}


def unregistered_headers(root: Path, manifest: dict) -> list:
    """Files under ``python/`` whose header credits an upstream but that vendor.json lacks.

    ``__init__.py`` files that sit next to registered files are package notes, not ports.
    """
    reg = registered_paths(manifest)
    reg_dirs = {str(Path(p).parent) for p in reg}
    bad = []
    for f in sorted((root / "python").rglob("*.py")):
        rel = str(f.relative_to(root))
        if rel in reg:
            continue
        if f.name == "__init__.py" and str(Path(rel).parent) in reg_dirs:
            continue
        head = "\n".join(f.read_text(errors="replace").splitlines()[:HEADER_LINES])
        if HEADER_RE.search(head):
            bad.append(rel)
    return bad


def tracking_problems(manifest: dict, root: Path) -> list:
    """vendored/derived entries with a missing/invalid status, or an active/vendored one with no tests."""
    bad = []
    for kind in ("vendored", "derived"):
        for e in manifest.get(kind, []):
            status = e.get("status")
            if status not in STATUSES:
                bad.append(
                    f"{e['path']}: status must be one of {STATUSES}, got {status!r}"
                )
                continue
            if status == "frozen":
                continue
            if status == "active" or kind == "vendored":
                tests = e.get("tests") or []
                if not tests:
                    bad.append(f"{e['path']}: {status} {kind} entry has no tests")
                bad += [
                    f"{e['path']}: test {t} does not exist"
                    for t in tests
                    if not (root / t).exists()
                ]
    return bad


def pyproject_packages(pyproject: Path) -> dict:
    """Every dependency declared in pyproject.toml (base, extras, dependency groups).

    Returns ``{normalized name: [specifier strings]}``; the project's own extras
    (``yunshu[vision]``) are skipped.
    """
    data = tomllib.loads(pyproject.read_text())
    own = data.get("project", {}).get("name", "")
    specs = list(data.get("project", {}).get("dependencies", []))
    for group in data.get("project", {}).get("optional-dependencies", {}).values():
        specs += group
    for group in data.get("dependency-groups", {}).values():
        specs += [g for g in group if isinstance(g, str)]
    out: dict = {}
    for spec in specs:
        m = re.match(
            r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*([^;]*)", spec
        )
        if not m:
            continue
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        if name == re.sub(r"[-_.]+", "-", own).lower():
            continue
        ver = m.group(2).strip()
        out.setdefault(name, [])
        if ver and ver not in out[name]:
            out[name].append(ver)
    return out


def unclassified_clones(ref_dir: Path, manifest: dict) -> list:
    """Clones under reference/ that are neither watched nor excluded with a reason."""
    known = {w["clone"] for w in manifest["watch"]} | set(
        manifest.get("watch_excluded", {})
    )
    if not ref_dir.is_dir():
        return []
    return sorted(
        f"reference/{c.name}"
        for c in ref_dir.iterdir()
        if (c / ".git").exists() and f"reference/{c.name}" not in known
    )


def added_files(clone: Path, since: str, ref: str, globs: list, skip: set) -> list:
    """Files matching ``globs`` that appeared upstream since ``since``."""
    out = git(clone, "diff", "--name-only", "--diff-filter=A", since, ref)
    return [
        f
        for f in out.splitlines()
        if f not in skip and any(fnmatch.fnmatch(f, g) for g in globs)
    ]


def check_vendored(entries, fetched: set) -> int:
    behind = 0
    for e in entries:
        if e.get("status") == "frozen":
            print(f"- {e['path']}  [frozen: {e.get('status_reason', 'skipped')}]")
            continue
        clone = clone_dir(e["clone"])
        ref = upstream_ref(clone)
        src = e["upstream_path"]
        reviewed = e.get("reviewed_commit", e["commit"])
        log = git(clone, "log", "--oneline", f"{reviewed}..{ref}", "--", src)
        ours = (ROOT / e["path"]).read_text()
        base = git(clone, "show", f"{e['commit']}:{src}")
        local_lines = sum(
            1
            for a, b in zip(ours.splitlines(), base.splitlines(), strict=False)
            if a != b
        )
        local_lines += abs(len(ours.splitlines()) - len(base.splitlines()))
        status = "UPSTREAM CHANGED" if log else "up to date"
        behind += bool(log)
        print(
            f"- {e['path']}  [{status}]  (copied at {e['commit']}, {local_lines} local line diffs)"
        )
        if "reviewed_commit" in e:
            print(f"    reviewed {reviewed}: {e['review_reason']}")
        if log:
            stat = git(clone, "diff", "--shortstat", reviewed, ref, "--", src)
            print(f"    upstream {ref}: {stat}")
            for line in log.splitlines()[:10]:
                print(f"      {line}")
            print(
                f"    intended local changes to keep: {', '.join(e.get('local_changes', []))}"
            )
    return behind


def check_history(entries) -> int:
    """derived / inspired: upstream commits on the upstream paths since our base."""
    behind = 0
    for e in entries:
        if e.get("status") == "frozen":
            print(f"- {e['path']}  [frozen: {e.get('status_reason', 'skipped')}]")
            continue
        clone = clone_dir(e["clone"])
        if not clone.exists():
            print(f"- {e['path']}  [no clone at {e['clone']}]")
            continue
        ref = upstream_ref(clone)
        paths = e["upstream_paths"]
        reviewed = e.get("reviewed_commit", e["commit"])
        log = git(clone, "log", "--oneline", f"{reviewed}..{ref}", "--", *paths)
        behind += bool(log)
        n = len(log.splitlines()) if log else 0
        flag = f"{n} upstream commits" if n else "up to date"
        print(
            f"- {e['path']}  <- {e['repo'].split('github.com/')[-1]} {', '.join(paths)}"
            f"  [{flag}]  (base {e['commit']}, {e['license']})"
        )
        if "reviewed_commit" in e:
            print(f"    reviewed {reviewed}: {e['review_reason']}")
        for line in log.splitlines()[:6]:
            print(f"      {line}")
    return behind


def _find_symbol(source: str, symbol: str):
    """The ast node for ``name`` or ``Class.name`` (functions, methods, classes)."""
    body = ast.parse(source).body
    node = None
    for part in symbol.split("."):
        node = next(
            (
                n
                for n in body
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                and n.name == part
            ),
            None,
        )
        if node is None:
            return None
        body = getattr(node, "body", [])
    return node


# Tokens that carry no code: comments, blank lines and the file bookkeeping tokens.
_SKIP_TOKENS = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}
_FSTRING_START = getattr(tokenize, "FSTRING_START", None)
_FSTRING_END = getattr(tokenize, "FSTRING_END", None)


def source_fingerprint(source: str, symbol: str) -> tuple[str, str] | None:
    """(sha256, signature) of a symbol's code, independent of the interpreter's ``ast.unparse``.

    The digest is over the symbol's token stream (from ``tokenize``) with comments, blank lines and
    indentation-free layout dropped; an f-string is one STRING token whether the interpreter tokenizes
    it as one token (<3.12) or as FSTRING_START/MIDDLE/END pieces (3.12+). So a formatting-only change
    in the upstream file, or a different Python, leaves the digest alone; a code change does not."""
    lines = source.splitlines(keepends=True)
    node = _find_symbol(source, symbol)
    if node is None:
        return None
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    segment = textwrap.dedent("".join(lines[start - 1 : node.end_lineno]))
    toks: list[tuple[str, str]] = []
    fstring_depth, fstring_text = 0, []
    for tok in tokenize.generate_tokens(io.StringIO(segment).readline):
        if tok.type in _SKIP_TOKENS:
            continue
        if _FSTRING_START is not None and tok.type == _FSTRING_START:
            fstring_depth += 1
        if fstring_depth:
            fstring_text.append(tok.string)
            if _FSTRING_END is not None and tok.type == _FSTRING_END:
                fstring_depth -= 1
                if fstring_depth == 0:
                    toks.append(("STRING", "".join(fstring_text)))
                    fstring_text = []
            continue
        toks.append((tokenize.tok_name.get(tok.type, str(tok.type)), tok.string))
    digest = hashlib.sha256(
        "\n".join(f"{t}\x1f{v}" for t, v in toks).encode()
    ).hexdigest()
    sig = ast.unparse(node.args) if hasattr(node, "args") else ""
    return digest, "(" + sig + ")"


def symbol_fingerprint(module: str, symbol: str):
    """(sha256 of the normalized source, signature) of an installed symbol, or None."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    return source_fingerprint(Path(spec.origin).read_text(), symbol)


def norm_sig(sig: str) -> str:
    return "".join(sig.split())


def check_patches(entries, update: bool) -> int:
    """Patched upstream symbols: did the code we patch change in the installed package?"""
    broken = 0
    for e in entries:
        got = symbol_fingerprint(e["module"], e["symbol"])
        label = f"{e['module']}:{e['symbol']}"
        try:
            version = importlib.metadata.version(e["package"])
        except importlib.metadata.PackageNotFoundError:
            version = "-"
        if got is None:
            print(
                f"- {label}  [MISSING in installed {e['package']} {version}]  <- {e['path']}"
            )
            broken += 1
            continue
        digest, sig = got
        if update:
            e["source_sha256"] = digest
            e["installed_version"] = version
            print(f"- {label}  recorded {digest[:12]} ({e['package']} {version})")
            continue
        if not e.get("source_sha256"):
            print(f"- {label}  [NO HASH RECORDED] run --update-hashes")
            broken += 1
        elif digest != e["source_sha256"]:
            broken += 1
            print(
                f"!! {label}  [UPSTREAM SOURCE CHANGED]  installed {e['package']} {version}"
            )
            print(f"   patched by {e['path']}: {e['why']}")
            print(f"   recorded {e['source_sha256'][:12]}, now {digest[:12]}")
            if norm_sig(sig) != norm_sig(e["signature"]):
                print(f"   SIGNATURE CHANGED: recorded {e['signature']}  now {sig}")
            print("   review our patch against the new source, then --update-hashes")
        else:
            print(f"- {label}  [same source]  ({e['package']} {version}, {e['path']})")
    return broken


def check_watch(watch, vendored_paths: set, pins: dict) -> int:
    news = 0
    for w in watch:
        clone = clone_dir(w["clone"])
        if not clone.exists():
            print(f"- {w['repo']}: no local clone at {w['clone']}")
            continue
        ref = upstream_ref(clone)
        since = w.get("commit") or pins.get(w["clone"])
        if w.get("pin_package") and not w.get("reviewed_commit"):
            # Compare against the release we actually run (tag v<installed>).
            try:
                tag = "v" + importlib.metadata.version(w["pin_package"])
                since = git(clone, "rev-parse", "--verify", "-q", tag) and tag or since
            except importlib.metadata.PackageNotFoundError:
                pass
        since = w.get("reviewed_commit") or since
        if since and not git(clone, "rev-parse", "--verify", "-q", since):
            since = None
        since = since or git(clone, "rev-parse", "HEAD")
        files = git(clone, "ls-tree", "-r", "--name-only", ref).splitlines()
        matched = [f for f in files if any(fnmatch.fnmatch(f, g) for g in w["globs"])]
        if not matched:
            commits = ""
        elif len(matched) < 5000:
            commits = git(clone, "log", "--oneline", f"{since}..{ref}", "--", *matched)
        else:
            commits = git(clone, "log", "--oneline", f"{since}..{ref}")
        new_files = added_files(clone, since, ref, w["globs"], vendored_paths)
        print(
            f"- {w['repo']} ({w['why']}): {len(commits.splitlines()) if commits else 0} commits on watched paths since {since[:10]}"
        )
        for line in commits.splitlines()[:8]:
            print(f"      {line}")
        if new_files:
            print(
                f"    new files not vendored ({len(new_files)}): {', '.join(sorted(new_files)[:12])}"
            )
        news += bool(commits)
    return news


def reviewed_package_blockers(
    name: str, installed: str, latest: str, reviews: dict, declared: str = ""
) -> list[str]:
    """A review expires when either version or the installed constraints change."""
    from packaging.requirements import Requirement
    from packaging.version import Version

    review = reviews.get(name, {})
    if (
        review.get("installed_version") != installed
        or review.get("latest_version") != latest
        or not review.get("reason")
    ):
        return []
    blockers = []
    for owner in review.get("blocked_by", []):
        if owner == "pyproject":
            # A deliberate pin of our own: expires when the pin or either version moves.
            from packaging.specifiers import SpecifierSet

            for raw in filter(None, (s.strip() for s in declared.split(","))):
                spec = SpecifierSet(raw)
                if Version(installed) in spec and Version(latest) not in spec:
                    blockers.append(f"pyproject: {raw}")
            continue
        try:
            requirements = importlib.metadata.requires(owner) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for raw in requirements:
            req = Requirement(raw)
            normalized = re.sub(r"[-_.]+", "-", req.name).lower()
            if normalized != name or (req.marker and not req.marker.evaluate()):
                continue
            if (
                Version(installed) in req.specifier
                and Version(latest) not in req.specifier
            ):
                blockers.append(f"{owner}: {req}")
    return blockers


def check_packages(packages, reviews: dict | None = None) -> int:
    """``packages``: names, or ``{name: [declared specifiers]}``."""
    behind = 0
    for name in packages:
        declared = ", ".join(packages[name]) if isinstance(packages, dict) else ""
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = "-"
        try:
            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{name}/json", timeout=10
            ) as r:
                latest = json.load(r)["info"]["version"]
        except Exception:  # noqa: BLE001
            latest = "?"
        flag = "" if latest in ("?", installed) else "  <- newer on PyPI"
        blockers = (
            reviewed_package_blockers(name, installed, latest, reviews or {}, declared)
            if flag
            else []
        )
        if blockers:
            flag = "  <- reviewed, blocked by " + "; ".join(blockers)
        behind += bool(flag) and not bool(blockers)
        decl = f" (pyproject: {declared})" if declared else ""
        print(f"- {name}: installed {installed}, PyPI {latest}{flag}{decl}")
    return behind


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument(
        "--update-hashes",
        action="store_true",
        help="record the installed sources of every patched symbol (after review)",
    )
    a = ap.parse_args()
    manifest = json.loads((ROOT / "vendor.json").read_text())
    tracked = [
        e
        for k in ("vendored", "derived", "inspired", "patches")
        for e in manifest.get(k, [])
    ]
    clones = {e["clone"] for e in tracked} | {w["clone"] for w in manifest["watch"]}
    if a.update_hashes:
        check_patches(manifest["patches"], update=True)
        (ROOT / "vendor.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    fetched = set()
    if not a.no_fetch:
        for c in sorted(clones):
            if clone_dir(c).exists():
                subprocess.run(
                    ["git", "-C", str(clone_dir(c)), "fetch", "-q", "origin"],
                    check=False,
                )
                fetched.add(c)
    print("## Patched upstream symbols (a change here can break us silently)")
    broken = check_patches(manifest["patches"], update=False)
    if broken:
        print(f"\n!!!!! {broken} PATCHED UPSTREAM SYMBOL(S) CHANGED OR MISSING !!!!!\n")
    print("\n## Vendored files")
    behind = check_vendored(manifest["vendored"], fetched)
    print("\n## Derived from upstream (rewritten; sync by hand)")
    behind += check_history(manifest["derived"])
    print("\n## Inspired by upstream (same idea, own code)")
    behind += check_history(manifest["inspired"])
    print("\n## Watched upstream paths")
    pins = {e["clone"]: e["commit"] for e in manifest["vendored"]}
    vendored_paths = {e["upstream_path"] for e in manifest["vendored"]}
    behind += check_watch(manifest["watch"], vendored_paths, pins)
    print(
        "\n## Packages (pyproject.toml, every extra and group, plus vendor.json extras)"
    )
    declared = pyproject_packages(ROOT / "pyproject.toml")
    for extra in manifest["packages"]:
        declared.setdefault(re.sub(r"[-_.]+", "-", extra).lower(), [])
    pkgs = check_packages(
        dict(sorted(declared.items())), manifest.get("package_reviews", {})
    )
    print("\n## Self-checks")
    bad = unregistered_headers(ROOT, manifest)
    for f in bad:
        print(f"!! {f} credits an upstream but is not in vendor.json")
    loose = unclassified_clones(clone_dir("reference"), manifest)
    for c in loose:
        print(f"!! {c} is neither in watch nor in watch_excluded")
    untested = tracking_problems(manifest, ROOT)
    for msg in untested:
        print(f"!! {msg}")
    if not (bad or loose or untested):
        print(
            "- every credited file is registered; every clone is watched or excluded; "
            "every active/vendored entry has tests"
        )
    sys.exit(
        2 if (broken or bad or loose or untested) else 1 if (behind or pkgs) else 0
    )


if __name__ == "__main__":
    main()
