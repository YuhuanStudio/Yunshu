"""Update one vendored kernel from upstream: review (dry-run) or re-import with the local changes kept.

    python scripts/vendor/vendor_sync.py <entry> [--to REV] [--dry-run] [--no-fetch]

``<entry>`` is a ``vendored`` / ``derived`` path in vendor.json, or an unambiguous suffix of one
(``omlx/verify_qmm``, ``verify_qmm.py``; ``omlx_q4/verify_qmm`` for the second copy).

Always: fetch the entry's upstream clone (``$YUNSHU_UPSTREAM_SCAN/<name>``, default
/Volumes/P5Plus/yunshu-build/upstream-scan), print the upstream log and the diff ``pin -> REV`` for the entry's
upstream file(s), plus a 3-way preview (conflicts a real sync would hit). Without ``--dry-run`` and only for
``status: active`` entries with one upstream file:

1. take the upstream file at REV and apply the ``import_rewrites`` table from vendor.json;
2. carry the local changes over -- ``vendor/patches/<entry>.diff`` (``git apply --3way`` onto the rewritten upstream)
   when it exists, else a 3-way merge of (rewritten pin, local file, rewritten REV);
3. on a conflict write ``<file>.rej`` (the merged text with conflict markers), leave the file and vendor.json
   alone and exit 1; otherwise write the file and set ``commit`` in vendor.json to REV.

It prints the entry's ``tests`` (it does not run them: those need the GPU). ``rewritten`` and ``frozen``
entries are always dry-run only. See docs/guides/VENDOR_SYNC.md.
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load_check_upstream():
    spec = importlib.util.spec_from_file_location(
        "check_upstream", HERE / "check_upstream.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cu = _load_check_upstream()


class SyncError(Exception):
    pass


def git(clone: Path, *args: str, check: bool = False) -> str:
    out = subprocess.run(
        ["git", "-C", str(clone), *args], capture_output=True, text=True, check=False
    )
    if check and out.returncode:
        raise SyncError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout if out.returncode == 0 else ""


def entry_id(path: str) -> str:
    """``omlx/verify_qmm`` for python/yunshu_engine/kernels/omlx/verify_qmm.py (parent dir + stem)."""
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"


def find_entry(manifest: dict, name: str) -> tuple[str, dict]:
    hits = []
    for kind in ("vendored", "derived"):
        for e in manifest.get(kind, []):
            p = e["path"]
            if (
                name == p
                or p.endswith("/" + name)
                or p.removesuffix(".py").endswith("/" + name)
                or name == entry_id(p)
                or name == Path(p).stem
            ):
                hits.append((kind, e))
    exact = [h for h in hits if h[1]["path"] == name or entry_id(h[1]["path"]) == name]
    hits = exact or hits
    if not hits:
        raise SyncError(f"no vendored/derived entry matches {name!r}")
    if len(hits) > 1:
        raise SyncError(
            f"{name!r} is ambiguous: " + ", ".join(h[1]["path"] for h in hits)
        )
    return hits[0]


def upstream_paths(e: dict) -> list:
    return [e["upstream_path"]] if "upstream_path" in e else list(e["upstream_paths"])


def apply_rewrites(text: str, table: list) -> str:
    for pattern, repl in table:
        text = re.sub(pattern, repl, text)
    return text


def patch_file(root: Path, e: dict) -> Path:
    return (
        root / "vendor" / "patches" / (entry_id(e["path"]).replace("/", "__") + ".diff")
    )


def merge3(ours: str, base: str, theirs: str) -> tuple[str, int]:
    """``git merge-file`` -> (merged text with conflict markers, conflict count)."""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for n, c in (("ours", ours), ("base", base), ("theirs", theirs)):
            (t / n).write_text(c)
        r = subprocess.run(
            ["git", "merge-file", "-p", "-L", "local", "-L", "pin", "-L", "upstream"]
            + [str(t / n) for n in ("ours", "base", "theirs")],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode < 0 or r.returncode > 127:
            raise SyncError(f"git merge-file failed: {r.stderr.strip()}")
        return r.stdout, r.returncode


def apply_patch_3way(
    new_text: str, base_text: str, patch: Path, rel: str
) -> tuple[str, bool]:
    """``git apply --3way`` of ``patch`` onto ``new_text``; the patch was cut against ``base_text``.

    Done in a scratch repo (base committed, new text staged) so the real worktree is never half-patched.
    Returns (resulting text, clean)."""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)

        ident = {
            **os.environ,
            "GIT_AUTHOR_NAME": "sync",
            "GIT_AUTHOR_EMAIL": "sync@localhost",
            "GIT_COMMITTER_NAME": "sync",
            "GIT_COMMITTER_EMAIL": "sync@localhost",
        }

        def run(*a):
            return subprocess.run(
                ["git", "-C", td, *a],
                capture_output=True,
                text=True,
                check=False,
                env=ident,
            )

        run("init", "-q")
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        (t / rel).write_text(base_text)
        run("add", ".")
        run("commit", "-qm", "base")
        (t / rel).write_text(new_text)
        run("add", ".")
        r = run("apply", "--3way", str(patch))
        return (t / rel).read_text(), r.returncode == 0


def resolve_rev(clone: Path, rev: str | None) -> str:
    target = rev or cu.upstream_ref(clone)
    sha = git(clone, "rev-parse", "--verify", "-q", f"{target}^{{commit}}").strip()
    if not sha:
        raise SyncError(f"{target!r} is not a commit in {clone}")
    return sha


def run(argv: list, root: Path = ROOT, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("entry")
    ap.add_argument(
        "--to",
        metavar="REV",
        help="upstream revision (default: the clone's origin/main)",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)

    def say(*x):
        print(*x, file=out)

    manifest_path = root / "vendor.json"
    manifest = json.loads(manifest_path.read_text())
    try:
        kind, e = find_entry(manifest, a.entry)
        status = e.get("status", "active")
        clone = cu.clone_dir(e["clone"])
        if not (clone / ".git").exists():
            raise SyncError(
                f"no upstream clone for {e['clone']} (looked in {cu.scan_dir()})"
            )
        if not a.no_fetch:
            subprocess.run(
                ["git", "-C", str(clone), "fetch", "-q", "--tags", "origin"],
                check=False,
                capture_output=True,
            )
        pin = e["commit"]
        if not git(clone, "rev-parse", "--verify", "-q", f"{pin}^{{commit}}").strip():
            raise SyncError(f"pin {pin} is not in {clone}; fix `commit` in vendor.json")
        pin_sha = git(clone, "rev-parse", f"{pin}^{{commit}}").strip()
        new_sha = resolve_rev(clone, a.to)
        paths = upstream_paths(e)

        say(f"## {e['path']}  [{kind}, status={status}]")
        say(f"upstream {e['repo']}  {', '.join(paths)}")
        say(f"pin {pin_sha[:12]} -> {new_sha[:12]}")
        log = git(clone, "log", "--oneline", f"{pin_sha}..{new_sha}", "--", *paths)
        say(f"\n### upstream log ({len(log.splitlines())} commits)")
        say(log.rstrip() or "(none)")
        say("\n### upstream diff pin -> REV")
        say(
            git(clone, "diff", f"{pin_sha}", f"{new_sha}", "--", *paths).rstrip()
            or "(no change)"
        )

        single = len(paths) == 1
        table = manifest.get("import_rewrites", [])
        merged, conflicts, base_text, new_text = None, 0, "", ""
        if single:
            base_text = apply_rewrites(
                git(clone, "show", f"{pin_sha}:{paths[0]}"), table
            )
            new_text = apply_rewrites(
                git(clone, "show", f"{new_sha}:{paths[0]}"), table
            )
            target = root / e["path"]
            pf = patch_file(root, e)
            if pf.exists():
                merged, clean = apply_patch_3way(new_text, base_text, pf, e["path"])
                conflicts = 0 if clean else max(1, merged.count("<<<<<<<"))
                how = f"patch {pf.relative_to(root)}"
            elif target.exists():
                merged, conflicts = merge3(target.read_text(), base_text, new_text)
                how = "3-way merge of local file"
            else:
                how = "no local file"
            if merged is not None:
                say(f"\n### 3-way preview ({how}): {conflicts} conflict(s)")

        if a.dry_run or status != "active" or not single:
            if not a.dry_run:
                why = (
                    f"status={status}"
                    if status != "active"
                    else "the entry has several upstream files"
                )
                say(
                    f"\nreview only ({why}): nothing written. Port by hand, then set `commit`."
                )
            say("\n### tests that pin this entry (run them after a real sync)")
            for t in e.get("tests", []):
                say(f"  {t}")
            return 0

        if merged is None:
            raise SyncError(
                f"{e['path']} does not exist locally; nothing to merge into"
            )
        if conflicts:
            rej = target.with_name(target.name + ".rej")
            rej.write_text(merged)
            say(
                f"\nCONFLICT: {conflicts} hunk(s). Merged text with markers: {rej.relative_to(root)}"
            )
            say(
                "Resolve it into the file by hand, set `commit` in vendor.json, then run the tests."
            )
            return 1
        target.write_text(merged)
        e["commit"] = new_sha
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        )
        say(f"\nwrote {e['path']}; commit -> {new_sha[:12]}")
        say("run these (GPU tests are not run by this script):")
        say("  pytest " + " ".join(e.get("tests", [])))
        return 0
    except SyncError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


def main():
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
