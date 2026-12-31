# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/developers/upstream-tracking.mdx).

# Tracking upstream code


> Console docs: the maintained, translated version of this page is `/docs/developers/upstream-tracking` (source `frontend/docs/developers/upstream-tracking.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/developers/upstream-tracking.mdx`](../../../frontend/docs/developers/upstream-tracking.mdx)); this file is its GitHub-facing counterpart.

Yunshu builds on other projects. `vendor.json` records every place it does, so upstream changes can be followed.

| kind | meaning | sync |
|---|---|---|
| `vendored` | file copied from upstream (`local_changes` lists deliberate edits) | re-copy, re-apply `local_changes` |
| `derived` | rewritten from specific upstream files (`upstream_paths`) | read the upstream diff, port what matters |
| `inspired` | same algorithm, independent code | read the upstream diff for ideas or bug fixes |
| `patches` | we monkeypatch an upstream symbol (`module`, `symbol`, `signature`, `source_sha256`) | re-check our replacement against the new source |

Every entry has `repo`, `clone` (a checkout under `reference/`), `commit` (the upstream commit or release tag we based
it on; for older entries the oldest commit in a shallow clone), `license`, and the local `path`.

## Run

    just vendor-check                                           # fetch the clones, report
    uv run python scripts/vendor/check_upstream.py --no-fetch   # offline

Sections: patched symbols, vendored files, derived, inspired, watched paths, packages, self-checks. Exit code 2 when a
patched symbol changed or is missing or a self-check fails, 1 when anything else is behind, 0 when clean.

## What is watched

- `watch`: every reference clone we follow for ideas or fixes, with the globs that matter and `commit` = the upstream
  commit we have reviewed up to (move it forward after reading the report). The report lists commits touching the
  globs since then and files added upstream that match them. Repos pinned to an installed package (`pin_package`) are
  compared against that release tag until an explicit reviewed_commit records unreleased changes.
  The release/copy commit remains provenance; reviewed_commit plus review_reason advances only the review frontier.
  Unreviewed watched commits make the check exit 1.
- `watch_excluded`: every other clone under `reference/`, with the reason it is not followed (parked modality,
  non-goal, superseded). A clone in neither list fails the self-check, so a new clone cannot go unclassified.
- Packages: read from `pyproject.toml` (base, every extra, every dependency group); `packages` in vendor.json only
  adds names that are not declared there (mlx-metal). The report shows installed, latest on PyPI and the declared
  specifier, so a new dependency cannot be missed. package_reviews can record an exact installed/latest
  pair blocked by named installed dependency constraints; it is clean only while those constraints
  still admit the installed version and reject the reviewed latest version. New versions report again.
- Self-check: a file under `python/` whose first lines say `# Upstream`, "ported/adapted/studied from" or
  "Inspired by" must be in vendor.json (a package `__init__.py` next to registered files is exempt).

A patched symbol is hashed (normalized AST source) in the installed package. `!! ... UPSTREAM SOURCE CHANGED` means the
code our replacement wraps or copies changed: read the new source, fix `python/yunshu_engine/...`, run the tests and
the parity checks, then record the new hash:

    uv run python scripts/vendor/check_upstream.py --update-hashes

## Sync a derived / inspired entry

1. `just vendor-check` lists upstream commits on its paths since `reviewed_commit` (or `commit` before the first review).
2. Read them (`git -C reference/<clone> show <sha>`) and port what applies.
3. When re-copying a file, set `commit` to its new upstream source. When deliberately retaining the local
   implementation, preserve `commit` as its provenance and record `reviewed_commit`, `reviewed_date`, and
   `review_reason`. Explain which upstream changes are already covered, inapplicable, or need a separate
   correctness/performance gate. The next check still reports changes after that review; local differences
   are always compared with the original copied source.

## Add a new one

Add the entry to the right list in `vendor.json` (patches: run `--update-hashes`), start the source file with an
`# Upstream (kind): repo (license) paths @ commit` comment, and add the license to `THIRD_PARTY_NOTICES.md`. If the
clone is missing, clone the repo into `reference/<name>` (`reference/` is gitignored).
