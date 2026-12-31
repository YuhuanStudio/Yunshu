# Updating vendored kernels

`vendor.json` lists everything copied from another project. Two tools work on it:
`scripts/vendor/check_upstream.py` (`just vendor-check`) reports what changed upstream, and
`scripts/vendor/vendor_sync.py` (`just vendor-sync`) reviews or re-imports one entry.

## Per-entry fields

- `status`: `active` (a re-import is mechanical: `vendor-sync` can apply it), `rewritten` (the local file diverged by
  more than 500 changed lines from the pinned upstream file, or is `derived` from several files: review upstream by
  dry-run, port by hand), `frozen` (TensorFold Python kernels; `check_upstream` skips them).
- `tests`: the unit tests that pin the entry. `check_upstream` fails its self-checks on an active/vendored entry
  without tests (or with a test file that does not exist).
- `import_rewrites` (top level): `[regex, replacement]` pairs applied to upstream text (`omlx.patches.X` ->
  `yunshu_engine.kernels.omlx.X`).
- Optional `vendor/patches/<parent>__<stem>.diff` (for example `omlx__verify_qmm.diff`): the local changes as a
  `git diff` against the import-rewritten upstream file at the pin.

## Where the clones are

`$VENDOR_SCAN_DIR` defaults to this checkout's `reference/` and holds one clone per upstream
(`omlx`, `TensorFold`, `mlx`, `mlx-vlm`, ...). Both tools look there first and fall back to this checkout's
`reference/`; they never borrow clones from another checkout. To use the shared machine inventory, set
`VENDOR_SCAN_DIR=<build root>/upstream-scan` explicitly. Its clone classification is then checked too.

## Weekly check

The daily verification tick (`python -m yunshu_verify.daily run`, hourly under launchd) also runs, at most once every 7 days,
`scripts/dev/refsync.sh` (fast-forward the reference clones) and then `scripts/vendor/check_upstream.py`. Both outputs go to
`<results>/daily/upstream-<day>.md`; vendor-check exits 1 when something upstream moved, which is the report. No GPU and no
extra LaunchAgent: it rides the existing daily one. Run both after every release as well (`just vendor-check`).

## Workflow

1. `just vendor-check --no-fetch` lists the entries that are behind.
2. Review one: `just vendor-sync omlx/moe_verify_gather --dry-run` (the entry is a path, a path suffix, or
   `<parent dir>/<stem>`; `omlx_q4/...` is the second copy). It fetches the clone, prints the upstream log and the
   `pin -> REV` diff for the entry's upstream file(s), and a 3-way preview (rewritten pin, local file, rewritten
   REV) with the number of conflicts a real sync would hit. `--to REV` picks the target (default: the clone's
   `origin/main`).
3. Apply, for `active` entries only: `just vendor-sync omlx/moe_verify_gather --to <rev>`. It rewrites imports,
   carries the local changes over (the patch file with `git apply --3way` when present, else a 3-way merge of the
   local file), and on success writes the file and moves `commit` in `vendor.json`. On a conflict it writes
   `<file>.rej` (the merged text with conflict markers), leaves the file and `vendor.json` untouched and exits 1.
4. The script prints the entry's tests but does not run them (they include GPU tests). Run them, and the identity
   cells the kernel is part of, before committing. Record a deliberate non-adoption with `reviewed_commit` /
   `review_reason` as before.

`rewritten` and `frozen` entries are always dry-run only.
