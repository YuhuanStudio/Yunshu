# Update code taken from other projects

`vendor.json` lists everything Yunshu took from another project. Two tools work on it:

- `just vendor-check` (`scripts/vendor/check_upstream.py`) reports what changed upstream;
- `just vendor-sync` (`scripts/vendor/vendor_sync.py`) reviews or re-imports one entry.

## Workflow

1. List the entries that are behind:

   ```bash
   just vendor-check --no-fetch
   ```

2. Review one. The entry is a path, a path suffix, or `<parent dir>/<stem>`.

   ```bash
   just vendor-sync omlx/moe_verify_gather --dry-run
   ```

   It fetches the clone and prints the upstream log, the `pin -> REV` diff of the entry's upstream files, and a three-way preview with the number of conflicts a real sync would hit. `--to REV` picks the target (default `origin/main` of the clone).

3. Apply it, for `active` entries only:

   ```bash
   just vendor-sync omlx/moe_verify_gather --to <rev>
   ```

   It rewrites imports, carries local changes over (`git apply --3way` of the patch file when there is one, else a three-way merge) and on success writes the file and moves `commit` in `vendor.json`. On a conflict it writes `<file>.rej`, leaves the file and `vendor.json` untouched and exits 1.

4. Run the entry's tests before committing. The tool prints them but does not run them, and some need a GPU. Run the identity cells the kernel is part of too.

Record a deliberate non-adoption with `reviewed_commit` and `review_reason`.

## Entry fields

| Field | Meaning |
|---|---|
| `status` | `active`: `vendor-sync` can apply it. `rewritten`: the local file diverged by more than 500 changed lines, or derives from several files; dry-run only. `frozen`: TensorFold Python kernels, skipped by `check_upstream` |
| `tests` | the unit tests that pin the entry; `check_upstream` fails when an active or vendored entry has none, or names a file that does not exist |
| `local_changes` | deliberate edits to keep on a sync |

At the top level, `import_rewrites` holds `[regex, replacement]` pairs applied to upstream text. An optional `vendor/patches/<parent>__<stem>.diff` holds local changes as a diff against the rewritten upstream file at the pin.

## Where the clones are

`$VENDOR_SCAN_DIR` defaults to this checkout's `reference/`, one clone per upstream. To use a shared inventory, set `VENDOR_SCAN_DIR=<build root>/upstream-scan`; its clone classification is then checked too.

## The weekly check

The daily verification tick (`python -m yunshu_verify.daily run`, hourly under launchd) runs `scripts/dev/refsync.sh` (fast-forward the clones) and `check_upstream.py` at most once every 7 days. The output goes to `<results>/daily/upstream-<day>.md`. `vendor-check` exits 1 when something upstream moved, which is the report. Run both after every release too.
