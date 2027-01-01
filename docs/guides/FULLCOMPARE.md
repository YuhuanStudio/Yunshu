# Run a full comparison

The full comparison is the fair, pinned, cross-engine benchmark behind every public performance table. It runs the same cells on every engine, from one frozen harness commit, with every version pinned, and an audit checks every number. This page is the procedure for the maintainer. For a change against its base, use [`yunshu-verify ab`](VERIFICATION.md#ab-runs) instead.

- The driver is `scripts/research/fullcmp_run.py`, with modules `scripts/research/fullcmp_*.py`.
- Reports and Weights & Biases upload are `scripts/dev/fullcmp_report.py` and `scripts/dev/fullcmp_wandb.py`.
- Private data (census, manifests, raw results, audit output) stays on the external disks and under `docs/research/`. None of it is committed.

In short: refresh the census, build the manifest, run the preflight and a dry run, launch detached, wait, audit, publish.

## 1. What it measures

A run is one batch. `--batch` takes `B1`, `B2`, `B4` or `SMOKE`, and the batches run in that order. `SMOKE` is the preflight matrix and audits only its own rows.

| Batch | Scope |
|---|---|
| `B1` | Qwen3.8-27B 4-bit, concurrency 1: context 1K, 8K, 32K, 64K, 128K x code and prose x 512 output. Cold TTFT and decode, warm TTFT, follow-up (turn 2) TTFT and decode, memory |
| `B2` | concurrency 2, 4, 8 at 8K and 32K code; contexts 4K and 16K; output 128 and 2048; tool chat, CJK and JSON schema at 8K; thinking on; generation-config cases; idle 5 s; restart with the disk cache; a mixed load (one 128K request among seven 1K); image inputs |
| `B4` | seven behaviour checks per engine, one repetition (about 3 minutes each), each `pass` or `unsupported` |

`B5` (agents) is planned only; the driver has no such batch.

A **cell** is one `tfbench` invocation with its own server start, so every cell is a cold process. Families are `cold`, `warm` (cache hit), `turn2`, `conc` and `conc-same`, `mixed`, `restart`, `idle`, `family` (tool chat, CJK, JSON schema, thinking, generation config) and `behaviour`. Cell ids read `<batch>.<family>.<engine>.<ctx>.c<conc>.<kind>.o<out>...`.

**Repetitions.** Every cell runs twice (`r0`, `r1`). The driver queues a third (`r2`, in a rotated slot) for a cell whose two runs differ by more than the threshold. Thresholds come from A/A control runs (`rep_thresholds.json`): at least 3 % for tok/s, 5 % for TTFT and memory, each raised to 3 times the largest A/A gap. A cell that still disagrees after the third run by more than twice the threshold is reported `unstable` with every value, not as one number.

**Engines are pinned.** The census (`census.json`) records each engine's version, release date and binary sha256, or for Yunshu the pinned source commit. The run fails closed when the census or a pin is missing. The driver makes a detached checkout of the commit in `yunshu_pin.json` (`--yunshu-commit` picks another), starts the server from it and checks version and process command line. Other engines start from their recorded binary, whose sha is checked first.

A self-updating engine is the main hazard, so:

- run a read-only pinned copy of the binary, never the installed one;
- switch updates off (`KAPITSA_NO_AUTO_UPDATE=1`, `CI=true`; TensorFold `--no-update-check`);
- check the binary sha at launch and fail on a mismatch;
- move an engine whose binary changed during the run to the appendix (section 5.4).

**A number counts only with complete evidence.** A missing or truncated record is an error, not a zero. The engaged speculative mode is read from the engine's own log and response (`fullcmp_engaged_evidence.json`), never from what was requested; a mode without evidence is `unverified` and not published as engaged. A job that exits 0 without a complete record has failed. An audit violation fails the batch (exit 1). A refused job (foreign GPU job, failed preflight, unmapped row) exits 2.

## 2. Before a run

### 2.1 Census and manifest

1. Refresh `census.json` in the run directory (`$YV_BUILD_ROOT/competitors/compsync/fullcmp-1103/`) when an engine version changes, and check that each pin matches the binary on disk. A stale census fails closed. Apply an engine-specific overlay before the run, not during it.
2. Build the expected-cell manifest with `scripts/research/fullcmp_manifest.py` (`--smoke` for the preflight matrix). Each row is `unverified` (it runs), `unsupported` (with a reason) or `cut` (removed to fit the budget, kept with its estimate). Nothing is dropped silently.
3. If an engine or mode changed, rebuild the evidence table with `fullcmp_engaged_merge.py` and check that new entries have a real and a negative example.

### 2.2 Preflight, before anything touches the GPU

1. Run the fast harness tests on the M3 so the M5 stays quiet (under two minutes; `m3run` is for CPU correctness only, never timing):

   ```sh
   scripts/dev/m3run -- python -m pytest -m fullcmp_quick -q tests/unit
   ```

2. The driver runs `scripts/research/fullcmp_preflight.py` as a CPU job before the first GPU job. It fails when swap grows.
3. Dry-run the batch. It prints every job and touches neither GPU nor queue:

   ```sh
   GPUQ_DIR=/path/to/yunshu-gpuq .venv/bin/python scripts/research/fullcmp_run.py \
     --batch B1 --manifest $M/manifest.jsonl --raw-root $RAW --work-dir $WORK --dry-run > $M/dryrun_B1.txt
   ```

4. Also run `--self-check`, which runs gpuq's preflight on every job without touching the queue.
5. The maintainer reads the dry run line by line before B1. No launching first and fixing later.

| Check | Must be |
|---|---|
| job count per engine and group | matches the manifest's `unverified` rows |
| lines marked `[over-margin: above the 70% limit, run alone]` | one cell each that needs its own job. A multi-cell job stays within the 20 min cap; a single cell is refused when estimate x 1.3 passes 45 min |
| job timeouts | estimate x 1.3, at most 20 min (45 for a single cell), never below the longest run of the same kind |
| prompt corpus (`TFB_WORK=`) | one path for the whole batch |
| `TFB_OBSERVE=` | `0` for every timed cell; `1` only on profile jobs |
| engine order | repetition r starts at engine r mod n; no engine twice in a row across a boundary when n is 3 or more |
| skipped rows | every one has a reason |

A `tfbench.py --part conc_decode` run is rejected when the cache hit is under 90 %, the first token takes more than 25 % of the run, or the streams do not overlap. `scripts/research/fullcmp_installed_versions.py` lists the competitor versions on this machine. The Flash-Next recipes `fn-tf-1.3.4` and `fn-splash-1.7.1` use TensorFold's 2-bit weights and are marked as different weights; with no Flash-Next GGUF, `fn-llamacpp-mtp` is recorded as unrunnable.

## 3. Launch

1. **Quiet machine.** Nothing else may use CPU or GPU on the M5: no other gpuq job, build, indexer or test suite. Run tests on the M3 or wait. Tests that need the external disks run before the quiet period. The quiet gate (`fullcmp_quiet.py`) refuses a job when a single foreign process holds 20 % of a core or more, or foreign CPU totals 150 % or more. Spotlight is not exempt, and agent sessions are named, not exempted.
2. **Harness commit first.** The driver snapshots HEAD and runs every job from the snapshot. Do not edit the harness while a batch runs; `--snapshot-dir` reuses a snapshot for a follow-on profile batch.
3. **Launch detached** in a new session (`setsid`, or Python `subprocess.Popen(..., start_new_session=True)`), with sleep prevention, so a killed agent or terminal does not take the driver. Record the pid.

   ```sh
   cd <worktree> && GPUQ_DIR=/path/to/yunshu-gpuq \
     caffeinate -i .venv/bin/python scripts/research/fullcmp_run.py --batch B1 --manifest $M/manifest.jsonl \
       --raw-root $RAW --work-dir $WORK --log-usage-sample > $M/run_B1.log 2>&1 &
   ```

4. **Arm one watcher** in its own session at launch. It waits for the pid, writes `<date> B1 rc=<code>` to a status file and runs the audit (5.1).
5. **Live view**, optional, uploading aggregated numbers and labels only (no prompts, outputs or logs; needs `wandb login` once):

   ```sh
   taskpolicy -b nice -n 19 /path/to/venv-wandb/bin/python scripts/dev/fullcmp_wandb.py \
     --raw $RAW --manifest $M/manifest.jsonl --project yunshu-fullcmp --group <run> --until-pid <driver pid>
   ```

`--direction-only --raw-root DIR` (never the production root, never with `--wiring-only`) is a ranking look on a machine that does not pass the quiet gate. The gate runs once and refuses nothing, cells carry `direction_only=true`, and the audit rejects them, so they can never be published.

## 4. During the run

The driver does these on its own:

- **Quiet refusals:** each job runs the quiet gate, retrying 3 times 30 s apart (`quiet/<label>.jsonl`). Exhausted retries exit 3 and name the holders.
- **Quiet requeue:** a cell whose quiet snapshot flagged a violation runs once more (`-qretry1`). The flagged file is renamed, not overwritten. Each retry needs its own HOME; check the `-qretry` jobs' HOME in the dry run.
- **Third repetitions:** after the first pass the driver audits the raw root, lists the cells that need `r2` (`fullcmp_reps.py`), queues them as `-rep3` and waits.
- **Audit:** `fullcmp_audit.py` runs at the end of the pass.

| What | Where |
|---|---|
| driver log | `$M/run_<batch>.log` |
| raw cells | `<RAW_ROOT>/<engine>/<cell>-r<rep>.jsonl` (a session header, then one row per request) |
| server homes and logs | `<WORK>/tfout/` |
| quiet gate, preflight and audit output | `<RUN_DIR>/quiet/`, `preflight/`, `audit/` |
| job state | `$GPUQ_DIR/jobs/` (`gpuq status`, `gpuq log <id>`) |

Wait with one background `gpuq wait --max-seconds 3000 <ids>`, not a polling loop. Read every job's log, not only its exit code: a log that ends early is a failure.

## 5. After the run

### 5.1 Audit

The audit only reads files. Run it through gpuq as a CPU job so it never shares the machine with a timing job:

```sh
scripts/dev/gpuq submit --label fullcmp-audit-B2 --timeout 20 -- \
  nice -n 15 .venv/bin/python scripts/research/fullcmp_audit.py --root $RAW --manifest $M/audit_manifest.json
scripts/dev/gpuq wait <id>
scripts/dev/gpuq log <id>
```

It runs 23 guards (`GUARD_CHECKS` in `fullcmp_audit.py`). Exit 0 means all passed; exit 1 prints `<guard>: <cell>: <reason>` for each violation.

| Guard | Checks |
|---|---|
| `usage_fields` | every request row has a real completion count |
| `prompt_identity` | prompt token count and sha equal across engines of a group |
| `provenance_identity` | a group mixes only identical provenance, output length and generation config included |
| `pinned_versions` | version, release date, sha256 or pinned tree, this run's id |
| `manifest_completeness` | every planned cell and repetition exists, nothing unplanned or duplicated |
| `record_count` | expected record count, every phase, complete streams |
| `engaged_mode` | speculative mode derived from evidence |
| `observe_state` | a timed Yunshu run had observe off |
| `weight_identity` | weight sha256, bits and group size equal within a weight group |
| `cold_cache` | cold cells are a fresh process with `cached_tokens == 0` |
| `gpu_exclusive_rotation` | each job ran alone; engines rotate |
| `output_sha` | an output sha per request; prompt identity per model, context and kind |
| `measured_only` | every number comes from a complete raw row; errors and truncations fail |
| `fairness_controls` | greedy sampling, a HOME per engine, A/A and injected-delay controls |
| `family_validity` | every tool chat, CJK or JSON schema reply is valid |
| `telemetry` | every cell has telemetry; throttling and swap growth flagged |
| `quiet_machine` | snapshots before and after exist and are within limits |
| `round_time_outlier` | no request whose per-round time is above 1.5 x the median |
| `attribution_fields` | both attribution layers complete |
| `behaviour` | each B4 check is `pass` or `unsupported` |
| `mixed_same_prompt` | a mixed record has exactly one long request and the short ones share a prompt |
| `harness_identity` | every cell of a batch ran from one clean harness commit |
| `launch_concurrency` | a concurrent cell was launched as N users would |

Known benign cases, which you still name in the audit note:

- a quiet flag on a cell that was requeued and passed (kept as `*.superseded-*`, not counted);
- any `*.superseded-*` file, replaced by a targeted re-run;
- an `unsupported` cell, whose route is expected to answer 404;
- profile rows under `<raw root>/profile/`, which the audit does not read;
- an engine excluded with `--engines`.

Anything else is a violation. Fix the cause, which is the engine, the harness or the run. Do not widen a guard to pass.

### 5.2 Re-run some cells with `--cells`

```sh
... fullcmp_run.py --batch B2 --cells '^B2\.ctx\.<engine>\.16K\.' --raw-root $RAW --work-dir $WORK2
```

`--cells` is a regex on manifest cell ids. Old records move to `<file>.superseded-fixN` before the new run writes, and a failed copy is never overwritten. Use a new work dir for each fix, then audit the whole raw root again. A re-run never silently replaces a published table: rebuild it and say which cells changed.

### 5.3 After the driver died: `--resume-reps`

Run the same command with `--resume-reps`. It skips the repetitions already on disk, audits and queues only the missing third repetitions.

### 5.4 Table and report

```sh
python3 scripts/dev/fullcmp_report.py --raw $RAW --manifest $M/manifest.jsonl --out $OUT
```

It writes `fullcmp_rows.json` (one row per engine, cell and phase; medians over repetitions, every run kept) and `fullcmp_report.html`. Superseded files are ignored.

- Publish only after the audit passes on the whole raw root for every batch in the table.
- Show both values where a cell has two runs and the median where it has three; label `unstable` cells with all values.
- An engine whose binary changed during the run, or whose version cannot be pinned, is not in the main table or charts. It goes to a footnoted appendix that says why (the report does this for `kapitsa*`).
- Engine labels follow the census, and a preview build is labelled as one.

## 6. Failures seen before, and what now prevents them

| What went wrong | Now enforced by |
|---|---|
| an engine updated itself mid-run and one row mixed four binaries | pinned copy, no-update switches, sha check, appendix rule |
| a `--cells` re-run was refused because old records blocked it | old records move to `.superseded-fixN` first |
| a harness edit mid-batch killed a job | every run uses a frozen HEAD snapshot |
| a census without the new engine version failed the harness tests | refresh and check the census before launch |
| quiet-retry jobs reused the original job's HOME | check the `-qretry` HOME in the dry run |
| third-repetition files of one batch were audited with the next | the audit covers a batch and earlier batches only |
| only the chat template differed and prompt identity failed | identity compares the prompt token sha, not rendered text |
| engines ran without their own speculation or prefix cache | engaged mode from evidence, and the `observe_state`, `cold_cache` and engaged guards |
| a run tied to an agent session died with it | launch detached, watcher armed at launch |
| a dry run was not read | the table in 2.2 |

## 7. Tests

The harness unit tests are part of the default suite: `scripts/dev/ci-local` and `just test-unit` run `pytest tests/unit -m "not serial and not fullcmp_e2e"`, which includes `fullcmp_quick` (`conftest.py` marks every `test_fullcmp_*` and `test_tfbench_fullcmp*` file). The `fullcmp_e2e` chains take 11 to 30 minutes each, use the real tfbench against a stub server, and are the harness's own preflight. Run them before every comparison, on the M3 while the M5 measures:

```sh
python -m pytest -m fullcmp_e2e -q -n 8 --dist loadfile tests/unit
```

Run harness tests under `nice -n 15`.

### 7.1 Tests that need the benchmark machine

A CI runner or laptop has none of the real run's state (`census.json`, the pins, the manifest, the pinned binaries and venvs, the corpus), and `scripts/dev/ci-local` hides the build volume on purpose. Two sets of tests check that state and cannot be hermetic: every test of the `test_fullcmp_e2e*` chains, and those in `_NEEDS_BENCH_MACHINE` in `tests/unit/conftest.py`. They are skipped with "needs the benchmark machine's fullcmp-1103 run dir" when `$YV_BUILD_ROOT/competitors/compsync/fullcmp-1103/census.json` does not exist.

On the benchmark machine none may be skipped. Run this before a comparison; any output line means the preflight failed:

```sh
python -m pytest -m fullcmp_quick -q -rs tests/unit | grep "benchmark machine"
```

All other harness tests are hermetic.
