# Historical reference snapshot

Retained from the guide at `dca4e7974` during documentation consolidation. Dates and measurements below belong to their original runs; this page is not current configuration guidance.

# Serve and develop on one machine


> Console docs: the maintained, translated version of this page is `/docs/developers/serve-and-develop` (source `frontend/docs/developers/serve-and-develop.mdx`). This file stays as the repository-side reference read by tooling.
The queue supports running a production Yunshu server for real users and still run development GPU jobs (benchmarks, evals).
The GPU queue (`scripts/dev/gpuq`) is aware of the production server: dev jobs run only while it is idle and are
frozen the instant user traffic arrives.

## How it works

| Piece | Behavior |
|---|---|
| Poller | The queue daemon GETs `/v1/yunshu/status` of each configured server every `poll_s` (default 1 s) and reads only `requests.active` / `requests.queued`. No prompts, no request items. |
| Start gate | A job starts only after every server has been idle (no active, no queued) for `idle_start_s` (default 120 s). |
| Preemption | A request appears: `SIGSTOP` to the job's own process group (the queue starts each job in its own session; nothing else is ever signalled, never the server). |
| Resume | `SIGCONT` after the servers have been idle for `idle_resume_s` (default 30 s). |
| Pause record | Each interval is stored in the job JSON (`pauses: [[t0, t1], ...]`, wall-clock) and in the file named by `$GPUQ_PAUSE_FILE`. |
| Timeouts | `--timeout` accepts minutes (bare numbers), `90m` or `2h`; above 240 minutes requires `--long`. It echoes hours at submit. `--timeout` and `--stall` count active time only; paused time is excluded. |
| Memory admission | A job declares `--mem-gb` (default 24, 0 with `--serving-ok`). It starts only if `free - mem_gb >= reserve_gb` (default 16, free = `psutil` available or `vm_stat` free + inactive + speculative + purgeable). |
| Bypass | `--serving-ok` skips the idle gate and serving pauses (CPU-only jobs). Priority preemption still applies. |
| Priority preemption (Q01) | Pending p>=0 work can `SIGSTOP` a running p<=-1 job when memory admits both resident jobs; no job is killed to reclaim memory. High-priority jobs run serially, then the low-priority job resumes when no uncancelled p>=0 job remains pending and the serving resume gate permits it. |
| Status | `gpuq status` shows `wait-idle`, `wait-mem`, `wait-cpu`, `paused` and a `pauses=N` count. When pending jobs have no active runner, an `idle:` line explains memory admission, serving, paused jobs, or a stopped daemon. |

An unreachable server (connection refused) counts as idle; a timeout, 5xx or unparsable answer counts as busy
(fail closed). Without configured URLs or an explicit reserve, there is no serving gate, serial memory
admission, or serving pause. Priority preemption still checks memory: the
measured available memory (which already excludes the resident low-priority job) minus the new job's `mem_gb`
must leave `reserve_gb` (default 16 GB). Unknown memory prevents priority preemption; the low-priority job
continues. A blocked pending high-priority job is shown as `wait-mem`. When memory does admit both jobs,
the low-priority job stays paused even if the high-priority job is still waiting for the serving start window.

## Enable it

Either environment variables for the daemon (set before the daemon starts) or `serving.json` in the queue directory
(`$GPUQ_DIR`), which is re-read every loop so it can be edited live:

```json
{"urls": ["http://127.0.0.1:8000"], "idle_start_s": 120, "idle_resume_s": 30,
 "poll_s": 1, "reserve_gb": 16, "api_key": "optional bearer if the server needs one"}
```

Environment overrides: `GPUQ_SERVING_URLS` (comma separated), `GPUQ_IDLE_START_S`, `GPUQ_IDLE_RESUME_S`,
`GPUQ_SERVING_POLL_S`, `GPUQ_RESERVE_GB`, `GPUQ_SERVING_KEY`.

```bash
scripts/dev/gpuq submit --label eval --mem-gb 30 -- python bench.py     # gated, preemptible
scripts/dev/gpuq submit --label lint --serving-ok -- python cpu_job.py  # bypasses the gate
scripts/dev/gpuq submit --label x-smoke --timeout 5 -- python smoke.py  # short lane (see below)
```

For a new result file, use the command's `--out` / `--output` flag or declare it before the separator:
`gpuq submit --out RESULT.json -- python -m your_tool --result RESULT.json`.
Preflight also accepts an ambiguous new path when its parent directory exists. Known inputs such as
`--prompts`, `--corpus` and `--model` must exist; a missing path error explains the explicit output marker.

`scripts/dev/gpu_guard_candidate.py` is the proposed execution-aware Bash hook for the lead to install;
`gpu_guard.py` and the user's Claude settings remain unchanged. It checks executable scripts, modules,
Python code/stdin and shell substitutions. File arguments, URLs, quoted prose and passive heredocs are
data. GPU queue/M3 wrappers, serial tests and help remain allowed. Both scripts run the original block/pass
tests; the candidate also tests misleading argument names, executable heredocs, pipelines and substitutions.

Submit-time refusals (nothing is queued): a label containing whitespace; an argv element with whitespace that looks
like several arguments (one part starts with `-` or `/`, a part is purely numeric, or every part is an existing path),
e.g. `--engine "yunshu-tf4 1024"` from an unsplit `$VAR` under zsh. Prompts such as `"hello world"` pass.
`--allow-spaced-args` submits such an element as one argument on purpose.

## One owner: the server's leases

With `"ledger": true` in `serving.json` the queue no longer judges memory and traffic itself. The first server in `urls`
does: it counts what each job may still take together with its own requests, stops a job while a user's request is served
and ends it when such a request needs its memory. The queue then puts a fresh copy of the job in line.

* A job's process stops before its first command and goes on when the server has granted it `mem_gb`.
* `wait-mem`: it does not fit beside the server's work now. `wait-idle`: a request was served in the last 30 s (60 s without
  any request for a `--quiet` job). `wait-server`: the server does not answer. Nothing starts without it.
* `--serving-ok` jobs are counted, but not stopped while requests are served.
* A `--quiet` job that met a request is marked contended.
* `idle_start_s`, `idle_resume_s`, `reserve_gb` and `background_actors` do not count for what the server decides.
* A job gets only memory that no program holds, so never the idle model's. While a job runs, the idle model's weights stay
  wired, and a chat finds them in place. Proof on your machine: the verification cell `job_beside_idle_model`.
* A job larger than this Mac can ever give fails at once. One that was ended for requests three times says so.
* A `--quiet` job needs 60 s without any request, batch lines included: beside a running batch none starts.
* A window that shuts the server down leaves nobody to grant anything, so nothing runs in it. With the switch on, open windows by
  the maintenance pause. Turn the switch off before you go back to a server without these routes.
* With API keys on the server, `api_key` has to be an admin key.
* Without any key on the server, every program on this Mac may ask for a lease in the name of any process of your user, and
  the server stops or ends that process when a request needs the room. It is the same trust the other local admin calls
  have; create an admin key to close it. Other machines can never ask.
* A job that has waited an hour is listed in `long_waits` of `GET /v1/yunshu/status` and gets one warning in the server log.

Change the switch when no job runs. A job keeps the way it was started with until it ends. If the server dies, a running
job goes on under its last grant, and one it had stopped is continued after 60 s.

## Submit labels and bounded waits

An active label (pending, running, or paused) is exclusive. Concurrent submissions with the same active label
are rejected. A label can be reused after its earlier job finishes; every submission gets a distinct job id.
Submission never deletes earlier logs, pause records, return codes, or output files.

Declare expected results with repeatable queue-level `--out` arguments **before** the command separator `--`.
`--expect-complete` requires every output to be a nonempty file containing a line with the literal `complete`.
Command-level `--out` / `--output` paths are also checked for older jobs. The command remains responsible for
writing its own outputs; declaring an output does not pass an argument to the command.

```bash
scripts/dev/gpuq submit --label eval-unique --out results/a.jsonl --out results/b.jsonl \
  --expect-complete -- python sweep.py
scripts/dev/gpuq wait --max-seconds 45 JOB_ID OTHER_JOB_ID
scripts/dev/gpuq digest --label-prefix eval- --since 6h
```

`wait` uses one deadline for the entire id list and prints one summary line per job: state, rc, output problems
(`missing_outputs`, including empty/incomplete outputs), and log path. Exit 0 means every job is `done` with rc 0
and verified outputs; exit 1 means a job failed, was cancelled, is missing, or has invalid outputs; exit 2 means
some jobs remain pending/running at the deadline. Exit 2 takes precedence over failures in finished peers so
callers know they must keep waiting. With no `--max-seconds`, wait blocks until all known jobs finish.

## Measurement-integrity rule

A benchmark number that includes paused time measures the user's traffic, not the engine. Harnesses must never
report such a sample.

* `scripts/dev/gpuq_pause.py` (stdlib only): `was_paused(t0, t1)` (wall-clock), `timed(fn)` which discards and
  re-runs a sample that overlapped a pause and raises `PausedSampleError` after repeated overlaps, and
  `pause_intervals()`. It fails closed: an unreadable `$GPUQ_PAUSE_FILE` means "paused"; outside gpuq the variable
  is unset and nothing is ever paused.
* Wired in: `scripts/research/agentic/replay_traffic.py` and `scripts/research/bench_engine_matrix.py` (every timed
  request is wrapped in `timed`), and the release gate's `cancel_then_next` wall-time check (paused seconds are
  subtracted). Other gate checks have no timing thresholds.
* Accuracy evals (`paired_eval`) need nothing: a pause only makes them slower.
* The offline live-A/B replay (`scripts/servedev/replay.py`, `ab()`) reads the same contract through
  `yunshu_engine.serving.pauses`: a pair whose window overlaps a pause is dropped from both arms and counted in
  `paused_pairs_dropped`; with no clean pair left the run fails closed.
* New benchmark scripts must wrap each timed sample in `timed(...)` (or check `was_paused`) before recording it.
* Limit: preemption happens within one poll interval of the first request, so a sample can briefly share the GPU
  with a request before the stop lands. Keep `poll_s` small; the idle gate makes this rare.

## Implemented offline measurement support

`YUNSHU_SERVE_LOG=1` writes a local, size-capped numbers-only event log: timings,
token counts, cache tier, speculative acceptance, concurrency, arm and build. It
never records prompts, outputs or token ids. `YUNSHU_SERVE_LOG_DIR`,
`YUNSHU_SERVE_LOG_MAX_MB`, `YUNSHU_SERVE_LOG_KEEP` control location and rotation;
`YUNSHU_ARM` labels a manually chosen configuration without changing behavior.
The server reports cumulative GPU busy seconds in `/v1/yunshu/status` and
`yunshu_gpu_busy_seconds_total` in `/metrics`. These are busy-time counters, not
hardware utilization samples. Offline switchback, CUPED and mSPRT helpers and
run-history variance profiling are implemented; no online arm selection is enabled.

## Local co-serving handshake and offline loop pieces

* `YUNSHU_RESEARCH_ACTIVITY_FILE` (server) plus `activity_files` in gpuq `serving.json`: the server writes a
  numbers-only activity file and, before inference, waits up to `YUNSHU_RESEARCH_PAUSE_TIMEOUT_S` for gpuq's fresh
  acknowledgement that every research process is observed stopped (timeout returns 503). This closes the
  poll-interval window in which the first request could share the GPU with a timing sample.
* `scripts/servedev/` holds the offline pieces: shape-only replay A/B (`replay.py`, token-identical or fail), a
  UCB1 bandit over registered lossless knobs with a reversible ledger (`bandit.py`) and a gated candidate loop
  (`loop.py`). None of them selects an arm on live traffic.

## Planned, not implemented

* Online lossless A/B on live traffic, recording metrics only (no prompts).
* Bandit auto-tuning of lossless knobs against those metrics.
* A gated autonomous improvement loop that proposes, measures and lands changes only through the existing gates.

## CPU contamination (Q02)

Every started job records `cpu_samples` at start, every 30 seconds and end: `load_1m`, `load_5m`,
`foreign_cpu_pct` and `top_cpu` (PID, name, `cpu_pct`, eight largest). The sum includes **all** non-job
processes, excluding the job's descendant tree, process group, and background processes with **nice >= 10**
(read via `ps -o nice`). One busy core is 100%. After the initial
`ps` estimate, CPU percentages use CPU-time deltas over the sampling interval. The monitor polls every two
seconds, stores `foreign_cpu_max_pct` / `foreign_cpu_mean_pct` across those polls, and latches `contended`
when the threshold is reached or sampling fails. An observation gap over five seconds resets the quiet
window, but never resets a reserved slot's deadline; time waiting behind other GPU jobs does not count
toward the CPU admission timeout. It writes a single CPU summary to the log at completion;
monitoring never adds log heartbeats that could mask a stalled command.

Priority aging and starvation. Waiting never lifts a job above its declared priority (a job at p >= 0 keeps it; a lead cap in
`priority_caps.json` only lowers it; a backlog job, p < 0, keeps its declared level too). After `GPUQ_AGE_S` (default 30 min) a pending
job wins ties by submit time against jobs of the same declared priority, so an old p1 beats a fresh p1 stream of another owner. Waiting
passes a higher priority only through a bounded admission: a p >= 0 job that waited over `GPUQ_AGE_STARVE_S` (default 2 h) gets one
admission per lane per `GPUQ_AGE_STARVE_WINDOW_S` (default 1 h), recorded as `aged_admit`; a backlog job (p < 0) that waited
`GPUQ_STARVE_S` (4 h) gets one per lane per `GPUQ_STARVE_WINDOW_S` (6 h), recorded as `starved_admit`, and is considered first.
(2026-11-27: unbounded aging let 55 early p1 agentbench jobs run before every later p4 merge gate, which waited 4-8 h; 2026-11-28:
the bounded lift still let a p4 job tie a fresh p6, and the p<0 lift to p0 is gone too.) These are daemon-environment queue settings,
not engine flags.

Only jobs explicitly submitted with `--quiet` must have foreign CPU below 90% of all cores (1620% on an 18-core Mac) for
20 continuous seconds before starting. Selection first applies priority, aging and owner fairness,
ignoring CPU admission (serving and memory admission still apply). A selected quiet job reserves the
GPU while waiting, subject to the bounded non-quiet filler lane described below.
The hold is bounded by `min(job max_wait_s, GPUQ_QUIET_HOLD_MAX_S)`, default 300 seconds;
the latter is configured in the **daemon environment**, including for already-submitted jobs with larger
max waits. On expiry the selected job is deferred once: a timing job whose quiet wait timed out yields to the next
runnable job and reopens its quiet window, at most `GPUQ_QUIET_DEFERRALS` times (default 3, daemon environment), and
the GPU never idles for it; `gpuq status` names the interfering process. After the last deferral the selected job starts with
`quiet_timeout` / `contended` set. Serving and memory admission still apply; `--serving-ok` does not bypass
the CPU gate. Configure per submission (values are saved with the job and exported to its harness):

```bash
scripts/dev/gpuq submit --quiet --priority -1 --quiet-window 20 \
  --quiet-max-wait 300 --label cpu-quiet-unique -- python bench.py
```

Environment defaults: `GPUQ_CPU_THRESHOLD`, `GPUQ_QUIET_WINDOW_S`, `GPUQ_QUIET_MAX_WAIT_S` and
`GPUQ_CPU_SAMPLE_S` (stored periodic sample interval, default 30). These are queue settings, not engine
experiment flags. `gpuq status` shows `wait-cpu` and each quiet job's `held=elapsed/limit` seconds,
plus the foreign CPU/threshold, sampling failure or quiet-window progress that explains its hold.
Quiet jobs awaiting selection show their slot/serving/memory blocker; any previous hold duration is frozen.
Higher-priority arrivals can take the reservation; a new reservation starts a new admission window.
Finished `done` jobs with contamination display as
`contended`. `wait` returns **3** for otherwise successful contended perf/quiet jobs; unfinished peers still
return 2, real command/output failures return 1. Contended negative-priority audits are shown but remain
successful. Digest flags contended perf/quiet jobs as untrustworthy, with a distinct family state.

Agents must run CPU-only test suites and builds directly under `nice -n 15`:

```bash
PYTHONPATH=python nice -n 15 \
  ~/Yunshu/.venv/bin/python \
  -m pytest tests/unit -q -p no:cacheprovider
nice -n 15 uv run --no-sync ruff check python tests
nice -n 15 npm run build
```

`nice -n 15` excludes the process and inheriting children from foreign-CPU admission/monitoring.
Do not add `taskpolicy -b` to unit tests: efficiency-core scheduling can break timing-sensitive checks.
Load averages remain recorded without filtering; they can still include background work.

The memory contention rule (policy version 2) independently rejects a job when:

- its observed process tree exceeds 64 MB of attributed compressed/swapped memory
  (`GPUQ_SWAP_MB`, decimal MB);
- host swap-ins during the job exceed 1 GiB (`GPUQ_HOST_SWAP_MB=1073.741824`);
- host free + inactive memory falls below 4096 MB (`GPUQ_MEMORY_FLOOR_MB`).

`footprint --swapped -f bytes` supplies each process's attributed dirty swap/compression;
`proc_pid_rusage` records its start identity and diagnostic page-ins. File-backed mmap
page-ins during model loading are expected and do not trigger the local swap budget.
Per-process peaks remain counted after children exit. This is conservative: compressed
pages need not be on disk, and peaks may occur at different times. Point sampling can
miss children or pressure that exist only between polls. Unreadable live processes,
missing memory evidence, and malformed output latch contention. Very short jobs with
no observed process memory fail closed; this does not turn correctness jobs into timing jobs.

Job JSON records `host_swap_mb` (also the legacy `swap_mb`), `job_swap_mb`,
`available_min_mb`, `memory_processes` and `memory_policy_version`. The host backstop
separates ordinary old-app swap-ins from large system pressure; it does not treat the
existing swap stock as current pressure. `gpuq_swap_review.py` reads historical JSON
without changing or resubmitting it. Records missing local swap/minimum-memory evidence
remain `UNVERIFIABLE`, even when the old host-only rejection clears. Contention clearance
alone does not establish successful completion or validate a benchmark's output.

`GPUQ_CONTENTION_FILE` names the atomic JSON flag file. Harnesses can use
`scripts/dev/gpuq_contention.py:was_contended()` for the latched job flag, or
`was_contended(t0, t1)` for one wall-clock attempt. Missing/bad files or flags with a last sample older than ten seconds fail closed when the variable is set;
outside gpuq it returns false. `tfbench` includes `contended` on every result row. The release gate includes
it on each check row and retries a contended server-path comparison once after a bounded quiet wait. Both
attempts are retained in `27b-server-path.json`; a quiet failure is FAIL, two contended timing attempts are
CONTENDED (gate exit 3), and text/spec mismatches remain FAIL. A quiet successful retry can validate that
check, while gpuq's job-wide flag still asks callers to remeasure other perf results from the job.

An adopted pre-Q02 job has no historical CPU evidence: it is flagged `unmonitored_before_adoption` and
receives new samples from adoption onwards. Already-running processes retain their original environment;
only newly launched jobs receive `GPUQ_CONTENTION_FILE`. Point sampling cannot observe every short-lived
process between polls; no tok/s or TTFT improvement is implied by these queue changes.

## Reading finished GPU jobs: `gpuq digest`

A job that finished is not a result anyone has read. `scripts/dev/gpuq digest` (`scripts/dev/gpuq_digest.py`, stdlib
only, python 3.9 safe) lists the jobs finished since the last digest, grouped by label family (`paired-gsm8k-ref-r3`
-> `paired-gsm8k-ref`): states, total time, the last job's log and every output path named by `--out` / `--output`
in the command or declared at submission. It flags first, and exits 1 on, any job that ended `failed`, `lost`,
`stalled`, `timeout` or `cancelled`, has an absent/nonzero rc, or has missing/empty outputs. When
`--expect-complete` was submitted, an absent `complete` line also fails verification. These are the same output
checks used by `wait`, so a clean process exit that wrote nothing is not a result.

```bash
scripts/dev/gpuq digest              # since the last digest (first run: last 24 h); moves the marker
scripts/dev/gpuq digest --peek       # same window, marker untouched
scripts/dev/gpuq digest --since 6h   # 90m / 2d / ISO time / epoch; never moves the marker
scripts/dev/gpuq digest --label-prefix eval- --since 6h # restrict to one worker/sweep
```

The marker is `$GPUQ_DIR/.digest_marker`, the time the previous digest started (taken before it read the jobs, so a
job ending mid-digest appears next time). Rule: the coordinator runs `gpuq digest` at every check-in and acts on
every flagged line (fix, requeue or explain) before starting new work. A label-filtered digest never moves the
global marker, even without `--since`, so inspecting one worker cannot hide another worker's results.

## Reloading daemon code between jobs

The daemon keeps the Python code loaded at startup. After the maintainer merges a queue change, hold new submissions
and restart the daemon. A job boundary is convenient; running/paused jobs are adopted on restart.
Pre-Q02 running jobs have no earlier CPU samples and are flagged for remeasurement. Use the shared queue directory, terminate only
the PID holding `daemon.lock`, and start the replacement with `/usr/bin/python3` (Python 3.9). Keep all job,
log, lock, and output files in place. These commands are for the maintainer to execute; workers must not restart the
live daemon during measurement.

`gpuq hold --until HH:MM [--reason TEXT]` keeps the GPU free for something else (a demo, a manual measurement): nothing new starts on
either lane until that time (the next one on the clock), running jobs go on and are named, and submissions are still accepted.
`gpuq status` shows the hold with its end; `gpuq release` ends it early. A time more than 12 hours away needs `--tomorrow`. A script
passes `--owner NAME` to both commands: it then never replaces or releases a hold that is not its own (exit code 3). A hold survives a daemon restart and needs no process.

While a speed window is open (jobs raised to p9 and production off), the next job is chosen in this order: the job ids in
`$GPUQ_DIR/WINDOW_FIRST`, one per line, in that order (another file: `"window_first": "/path"` in `serving.json`); then new work, that
is, jobs whose own priority is 0 or more and that were submitted within 12 hours, raised or not; then the backlog. After three picks of
new work the oldest backlog job that fits runs. The file is read at every admission, so a line added while the window is open counts at
the next job; `gpuq status` names ids in it that the queue does not know.

Memory is planned from what was asked for (`mem_requested_gb` in the record; editing `mem_gb` by hand has no effect) and from measured
peaks of the last 30 days: runs with the same arguments, else runs of the same workload; the largest of the newest eight, or of all when
they are more than 1.5x apart.

`gpuq restart` drains first (nothing new starts) and waits only for running **local** jobs: unpaused ones with a live pid. While it
waits, `gpuq status` prints how long the drain has lasted and names each job the restart waits for with its label and run time. A
running laptop (m3) job is not waited for, because its worker thread, ssh session and result rsync live in the daemon and the
replacement daemon's adoption would stop it and mark it lost. The restart therefore refuses with exit code 2, naming the job, before
the drain file is written; `gpuq restart --abandon-remote` restarts anyway and loses those jobs.

```bash
cd ~/Yunshu
export GPUQ_DIR=/path/to/yunshu-gpuq
scripts/dev/gpuq status                    # inspect running/paused jobs (adopted after restart)
GPUQ_DAEMON_PID="$(lsof -t "$GPUQ_DIR/daemon.lock")"
ps -p "$GPUQ_DAEMON_PID" -o pid=,command=   # must be gpuq.py _daemon
kill -TERM "$GPUQ_DAEMON_PID"              # PID only, never a process group
while kill -0 "$GPUQ_DAEMON_PID" 2>/dev/null; do sleep 1; done
nohup /usr/bin/python3 scripts/dev/gpuq.py _daemon \
  >> "$GPUQ_DIR/daemon.log" 2>&1 < /dev/null &
scripts/dev/gpuq status
```

## Optional M3 correctness lane

`gpuq submit --device m5|m3|any` keeps `m5` as the default. One daemon runs a
local M5 slot and a remote M3 slot concurrently. `any` is explicit: a job is
reserved once by whichever slot admits it first. Local serving, quiet admission
and priority preemption apply to the M5 slot. `--quiet` is rejected with `m3`
and `any`: timing measurements belong on the M5. A running legacy daemon
without M3 capability is refused for `m3`/`any` submission; use an upgraded
isolated queue until the queue owner schedules deployment. Do not restart a
live timing daemon to activate this lane.

Configure `M3_HOST`, `M3_KEY` and `M3_REPO` as for `scripts/dev/m3run`; the remote
repository must already have its working `.venv`. The M3 is a personal laptop:
all worktrees, outputs, models, HOME, temporary files and caches stay within that
checkout. Remote GPU commands share m3run's lock. A 36 GB laptop admits declared
memory up to 28 GB, reserving 8 GB of capacity for its user. Declare realistic
peak memory; a 16 GB 27B 4-bit correctness smoke fits this admission limit.

```bash
scripts/dev/gpuq submit --device m3 --label worker-tiny-smoke-unique --mem-gb 3 \
  --out /path/to/smoke.jsonl --expect-complete -- \
  python scripts/dev/m3q_smoke.py --model /path/to/small-model \
  --out /path/to/smoke.jsonl
```

The remote snapshot contains HEAD plus tracked edits (including staged new
files), in a detached `.m3-wt/gpuq-<id>` worktree. The command and environment map
worktree paths and venv executables to their remote equivalents. Checkpoints
under either model root (primary or secondary) map to
`.m3-home/models/<checkpoint-name>`; checksum rsync reuses the retained copy.
Outputs under the build root map to `.m3-home/out` and declared
outputs return to their original paths even when the command fails. Declare
outputs with queue-level `--out` or command-level `--out`/`--output`. Other
external output destinations are rejected. Logs stream to the usual queue log.
Cancellation, timeout and stall handling stop the remote command's process group;
SSH or transfer failure is a failed job, never a successful receipt. If remote
cleanup cannot be confirmed, `m3-quarantine.json` prevents further M3 dispatch.
Inspect and confirm cleanup before removing that marker; M5 work continues.

Job JSON, status, wait and digest carry `device`; completed M3 JSON/JSONL outputs
also carry the execution device. M3 digest entries say **portability evidence
(not M5)**. Same-device correctness comparisons are allowed; mixed-device
accuracy/parity arms and M3 performance verdicts are refused by the research
analysis helpers. Unlabelled historical receipts predate M3 offload and retain
their M5 meaning. An M3 failure requires M5 reproduction before rejecting an
M5 optimization; an M3 pass cannot approve an M5 GPU hot-path default or merge.
Use M3 results for portability and fast logic feedback, then run the final M5
gate. CPU suites should use `nice -n 15`, directly or via `m3run --no-lock`.

## Short-job lane

A job whose declared `--timeout` is at most 10 minutes (`GPUQ_SHORT_MIN`), or that is submitted with `--short`
(timeout capped at 10 minutes), is a *short* job. When the lane is free and the next pick would be a non-short
job, a pending short job with priority >= -1 that has waited 5 minutes (`GPUQ_SHORT_WAIT_S`) runs first, so
verification jobs are not stuck for hours behind a long suite. Limits: interleaved time stays under 15%
(`GPUQ_SHORT_SHARE`) of the long-job time in the rolling 2-hour window; never two interleaved shorts in a row
(short, long, short, long); `--gate` jobs still go first; p-2 (big-memory) jobs are not eligible; a running job
is never paused or preempted for the lane. A short job that exceeds its timeout is killed and marked `timeout`
with the reason in its log, so declare an honest `--timeout`. `gpuq status` shows the budget and which jobs are
short; `gpuq stats` reports interleaved minutes.

### Filler for a CPU-quiet-blocked head

When the head job is a `--quiet` timing job that waits only for a quiet CPU (never for memory or serving), the GPU would
sit idle. After the head has waited 30 s (`GPUQ_FILLER_WAIT_S`) in its current window, the daemon starts one pending job
that needs no quiet CPU, passed memory admission, and declares a timeout of at most 30 min (`GPUQ_FILLER_MAX_MIN`);
short jobs first, and short fillers count against the short-lane budget. The head's window restarts when the filler
ends, so the head gets the next quiet slot before any second filler. The daemon also caches parsed job files, so a queue
with thousands of finished jobs costs about 2.5% of a core idle and about 4% while a job runs.

## Current qualification status

Always-on 27B serving alongside development remains gated on long-context parity across
cold, warm and immediate follow-up TTFT, decode, concurrency and memory. The queue
mechanisms above are implemented; this is not a claim that that performance gate has passed.
