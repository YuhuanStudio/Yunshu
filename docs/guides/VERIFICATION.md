# Verification system

`scripts/dev/yunshu-verify` is the one place that says what Yunshu verifies, runs those tests and records what
happened. It replaces the collection of older tools (`yv`, `route_checks`, `scripts/verify/verify_*.py`,
`scripts/regression.py`, `m3sweep`, the release gate scripts and the comparison harness) one milestone at a time; each
old check is deleted only after the new system covers it. This guide grows with the system and describes only what
exists today.

## The idea

1. **A manifest generated from the code.** Everything that must be verified is read from the code's own registries,
   never from a hand-kept list: every `YUNSHU_*` setting and its values, every cell of the path matrix and the API
   matrix, every route the gateway serves, every CLI command, every engine kind, architecture family and diffusion
   pipeline, every custom Metal kernel, every console page and admin client function, every catalog model and every
   check of every old tool.
2. **Every item is mapped, excluded or listed.** A test spec covers it, or a written exclusion explains why not, or
   the item is in the baseline of known gaps. Anything else fails `tests/unit/test_verify_manifest.py`.
3. **The baseline only shrinks.** It holds the items that were unmapped when the guard was introduced. A new setting,
   route or feature can never be added to it; it must be tested or excluded in the same change.
4. **No measurement without evidence.** Statuses are `PASS`, `FAIL`, `INFRA`, `INCONCLUSIVE`, `NOT_RUN`, `N/A` and
   `EXCLUDED`; only `PASS`, `N/A` and `EXCLUDED` are green. A failed check is `FAIL`; an error in the tool or the
   environment is `INFRA`; a model that lacks a trait a cell requires is `N/A` with the trait named; a session that
   did not come up leaves its cells `NOT_RUN`. A run with nothing in it is `NOT_RUN`, never `PASS`.
5. **Specs are data.** A new test is a TOML cell for one of a few generic executors, not a script.

## Commands

```sh
scripts/dev/yunshu-verify coverage                 # per-source table; exit 1 on any problem (also lints every cell)
scripts/dev/yunshu-verify coverage --list baseline # the items still waiting for a test
scripts/dev/yunshu-verify coverage --json          # status of every item
scripts/dev/yunshu-verify coverage --shrink-baseline   # drop baseline entries that are now mapped or gone
scripts/dev/yunshu-verify manifest                 # every item: id, source file, detail
scripts/dev/yunshu-verify migrate-status [--table] # how many old checks the new system has taken over (the table: row by row)
scripts/dev/yunshu-verify run                      # every in-process cell: the gateway app, no model, no GPU
scripts/dev/yunshu-verify run --only 'files_*' --tier merge
scripts/dev/yunshu-verify run --model qwen2.5-3b-instruct-4bit --device m3   # one server session on the helper Mac
scripts/dev/yunshu-verify run --model gemma-4-e2b-it-4bit --no-lock   # skip the helper's job lock (see Sessions)
scripts/dev/yunshu-verify gpu --model ID [--tier merge] [--timing]   # one model = one gpuq job; waits and stores the results
scripts/dev/yunshu-verify session --model ID --run-id RID   # what m3run and the gpuq job invoke (--events FILE, --skip-done to resume)
scripts/dev/yunshu-verify ab --base REF --cand REF --model ID --suite quick   # candidate against base (see A/B runs)
scripts/dev/yunshu-verify ab-status RUN / ab-wait RUN / ab-reprioritize RUN P   # follow, wait (exit code = the verdict's) or re-queue an A/B run
scripts/dev/yunshu-verify runs                     # recent runs and verdicts
scripts/dev/yunshu-verify reindex                  # rebuild the sqlite index from the event files
```

`run` exits 0 only for a green run, and prints every cell that is not green with its reason.

## Item ids and statuses

| Source | Id | Read from |
|---|---|---|
| setting | `setting:YUNSHU_X=<value>` | `python/yunshu_engine/settings.py` registry (bool: true/false; enum: each choice; numbers: default and bounds) |
| feature | `feature:<id>@<path>`, `@<modality>`, `@arch:<column>` | `python/yunshu_engine/path_matrix.json` |
| exclusion | `exclusion:<id>` | the same file: features that must be refused together |
| apicell | `apicell:<feature>/<route>/<mode>` | `python/yunshu_gateway/api_matrix.json` |
| route | `route:METHOD /path` (`WS` for websockets) | the live FastAPI app |
| cli | `cli:yunshu <command path>` | the live typer application |
| engine | `engine:<ModelType>` | `ModelType` in `python/yunshu_engine/model_manager.py` |
| arch | `arch:<package>` | `python/yunshu_engine/arch/registry.py` |
| pipeline | `pipeline:<name>` | `register_pipeline` calls in `python/yunshu_engine/image_pipeline.py` |
| kernel | `kernel:<module>` | `python/yunshu_engine/kernels/` |
| ui | `ui:page/<page>`, `ui:api/<file>.<function>` | `frontend/src/route.ts`, `frontend/src/admin-*-api.ts` |
| model | `model:<id>` | `python/yunshu_verify/catalog/models.toml` |
| legacy | `legacy:<tool>.<check>` | the old tools' own registries |

An item is `mapped` when a spec covers it, `excluded` when a written exclusion or its source says so (a matrix cell
marked `na`, a documented gap with an owner, an engine kind the engine recognises but does not serve), `legacy` when
only an old tool covers it today, and `baseline` when it is a known gap. The `legacy` status protects nothing after
the old tool is deleted: the item becomes unmapped and fails the guard, so the new test must exist first.

A mapped item also needs a high enough **level**: `L0` contract (parsing, round trips, rejection of bad values, help
text), `L1` engaged (the path really ran and answered), `L2` quality or performance. Settings in the performance
categories (speculative, vlm-runner, cache, kernels, text-engine, memory), routes, features, console pages and kernels
need more than the contract; client functions (`ui:api/`) and CLI commands need `L0`.

## Writing a test

A cell is a table in `python/yunshu_verify/specs/*.toml`:

```toml
[cell.files_lifecycle]
covers   = ["route:POST /v1/files", "route:GET /v1/files/{file_id}"]   # ids; `*` and `?` wildcards
level    = "L1"
kind     = "http_case"                 # the executor
target   = ["inproc"]                  # inproc (the app, no model), server (a served model); default inproc
requires = ["chat"]                    # model traits; a model without one is N/A, with the trait named
est_s    = 3                           # expected seconds (required for server cells); a clear overrun is reported
env      = { YUNSHU_X = "1" }          # restart-class settings; cells with the same env share one server
where_not = { category = ["cache"] }   # narrow `covers` by item facet (`where` includes, `where_not` excludes)
step = [ ... ]                         # the executor's own parameters
```

| Executor | What it checks | Parameters |
|---|---|---|
| `http_case` | a sequence of HTTP requests with expectations, against the in-process app or a server | `step`: `method path json data files params headers stream expect save poll over_context`; `${name}` uses a saved value; `${model}` is the served model id; `poll = {until, field, every, within}` repeats a GET until a terminal state (a non-2xx answer or the deadline fails); `over_context = {var, ratio}` saves a prompt of the card's context length times `ratio` words |
| `settings_contract` | every covered setting: parse, bounds, rejection of bad values, override > environment > config file > default, `applies` class, `docs/CONFIGURATION.md` generated | none; the settings come from `covers` |
| `cli_help` | every covered command answers `--help` and lists its subcommands | none; the commands come from `covers` |
| `node_test` | `node --test` on console test files; every covered `ui:api/` function must be named in them | `files` |
| `sdk_case` | calls through the official `openai` / `anthropic` SDKs and checks the parsed result | `sdk`, `step`: `call args expect save join sum error bytes` |
| `reasoning_split` | content / reasoning_content of a thinking model against evidence the server's own parser did not make: the markerless `/v1/completions` text (conservation), the engine's reasoning-token count against the tokenized reasoning, the text before `</think>` (stop oracle), stream == plain, Anthropic thinking blocks and Responses reasoning items | `prompt`, `max_tokens`, `budget` |
| `card_probe` | each flag of the model card against a probe of the capability, both directions (claimed but broken, or working but unclaimed, is FAIL); the evidence is the claimed x measured matrix | `probe`: `name flag contains trait step success` |
| `tool_parse` | tool-call count, finish reason, ids, argument JSON against the schema, no raw markup, stream == plain | `tools`, `case` |
| `identity` | `mode = apc`: a prefix-cache hit and a partial hit equal a cold run token for token, engagement proven by `cached_tokens` against the card's claim; the cold reference is cold in every tier (RAM, warm and SSD are cleared through `POST /v1/yunshu/cache/tiers/clear`, repeated while the write-behind is busy), and a reference that still hits makes the cell INCONCLUSIVE; `mode = concurrent`: n requests together equal their solo runs | `mode`, `n`, `max_tokens` |
| `error_sweep` | every probe is refused with a 400/422 in the API family's error object (a 404 for an unknown model does not count); probes TOML cannot hold are `raw` strings; `served = true` probes are judged by the engine and run on a server only | `path` (or a list), `family`, `probe` |
| `speed` | cold and warm TTFT at several sizes, decode tokens/s, concurrent throughput; the first request is a discarded warm-up, a cold request must report `cached_tokens` 0 and a warm one above 0, the noise (half the range over the median) above `max_noise` adds repeats and then makes the cell INCONCLUSIVE; always `timing = true` | `mode` (`ttft` `decode` `concurrent`), `facts`, `reps`, `n`, `max_tokens`, `min_tokens` |
| `golden` | greedy digests (`mode = digest`) or teacher-forced top-k scores (`mode = logprobs`: mean KL, top-1 agreement, realized-logprob difference) against a golden recorded on an accepted build of the same checkpoint in `$YUNSHU_VERIFY_GOLDEN` (default `<store>/golden`); no golden is INCONCLUSIVE, `--record-golden` records one where none exists (that run is INCONCLUSIVE too) | `mode`, `prompt` / `window`, `k`, `max_kld`, `min_top1` |
| `capmatrix` | the rows of one group of `scripts/dev/capmatrix.json`, run with the matrix's own runner (shared with the competitor comparison); rows the model cannot serve are N/A by their declared feature | `group` |
| `memory_ladder` | requests at a context ladder in the one session: each rung is a reply or the engine's memory refusal (a 5xx, an empty reply or a crash fails); Metal peak and footprint per rung, the logged admission estimate against the measured peak, then idle release, `memory-census` owners (unowned > 1 GiB fails) and the footprint after a follow-up | `rungs`, `margin`, `unowned_gib`, `idle_slack_gib`, `cache_slack_gib`, `idle_s` |
| `modality` | the non-chat engines on small checkpoints: embeddings (paraphrase nearer than unrelated, batch == single, base64, `dimensions` as an L2-normalized prefix, an oversize dimension is a 4xx), score/classify, rerank order, TTS (a real WAV whose length grows with the text), ASR (words of audio spoken by the OS `say` voice, English and Chinese), OCR (text drawn with PIL) | `mode` (`embeddings scoring rerank tts asr ocr`), `phrase`, `expect`, `locale` |
| `chat_contract` | gateway contracts of a chat model: token accounting against the server's own tokenizer and streamed usage, `n` choices, JSON mode; a model that cannot stop thinking gets a larger token budget | `mode` (`usage n_choices json_mode`) |
| `playwright` | one browser spec on one project (needs the console's dependencies; without them INFRA) | `spec`, `project` |

An expectation has one subject (`status`, `json` path, `header`, `text`) and any number of operators: `eq ne type
nonempty contains not_contains matches in gt gte lte len_gte len_eq absent joined_contains joined_matches joined_nonempty each_has increasing all_null null_except_last`, plus `eq_sum` (equals the sum of other paths), `joined_eq_path` (the text pieces joined equal another path's) and `when` (a condition under which the rest applies). `distinct_words_gte` (on a text subject) counts the case-folded distinct words of a string: at least N. A streamed step
(`stream = true`) is read as server-sent events and the body is `{events: [...], done: bool}`. Every operator has a
failing example in `tests/unit/test_verify_runner.py`, so a check that cannot fail is caught. Malformed cells fail the
guard (`coverage` lints them) before they can run.

An **exclusion** is an `[[exclude]]` in `python/yunshu_verify/exclusions.toml` with `kind`, a one-sentence `reason`, an
`owner` and an `expires` date. Expired, ownerless or reasonless entries and patterns that match nothing fail.
A **model** is a `[[model]]` in `python/yunshu_verify/catalog/models.toml` (id, name, engine, family, devices, and for
sessions `dir` (the checkpoint directory name) and `traits`).

## Sessions

A session is one server load for one model; every server cell of that model runs against it, and the cells that need
different restart-class settings (`env`) get one server per distinct setting group. `run --model ID --device m3` runs
the session on the helper Mac through `scripts/dev/m3run` (so it waits for the helper's lock like any other job and runs
this exact tree), brings the events back and stores them locally. `--no-lock` skips that lock; use it only while a
CPU-only job (a unit-test run) holds it and nothing else uses the helper's GPU. The helper's small allowlisted models are the only
ones that run there, and it judges correctness only. A server that does not come up, or a helper run that ends without
finishing its session, is `INFRA` and never green. The in-process target (`run` without `--model`) starts the gateway
app once on a throwaway HOME with auth off and no model, so it needs no GPU and no checkpoint.

## Result store

Results only; no server logs or raw captures are kept. The default root is `/Volumes/P5Plus/yunshu-build/verify-results`;
`YUNSHU_VERIFY_RESULTS` (or `--results`) overrides it, and the same variable is how the engine's console finds the
store. `runs/<run_id>/events.jsonl` is append-only and is the source of truth; `index.sqlite` holds the tables `runs`,
`sessions`, `cells`, `metrics`, `coverage` and `baselines` and can be rebuilt from the event files (`reindex`). The
schema is `python/yunshu_verify/store/schema.py`. Every run also stores one coverage row per manifest item (the worst
status of its cells in that run, `NOT_RUN` when none ran).

The engine serves the store read-only for the console's Verification tab (`#/qa`, under Diagnostics):
`GET /v1/yunshu/qa/runs`, `/runs/{run_id}`, `/runs/{run_id}/cells`, `/runs/{run_id}/sessions` and `/coverage`
(the latest known status per item over the last 30 runs).

## GPU sessions

`yunshu-verify gpu --model ID` queues one gpuq job for the model (priority 3 by default): one server load, every server
cell of that model, events appended to a file the job owns and ending with a `complete` record. A job that ends without it
(killed, preempted, timed out) is queued once more and resumes at the first unfinished cell, costing one more load; a session
that still does not complete leaves its cells `NOT_RUN` and the session `INFRA`. A server whose model fails to load fails
the session at once with the health route's reason. `--timing` queues with `--quiet`, and a job gpuq latched as contended
turns the PASS of every `timing = true` cell into `INCONCLUSIVE`. The measured GPU seconds (wall time minus paused time) are
stored on the session and the run; a session over its estimate x 1.5 records `budget_drift_s`, and one over its tier's GPU
cap (quick 12, merge 45, release 150, nightly 120, bringup 25 minutes) makes a passing run `INCONCLUSIVE`. Cells that need
different restart-class settings cannot share one job, so the command refuses them. The job runs from a frozen checkout of
HEAD under `/Volumes/P5Plus/yunshu-build/snapshots` (uncommitted changes are not in it, and the command says so), and the
server it starts must import exactly that tree or the session fails before loading. The `bringup` tier runs every cell that
needs a served model (and, with `--record-golden`, records the goldens of a new model); `yunshu-verify nightly` queues the
nightly tier for the catalog models marked `nightly = true`, at priority -1 (preempted by normal work, started when serving is
idle), inside `--budget-min` (default 120): a model whose estimate would pass the budget is skipped and named.

Cells read the served model's card and judge by it, so one cell serves every catalog model: a trait the model lacks
(`requires`, or `trait` on a probe or case) is N/A or skipped with the trait named; `!trait` requires its absence (a chat model must refuse speech). `parity.toml` is the migration table of the
old route checks and the family check: `map` rows count as migrated (all assertions are in the named cells), `partial` rows
list the gap, `later` rows say what they wait for.

## A/B runs

`yunshu-verify ab --base REF --cand REF --model ID --suite SUITE --label NAME [--priority P] [--detach]` is the merge-decision
tool: it measures a candidate commit against a base commit on one model and ends in one verdict (`PASS` exit 0, `FAIL` 1, `INFRA_ERROR`
2, `INCONCLUSIVE` 3). A ref gets a pinned worktree under `/Volumes/P5Plus/yunshu-build/verify/trees`, a directory is used as it is
(its uncommitted changes are hashed into the arm's key); the base must be an ancestor of the candidate (`--base-not-ancestor-ok`).
`--model` is a catalog id or a checkpoint directory; `--env`, `--cand-env` and `--base-env` set restart-class settings and are parsed by
each arm's own settings registry on the CPU first.

* **Rounds.** One gpuq job is one round: the arms' servers load one after the other inside it (base, candidate, then the candidate
  with `YUNSHU_VLM_DRAFT=off` while its speculation is engaged), the order alternating every round. The harness is a frozen copy of
  this checkout's HEAD; only the server's tree differs per arm. Greedy digests and scores are deterministic and are taken in round 0;
  every round measures the speed cells (`--reps` rounds, default 3).
* **Suites** (`yunshu-verify ab --help`): `quick` (identity, apc, kld, speed), `decode`, `prefill`, `scheduler`, `zh`, `kld`, `long-speed`
  (32K and 128K cold/warm TTFT and a 2048-token decode), `round_profile` (candidate only: the round driver's GPU-gap and stage profile);
  or a comma list of stages (`identity,speed`). A yv stage that is not ported (`probe`, `smoke`, `quality`, `longqa`, `conc`, `memory`, ...)
  is refused with exit 2, never skipped; the verdict names the yv stages a suite no longer runs.
* **Identity.** Base and candidate greedy digests and prompt-token counts must be equal over eight prompts (English, code, two Chinese
  scripts, 1K/2K/8K of reference notes); a logprob difference on equal tokens is cross-version drift and only reported. Spec on == off
  must be bit-equal and the engine's own log must say `draft=off` for the off arm; a base and a candidate that engage different modes fail.
* **Speed.** TTFT cold/warm at three sizes and decode tokens/s on three prompts, judged on the paired per-round deltas: a regression is
  worse than `max(2 %, noise)` (`--speed-tol`) with all but one round agreeing (and 5 ms for a time), regressions are confirmed with two
  more rounds and robust statistics (median of deltas, 1.4826 x MAD), and a metric whose noise is above 5 % makes the stage `INCONCLUSIVE`.
  A round whose job was CPU-contended or paused is rerun (timing cells only, twice); still rejected, the stage is `INCONCLUSIVE`.
* **State and results.** `<store>/ab/<label>-<candidate key>/` holds `state.json`, the event files, `verdict.json` and `verdict.md` (a Chinese
  summary and an English PERF_TREND block). Rerunning the same command re-attaches to a live job and reuses finished rounds; other
  parameters under the same label are refused. The result store gets a run of tier `ab` (arm cells as variants `<arm>.r<round>`, the
  comparisons as cells `ab:<stage>`, GPU seconds and loads as `ab:budget`), so the console's Verification tab lists A/B runs.
* **Not ported from `yv ab`.** The context x kind grid and follow-up turns, the fp32-reference KLD arm, `--spec-modes` and the
  `--*-change-ok` allowances, arm-specific virtual environments, `--observe`, base caches (`--reuse-base-speed`) and the m3 lane of
  `round_profile`. `docs/research/verify2/AB_PARITY.md` lists every yv mechanism and where it went.

## Cold references and speed cells

A speed cell in a session is a stand-in for a fresh process's first request only if the two agree. `yunshu-verify cold-ab
--model ID` measures that as one GPU-queue job: three fresh servers, each timing one prompt as the process's first request, after an
unrelated request and a clear of every cache tier (session-cold), and behind a new nonce prefix (nonce-cold). Verdict: the median
session and nonce TTFT within `max(5 %, half the spread of the process samples)` of the process median, no cached tokens, identical
greedy tokens. On 27B oQ4e-mtp (2026-11-15, 3.4K-token prompt) the process TTFT was 4.51 s, session 4.41 s, nonce 4.48 s
(band 0.23 s) with identical tokens, so the speed cells run inside the one session. One prompt size and one model were measured;
re-run it for another family before trusting a speed cell there.

## Status of the build

Built: the manifest and its extractors, the coverage guard with the shrink-only baseline, the cell format and its
lint, the runner (selection by target, tier and trait; fail-closed statuses; budget-drift report), the executors in the
table above, in-process, helper-Mac and GPU-queue sessions, the model catalog, the migration table, the result store, the
read-only QA routes and the console's Verification tab with its coverage and trends views. Not built yet: engagement counters, long-context needle
and paired MMLU-Pro executors, the baseline comparison of speed numbers, the three-arm hooked KLD capture, image / video generation and Realtime cells, the
receipts view in the console, and the removal of the old tools. Coverage numbers come from `yunshu-verify coverage`;
this guide does not repeat them.
