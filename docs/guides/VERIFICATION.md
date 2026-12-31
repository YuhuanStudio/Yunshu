# Verification system

The console's developer docs have the same page: [Verification](../../frontend/docs/developers/verification.mdx).

`scripts/dev/yunshu-verify` is the one place that says what Yunshu verifies, runs those tests and records what
happened. It replaces the older tools (`route_checks`, `scripts/verify/verify_*.py`, `m3sweep`,
the release gate scripts and the comparison harness) one milestone at a time; each old check is deleted only after the
new system covers it. The earlier `yv` tool (`scripts/dev/yv`) is deleted: its A/B stages live in `yunshu-verify ab`
(see [A/B runs](#ab-runs)), the candidate-only probe scripts in `yunshu-verify probe`, and the rest are listed under
[Probe scripts that run directly](#probe-scripts-that-run-directly) or are dropped. `python/yunshu_verify/yv_retired.toml`
says where every old stage went. This guide describes only what exists today.

Decode speed results report `copied`, the share of reply tokens in matching runs of at least eight tokens from the prompt or an earlier reply; exact captured IDs take precedence, local retokenization is labelled `approximate (retokenized)`, and missing IDs and tokenizer evidence say `not known`. New short-instruction code, prose and Chinese prompts request at least 300 tokens alongside the historical prompts, with copied shares reported separately and all verdict rules unchanged.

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
# the manifest and the coverage guard
scripts/dev/yunshu-verify coverage                  # per-source table; exit 1 on any problem (also lints every cell and parity row)
scripts/dev/yunshu-verify coverage --list STATUS    # the items with one status: mapped excluded legacy baseline unmapped
scripts/dev/yunshu-verify coverage --json           # status of every item
scripts/dev/yunshu-verify coverage --shrink-baseline   # drop baseline entries that are now mapped or gone
scripts/dev/yunshu-verify coverage --init-baseline  # create baseline.json (refused when it exists)
scripts/dev/yunshu-verify manifest                  # every item: id, source file, detail
scripts/dev/yunshu-verify migrate-status [--table]  # old checks taken over by the new system (--table: row by row)

# cells: in-process, or one model's server session
scripts/dev/yunshu-verify run [--tier quick|merge|release|nightly|bringup] [--only GLOB]...   # in-process cells: the gateway app, no model
scripts/dev/yunshu-verify run --model ID [--device m3] [--no-lock] [--models-dir DIR]   # one session on the helper Mac
scripts/dev/yunshu-verify session --model ID --run-id RID [--events FILE] [--skip-done] [--record-golden]   # what m3run and the gpuq job invoke
scripts/dev/yunshu-verify gpu --model ID [--tier T] [--only GLOB] [--priority 3] [--timing] [--record-golden] [--no-snapshot]   # one gpuq job, waits, stores
scripts/dev/yunshu-verify nightly [--day auto|all|mon..sun] [--budget-min 120] [--priority -1] [--dry-run]   # nightly tier, rotated by weekday
scripts/dev/yunshu-verify nightly --report   # regressions against the previous nightly run; exit 1 on one
scripts/dev/verify-nightly-install [--apply] [--uninstall]   # the 02:30 LaunchAgent (dry run unless --apply)
scripts/dev/yunshu-verify cold-ab --model ID [--reps 3] [--priority 3]   # is a session's cold TTFT a fresh process's? (one gpuq job)

# candidate against base
scripts/dev/yunshu-verify ab --base REF --cand REF --model ID --suite NAME --label NAME [...]   # see A/B runs
scripts/dev/yunshu-verify ab-status RUN             # state of a run (running, or not running and how to resume)
scripts/dev/yunshu-verify ab-wait RUN               # block until the verdict; exit code = the verdict's
scripts/dev/yunshu-verify ab-reprioritize RUN PRIORITY   # move the run's queued jobs to another priority
scripts/dev/yunshu-verify ab-orphans [--resume NAME]   # runs whose orchestrator died with no verdict; --resume relaunches one from its resume.json
scripts/dev/yunshu-verify blocks [--model ID] [--tree REF] [--priority 3] [--check | --write] [--commit HEX]   # per-block performance contracts (see Per-block contracts)

# the quality gate (replaces bit identity as the ship gate; see Quality gate)
scripts/dev/yunshu-verify quality MODEL_DIR --base REF --cand REF [--no-wait | --calibrate | --controls]   # PASS 0 / FAIL 1 / INCONCLUSIVE 2 / pending 3

# other gates and probes
scripts/dev/yunshu-verify preflight --base REF --cand REF   # CPU only: changed python/ modules with no unit test (runs nothing)
scripts/dev/yunshu-verify gate [--fresh] [--stages LIST] [--priority 0] [--ref REF]   # release gate through gpuq, one job per stage
scripts/dev/yunshu-verify release [--dry-run] [--models focus|all] [--retry-failed] [--waive JOB=REASON --waived-by WHO]   # the release tier as one resumable plan (model sessions + gate serve-27b / soak); --dry-run lists jobs, GPU minutes, memory
scripts/dev/yunshu-verify ab ... [--chunk-min N] [--no-base-reuse] [--base-reuse-h 24]   # N GPU min per invocation (exit 75 = resume with the same command); stored base cells are reused ("base reused from <run>")
scripts/dev/yunshu-verify probe NAME [--cand REF] [--model DIR] [--priority 3]   # one candidate-only probe script as a gpuq job

# results
scripts/dev/yunshu-verify runs [--limit 10]         # recent runs and their verdicts
scripts/dev/yunshu-verify reindex                   # rebuild the sqlite index from the event files

scripts/dev/yunshu-verify manifest                 # every item: id, source file, detail
scripts/dev/yunshu-verify migrate-status [--table] # how many old checks the new system has taken over (the table: row by row)
scripts/dev/yunshu-verify run                      # every in-process cell: the gateway app, no model, no GPU
scripts/dev/yunshu-verify run --only 'files_*' --tier merge
scripts/dev/yunshu-verify run --model qwen2.5-3b-instruct-4bit --device m3   # one server session on the helper Mac
scripts/dev/yunshu-verify run --model gemma-4-e2b-it-4bit --no-lock   # skip the helper's job lock (see Sessions)
scripts/dev/yunshu-verify gpu --model ID [--tier merge] [--timing]   # one model = one gpuq job; waits and stores the results
scripts/dev/yunshu-verify session --model ID --run-id RID   # what m3run and the gpuq job invoke (--events FILE, --skip-done to resume)
scripts/dev/yunshu-verify ab --base REF --cand REF --model ID --suite quick   # candidate against base (see A/B runs)
scripts/dev/yunshu-verify ab-orphans [--resume NAME] (runs whose orchestrator died before a verdict) / ab-status RUN / ab-wait RUN / ab-reprioritize RUN P   # (a suite mixing gspec_* with other stages is submitted as two runs, LABEL and LABEL-spec; a refused submission ends its log with a REJECTED line and exits 2; every run writes resume.json before its first job) follow, wait (exit code = the verdict's: 0 only for PASS; a run that ends without a PASS / FAIL verdict, e.g. an impact skip or every stage dropped, exits 4) or re-queue an A/B run
scripts/dev/yunshu-verify m3sweep [--only KEY,...] [--commit REF] [--dry-run]   # the helper Mac's correctness sweep (see "M3 sweep")
scripts/dev/yunshu-verify train --m3 --branch B1 --branch B2 ...   # merge train, M3 lane: the branches are merged in order into a private worktree (a conflicting one is dropped and named), ONE full unit-suite run on the helper covers the stack instead of one per branch behind the single m3run lock, and a failure drops the first breaking branch (binary search over prefixes, a failing stack is never run twice) and re-runs the rest; ssh drops / stall kills / no pytest summary are INFRA (retried once, never blamed on a branch); without --m3 the same train gates the GPU refequiv set
scripts/dev/yunshu-verify runs                     # recent runs and verdicts
scripts/dev/gpuq ledger --days 7 --causes          # per-day GPU-min by purpose: useful / control / re-measure (exact: an earlier run measured the same arm) / discarded (contended timing) / verdict FAIL / failed / cancelled, and the top 10 causes of lost minutes (= `yunshu-verify costs --ledger 7`, `--causes 7`)
scripts/dev/yunshu-verify reindex                  # rebuild the sqlite index from the event files
```

Subcommands that are internal to a queue job, not for people: `ab-worker` (one A/B round), `cold-ab-worker`.
Every command takes `--help`; `--results DIR` (where given) overrides the result store root.

Exit codes: `run`, `gpu`, `nightly` and `cold-ab` exit 0 only for a green (PASS) run. `session` exits 0 once its session
has run to its `complete` record; its verdict is the ingester's, read from the events. `ab` and `gate` exit with the
verdict's code (see [A/B runs](#ab-runs)). `probe` exits 0 for PASS, 1 for FAIL and 2 for INFRA. `preflight` exits 1 when
a changed module has no test and is not allowed by the allowlist. `coverage` exits 1 on any problem. Usage and tool errors
exit 2.

## Verification tiers

A cell's `cost` field (`python/yunshu_verify/spec.py`) names the cheapest tier that can catch its bug: **T0** a CPU proof, in process, no model
(`cost = 0`); **T1** a tiny architecture checkpoint, a few layers built from the family's own config, run on the CPU or the helper Mac
(`cost = 1`); **T2** the real model on the GPU through gpuq (`cost = 2`, the default for any cell that needs a server). Run the cheapest tier
that can see the bug first; only a T2 result is a statement about a real checkpoint. The ship decision for a change that can move output
is the quality gate below; the refequiv gate (below) covers refactors that claim an identical dispatch trace.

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
categories (speculative, engine, cache, kernels, text-engine, memory), routes, features, console pages and kernels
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
| `playwright` | one browser spec on one project (needs the console's dependencies; without them INFRA) | `spec`, `project` |
| `sdk_case` | calls through the official `openai` / `anthropic` SDKs and checks the parsed result | `sdk`, `step`: `call args expect save join sum error bytes` |
| `reasoning_split` | content / reasoning_content of a thinking model against evidence the server's own parser did not make: the markerless `/v1/completions` text (conservation), the engine's reasoning-token count against the tokenized reasoning, the text before `</think>` (stop oracle), stream == plain, Anthropic thinking blocks and Responses reasoning items | `prompt`, `max_tokens`, `budget` |
| `card_probe` | each flag of the model card against a probe of the capability, both directions (claimed but broken, or working but unclaimed, is FAIL); the evidence is the claimed x measured matrix | `probe`: `name flag contains trait step success` |
| `tool_parse` | tool-call count, finish reason, ids, argument JSON against the schema, no raw markup, stream == plain | `tools`, `case` |
| `identity` | `mode = apc`: a prefix-cache hit and a partial hit equal a cold run token for token, engagement proven by `cached_tokens` against the card's claim; the cold reference is cold in every tier (RAM, warm and SSD are cleared through `POST /v1/yunshu/cache/tiers/clear`, repeated while the write-behind is busy), and a reference that still hits makes the cell INCONCLUSIVE; `mode = concurrent`: n requests together equal their solo runs | `mode`, `n`, `max_tokens` |
| `error_sweep` | every probe is refused with a 400/422 in the API family's error object (a 404 for an unknown model does not count); probes TOML cannot hold are `raw` strings; `served = true` probes are judged by the engine and run on a server only | `path` (or a list), `family`, `probe` |
| `speed` | cold and warm TTFT at several sizes (`ttft`), decode tokens/s (`decode`), concurrent throughput (`concurrent`), and the next turn of a conversation (`followup`: turn 1 cold, then turn 2 must hit the cache the reply left); the first request is a discarded warm-up, a cold request must report `cached_tokens` 0 and a warm one above 0, the noise (half the range over the median) above `max_noise` adds repeats and then makes the cell INCONCLUSIVE; always `timing = true` | `mode` (`ttft` `decode` `concurrent` `followup`), `facts`, `reps`, `n`, `max_tokens`, `min_tokens`, `think_s` (followup: idle time between the turns) |
| `golden` | greedy digests (`mode = digest`) or teacher-forced top-k scores (`mode = logprobs`: mean KL, top-1 agreement, realized-logprob difference) against a golden recorded on an accepted build of the same checkpoint in `$YUNSHU_VERIFY_GOLDEN` (default `<store>/golden`); no golden is INCONCLUSIVE, `--record-golden` records one where none exists (that run is INCONCLUSIVE too) | `mode`, `prompt` / `window`, `k`, `max_kld`, `min_top1` |
| `capmatrix` | the rows of one group of `scripts/dev/capmatrix.json`, run with the matrix's own runner (shared with the competitor comparison); rows the model cannot serve are N/A by their declared feature | `group` |
| `memory_ladder` | requests at a context ladder in the one session: each rung is a reply or the engine's memory refusal (a 5xx, an empty reply or a crash fails); Metal peak and footprint per rung, the logged admission estimate against the measured peak, then idle release, `memory-census` owners (unowned > 1 GiB fails) and a follow-up after idle (the footprint may rise by the allocator pool the request leaves, which the next idle trim must return; anything beyond the pool fails) | `rungs`, `margin`, `unowned_gib`, `idle_slack_gib`, `cache_slack_gib`, `pool_return_gib`, `idle_s` |
| `needle` | retrieval of one shelf's ledger volume from a context of `facts` reference notes (2300 = 32K, 9200 = 128K); `items` shelves per context, each a cold request. Outside an A/B run the cell passes when every item is correct; in an A/B arm the per-item results go to the capture sink | `facts`, `items` |
| `long_ladder` | the long-context ladder in one session, 64K to 1M and the card's declared window: each rung is sized with the served model's own token count; a nonce-prefixed cold request must report `cached_tokens` 0 and the repeat must hit the cache the card claims; the recall is the shelf's ledger volume; the rung is a reply or the engine's memory refusal (a 5xx, an empty reply, a crash or a client timeout fails it). Per rung: TTFT cold and warm, decode rate with its noise over the two samples, Metal peak and footprint; then idle release and the owner census. A rung above the card's window is N/A with the window named | `rungs`, `decode_tokens`, `idle_s`, `unowned_gib`, `idle_slack_gib`, `timeout_base_s`, `timeout_per_ktok_s` |
| `soak` | sustained mixed load for `minutes` (default 10): concurrent streamed chats of four prompt sizes (about 1K to 32K tokens), client cancels and follow-up turns. Judged on zero 5xx, complete replies or clean refusals only, the p99 TTFT of each size class against its own first minute (`ttft_factor`), one answer after the load, and memory after idle against the start (active, footprint, allocator cache, and the census of holders with no Python owner). Too few samples, or no cancel or follow-up, is INCONCLUSIVE | `minutes`, `concurrency`, `first_s`, `ttft_factor`, `cancel_p`, `followup_p`, `idle_s` |
| `agent_session` | a scripted tool-using session through the OpenAI chat API, ported from the Read scenario of `scripts/research/covaudit_session.py`: each tool call must parse and name the expected file, the final reply must recall every needle, and with a claimed prefix cache each request after the first reports `cached_tokens` of at least 85 % of the previous prompt, across an idle gap (`gap_s`). The SIGTERM restart half of that script is not in this cell | `files`, `file_tokens`, `gap_s`, `rules` |
| `agent_eval` | GENERATED multi-turn tool tasks judged fail closed (F18 `mode = "tasks"`: price lookup, two lookups plus `add`, file read; F19 `mode = "chains"`: `lookup` chains of `depths` where each key comes from the previous result, `pad_tokens` of filler per result). Seeded, so every model gets the same tasks and tool results. Reports task pass rate (a task that errors stays in the denominator), valid tool-call rate against the declared schema, leaked tool markup, out-of-order chain calls, streamed TTFT median / p95, prompt / cached tokens and the cached share of the previous prompt (judged when the card claims a prefix cache). A cell with `YUNSHU_KV_PRECISION=int8` in its `env` (`agent_eval_chains_kv8`) is a separate cell with `@kv8` metric names, never merged with the lossless numbers | `mode`, `tasks`, `depths`, `chains_per_depth`, `pad_tokens`, `min_pass`, `min_valid`, `seed` |
| `probe` | deterministic engine counters of a few short cold decodes, read from the server's own log: tokens per round with the acceptance histogram, nodes per round, rounds, ms per round, joined with the client's decode rate and TTFT. A log with no counter line is not a cell error: the evidence says `no_counters` and the A/B stage decides | `prompts` (`{name, text \| facts}`), `max_tokens` |
| `round_profile` | candidate only, diagnostic: the round driver's own profile of a long greedy decode, read from the server log (GPU idle and host time per round and segment, or synchronized per-stage sums). PASS means complete evidence, never a speed or identity win; a log without the records is FAIL | `facts`, `max_tokens` |
| `modality` | the non-chat engines on small checkpoints: embeddings (paraphrase nearer than unrelated, batch == single, base64, `dimensions` as an L2-normalized prefix, an oversize dimension is a 4xx), score/classify, rerank order, TTS (a real WAV whose length grows with the text), ASR (words of audio spoken by the OS `say` voice, English and Chinese), OCR (text drawn with PIL) | `mode` (`embeddings scoring rerank tts asr ocr`), `phrase`, `expect`, `locale` |
| `chat_contract` | gateway contracts of a chat model: token accounting against the server's own tokenizer and streamed usage, `n` choices, JSON mode; a model that cannot stop thinking gets a larger token budget | `mode` (`usage n_choices json_mode`) |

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

### Hermetic server environment

A verification server never inherits the caller's Yunshu configuration (`python/yunshu_verify/hermetic.py`). The rule is built in three places:

* **Dropped variables.** `hermetic.DROP_PREFIXES = ("ANTHROPIC_", "OPENAI_", "CLAUDE", "CODEX", "YUNSHU_")` (`hermetic.py:22`). Every
  name with one of these prefixes is removed from the inherited environment before the process is built.
* **Server process** (`class Server`, `python/yunshu_verify/target.py:211`). The environment is the inherited variables minus
  `DROP_PREFIXES`, then `HOME` (a caller-owned home if one is passed, else a throwaway `verify-server-*` directory removed on stop),
  `NO_PROXY=127.0.0.1` and `HF_HUB_OFFLINE=1`, then the cell's own `env`. Only the cell's `YUNSHU_*` keys become `--set` arguments;
  any other cell key goes to the process environment. Without `--models-dir` or a stand-in `argv`, `YUNSHU_MODELS_DIR` is set to the
  model's library root, because the drafter auto-detect searches it and the empty HOME has none. `HF_HOME` is not pinned here: it
  is inherited only if the caller set it, so a model in the default cache needs `HF_HOME` in the cell `env`.
* **Refequiv workers** (`python/yunshu_verify/refequiv/runner.py:58`). `hermetic.scrub(declared)` builds the environment: the same
  drop, a fresh HOME, `HF_HOME` pinned to the caller's real cache (or `~/.cache/huggingface`), `HF_HUB_OFFLINE=1`,
  `NO_PROXY=127.0.0.1`, then only the declared entries. The declared set always includes `hermetic.APC_DISK_OFF`
  (the current APC disk setting and its pre-rename spelling, which `hermetic.py` builds from parts) so the disk tier is off under both spellings of the renamed setting.
* **Tree preflight** (`preflight_tree`, `target.py:126`). Drops `DROP_PREFIXES` and sets `PYTHONPATH` to the tree. It does not
  replace `HOME`; it only checks that each package resolves inside the tree.

Two checks then fail closed. After a server is ready, `target.py:403` reads `/v1/yunshu/config` and raises if any setting's
source is `file` or `env` and the cell did not declare it. The refequiv runner runs the same check on the settings its workers
report (`refequiv/runner.py:92`). The non-default settings that remain are recorded in the verdict (`hermetic.non_default`).

## M3 sweep

`yunshu-verify m3sweep` is the helper Mac's correctness sweep (the `m3sweep` check of the release checklist). It runs the
fourteen keys of the retired `scripts/dev/m3sweep` (`PLAN` in `python/yunshu_verify/m3sweep.py`), each one job of
`scripts/research/m3sweep_jobs.py` with the same argv (`tests/unit/test_verify_m3sweep.py` pins it): `env`, `wire-q25-3b`,
`wire-q35-08b`, `wire-q35-9b`, `routes`, `omni-gemma`, `routes-speech`, `routes-ocr`, `routes-image`, `routes-embed`,
`routes-embed2`, `agent-q35-2b`, `agent-q25-3b` and `units`. `--only` takes keys (comma list or repeated). `--commit REF`
(default HEAD) sweeps a clean detached worktree of that commit.

* **The lane.** Each key is one `scripts/dev/m3run --committed` session (the helper's lock, its stall guard, its checkout of
  the commit). The helper side runs `python -m yunshu_verify.m3sweep worker --key KEY`, which runs the job in its own process
  group under the key's time limit and prints one `VERIFY-M3SWEEP` record: the exit code, the job's output, and the device m3run
  set. Checkpoints are synced by m3run and refused up front unless they are on the helper's allowlist (the same list as the
  retired queue's; a test keeps them equal).
* **Judgement, fail closed.** PASS needs exactly one record, a job exit of 0, a complete output with `pass` true, and the
  device m3. A missing record, a nonzero exit, an incomplete or failed output, or a device other than m3 is FAIL. A stall
  (m3run 124), a dropped ssh (255) or the job's time limit is INFRA. Route coverage (every served route has a passing check in
  one of the six routes keys) is judged only when the run includes all six; a partial run says nothing about it.
* **Not carried over.** No queue priority, label or memory admission (the lane has none; the M3 holds one small model at a time),
  and no `--collect` (a run is synchronous). The M3 is portability and correctness evidence only: no tok/s, no timing verdict.
* **Where it goes.** `<build>/<sha7>-<time>/verdict.json` (`verdict`, `sha`, `jobs` with each key's `status` and `problems`,
  `known_gaps`, `env_versions`, `note`) and the per-key outputs beside it. The result store gets a run of tier `m3`, one cell per
  key as `m3sweep:<key>` (`route-coverage` for the cross-key check), and the coverage rows.
* **Parity.** Each key's row in `parity.toml` is `command` (`yunshu-verify m3sweep --only KEY`): the same job, the same judgement,
  run on the helper through m3run instead of the retired queue. `--dry-run` prints every key's local argv and checkpoints.

## Result store

Results only; no server logs or raw captures are kept. The default root is `verify-results` under the build root (`$YV_BUILD_ROOT`);
`YUNSHU_VERIFY_RESULTS` (or `--results`) overrides it, and the same variable is how the engine's console finds the
store. `runs/<run_id>/events.jsonl` is append-only and is the source of truth; `index.sqlite` holds the tables `runs`,
`sessions`, `cells`, `metrics`, `coverage` and `baselines` and can be rebuilt from the event files (`reindex`). The
schema is `python/yunshu_verify/store/schema.py`. Every run records the worst status of each manifest item's cells
(`NOT_RUN` when none ran), stored compactly: one content-hashed default set per run (kept once in `coverage_sets/`) plus
rows only for the items whose status differs from it. Readers go through `yunshu_common/coverage_view.py` (the `/qa/coverage`
routes too); an old-format store folds itself when opened and is vacuumed (a real store went from 488 to 106 MB with the
same per-item status for all 1097 runs).

The engine serves the store read-only for the console's Verification tab (`#/qa`, under Diagnostics). Every route needs
`admin`; with `YUNSHU_VERIFY_RESULTS` unset each answers 404 and names the setting, and an empty directory answers 404 too.
A malformed query is a 400 through the gateway's validation handler (the router alone would say 422).

| Route | Answers |
|---|---|
| `GET /v1/yunshu/qa/runs?tier=&commit=&limit=` | recent runs, newest first, with the cell counts per status |
| `GET /v1/yunshu/qa/runs/{run_id}` | one run: counts per status, its sessions |
| `GET /v1/yunshu/qa/runs/{run_id}/cells?status=` | its cells with reasons and the `probes_json` summary |
| `GET /v1/yunshu/qa/runs/{run_id}/sessions` | its server sessions (load seconds, loads) |
| `GET /v1/yunshu/qa/coverage` | the latest known status per manifest item over the last 30 runs |
| `GET /v1/yunshu/qa/coverage/trend?runs=` | per recent run, oldest first: item counts by status (default 20 runs) |
| `GET /v1/yunshu/qa/ab/{run_id}` | an A/B run (tier `ab`): candidate, base, suite, label, GPU seconds, loads, the comparison per stage and the arm cells |
| `GET /v1/yunshu/qa/trend?cell=&metric=&model=&ctx=&limit=` | one metric over the recent runs: commit, time, value, noise, samples |
| `GET /v1/yunshu/qa/trends` | every (cell, metric, model) series with its recent values (feeds the trend picker) |

The A/B route answers 404 for an unknown run and for a run that is not tier `ab`. The index does not keep the run event's
`base_sha`, `label` and `suite`, so that route reads them from the one run's `events.jsonl` (read-only; only run ids the
index already knows are opened); a run whose event file is gone shows the base as not recorded. Its comparison rows are the
`ab:<stage>` cells' metrics `<metric>.delta_pct` and `<metric>.noise_pct` with their context length; its arm cells are the
per-arm cells, variant `<arm>.r<round>`. A trend point is one (run, context length): a run that recorded a metric more than
once gives the mean of those values and `samples` says how many there were.

The console page shows, for the selected run: its verdict and cells (failing cells with reasons, then the receipts: every
cell with its reasons and the probe summary collapsed); for an `ab` run the A/B comparison and arm cells; the trend chart
of a picked series (an inline SVG line, with a context-length picker when the metric has several); and the coverage
table and the green share over the recent runs. Nothing on the page writes to the store.

## GPU sessions

`yunshu-verify gpu --model ID` queues one gpuq job for the model (priority 3 by default): one server load, every server
cell of that model, events appended to a file the job owns and ending with a `complete` record. A job that ends without it
(killed, preempted, timed out) is queued once more and resumes at the first unfinished cell, costing one more load; a session
that still does not complete leaves its cells `NOT_RUN` and the session `INFRA`. A server whose model fails to load fails
the session at once with the health route's reason. `--timing` queues with `--quiet`, and a job gpuq latched as contended
turns the PASS of every `timing = true` cell into `INCONCLUSIVE`. The measured GPU seconds (wall time minus paused time) are
stored on the session and the run; a session over its estimate x 1.5 records `budget_drift_s`, and one over its tier's GPU
cap (quick 20, merge 45, release 150, nightly 120, bringup 25 minutes) makes a passing run `INCONCLUSIVE`. Cells that need
different restart-class settings cannot share one job, so the command refuses them. The job runs from a frozen checkout of
HEAD under a `snapshots` directory under the build root (uncommitted changes are not in it, and the command says so), and the
server it starts must import exactly that tree or the session fails before loading. The `bringup` tier runs every cell that
needs a served model (and, with `--record-golden`, records the goldens of a new model). `yunshu-verify nightly` queues the
nightly tier for the catalog models marked `nightly = true`, at priority -1 (preempted by normal work), inside `--budget-min`
(default 120): a model whose estimate would pass the budget is skipped and named; `--dry-run` prints the plan only.
The nightly section below covers the rotation, the scheduler and the report.

Cells read the served model's card and judge by it, so one cell serves every catalog model: a trait the model lacks
(`requires`, or `trait` on a probe or case) is N/A or skipped with the trait named; `!trait` requires its absence (a chat model must refuse speech). `parity.toml` is the migration table of the
old route checks and the family check: `map` rows count as migrated (all assertions are in the named cells), `partial` rows
list the gap, `later` rows say what they wait for. `unit` rows name a test function that must exist, and `command` rows
name a `yunshu-verify` subcommand that must exist.

Two more grades cover checks that live outside the cells. `unit` (`tests = ["tests/unit/test_x.py::test_name"]`) says a named
unit test asserts everything the old check asserted, for checks that need no model; the guard fails when the named function
does not exist, so a renamed test cannot keep a migrated row green. `command` (`command = "yunshu-verify <subcommand> ..."`) says a
`yunshu-verify` command is the replacement; the guard fails when the subcommand does not exist. A row is only `unit` when the
test would fail on the old check's bad input: a test that cannot fail is not a migration, so a partly covered check stays `partial`.

## Nightly

The nightly tier runs the catalog models marked `nightly = true`, each as one gpuq job at priority -1 (preempted by normal
work; it starts only when serving is idle), one model after another. `--day` picks the rotation:

- `--day auto` runs today's weekday. A model with `nightly_days = ["mon", ...]` in `catalog/models.toml` runs only on those
  days; a nightly model with no `nightly_days` runs every night. `--day all` (the default for a manual run) ignores the days.
- The rotation (DESIGN §6.2): Monday the 27B full option sweep (`qwen3.8-27b-oq4e-mtp`, 39 min estimated); Tuesday
  Flash-Next; Wednesday DeepSeek-V4-Flash; Thursday GLM-5.3; Friday Qwen3-Omni-30B plus ASR, TTS, OCR and image
  (`glm-ocr-bf16`, `z-image-turbo-mflux-4bit`); Saturday and Sunday the small families (Qwen3.5 9B, 2B and 0.8B on Saturday,
  Qwen2.5-3B, Gemma-4 E4B and E2B on Sunday, about 38 min each, so one night stays inside the 120-minute budget).
- The budget applies per night: a model whose estimate would pass `--budget-min` is skipped and named, never half-run.
- The 27B estimate is kept under 40 minutes by `memory_ladder` leaving the nightly tier (it runs on quick, merge, release
  and bringup). The 128K ladder of the DESIGN table is not a nightly cell yet: the A/B long-context cells (`ab_memory_long`)
  run only under `yunshu-verify ab`.

Scheduler: `scripts/dev/verify-nightly-install` renders `scripts/dev/launchd/com.yunshu.verify-nightly.plist.template` with
this checkout's path and prints the `launchctl` commands. Nothing is copied or loaded without `--apply`; `--uninstall` removes
the job. The job runs `scripts/dev/yunshu-verify nightly --day auto --priority -1` at 02:30 local time, with its output in
`$YUNSHU_VERIFY_RESULTS/nightly.log`. The external disk must be mounted at 02:30 or the job cannot open
its log. The report is a separate command: the scheduler does not run `nightly --report`.

Report: `yunshu-verify nightly --report` reads the result store's finished runs with tier `nightly`. For each model it compares
the latest run with the one before it, cell by cell (`cells` by run, cell and variant), and prints the commits between the two
runs' `commit_sha`. A cell that was PASS and is now FAIL or INFRA is a regression and the command exits 1. A PASS that now reads
INCONCLUSIVE, NOT_RUN or is missing is printed as `weakened` and does not change the exit code. A store with no finished nightly
run prints `NOT_RUN` and exits 1: nothing measured is not a pass. A model with one nightly run has nothing to compare yet.

## A/B runs

`yunshu-verify ab` is the merge-decision tool: it measures a candidate against a base on one model and ends in one verdict.

**Absolute floors next to the percent interval.** A time metric whose median moved by less than 0.5 ms (`ABS_FLOOR_MS`, timer granularity) is never a regression. A warm TTFT (`ttft_warm`, a few tens of ms: 27B at 8K is 13 ms server-side, 6-8 ms of it the CPU cache lookup) also judges against `WARM_FLOOR_MS` = 8 ms: a cell whose whole interval half-width is under it is `ok` (it cannot show more than level noise) instead of waiting for its pair cap, and sampling stops once the interval is narrower than it; a decided percent regression or improvement still wins, so a tight 3 ms shift on a 40 ms warm TTFT is a regression. The number is the measured noise of the shared-nonce A/As of one commit on both arms (warm@8k levels moved 17 -> 27 ms, one arm 7 ms above the other for ten blocks, MDE 34 % = 7.8 ms; warm@1k +-0.5 ms). A 10 ms warm regression is still one.

```sh
scripts/dev/yunshu-verify ab --base REF --cand REF --model ID --suite quick --label NAME [--priority 3] [--detach]
```

* **Arms.** `--base` and `--cand` take a git ref (a commit gets a pinned worktree under
  a `trees` directory under the build root) or a checkout directory (used as it is; its uncommitted changes are hashed
  into the arm's key). The base must be an ancestor of the candidate unless `--base-not-ancestor-ok` is passed.
  `--model` is a catalog id or a checkpoint directory. The harness always runs from a frozen copy of this checkout's HEAD
  (`--no-snapshot` runs it from the checkout instead); only the server's tree differs per arm.
* **Own-venv arms.** An arm whose checkout holds `.verify-own-venv` and a `.venv/bin/python` runs its server (and its
  quality job) on that interpreter: a dependency-upgrade A/B. Its key carries a fingerprint of the venv's wheel receipts,
  so a rebuilt wheel never reuses another build's verdict. (`.yv-own-venv` is accepted as the old marker.) Arms without the
  marker use the harness's interpreter.
* **Rounds.** One gpuq job is one round: the arms' servers load one after the other inside it (base, candidate, then the
  candidate with `YUNSHU_DRAFT=off` while its speculation is engaged), the order alternating every round, so a round
  is paired in time. Captures (greedy digests, teacher-forced scores) are deterministic and are taken in round 0 only;
  every round measures the speed cells. `--reps` sets the number of rounds (default 4, minimum 4). A round whose job was CPU-contended
  or paused is not a measurement: its timing cells are rerun (at most twice), and a round still rejected makes the speed
  stage INCONCLUSIVE. A job that ends without its `complete` record is rerun whole.
* **Environment.** `--env K=V` applies to both arms, `--cand-env` to the candidate only, `--base-env` to the base; these
  are restart-class settings and are parsed by each arm's own settings registry on the CPU first.
* **Suites** (`yunshu-verify ab --help` lists them):

  | Suite | Stages |
  |---|---|
  | `quick` (`--quick`) | smoke, probe, identity, apc, kld, speed |
  | `decode` | smoke, probe, identity, apc, speed |
  | `prefill`, `scheduler` | smoke, identity, apc, kld, speed |
  | `tiny` | smoke, identity, apc, speed, memory (a dry run of the tool on a small model) |
  | `memory` | smoke, identity, memory |
  | `full` | smoke, identity, apc, quality, kld, speed, memory |
  | `long` | identity, apc, speed_long, memory_long, longqa, conc |
  | `long-gate` | identity, apc, conc |
  | `long-speed` | speed_long |
  | `zh` | identity, speed (Chinese prompts are in the identity set) |
  | `console-identity` | identity, apc |
  | `probe` | probe |
  | `quality` / `quality-think` | quality (MMLU-Pro, 200 items; `quality-think` 300 items with 16K-token thinking replies) |
  | `kld` / `kld-ref` / `kld-decode` | kld / kld_ref / kld_ref_decode |
  | `round_profile` | round_profile (candidate only) |

The long trend run (base against candidate at 32K / 128K on 27B and Flash-Next) is `python -m yunshu_verify.longtrend plan|run --base <ref>`: it wraps `ab --suite long-speed` with base reuse on, `--chunk-min` (default 120, resume with the same command), memory declared from the peaks of earlier jobs of the same shape (`jobest.measured_mem_gb`: earlier runs declared 70 GB and held 83-91 GB), a merged stage list (`ttft-long` is a cell of `long-speed` and never runs twice) and the planned GPU minutes per model printed first.

  A comma list of stages, such as `--suite identity,speed`, runs those stages in the canonical order. A name that is an old
  `yv` stage this tool does not port is refused (exit 2), never skipped.

* **Stages** (run in this order: `smoke probe identity apc quality kld kld_ref kld_ref_decode speed speed_long conc memory memory_long longqa round_profile`):

  | Stage | What it does | Passes when |
  |---|---|---|
  | `smoke` | both arms serve and answer a short greeting. `--engaged log:REGEX` (a line in the candidate's server log) or `spec:MODE` (the candidate's speculative mode, read from the engine's runner line) proves the candidate path ran | the arms answer and every `--engaged` check matched |
  | `probe` | a few short cold greedy decodes per arm (`ab_probe`). The engine's per-request round counters (tokens per round with the acceptance histogram, nodes per round, rounds) must match between arms; ms per round and tok/s are compared within `--probe-ms-tol` (default 3 %) | counters match and the timings are within tolerance. An arm that prints no counters is INCONCLUSIVE when the suite runs `speed` (which decides), otherwise FAIL |
  | `identity` | greedy digests of eight prompts (arithmetic, code, prose, two Chinese prompts, 1K, 2K and 8K of reference notes; the 2K and 8K ones also run a follow-up turn), covering text, reasoning, tool calls, finish reason and token count. The candidate with drafting off (`candoff`) must equal the candidate with it on, unless `--no-spec-off` | base and candidate digests and prompt-token counts are equal; spec on == off bit for bit; the engine's log says `draft=off` for the off arm |
  | `apc` | the warm request (served from the prefix cache) equals the cold one and reports `cached_tokens > 0` (the `apc_hit_equals_cold` cell) | hit equals miss |
  | `quality` | paired MMLU-Pro through `scripts/research/accuracy/paired_eval.py`, one gpuq job per arm and round (up to six rounds) until both arms scored every item; each arm uses its own interpreter (or the `PAIRED_PY` environment) and the stage refuses before queueing when that interpreter lacks the tree's dependencies. Release suites only | every item scored in both arms and the net difference in correct answers within the stage's bound of one (`--mmlu-n`, `--quality-thinking`). A larger gap is triaged under the accuracy rule: a handful of near-tie flips in both directions with no broken output and identity holding is random and passes; a systematic drop or a broken output (truncation, garbage, repetition) is a bug to fix |
  | `kld` | teacher-forced top-k logprobs of five short windows (`ab_kld`, `golden` mode `logprobs`) on base and candidate | KL and top-1 agreement within the cell's bounds (`max_kld`, `min_top1`); a real difference is reported |
  | `kld_ref` / `kld_ref_decode` | fp32-reference captures through `scripts/kldcap` (the base tree with dense fp32 attention) over the 15-window corpus of 8K and 32K real documents: `kld_ref` scores the prefill path, `kld_ref_decode` the decode path (T=1 steps through the served decode kernels). Captures are cached under `$YV_KLD_CACHE` per engine source, model, environment and corpus | PASS when `KLD(ref\|\|cand) <= KLD(ref\|\|base) x 1.1 + eps` and the candidate's top-1 agreement with the reference is not lower than the base's beyond the noise (`scripts/kldcap/noise.json`: eps 0.002, top-1 noise 0.001). An incomplete window fails. The prefill reference applies to the Qwen3.5 and Qwen4 model types only, and the decode reference to any model: elsewhere the stage is N/A, INCONCLUSIVE (`--arith-change-ok` makes it FAIL) |
  | `speed` | paired resident servers in one gpuq job (`pairedspeed.py`, no arm-session cells): cold, warm and prefix-hit (cached prefix plus a fresh tail, from 3072 tokens up) TTFT at the `--ctx` sizes (default 1024 and 8192 tokens), decode on three prompts (prose, code, Chinese), and recorded agent request bodies when present. Judged on the paired per-round deltas: a regression is worse than `max(--speed-tol, noise)` (default 2 %) with all but one round agreeing (and 5 ms for a time metric); regressions are confirmed with two more rounds and robust statistics; a metric whose noise is above 5 % makes the stage INCONCLUSIVE | no metric regresses; a regression or a noisy stage is FAIL or INCONCLUSIVE as above |
  | `speed_long` | arm sessions on 32K and 128K prompts (`ab_speed_ttft_long`, `ab_speed_decode_long`, `ab_speed_followup_long`): TTFT, a 2048-token decode, and a follow-up after a 12 s pause | the same rules as `speed` |
  | `conc` | one reference stream and N simultaneous streams (`--conc-streams`, default 1,2), each decoding from a warm 8K-token prompt on paired resident servers; per-stream tokens per second | regression beyond 5 % (`tol`) fails |
  | `memory` | a context ladder of 8K and 32K (`ab_memory`): Metal peak, footprint and idle excess per rung | the candidate may use at most 3 % + 0.25 GiB more than the base on each metric |
  | `memory_long` | the same at 32K and 128K (`ab_memory_long`) | the same rule as `memory` |
  | `longqa` | needle retrieval (`ab_needle`): four shelves at 32K and four at 128K, each a cold request | net difference in correct items within the stage's bound of one of the base, and no missing item (a larger gap is triaged under the same accuracy rule as `quality`) |
  | `round_profile` | candidate only and diagnostic: two candidate arms with the Metal trace interposer, one in gaps mode and one in stages mode, through `ab_round_profile` | the evidence is complete. It is not a speed or identity verdict |

  An arm's stage that reports nothing usable is `INFRA`; a stage that cannot decide is `INCONCLUSIVE`. Both are
  reported with their numbers.

* **Exit codes.** `0` PASS, `1` FAIL, `2` INFRA_ERROR (the tool, git, the queue, a missing arm, a parameter the tool
  refuses; or a stage that did not run), `3` INCONCLUSIVE, `4` no verdict (nothing to run), `5` CANCELLED (the operator cancelled a job in gpuq: no verdict, not an
  infrastructure failure, never resubmitted). An INFRA_ERROR always names its cause. Any stage with INFRA makes the run INFRA_ERROR, never a
  regression. `ab-wait` returns the same codes.
* **Lossless commits and the refequiv gate.** `ab` runs the refequiv gate first (and skips the speed pairs when the dispatch traces
  and host time match) when every engine-touching non-merge commit of `base..cand` declares itself lossless: a `Lossless: yes`
  trailer or a `refactor` subject (`Lossless: no` overrides). One undeclared engine commit means the gate is not the default and
  `ab` prints why. `scripts/dev/commit_lossless_check.py <msg-file>` is the commit-msg check that requires the trailer on a commit that
  touches engine code; the maintainer hooks dir (`.git/hooks-lead/commit-msg`, `core.hooksPath` of the checkout and every worktree) runs it, so
  every engine commit says `Lossless: yes` (same tokens and dispatch) or `Lossless: no`; docs, tests, scripts and verify-tool commits need
  nothing. Both gates run at the A/B's priority, print the queue state every 5 minutes while they wait, and declare a
  timeout learned from the model's finished refequiv jobs (p95 x 1.5 + 3 min).
* **Session jobs.** `yunshu-verify session` (the GPU queue job) writes its closing record first, then exits 0 (all cells green),
  1 (a cell FAILed), 4 (a cell INCONCLUSIVE) or 3 (a cell never ran), so the queue views never show a non-green session as done.
* **Repeat loops.** `scripts/dev/m3run --repeat N -- CMD` runs N real helper runs (the result cache is forced off) and ends with
  `REPEAT N runs: a passed, b failed, c invalid`; a cached replay is invalid and never a repeat.
* **Flags** (`yunshu-verify ab --help` is the authority):

  | Flag | Meaning |
  |---|---|
  | `--base REF\|DIR`, `--cand REF\|DIR`, `--model ID\|DIR` | required: the two arms and the model |
  | `--suite NAME\|LIST`, `--quick` | a suite or a comma list of stages (`--quick` is `--suite quick`) |
  | `--label NAME` | required: names the run directory; reusing a label with other parameters is refused |
  | `--env K=V`, `--cand-env K=V`, `--base-env K=V` | server settings: both arms, the candidate, the base |
  | `--reps N`, `--speed-tol PCT`, `--ctx T1,T2,...` | speed rounds (default 4, minimum 4), regression tolerance (default 2 %), TTFT sizes in tokens (about 14.6 tokens per fact); the default is 1024,8192,32768 |
  | `--short` | the cheaper short-only speed plan (1K and 8K, no 32K cells). The stage numbers carry `short_only` and the verdict line says "SHORT-ONLY: no 32K+ cell, says nothing about long contexts"; an explicit `--ctx` without a 32K+ size is labelled the same way |
  | `--probe-ms-tol PCT` | probe timing tolerance (default 3 %) |
  | `--engaged SPEC` (repeatable) | smoke must see the candidate path: `log:REGEX` or `spec:MODE` (`field:` is refused) |
  | `--engaged-na REASON` | the change is not behind an engaged path (a kernel on every path, a scheduler). A suite with a timing stage (`speed`, `speed_long`, `speed_ttft_long`, `gspec_speed`, `conc`, `round_profile`) must give `--engaged`, or change files that name exactly one speculative mode (a `dflash` / `mtp` / `ngram` / `draftlm` file of `python/yunshu_engine` derives `spec:<mode>`), or this reason: otherwise it is refused at submit ("feature not engaged check missing"). `smoke` is added to such a suite and the candidate's engagement is checked after the first arm session: a path that did not run ends the run as FAIL ("feature not engaged") before any timing round or paired-speed job. An A/A is exempt |
  | `--engaged-stage speed\|conc` | judge the `--engaged log:REGEX` items on that stage's own candidate server logs (`<run>_<stage>_cand_N.log`) instead of the round-0 smoke log. A multi-row feature (stacked layers print only when two rows run together) never shows in the single-row smoke capture; fails closed when the stage is not in the suite (refused at submit) or left no candidate log |
  | `--mmlu-n N`, `--quality-thinking` | quality: item count (200; 300 for `quality-thinking`) and thinking-mode replies of 16K tokens |
  | `--no-spec-off` | skip the candidate's drafting-off arm (identity then compares base and candidate only) |
  | `--followup-drift-ok` | turn-2 digests may differ when the token counts are equal (the follow-up resumes from the reply's decode KV); spec on/off stays strict |
  | `--input-change-ok` | prompts whose token count differs between base and candidate (a deliberate tokenization change) are listed instead of failing identity |
  | `--arith-change-ok` | base and candidate digests may differ (a kernel that changes arithmetic); the run then requires `kld_ref` and `kld_ref_decode` to pass |
  | `--spec-mode-change-ok` | base and candidate engage different speculative modes on purpose: candidate spec on == off is still checked, base vs candidate digests are skipped |
  | `--base-not-ancestor-ok` | run although the base has commits the candidate lacks |
  | `--priority P` (default 3) | gpuq priority of the rounds |
  | `--budget-min M` | stop queueing rounds after M GPU minutes; the verdict is then INCONCLUSIVE |
  | `--detach` | return at once (the run goes on in the background, its log in the run directory); follow with `ab-status` and `ab-wait` |
  | `--models-dir DIR`, `--results DIR`, `--no-snapshot` | checkpoint directory, result store root, run the harness from this checkout |

* **Labels.** `--label` names the run directory and the gpuq jobs. Each gpuq job is `ab-<short>-<key>` (`abplan.job_label`):
  `<short>` is the label itself when it is 30 characters or fewer; a longer label keeps its first 21 characters, then `-`, then
  the first 8 hex digits of the SHA-1 of the whole label. Two labels that share their first 30 characters therefore get different
  gpuq labels (`tests/unit/test_verify_ab_submit.py::test_labels_sharing_thirty_characters_get_distinct_gpuq_labels`), and a
  resubmission of the same label maps to the same job. Reusing a label with other parameters (base, cand, env, suite, model, reps)
  is refused (`abrun.py:781`); gpuq itself refuses a second active job with the same label (`scripts/dev/gpuq.py:299`).
* **State and results.** `<store>/ab/<label>-<candidate key, first 21 characters>/` holds `state.json`, the event files,
  `verdict.json` and `verdict.md` (a Chinese summary and an English PERF_TREND block), and `ab.log` for a detached run.
  A run that ends without a PASS / FAIL verdict prints `NO VERDICT: <reason>` and exits 4.
  A submission the CLI refuses (no `--suite` or `--quick`, fewer than 2 paired reps, another parameter set under the same
  label, an underpowered cell plan) submits nothing to gpuq, prints the reason, ends its output (and a detached run's `ab.log`)
  with a `REJECTED: nothing was submitted to gpuq (...)` line and exits 2; `ab-status` and `ab-wait` read that line as a
  refusal, not as a run still in progress.
  A suite that mixes the speculation stages (`gspec_identity`, `gspec_speed`; they arm the drafter and run alone) with other
  stages is submitted as two runs, `<label>` (the other stages) and `<label>-spec` (the spec stages), each with its own
  verdict; both names are printed and the exit code is the first non-zero. `--arith-change-ok` adds `kld_ref` only to a run
  that has non-spec stages.
  Every run writes `resume.json` (the full arguments, each arm pinned to its commit) in its run directory before the first
  job is submitted. A detached orchestrator runs in its own session, ignores SIGHUP and has no stdin, so the launching shell
  or agent exiting does not stop it. When one dies anyway, `ab-orphans` lists the runs under `<store>/ab/` that have no
  verdict, a dead orchestrator pid and unfinished jobs (their gpuq jobs may still be queued or running), with the
  unfinished-job count; it exits 1 when there are any. `ab-orphans --resume NAME` relaunches the named run from its
  `resume.json` (a run without one prints "retype the original command").
  When base and candidate resolve to the same git tree (the same commit, or different commits with identical content), the
  prefill-proxy `refequiv` step is skipped with `refequiv skipped: same tree (the arms differ by environment only)`: an
  environment-only A/B queues no dispatch-trace GPU job; the speed stages still run.
  The nightly housekeeping appends a compact `docs/reports/PERF_TREND.md` entry for each merged A/B run that has a measured
  speed or concurrency verdict (once per run, 14 days back): date, model, label, base -> candidate, merged commit, a
  base / candidate / delta / noise table of the cells that moved beyond noise (the three largest moves for a flat run) and
  a count of the rest. Infra errors, not-run / inconclusive / underpowered stages, harness stops (no decode rate, missing
  TTFT, no spec counters), drift stages and probe- or identity-only failures are skipped.
  Rerunning the same command re-attaches to a live job and reuses finished rounds; other parameters under the same label
  are refused. The result store gets a run of tier `ab` (arm cells as variants `<arm>.r<round>`, the comparisons as cells
  `ab:<stage>`, GPU seconds and loads as `ab:budget`), so the console's Verification tab lists A/B runs.
* **Cold references.** A speed cell in a session is a stand-in for a fresh process's first request only if the two agree.
  `yunshu-verify cold-ab --model ID` measures that as one GPU-queue job: three fresh servers, each timing one prompt as the
  process's first request, after an unrelated request and a clear of every cache tier (session-cold), and behind a new
  nonce prefix (nonce-cold). Verdict: the median session and nonce TTFT within `max(5 %, half the spread of the process
  samples)` of the process median, no cached tokens, identical greedy tokens. On 27B oQ4e-mtp (2026-11-15, 3.4K-token
  prompt) the process TTFT was 4.51 s, session 4.41 s, nonce 4.48 s (band 0.23 s) with identical tokens, so the speed cells
  run inside the one session. One prompt size and one model were measured; re-run it for another family before trusting a
  speed cell there.

## Refactor equivalence (`refequiv`)

A lossless refactor changes how the engine is written, not what it computes, so it is judged below the speed pairs: first by
what the GPU is asked to do, then by what the host spends asking.

```bash
yunshu-verify refequiv --base 75b35eade --cand fa794931f --model qwen3.8-27b-oq4e-mtp   # modes: mtp (+ dflash when the model has the trait)
```

One gpuq job starts a worker per tree (the real engine on the real checkpoint, under the Metal interposer
`libmetalrt_trace6.dylib`, source `scripts/research/metalrt_trace.mm`). The worker hooks `RoundDriver._decode_step` and
`_prefill_step` from outside, so a base tree needs no engine change.

1. `dispatch_trace_equal`: the ordered Metal dispatches of one decode round and one prefill span (pipeline name, grid, threadgroup,
   binding count). PASS only when both sequences are identical. A difference reports the first differing dispatch with its
   neighbours and the per-pipeline count surplus on each side.
2. `host_overhead_per_round`: the host CPU time (the MLX thread's `thread_time`, so GPU wait is excluded) of the same decode steps on
   both trees, the two engines alternating ABAB, per-rep medians paired. It reports the median difference in microseconds with a
   bootstrap CI. The threshold below which a difference is ignored comes from the same run: the base-vs-base spread of
   alternate reps (2x its CI half-width, never below 20 us). The exact Python call counts of the hot functions and of `mx.*`
   builtins are compared too; a count difference is reported even when the time is within noise.
3. Speed pairs (`ab --suite speed`) are needed only when 1 fails or 2 is slower, faster or unclear. Otherwise the report says
   "no speed pair needed" and the refactor is judged equivalent.

Exit 1 on FAIL (a trace differs, or the host time is clearly slower). A trace difference from an intended change (a new default
kernel) is a real finding to read, not noise. Pure logic is in `python/yunshu_verify/refequiv/trace_diff.py` (T0 tests
`tests/unit/test_refequiv_trace_diff.py`, `test_refequiv_runner.py`); mutants (an extra no-op kernel or an extra Python call per
layer) are caught by trace and counts respectively.

Cost model (M25): the interposer also dumps the bytes each dispatch binds (`metalrt_cap_dump_bytes`), and `refequiv/cost.py` prices the captured
decode round as `sum(max(bound bytes / bandwidth, launch floor))` (the `cost` block of the result: predicted round time per tree, delta, bytes
moved). A trace that differs only in launch shapes, with no kernel added, removed or replaced, a predicted round time that moves under 1 % and
host time within noise skips the wall-clock speed pairs; a changed kernel name is never priced (its arithmetic is not modeled) and always runs
them. FLOPs are not modeled.

Default gate: `yunshu-verify ab` runs `refequiv` first for a candidate commit whose subject starts `refactor` (or `refactor(scope):`) or
that carries a `Lossless: yes` line (`--refactor` forces it, `--no-refequiv` skips it; skipped when the arms differ by environment). A
FAIL ends the run; a PASS that needs no speed pairs drops the speed stages from the suite (`python/yunshu_verify/refactorgate.py`).
**The one command for a mechanical refactor or any change meant to be lossless** (no end-to-end speed pairs unless a difference is found):

```bash
scripts/dev/yunshu-verify ab --base <merge-base> --cand <commit> --model qwen3.8-27b-oq4e-mtp --suite identity,apc --refactor
```

`--refactor` (or the `refactor:` subject / `Lossless: yes` trailer) runs the dispatch-trace and host-time gate first. Without any
declaration, a suite that contains a speed stage still runs one refequiv probe first: when the decode and prefill dispatch traces are
identical, host time is within noise and the arms differ in no kernel source, lock or native file, every speed stage is skipped
(`--no-refequiv` forces the wall pairs); a differing trace, an unclear host time or a kernel-source diff runs the pairs as given.

Both arms run in the harness interpreter, so base and candidate must run on the same MLX (a tree older than an MLX swap may not even
compile its Metal kernels against the new MLX: compare commits from the same side of the swap). Draft depth is pinned in the worker
(`CostCurve.observe` and `chain_ms` neutralised), and a function called at most once per window (a lazy cache refresh) never decides the
call counts.

## Per-block performance contracts (`blocks`)

`python/yunshu_verify/block_contracts.json` (page: `docs/reports/BLOCK_ROOFLINE.md`) holds, per model / mode / context, one decode round and one prefill span
attributed to blocks (embed, attention, gdn, mlp, moe, norm_residual, head, sampler): dispatches, bound bytes and GPU time of each. A capture job loads a model
once per cell of its plan (`refequiv/blocks.py` `PLANS`) with one op per command buffer and keeps the raw dumps under `<results>/blocks/<commit>/<model>/`.

```bash
yunshu-verify blocks --run                      # the nightly / pre-merge cell: 27B + Flash-Next, submit what is not captured, wait, check; exit 0 only when every planned cell holds
yunshu-verify blocks --run --model qwen2.5-7b-instruct-4bit --priority 1   # any plan; --priority is the gpuq priority (default 3)
yunshu-verify gate --stages blocks              # the same cell as an optional gate stage (not in the default set): for a kernel / perf change
yunshu-verify blocks --tree <ref> [--rep N]     # submit the captures only (one gpuq job per model); --rep N>=1 repeats the same commit into <commit>-rN
yunshu-verify blocks --check [--commit C]       # attribute captures that finished and check them (submits nothing)
yunshu-verify blocks --noise --commit C         # GPU-time spread of every block between repetition 0 and 1 of one commit
yunshu-verify blocks --write [--commit C]       # re-baseline the contract rows and the page from the captures (say why in the commit)
```

A run is resumable: a model whose cells are all captured for the commit is not submitted again, and a job killed half way keeps the cells it wrote (each is
written atomically; `--fresh` captures them again). Each job is its own gpuq job per model, so the cell never holds the GPU for more than one model load.

**Fails closed.** The check is an error, never a silent pass, when a planned cell has no usable capture (its job failed or did not run), a planned cell has no
contract row, a dump is empty, a round does not split into layers, more than 3 % of its GPU time lands in no block (kernel names the attribution does not know),
or the attributed layer counts are not the checkpoint's. The expected counts come from the checkpoint's `config.json` (`layer_types`: `linear_attention` = gdn,
the rest attention; an `mtp` decode round adds the MTP head's layer), not from the stored contract, so a baseline cannot bake in a wrong split. A contract
phase the capture lacks, a block the contract does not have, more dispatches than the contract, and a command buffer that never finished all fail.

Flash-Next has no prefill rows: its prefill graph inlines the norms into fused elementwise kernels, so the layers cannot be split by them (19 of 48 were
found); the old rows with those wrong counts were removed rather than carried (`blocks.PHASES`).

**Tolerance** (`GPU_TOL_PCT`, `GPU_ABS_US`, `BYTES_TOL_PCT` in `refequiv/blocks.py`) is sized from the capture noise: `blocks --noise` takes two captures of the
same commit and reports every block's spread, and fails when a block spreads wider than the tolerance (the contract would fail an unchanged tree). Dispatches,
layers and bound bytes are deterministic for one commit; only GPU time carries noise. Measurement: see below.

## Release gate

The release gate’s long A/B does not gate on spec-on/off bit identity. Run `yunshu-verify quality` for the fp32-reference KLD and top-1 quality verdict, including its speculative verify path.

`yunshu-verify gate [--stages S1,S2,...] [--fresh] [--priority P] [--root DIR]` is the release gate (`scripts/release/gate.sh`
through gpuq). Each stage is one gpuq job; a stage passes when its check rows (prefix per stage) are all PASS (a FAIL, a non-optional
SKIP, CONTENDED, a missing row, or a job that did not finish fails it, `judge_rows`). The stages are `install`, `serve-27b`,
`families`, `agent-sessions`, `soak-mmlu`, `soak-realistic` and `long` (`long` is not a gate.sh stage: it runs the quality gate
`yunshu-verify quality <M> --base <newest release tag> --cand <commit>` and passes only on its PASS; token identity is not
judged). A rerun on the same commit skips a stage that passed with the same evidence fingerprint
(`stage_fingerprint`: the env the gate reads, the checkpoint identity of each model path, the long reference and the uncommitted
diff). The gate's check functions in `scripts/release/gate_checks.py` (`sdk`, `cancel`, `long`, `family`) run inside the
`serve-27b` and `families` stages; `tests/unit/test_verify_gate_checks.py` asserts the judges fail closed and that gate.sh runs each
check in the stage the parity row names. The gate's 11 legacy rows are `command` rows in `parity.toml`. The stage's own checks are
still written in gate.sh; they are not reimplemented as cells. A failed stage does not stop the later ones: one run reports them all,
and a rerun on the same commit reruns only what did not pass. `--waive STAGE=REASON --waived-by WHO` records that a stage is not run
or judged for that commit; the verdict lists every waiver, and `--fresh` drops them.

## Release gate entry point

Run the gate on a pinned commit (a clean ref, so the verdict names exactly what was tested):

```sh
scripts/dev/yunshu-verify gate --ref REF --priority P --root /path/to/gate \
  --stages install,serve-27b,families,agent-sessions,long,soak-mmlu,soak-realistic
```

* `--ref REF` pins the commit (a pinned worktree is made for it). Without it the gate runs the current tree and warns when
  tracked changes exist. `--priority P` is the gpuq priority (default 0; `release_check` uses 2). `--stages` is comma
  separated and defaults to the seven stages above. `--root` is the install and cache root (`GATE_ROOT`); its default is
  `gate-root` beside the result store (`gate.sh` alone uses `~/.cache/yunshu/gate`); pass an external directory. `--fresh` reruns every stage; `--cell-timeout-min` caps the gate.sh jobs.
* `scripts/dev/release_check [REF]` is the release wrapper. It runs `ci-local` through gpuq first; when that passes it
  launches the blocking checks at once and waits for all of them: `gate`, `m3sweep`, `agentcompat`, and `agentbench`
  (priority -3, non-blocking, collected later). It then writes `verdict.json` under `<store>/release-check/<sha>/`.
  Its gate row runs `yunshu-verify gate` and reads `<out>/verify/gate/gate-<sha12>/verdict.json`.
* Verdict: `<store>/gate/gate-<sha12>/verdict.json` (`overall`, `exit_code`, one entry per stage with its status, reasons and
  job) and `verdict.md` (Chinese summary). The store is `$YUNSHU_VERIFY_RESULTS`, default
  `verify-results` under the build root. Each stage also appends `<stage>.jsonl`, and its check rows sit in
  `gate-<stage>/results-*.jsonl`. The `long` stage's own A/B verdict is under `<store>/ab/`, named in its stage entry.
* Resume: rerunning the same commit reuses every stage that passed with the same fingerprint (see above); a stage that failed
  or never ran is rerun. Every stage except `long` is rerun unless the install marker under the gate root names this commit.
* Exit codes: `0` the gate passed (`overall` PASS); `1` a stage failed, or `long` lacked its checkpoint (`M`, set in
  `scripts/research/local.env` of the main checkout). An error that stops the run before a verdict (for example git failing or
  the queue unreachable) raises `InfraError`, writes no verdict and exits `1` with a traceback; a missing verdict is never a pass.

## Comparison (`fullcmp`)

`yunshu-verify compare --batch B1|B2|B4 [--manifest M] [--priority P]` runs one competitor batch of
`scripts/research/fullcmp_run.py` as **one** gpuq job. The driver runs with `--inline`: each planned slot's own command (the same
wrapper, env, raw output and audit as before) runs inside that job, one after another, instead of a nested `gpuq submit`. The
driver's fair-fresh rules (latest competitor releases, interleaved reps, rep 3 by rule) are unchanged.

The verdict is fail closed (`python/yunshu_verify/compare.py`):

- `INFRA`: the job is not `done` with rc 0, or its log has no `<batch>: N jobs done, audit clean` line, or the audit manifest
  was not written.
- `FAIL`: a record the audit manifest expects is missing (each cell x its rep, complete per the raw file), or the driver's audit
  (`fullcmp_audit.py`, run by `fullcmp_run.run_audit`) exits nonzero.
- `PASS`: neither. Recorded as tier `compare`, cell `compare:<batch>`.

`B1`, `B2` and `B4` are `command` rows in `parity.toml`; `B5` stays `later` (its agent records are not unit-tested through
`compare`). `tests/unit/test_verify_compare.py` covers the judgement with fakes (no GPU, no competitors) and the `--inline` mode.
The competitor batches themselves are hours of GPU and are run by hand, not by the tests. The private procedure (census, manifest,
pins, the 2-hour-plus batch) is in [FULLCOMPARE.md](FULLCOMPARE.md).

## Probe scripts that run directly

`yunshu-verify probe NAME` runs the candidate-only probe scripts (`console`, `toolparse`, `lane_bandwidth`, `qwen4_mtp`,
`searchrank`, `telemetry`, `telemetry-tiny`, `client_compat`) as one gpuq job each, with the judgement the old harness made.
The scripts below have no `probe` name yet. Run each one as one gpuq job, from the main checkout's `.venv` with
`PYTHONPATH=<cand>/python` where a script needs it (`scripts/dev/gpuq run --help` lists the device and priority flags).
`<cand>` is the candidate checkout and `M` a model directory. Each script writes its own verdict; the check is noted when
it is not in the script.

| Stage | Script | Command (flags after the script) |
|---|---|---|
| phaseb-identity, phaseb-speed | `scripts/research/phaseb_conc.py` | `--mode identity\|speed --ctx-tokens N --rep R --arms base cand --scenarios S --shapes greedy seeded --out f`, one job per cell; `validate_records`, `speed_verdict` |
| jump_forward | `scripts/research/probe_jump_forward.py` | `--base-src B --cand-src C --model M --reps 3 --out f`; `validate_records` |
| round-golden | `scripts/research/round_driver_golden.py` | tiny cell `--layer L --device gpu --out f`; checkpoint cell with `--model M` only when the tiny cell passed; `validate` |
| ngram | `scripts/research/probe_ngram.py` | `--src C --model M --expect engaged --reps 3 --out f` |
| ssd_ttft | `scripts/research/ssd_ttft_probe.py` | four cells in series (base r0, cand r0, cand r1, base r1), each with its own `YUNSHU_APC_DISK_DIR` and `YUNSHU_APC_MEMORY_GB=18` |
| ssd_ttft_profile | `scripts/research/ttft_warm_probe.py` | `--warm 1 --spill-context 131072 --max-tokens 512 --followup-tokens 512 --rehearse --cleanup-apc --calls --no-stacks --tag T --out f`, per (ctx, kind, arm) |
| ttft_profile | `scripts/research/ttft_warm_probe.py` | `--warm 3 --calls --no-stacks --tag T --out f`, per cell (diagnostic) |
| snapshot | `scripts/research/bench_snapshot.py` | no single command; its planner `plan_pilots` / `plan_cells` is the entry point |
| deployment | `scripts/research/deploy27b_segment.py` | pilot `--pilot`; hour-1 `--minutes 60 --seed 171`; resident load `--pilot --resident-load-gib 16`; all with `--model M --output f`; device m5, priority 0, no retries |
| deployment-idle | `scripts/research/deploy27b_segment.py` | `--model M --output f --minutes 15 --seed 17 --diagnostics` |
| service_deploy | `scripts/research/deploy27b_service.py` | `--python PY --wheel WHL --launch-method bootstrap --model M --output f` |
| respfeat | `scripts/research/respfeat_routes.py` | `--model M --tree-sha $(git rev-parse HEAD^{tree}) --device m5 --out f`, run from `<cand>`; `judge` |
| priorart | `scripts/research/priorfix_runtime_parity.py`, `priorfix_diffusion_timing.py`, `priorfix_capabilities.py` | `--kind retrieval\|classifier\|omni` per kind; fetch the pinned reference server (commit cfe20b0) by hand first |
| evals | `scripts/research/evals_verify.py` | `--model M --src C --out f` (`HF_HUB_OFFLINE=1`, device m5, priority -1, mem 6 GB) |
| rerank | `scripts/research/rerank_reference.py`, `rerank_parity.py` | CPU oracle `nice -n 15 .venv/bin/python scripts/research/rerank_reference.py MODEL --items items.json --out ref.json`, then `rerank_parity.py --model MODEL --reference ref.json --out f` |
| embedding | `scripts/research/priorfix_embedding_parity.py` | `--model ROOT/NAME --reference REF --out f` |
| modelprobe | `scripts/research/bigmoe_probe.py` | `--model M --src C --out f` |
| websearch | `scripts/research/websearch_probe.py` | base `--baseline`; cand `--embedding-model /path/to/Qwen3-Embedding-0.6B --eval-snapshot scripts/research/data/websearch_adversarial.jsonl`; `--src ARM --model M --out f` |
| multimodal | `scripts/research/multimodal_apc.py` | per-arm cells (reps 3), then the paired-quality cell with `--parity-items` |

## Status of the build

Built: the manifest and its extractors; the coverage guard with the shrink-only baseline; the cell format and its lint;
the runner (selection by target, tier and trait; fail-closed statuses; budget-drift report); the executors listed above,
run in-process, on the helper Mac and in GPU-queue sessions; `cold-ab`; the model catalog; the migration table and the
result store; the read-only QA routes and the console's Verification tab (coverage and trends views); the A/B runner with
every stage above, its suites, flags and own-venv arms; the candidate-only `probe` names; the release `gate` with
per-stage persistence; `nightly`; and `preflight`.

Not built yet: an on-device engagement counter (the ANE FFN split's use can only be read from its log lines, and the
parity rows say so); a store of baseline speed numbers that compares across commits (the `baselines` table exists in the
schema, nothing writes it yet; the A/B speed stage compares base and candidate of one run only); generation-quality cells
for image and video generation, and Realtime voice-session cells (only wire-contract cells exist: image generation
requests and Realtime client-secret and session creation); a receipts view in the console; and the removal of the older
tools still in the repo (`scripts/verify/verify_*.py` and the other scripts listed in the introduction; `yv` itself is
gone). Coverage numbers come from `yunshu-verify coverage`; this guide does not repeat them.

* **Long cells are the default (long-requests-first).** A `speed` plan without `--ctx` carries a 32K long cell next to 1K and 8K: cold, warm and
  prefix-hit TTFT at 32K and `decode_ctx@32k` (decode tokens/s of one stream from a warm 32K prompt). Long cells take 4-5 pairs
  (`LONG_MIN_PAIRS`), and `plan_long` sizes the job budget, chunk and timeout from the prefill cost plus the decode window (`DECODE_CTX_S`).
  The paired job keeps the plain memory reservation (a 32K KV is a few GB), so both arms stay resident. `--short` is the only way to a short-only plan;
  `tests/unit/test_verify_token_sizing.py` pins that a default plan has a 32K cell.

* **Planner and harness are one frozen tree** (`python/yunshu_verify/harness.py`, one helper for every command). `cli_parser.main` re-executes any
  subcommand that can queue a job from the run's snapshot (`YV_HARNESS_TREE`; a detached `ab` child and every `ab-wait` resume reuse the tree pinned in
  `<run>/harness.json`), so the code that plans a run is the code its jobs run, and uncommitted edits of the live checkout are in neither. Only the
  read-only views and the in-job workers are exempt (`harness.NO_HARNESS`, pinned by a test): a new subcommand is a harness command by default.
  `Gpuq.submit` parses every queued `yunshu-verify <sub> ...` job with its own tree's parser (`--parse-only`) before queueing, and the speed stage also
  validates its spec in the harness tree (`speed-pairs-worker --check`): an unknown command, flag or workload kind, or a tree too old to answer, is an
  INFRA error at plan time. The worker validates the kinds again before loading a model, and every start imports all modules (`cli.pin_modules`).
  (fixpath6: the planner emitted `decode_ctx` into a spec its older snapshot could not run, and the job died hours later.)

* **Receipts from the result store** (`python -m yunshu_verify.receipts ...`, output only): `model-support` (one row per catalog model), `family-support`
  (one row per architecture family, each cell the worst newest status among the family's models and how many ran it; a family with no verdict is
  `NOT_RUN`), `compare A B` (speed by commit) and `accuracy [--model ID]` (arithmetic accuracy per investigation: one row per A/B label and KLD stage with
  KLD mean / p99, top-1 agreement and the perplexity delta, from `kld`, `kld_ref` and `kld_ref_decode`; the per-block contracts track time and bytes, not accuracy).

* **Measurements are protected from CPU-heavy work, and the GPU never waits for it.** (a) `scripts/dev/cpu-heavy [--label NAME] [--wait-for-measuring] -- COMMAND ...`
  runs a Playwright full suite, a vite build or a local test fan-out niced to 10 at macOS background QoS (`taskpolicy -b`: efficiency cores, throttled
  I/O). gpuq's CPU sampler does not count a process niced to 10 or more as foreign load, so the command neither delays the admission of a timing job nor
  trips its contention bound; its holder record in `$GPUQ_DIR/cpu-heavy` is attribution only. (The first version held timing jobs for a live holder and the M5
  sat idle with ten p5 jobs queued.) A Playwright command runs as two passes (`--no-split` disables): the specs listed in
  `frontend/browser/timing-specs.ts` (frame counts, layout stability, live motion, real-load replay: they record 171-175 frames against 300 required on E-cores)
  run as a gpuq JOB (`PLAYWRIGHT_PASS=timing`): quiet, 1 GB declared memory, its own timeout (`--timing-timeout-min`, default 30) and the caller's
  priority (`--priority`, default 5), so the scheduler slots it between timing jobs like any other quiet job and it never overlaps a measuring one (polling for a
  gap starved: timing jobs run back to back and one pass waited 47+ min); `cpu-heavy` waits for that job and returns its status. Without a reachable queue it
  falls back to the strict wait (exit 75 after `--max-wait-min`). Everything else runs at background QoS at once (`PLAYWRIGHT_PASS=rest`). `--wait-for-measuring` is the strict mode (waits while a timing job runs, exit 75 after `--max-wait-min`). (b) A running
  timing job is flagged contended by SUSTAINED foreign load over its measurement window, not by a peak: the pre-start baseline (the admission sample, capped at
  half the bound, so a steady process such as a status line is in it) is subtracted from every poll, and the job is contended when the polls at or above
  `GPUQ_MEASURE_CPU_PCT` (default 25% of the cores) after the baseline cover at least 5% of the elapsed window (decided from the first minute), or the mean
  excess stays at 40% of the bound over at least five minutes. The peak stays a note (`foreign_cpu_max_pct`); the 90% saturation bound still flags at once.
  (Three GLM-5.3 reruns were flagged by 2 s spikes of 537 / 585 / 627%, 0.1-1.5% of a 2000 s window, and ran three times.) (c) `ab` reruns a contended speed job up to twice; one still contended after that is void as `ENV:` (INCONCLUSIVE, never a FAIL, never counted as noise;
  the measured verdict is kept in `numbers.measured_verdict`).

* **The machine canary brackets the accepted attempt, and an alternating run has the power of a resident one.** The speed job samples the canary itself (matmul
  time and copy bandwidth) before its servers load and after they stop (`spec.canary`, events `canary` with `phase`), so a rerun after a contended first attempt
  is judged against its own canaries (the old separate canary jobs ran up to six hours apart and each waited its own queue turn: fv2-negctrl4-4pct-fn read +8.4%
  "drift" between a canary taken under 402-579% foreign CPU at 18:06 and one at 00:05). A model that cannot keep two copies resident (Flash-Next) alternates arms
  per residency, 6 samples a swap: its decode cap is `DECODE_PAIRS_ALT` (180 samples) and its budget 3000 s, against 60 samples (10 groups, MDE 2-4%) before.

* **Negative controls (11-29/30): detection is proven at 2x the tolerance.** A deliberate slowdown of 4% of every decode step (blocking GPU matmul work sized from the
  measured step time; a host sleep is hidden by the pipelined decode and measured -1% for 7% intended) FAILs on the 27B resident run in all three decode cells
  (-3.6 to -3.8%) and on the Flash-Next alternating run in `decode:code` (-3.1%, worseness CI [2.24, 4.47]) and `decode:zh` (-3.8%, [2.7, 5.26]). Flash-Next
  `decode:prose` read -2.62% (CI [1.6, 4.73], MDE 1.57%): the injected 3.9% per step is only ~2.6% per token there (speculative rounds amortise the per-step cost), and a
  true 2.6% effect is "real but not provably beyond the 2% tolerance" (inconclusive), which is the right verdict. A FAIL needs an effect above tolerance + MDE.
  The background-QoS rule is confirmed: a 27B A/A with the console Playwright suite running at background QoS (3 shards; load average 3.2-3.5, foreign CPU
  peak 860% / mean 124%) PASSed with decode MDE 0.4-1.0% (`fv2-qos-load`).

* **Streamed giants (catalog `streamed_giant`: GLM-5.3, DeepSeek-V4) have their own speed profile.** One sample takes 15-45 s and one arm load about 40 s, so the generic
  alternating protocol fitted ONE group in its 1800 s budget and every cell ended "time budget" with a single pair. The profile runs `decode:prose`, `decode:code` (where
  draft acceptance differs most) and cold `ttft_cold@1k` (zh and cold 8K only through `--ctx`), `STREAM_BLOCK` = 8 samples per cell per arm per residency block, the arm
  order alternating (A B | B A: the resident arm stays resident and the first-loaded arm's cold start cancels), cells that decided dropping out. The group count and the
  budget are planned from the model's own earlier runs (seconds per sample, within-block CV, load time; a streamed-profile history adds the block-to-block spread) and the plan
  is printed at submit and stored in `numbers.streamed_plan`: e.g. GLM-5.3 `6 groups, budget 120 min; expected MDE decode:prose +-1.5%, decode:code +-2.3%, ttft_cold@1k
  +-0.6% (tolerance 2%; NOT reachable within 2 h: underpowered)`. A tolerance the cap (`STREAM_BUDGET_CAP_S`, 2 h) cannot reach is refused unless `--allow-underpowered`,
  which then runs `STREAM_GROUPS_RUN` groups and states that MDE; the tolerance is never widened.
* **Every prompt-building cell fits the model window at plan time** by its composed length (prompt + generation + for a follow-up the first reply and the new turn + 512):
  named prompts, `tokens` lists (cold TTFT, follow-up, `--ctx` rewrites judged after the rewrite), `facts` lists (23 tokens per fact) and the paired-speed sizes; what does not fit
  is dropped and listed (`numbers.window_dropped`), the smallest size is always kept.

* **A pass the caller chose is honoured.** `cpu-heavy -- env PLAYWRIGHT_PASS=timing npx playwright test ...` (or `PLAYWRIGHT_PASS` in the inherited environment) runs only that pass: `timing` goes to the
  gpuq timing job alone (never also to the background pass, where a blank page renders 5-10 fps and every frame-count spec fails), `rest` runs at background QoS alone; any other value is refused (exit 2).

* **Decode-rate samples get their length from the prompt, never from `min_tokens`; a bringup cap is per model.** A request with `min_tokens` runs its row un-pipelined (`round driver: row not pipelined:
  processors`, 0 pipelined steps), so a decode rate measured with it is the slow path's, not what users get (W-SPEEDSTOCK, until the engine keeps min_tokens pipelined). The decode-at-context and concurrent
  streams therefore end their prompt with "a numbered list of 150 items" (about 5000 tokens of natural reply: Qwen3-Omni-Instruct answered "write a long story" over 32K of notes in 1-3 tokens), the 80% completion
  check stays, and every sample's pipelined-step count is read from the server log ("round driver idle: N decode steps (M pipelined)"; the row's `numbers.pipelined_steps` per arm). A single-stream sample of 8 or more steps with
  none, on a model with no drafter (`pairedspeed.pipelinable`: a drafting model runs rounds, not plain steps), is `NotPipelined`: the cell is INFRA, never a verdict. A catalog row may declare `bringup_timeout_min` (the bringup tier's session cap for that model: a first bringup loads 20 GB and walks the memory ladder, and
  Inkling-2-Mini timed out at the global 25 min); it never lowers the tier cap and no other tier reads it.

* **Models whose speed level differs from one server process to the next use the many-residencies profile** (catalog `speed_profile = "residencies"`: Qwen3-Omni, residency medians
  78.6-93.6 tok/s on one tree, residency-pair deltas -16..+17%, sd 5.6% on prose and 10.9% on code against 0.5% for the 27B). The interval counts PROCESSES (t(R-1) * sd / sqrt(R)),
  so the only lever is the number of residencies: both arms restart every residency (the load order alternates), 8 samples per cell per arm in between, cells `decode:prose`,
  `decode:code`, `ttft_warm@8k`. The plan (residencies, budget, expected MDE per cell, whether the tolerance is reachable within the 1 h cap) is printed at submit and stored in
  `numbers.residency_plan`; an unreachable tolerance is refused unless `--allow-underpowered`; the sd comes from the model's own earlier resident runs (prior 8% without). The
  per-process spread itself is a product question (a random ~19% speed per restart): `scripts/research/omni_process_variance.py` is the per-process diagnostic.

* **`m3run` cancels the remote run when it is killed, and `m3run --cancel [JOB]` can do it by hand.** SIGINT / SIGTERM / SIGHUP to the wrapper run the remote kill script (the recorded pid tree, never
  by name) and then the local pipeline; a SIGKILLed wrapper is caught by the helper's own client-gone watcher within seconds, and a lock whose holder is gone frees itself (`lockf`).
  `--cancel` kills the running m3run job (or the named one) and removes its record; only runs started through `m3run` have one. The census chains (`test_fullcmp_e2e*`, about 2 h in all) skip on the
  bench machine unless asked for with `-m fullcmp_e2e` (or the test-only environment switch named in `tests/unit/conftest.py`), so a broad `pytest tests/unit` no longer starts them by collecting them.


* **A/A false alarms: what the 7-day scoreboard (25 A/A runs, 44% not green, 16% FAIL, 20 that never ran) was made of, and the rules that came out of it.**
  (1) A trend both arms share (clocks warming, a neighbour job) is no longer a void cell: the paired ratio cand/base is what the interval measures, and a common trend cancels in
  it. When both arms drift and the ratio's earlier-to-later-half growth stays under the tolerance and under half of either arm's growth, the cell is decided by the pairs and the row
  carries `common_mode_drift` (the arms' findings and the ratio growth); a trend of one arm alone, or of both at different rates, still voids or fails it (`pairedspeed.ratio_growth_pct`).
  (2) For a warm TTFT, both arms drifting with the pair ratio moving by less than the warm floor (8 ms) is level noise, not an effect (27B ttft_warm@8k sits at 23 ms; the ratio moved 0.8 ms); a candidate drifting alone still fails. The same floor applies to the round-based
  `speed_ttft_long` stage (Flash-Next 32K warm TTFT 37 ms with 7 ms of round spread was called noisy against the 5 ms bound) and to the submit-time underpowered check (a 3% MDE of 13 ms is 0.4 ms).
  (3) `ttft_prefix` cells take up to 240 pairs (were 40): the recorded per-pair spread (27B 3.6%, Flash-Next 4.6%) needs ~80 / ~250 pairs for the 2% tolerance and a pair is ~0.6 s; a decided cell still stops early.
  (4) A candidate-only diagnostic (`round_profile`) has the same tree on both sides by construction and is no A/A. (5) The 17 `keeper-aa` runs that never ran were duplicate gpuq labels (two models cut to the same 30
  characters; fixed 11-28), the two `pub-live` runs ran from a deleted worktree (planner/harness from one frozen tree, 11-28), one kld_ref INFRA was a generic tokenizer whose window is not exactly 8192 tokens (11-24).

* **Models whose reasoning cannot be switched off (catalog trait `reasoning_cannot_disable`).** Inkling-2-Mini's lowest effort still reasons first, so a cell asking for 4-64 output tokens got an empty
  `content`, finish "length" and a full `reasoning_content`: 39 of 60 bring-up cells (run 20261130-111810-99b52412; quality_mmlu_pro 98/100, quality_needle 4/4) FAILED on the budget, not the answer.
  For a model with the trait the session client (1) adds the model's measured reasoning length (three probe prompts x 1.5, clamped to 256-4096; `reasoning_reserve_tokens` in the catalog states it instead) to every
  JSON request's output-token limit (`max_tokens`, `max_completion_tokens`, `max_output_tokens`, ollama `num_predict`; a cell that asserts the exact count sets `max_tokens_exact = true`), and (2) judges a FAIL
  whose answers were empty, length-cut and reasoning-only as INCONCLUSIVE with a `BUDGET:` reason and `evidence.budget` (the original failure stays in the reasons). Streaming answers get the reserve but are not
  classified. Code: `python/yunshu_verify/reasoning_budget.py`; the catalog row gets the trait with the Inkling line.

* **The memory cells gate what is attributable, not the footprint right after a request (B11).** W-BLOCKCOV's 32K owner probe showed the process footprint after a request carries the allocator cache the request left (+0.5 GiB that was
  +0.51 GiB of cache) and the loaded-state footprint varies ~1 GiB run to run, while Metal active bytes and the Metal peak were equal in both arms and the footprints matched after 60 s idle. `memory` / `memory_long` now gate (a) the Metal
  peak and the Metal active bytes during the request (`mem_peak_gib`, `mem_active_gib`) and (b) the idle-release end state (`mem_idle_active_gib`, `mem_idle_other_gib`, every owner, and `mem_idle_footprint_gib` with a flat 0.5 GiB limit);
  `mem_footprint_gib` and `mem_cache_gib` (per rung) are reported under `numbers.not_gated`, never gated. The failed `fixmodm7-g4-dense` memory_long (footprint@32768 +1.04 GiB against a 1.03 limit) re-decides PASS from its recorded events
  (peak +0.15 GiB against 1.44, idle active, other and every owner equal); that run predates `mem_active_gib` and `mem_idle_footprint_gib`, so those two gates were not available to it.

## Quality gate: `yunshu-verify quality`

Bit identity (spec on == off, solo == concurrent, APC hit == cold) is no longer a gate; quality is. A change ships when it lowers quality on
**no** serving path, and a change that only reorders arithmetic (another reduction split, another chunking, another kernel of the same math) must
not fail. One command decides:

```bash
yunshu-verify quality <model-dir> --base <git ref> --cand <git ref or checkout>   # PASS 0 / FAIL 1 / INCONCLUSIVE 2 / jobs still pending 3 (--no-wait)
yunshu-verify quality <model-dir> --base <ref> --calibrate                         # the neutral arms: does the verdict rule hold on this model, once
yunshu-verify quality <model-dir> --base <ref> --controls                          # positive / negative controls: the detection power
```

Captures are queued with `--serving-ok`: teacher-forced logits do not depend on timing, so they run beside production
traffic (memory is still admitted by `--mem-gb`). A capture gpuq marked contended is counted in the verdict's totals but
does not make it INCONCLUSIVE; only speed measurements (`--quiet`) wait for an idle server.

### What changes a quality capture key

The capture dependency boundary is explicit in `scripts/kldcap/qidentity.py`. A judge-only commit and
an uncommitted judge edit share their arm/reference captures with the original serving source. Runtime,
checkpoint, effective switches, mode, corpus and plan still participate. The dependency classes are:

| Class | Modules / files | Key behavior |
| --- | --- | --- |
| Serving source | `python/yunshu_engine`, `yunshu_gateway`, `yunshu_cli`, `yunshu_common`, legacy `yunshu_kv`; `pyproject.toml`, `uv.lock` | File content, including relevant dirty edits, additions and deletions; excludes the arm's commit id and `yunshu_verify` tree. Own-interpreter wheel receipts remain part of the arm identity. |
| Corpus and request plan | `qplan`, `qlevel`; capture definitions in `qask`, `qbusy`, `qhand`, `qlong`; `scripts/data/quality_{corpus,short,long}.jsonl` | Only the suites/roles using each corpus and selected definitions change. Local definition dependencies and used imports are followed; comments, docstrings and unused imports are omitted. |
| Forward and numerical recording | `qhooks`, numerical/tokenizer/architecture helpers of `capture`, `exactgdn`, `teacher`, `teacher_long` | Forward, forced-token, reduction and recorder edits invalidate their users. Teachers also depend on `qhooks.topk_rows`; engine-only installation hooks do not invalidate teachers. |
| Request scheduling and parameters | `qrun.run_group`, `give_up`, `fill_cache`, `request_body`, server settings; busy-only `qleave` | Concurrency, cancellation, cache filling and request parameter changes invalidate arm captures. Plain HTTP response handling is outside the key. |
| Mode-specific arithmetic | `qneutral` for `n-rms` arms | Changes the neutral mode's key only. |
| Judging and reporting | `qjudge`, `qrule`, `qstats`, `qshort`, `qhandover`, `qfaults`, `metrics`; judging/reader functions in mixed plan modules; `yunshu_verify.quality*` report functions | Rejudge existing records; no capture invalidation. |
| Transport and evidence | `qrun.ask`, `outputs`, `note_cells`, `long_cell_check`, driver/report entry points; `capture.ask/run`; `qswitches`, `ran`, `qauth`; `Recorder.note*`; `yunshu_verify` queue, target, report and judging code | No source hash in capture keys. Request parameters live separately in `request_body`; evaluated runtime switches remain explicit inputs. A transport edit that changes the workload must move that change into the plan/scheduling definitions. |

`qidentity_baseline.json` is unchanged. `qidentity_projection.json` freezes the dependency projection of
the pre-change current and historical fixture sources to existing suite ids; neither map is a
version counter or regenerated after capture edits. The serving-content and teacher key layouts have
a one-time namespace change with this dependency projection. Older directories are left intact; subsequent tool-only
commits reuse the new namespace. No capture files or completion markers are renamed or rewritten.

### Why this method (design note)

The first gate scored 56 windows x 128 decode tokens and failed a change when the WORST single window rose by more than a fixed margin. An
equal-quality reorder moves every window by noise, so the worst of 56 rises about as often as it falls: the one-row `lane_qmv` kernel improved every
mean (27B: KLD 0.00055 -> 0.00057, top-1 0.9916 -> 0.9922, PPL 4.121 -> 4.120) and still FAILed on one code window (0.00225 against 0.00134 + 0.00063), and
a control with another K split failed too, while a real loss (`mx.fast` SDPA for one-row attention, KLD +8 %) was caught only because it was large. The method
therefore changes four things at the root.

1. **The unit is a token, the cluster is a block.** Every scored position carries KLD(ref || arm), the regret `nll_arm - nll_ref` of the true
   next token and whether the top-1 equals the reference's. Candidate and base are compared on the SAME tokens (a paired difference). Tokens of one window are
   correlated, so the bootstrap resamples blocks of 256 consecutive positions, stratified by text domain (the measured autocorrelation of the per-token KLD
   is measured per run in the report); a window or a single token is never the unit.
2. **Cells are means, not worst cases.** Per path: the mean KLD difference, the mean regret difference (the per-token NLL delta), the top-1 agreement,
   and the paired difference of the EXCEEDANCE RATE above the base's own p99 and p99.9 of KLD and of regret (a mean of indicators: it bootstraps like a
   mean and a few windows cannot own it the way they own a raw upper quantile; the quantiles themselves are reported). Per-domain means of KLD and regret
   too. A cell exists only when the tokens behind it can decide it (means 1,500 tokens, p99 8,000, p99.9 50,000, at least 6 blocks); a path without a
   testable cell is INCONCLUSIVE, never PASS.
3. **A FAIL needs significance and size.** Each cell is standardized, `t = difference / bootstrap SE` (worse direction positive, so an improvement is negative and
   passes). A path fails when a cell is worse by `t > 3.5` **and** by at least 0.3 % of the path's mean KLD. `t` alone says nothing about size: a variant that moves 0.5 % of
   the tokens by 1e-8 nats still has cells at `t` = 4.
4. **A PASS needs power.** "No significant loss seen" in too few tokens is INCONCLUSIVE. A path passes only when the 95 % upper limit of its loss, in KLD and in top-1
   agreement, is under the path's margin, and the single-row decode paths that differ must also pass together under a tighter one. Every verdict prints both limits: what
   it excludes, and the smallest loss it would have failed four times in five.
5. **Every verdict carries its own positive controls**, computed from the base's stored records (no GPU): logits scaled down and another first choice on 2 % of the tokens of
   both, on the prefill paths and on the decode paths together. The down-scaling control has no scale of its own: each prefill path walks 0.99, 0.985, 0.98, 0.975, 0.97, 0.965,
   0.96 and takes the first whose own KLD cost reaches 1.5 x that path's floor, and that one must FAIL; the report prints the scale, what it cost and the floor it had to beat
   per path, so a reader can see whether the control could have seen anything on this checkpoint at all. A fixed x 0.985 cost 0.4 % on Qwen4-35B-A3B against floors of 1.4 to
   2.5 %, so it could never FAIL and every verdict was INCONCLUSIVE for a reason that says nothing about the change. logits x 0.97 on three prefill paths, logits x 0.95 on
   the decode paths together (+10 % KLD, the margin) and the two first-choice flips are as they were. They must FAIL. If one does not, the comparison could not have seen such
   a loss, and it is INCONCLUSIVE. Concurrent rows and the cache paths have no control of their own; there only the margin protects.

A path whose records are bit-identical to the base's passes as such (no NaN from a zero variance).

### Paths (each is a category; every one must pass)

| path | what is scored | tokens (per arm) |
|---|---|---|
| `prefill` | cold single-row prefill of 28 windows x 1,919 positions (7 per domain: prose, code, math, zh) | 53,732 |
| `decode` | the same requests' forced decode steps through the one-row decode kernels | 3,584 |
| `rows` | four rows (one window of each domain) decoding in one batch, seven times | 14,336 |
| `chunk` | cold prefill of the 28 windows with 512-token chunks instead of 2,048 | 57,316 |
| `long_prefill`, `long_decode` | a 17K and a 65K window: cold prefill, then 768 forced steps each past the 16K keys where the decode attention kernel changes ; the prefill is judged together with forty more texts of 16,000 tokens, see [Long prompts are judged by text](#long-prompts-are-judged-by-text) | about 274,000 prefill + 1,536 decode |
| `spec` | verify windows of T = 2, 3, 4, 6, 8 (the tile verify's window is at most 8) with an ORACLE draft: the true continuation is fed as the draft, so every position is conditioned on the true prefix, the verify forward is the real one, and the drafter (MTP or DFlash) is not needed: only the target's logits are scored | 10,752 |
| `apc_prefill`, `apc_decode` | after a prefix-cache restore (APC on, a seed request then the full prompt): the prefill of the uncached suffix and the decode behind it, scored against the COLD reference at the same positions | about 30,000 prefill + 3,584 decode |
| `apc_long_prefill`, `apc_long_decode` | the same behind a RAM-tier restore of an 8K and a 32K prefix of the two long windows (at least 4,096 tokens restored), and of the first half of the forty long texts, whose second half is scored; server D | about 360,000 prefill + 1,536 decode |
| `apc_ssd_prefill`, `apc_ssd_decode` | the same behind an SSD-tier hit: the seeds run on one server, which persists its checkpoints when it stops, and the requests on a second server on the same HOME (its RAM tier is empty), so the hit is a promotion from the SSD tier; the job fails unless every reply reports `cache.tier = ssd` and at least 4,096 cached tokens; server E | same |

The reference is the base tree's own engine with dense fp32 attention and an exact fp32 per-token GatedDeltaNet recurrence (independent of both trees),
every window cold and in one piece, scored at every position; every path joins it by `(window, absolute position)` and the input token must equal the
reference's (a retokenized prompt is an error, not a silent mismatch). The capture hooks (`scripts/kldcap/qhooks.py`) force the true continuation as every
draw, so rows and verify windows are teacher-forced; engagement checks (rows really sharing a batch, verify windows with T > 1, restored prefixes) must
show the path ran or it is INCONCLUSIVE. The long APC paths are judged on what each request's own reply reported it restored (at least 4,096 tokens, the SSD cell from the SSD tier); the report prints them per cell group. Of the neutral arms only `n-ragged64` / `n-ragged256` capture the long APC servers (they move the prefill attention's split); the others are declared equal to the base there.

### The reference: the checkpoint in exact float32

`scripts/kldcap/teacher.py` computes every scored window with every floating parameter in float32, scales and biases of the packed weights included, through the stock `mlx_vlm`
forward, and fails when a layer returns another type. It sets `MLX_ENABLE_TF32=0`, because an M5 computes a float32 matmul in a reduced precision by default. It runs none of the
engine, so one capture per checkpoint serves every verdict on it; two captures were bit-identical.

Until 2026-12-24 the reference was an arm of the engine with only the attention and the GDN recurrence in float32. It lies 0.015 nats from the exact result, as far as the served engine
(0.020), and shares its rounding elsewhere, so it refused arithmetic that is better: a candidate with an exact MoE router (`92b40f0fa` against `95cc486a8`) failed 6 paths there. Against
the teacher the same captures are 23 to 41 % closer on every path, and the way back fails on all of them.

A checkpoint whose teacher would need more than 96 GB (Flash-Next) keeps the older arm. The report says so in its second line, and a FAIL there is read
by hand. The short prompts are left out. The noise check is kept per reference.

### One model's verdict is not another's

Qwen4-35B-A3B reacts to a change of arithmetic far more than the other models. Plain bf16 against exact float32, both with the stock mlx-vlm model, at the first answer token of 80 tool
prompts with a checkpoint in the middle (2026-12-24/25):

| model | mean KLD | the most likely token changes |
| --- | --- | --- |
| Qwen3.5-9B 4-bit | 0.0003 | 0 of 80 |
| Gemma 4 E4B 4-bit | 0.0006 | 0 of 80 |
| Qwen3.8-27B oQ4e | 0.0013 | 0 of 80 |
| Qwen3.5-35B-A3B 4-bit | 0.0029 | 0 of 80 |
| Qwen4-35B-A3B oQ4e | 0.26 to 0.30 | not counted |

So a kernel, a dtype or another cut that shows on Qwen4 may be nothing on the others, and one that is quiet on the others may still move Qwen4's answers. Judge a shared change on Qwen4
**and** on another family, and carry no number from one to the other. The table is about the models; it does not say how exactly the engine serves them.

### What a neutral arm is

A neutral arm computes the same weights in another way: another order, width or kernel. The rule must not FAIL it. An arm with other weights is another model.

**`n-ulp` was wrongly counted as neutral until 2026-12-24.** It changes one unit in 1/64 of the unpacked weights. Against the older reference it passed; against the exact teacher `n-ulp1` is 10 % and
`n-ulp2` 6 % worse on `long_prefill`, and both FAIL there. That is what a small real loss looks like, and the rule was right to see it. But this was understood **after** the arms had failed, and it
left one neutral arm that moves the model (`n-qsa-dense`). One is too few for the tool to decide alone. A verdict therefore says how many there are, and with fewer than three it ends in `READ THIS VERDICT
BY HAND`.

**Two more, written down before their first capture** (2026-12-24, Qwen4-35B-A3B, base `5ea63a255`):

| arm | what changes | why it is the same model |
| --- | --- | --- |
| `n-chunk1024` | prompts are computed in pieces of 1,024 tokens instead of 2,048 (the path `chunk` keeps its 512) | the same operations, cut at other places |
| `n-hc-stock` | the hyper-connections of a prompt run in upstream's loop instead of our three-dispatch kernels | the same formula and weights; our kernels are admitted within 2 % of it, not bit for bit |

Both are captured on every path, the long cache paths too. Each must PASS on every path at the limits as they were on that day, and must move at least half of the tokens on most paths, or it proves
nothing. If one fails, no limit is moved. Qwen3.8-27B has neither hyper-connections nor
the sparse attention of `n-qsa-dense`. Its three arms, chosen on the same day and before any capture of them against the teacher: `n-chunk1024`, `n-prefill-lanemm` (the row-invariant matmul instead of MLX's) and
`n-prefill-stock` (MLX's attention instead of our tile kernel). Qwen3.5-9B, the second family for a shared change, has the same three (chosen
2026-12-25, before any capture of them against the teacher).

**Result** (2026-12-24). Both arms moved 99.8 % of the tokens. `n-chunk1024` passed every path (largest t 2.12). **`n-hc-stock` FAILed `long_prefill`** (t 3.71 at a limit of 3.5, KLD 4.4 % higher) and
could not be decided on `long_decode` and `long_spec`; it passed the other eleven. The error estimate is not the reason: blocks of 128 to 8,192 tokens give t 3.5 to 4.1. So the noise check does not hold on this
model, no verdict on it is a PASS, and no limit was moved. Open: whether upstream's loop is really a little less exact
on long cold prompts, or whether it is these two texts. Its hyper-connections as they are served are 20 % more exact than ours on the mixed output and 30 % less on the injection gate, and on 28 short
texts the arm is 1.6 % better. Twelve more long texts answered it (next section): over 14 texts the arm is 1.3 % better, t -1.1. It was the two texts.

A path that passes with less than 5 % of a limit to spare is printed as `NEAR THE LIMIT`, in a verdict and in the noise check. On Qwen4-35B-A3B one neutral arm
(`n-qsa-dense` on `chunk`) reaches t 3.48 of 3.5.

### MLX's reduced float32 matmul

An M5 computes a float32 matmul in a reduced precision (TF32) unless `MLX_ENABLE_TF32=0`. The installed server does not set it. Against the exact teacher it makes no clear difference (2026-12-26, `48ddd373d`): on Qwen3.5-9B not one of
the recorded positions changes; on Qwen4-35B-A3B nearly all do, in both directions: with TF32 off `prefill` is 3.5 % worse (t 2.5), the two long windows 1.8 % better (t 1.7), the fourteen long texts of that day 0.7 % worse (t 0.7).

### Forty texts, and what decides then

**Eight texts of each kind since 2026-12-25**: code, agent transcripts, Chinese, prose, tables; the first twelve are among them unchanged. With the two windows `long_prefill` stands on 42 texts of equal weight (Student, 95 % factor 2.02). Every cap
and limit stays: 10 % and 1.0 point for a kind and a band, 25 % and 2.0 for a single text, t 3.5, 0.0002 nats. The mean of eight texts varies by about 1.4 % between sound arms (prose 2 %), so a cap of 10 % is no longer near what they do.

**Written down before any capture of these texts, in the arithmetic of the installed server** (Qwen4-35B-A3B; the earlier captures had `MLX_ENABLE_TF32=0`):

* **Planted losses**: `c-int8`, `c-proj=5`, `c-proj=6` and `n-ulp1`, each in four forms: whole, only behind token 16,000, only in the last 2,048 tokens of every text, only in one kind of text (each of the five). The rule by text, with its caps and
  bands and without the two windows, must FAIL every form that the two windows by blocks FAIL. Then the windows are only printed. If one slips through, they stay a second condition.
* **Neutral arms**: `n-chunk768`, `n-chunk1536`, `n-gdn-chunked`, `n-hc-stock`, `n-qsa-dense`. Each must move at least half of the tokens, PASS `long_prefill` by text with no cap exceeded, as the candidate and as the base, and FAIL no other path either way.
* If one of them does not come out so, no limit moves and the rule does not go in.

**Result** (2026-12-26, `48ddd373d`). Not all of it came out so, and no limit was moved.

* **The two windows stay a second condition.** `n-ulp1` slips through the rule by text: 3.8 % worse, t 3.2, PASS; the two windows FAIL it (t 5.9). `c-int8` (+42 %), `c-proj=5` (+35 %) and `c-proj=6` (+14 %) FAIL by text in every form the windows FAIL: whole,
  behind 16,000 and in the last 2,048. Alone in code, Chinese, prose or tables they FAIL too, where the windows see nothing. Alone in the agent transcripts `c-int8` FAILs, `c-proj=5` and `c-proj=6` pass both rules.
* **`long_prefill` holds for the neutral arms.** All five moved every path and PASS it as the candidate and as the base, by text and by the windows, and no cap is exceeded (largest part +5.8 %, tables). `n-hc-stock`, which failed the windows with `MLX_ENABLE_TF32=0`,
  passes them here.
* **Two conditions are not met.** What was written is "FAIL no other path". Two of the five neutral arms FAIL one, as candidates against the base:
  * `n-qsa-dense` FAILs `chunk`, t 3.57 at a limit of 3.5: KLD 23 % worse on mathematics (three texts).
  * `n-hc-stock` FAILs `decode_pooled`, the decode paths together, t 3.64: the probability of the true next token 44 % worse on code. The noise check did not compare that path, although a verdict judges it, so this was first missed and the count was wrong.

  Compared all with one another in both directions, the base among them, the sound arms give 410 comparisons: 365 PASS, 39 INCONCLUSIVE, **6 FAIL, in 6 of 30 ordered pairs** (three on `chunk`, two on `decode_pooled`, one on `long_prefill`, the single text below). The rule
  went in all the same, by decision of the project lead on 2026-12-26, because the gate before it computed with another arithmetic than the installed server and left out missing numbers. No limit was moved.
* Between two neutral arms one single text goes beyond its cap: `text-35`, a CSV file whose KLD is 0.0003 (69 % at a cap that the 0.0002 nats raise to 66 %).
* Sound arms differ from text to text by 3.4 % in code, 2.0 in agent transcripts, 2.7 in Chinese, 4.1 in prose and 11 in tables, where that CSV weighs as much as the others.

### What a verdict needs from the noise check

A noise check counts for the paths a candidate moves, and only for them. A path moves when any recorded field differs from the base's; `rows` too, however far the base lies from itself. A path that was not captured counts as moved.

* **Nothing moves, nothing is missing**: PASS as far as the numbers go, and the report says `IDENTICAL`. (That the change ran is asked for all the same.)
* **Some paths move, and no neutral arm FAILs one of them**: the rule decides.
* **A neutral arm FAILs a path that moves, or none was judged on it, or the model has no noise check**: the verdict is no PASS but INCONCLUSIVE, names the path, and is read by hand. A FAIL stands. A model gets a noise check with `--calibrate`, which captures its base and
  neutral arms.

State on 2026-12-27: on Qwen4-35B-A3B it holds (next section). Qwen3.5-9B has none in the installed server's arithmetic yet. Every other model has none. A check counts only for the requests it was made with: after a change of `qplan.py` it has to be made again.

### Seven of each kind on every path

`chunk`, `spec` and `apc_*` had three texts of a kind and `rows` four, `prefill` seven. With three, one kind decided `chunk` and a sound arm failed it. Since 2026-12-26 every path of the short windows takes all 28, seven of a kind. The two
long cache paths had no kinds at all, only the 17K and the 65K window. `apc_long_prefill` now also computes the second half of each of the forty long texts behind a restored first half, and is judged by text like `long_prefill`, with the same
caps and with the two windows as the second condition. If one text was not captured, or was restored at another place than in the other arm, this path alone has no verdict. `apc_ssd_prefill` keeps the two windows: a restore from the SSD gives the numbers of one from memory (425 of 438 stored pairs of records are equal in every field, the other 13 restored at another place),
and forty more texts there would double the time of the round. `long_decode`, `long_spec` and the replies behind the long restores stay on the two windows too: 768 forced steps on forty texts would take longer than everything else together.
These have no kinds and are the weakest paths here.

**Written down before any of these captures** (Qwen4-35B-A3B, base `48ddd373d`):

* The five neutral arms (`n-chunk768`, `n-chunk1536`, `n-gdn-chunked`, `n-hc-stock`, `n-qsa-dense`) FAIL no path, as the candidate and as the base, and exceed no cap on the two paths judged by text. Then the noise check holds and the tool decides alone.
* `c-int8`, `c-proj=5` and `c-proj=6` FAIL `chunk` and `apc_long_prefill`. `n-ulp1` does not PASS a path that the two windows FAIL.
* Qwen3.5-9B gets its noise check in the same round, with `n-prefill-lanemm`, `n-prefill-stock` and `n-gdn-chunked` (`n-chunk1024` moves nothing there). The same must come out; an arm that moves less than half of the tokens does not count.
* A pilot had run before the last change of this list, on the long cache servers with the base and `c-int8`. It showed the time and that writing forty prefixes to the SSD in a row loses one; no comparison was made on it, and its captures were deleted.
* No limit is changed after the numbers are seen. What does not come out so is written here.

**What came out** (2026-12-27, Qwen4-35B-A3B, base `48ddd373d`, all five neutral arms on all paths):

* **The noise check holds.** No neutral arm FAILs a path against the base, in either direction. The largest t is 3.36 of 3.5 (`decode_pooled` of `n-gdn-chunked`), so there is little room left there. With three and four texts of a kind `n-qsa-dense` had
  failed `chunk` (t 3.57) and `n-hc-stock` `decode_pooled` (t 3.64); both pass now.
* `c-int8`, `c-proj=5` and `c-proj=6` FAIL `prefill`, `chunk`, `long_prefill`, `apc_long_prefill` and `apc_ssd_prefill`. `n-ulp1` FAILs `chunk` and `apc_long_prefill`, and is INCONCLUSIVE on `long_prefill`, where the two windows FAIL.
* The decode paths see less. The four losses were captured on four of the eight only: `decode`, `long_decode` and the replies behind the two long restores. `c-proj=6`, 13 to 15 % worse in the prompt, FAILs none of these four, though its `decode` is 41 % worse;
  on `rows`, `spec`, `long_spec` and `apc_decode` nothing is known about any of the losses.
* **What a PASS can hide in the replies** (H144, planted in the stored records): a loss of 3.6 % on all decode paths together PASSes, one of 8 % FAILs. On one path alone more passes: 11 % on `apc_decode`, 14 % on the replies behind the two long restores. That is within the
  margin of 25 %.
* **A person still reads most verdicts.** Against the base, four of the five neutral arms come out INCONCLUSIVE, nearly always on `decode`; of 30 pairs of sound arms 14 PASS, 15 are INCONCLUSIVE and one is a FAIL. So a sound change that moves tokens is usually read by hand until `decode` is
  judged by text. What the tool decides alone is a FAIL, and that records are identical.
* Of all 450 comparisons, with every arm as the base of every other, two are a FAIL. Both are `n-chunk768` against `n-gdn-chunked`; the next paragraph says why.
* Qwen3.5-9B: its captures are made, its reference on the long texts is not complete. Until its check is run the tool says for this model that the rule was never checked.

**"Exceeds no cap" was not met.** `n-chunk768` against the base lies 12 % above it on the tables of `apc_long_prefill` (cap 10 %, t 2.3). It is one text of eight, `text-35`: its KLD is 0.00002 nats with the base and 0.00004 with `n-chunk768`. That difference is
a ninth of the 0.0002 nats a loss must have, but a kind is the mean of the ratios of its texts, and as a ratio it is large. Without this text the tables are 1.6 % worse; as a mean in nats over all eight they are 2.2 % worse (0.00015 nats). For the same reason
`n-chunk768` FAILs both paths judged by text when `n-gdn-chunked` is taken as the base.

*What it means for a verdict.* A kind above its cap is a FAIL only above t 3.5; below that the path is INCONCLUSIVE. So a candidate that changes where a prompt is cut can come out INCONCLUSIVE on `apc_long_prefill`, or in the worst case FAIL, for this reason
alone. Then read the kind in nats, text by text. The rule was not changed after these numbers; whether a kind must also lose its cap in nats is open and has to be shown on planted losses and on new captures.

### A loss must have a size

A share of a KLD says nothing when the KLD is next to nothing: on Qwen3.5-9B it is 0.001 nats, and 10 % of that is 0.0001. So on every path and every model a loss of KLD, or of the probability of the true next token, counts only
from **0.0002 nats** per token. It then has to pass the shares as before; a margin or a cap below 0.0002 nats is raised to it.

*Where the number comes from.* What a user notices is another decision: another word, a call that is not made. By Pinsker's inequality a KLD of *d* at a token changes the chance of anything decided there by at most
the square root of *d* / 2, and a loss of *d* on top of any KLD adds at most that much. The gate already lets a prefill path PASS with up to 1.0 point less top-1 agreement. The KLD that can cost no more than this one
point is 2 x 0.01² = 0.0002. For scale: this gate's tool prompts can tell 3 to 5 points apart, which would be 0.0018 to 0.005 nats.

*What it lets through.* On a model with a very small KLD a large share is still nothing: on Qwen3.5-9B, whose `decode` lies 0.00045 nats from the teacher, a decode that is evenly 30 % worse (0.00014 nats) PASSES, and so does an
`apc_prefill` 5 % worse. A loss of top-1 agreement is caught there as before.

*What it does not say.* It is a mean over tokens: a loss that sits on few tokens can be larger there, which is what the bands, the kinds and the tails are for. And over a long answer small changes add up. The number was fixed on
2026-12-25 before the three fresh neutral arms were captured, but after the Qwen3.5-9B arms had been read, and it was not fitted to them: single texts of `n-prefill-lanemm` there still go beyond it. On Qwen4-35B-A3B it changes next to nothing
(1.3 % of the KLD on `prefill`).

### Rows that decode together

`rows` cannot be identical on Qwen4-35B-A3B: the four rows join the batch at another step in every run, and what one row gets depends a little on who decodes beside it (on Qwen3.5-9B it does not, and the path is identical there). So the base's
rows are captured twice for every candidate, and the report puts the distance between these two beside that of the candidate. If the two captures of the base are identical and the candidate is not, it is the change. The verdict on the
path is still the error times 1.6 and the margin.

### A capture server computes like the installed one

It starts from the environment launchd gives the installed server (`yunshu_cli.service.launch_env`), not from that of the shell or the tool. Every `YUNSHU_*`, `MLX_*`, `METAL_*`, `MTL_*` and `AGX_*` variable the server has once a prompt
has run is written to `_env.json` beside the records, and arms whose servers had other values are refused unless an arm asks for the value by name. The same goes for the place of Qwen4's n-gram table.
A server that is started twice with settings of its own (J of the hand-over suite) has one record for each part (`_env.json`, `_env.1.json`), and each part is compared with the same part of the base. The short, busy and hand-over suites are compared like the main captures.

Switch names containing `TOKEN`, `KEY`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL`, `BEARER` or `AUTH` remain in `_env*.json`: credentials carry presence and an HMAC-SHA-256 digest, never their value. A setting registered as nonsecret is kept in full even when its name contains one of those words. Arms and shards share the cache's 0600 `_switch_salt` outside the arm records; the key is never written into a record. Changing a secret changes the comparison. The tool version stays at 2 so stored arm keys remain valid.

Each server part also writes `_settings.json` / `_settings.1.json`, including CLI overrides and defaults (secrets are digests). The verdict reads the installed service's plist and follows its `--config` or `config.toml` in its own `YUNSHU_HOME`, independently of the submitting shell's config. Its plist environment is included, overriding the file. Differences are printed and saved as `installed_settings` in the verdict JSON: values are shown only for registered numbers, switches and fixed choices. Paths, URLs, free text, unregistered settings and secrets are named without values; config and capture paths are omitted from this evidence. This is a limit of what was measured, not an instruction to inherit the installation's state. A missing effective-settings record is reported once per arm as “not recorded”; repeated differences are grouped. Unreadable or malformed evidence costs the note, never the verdict.

**Captures before this are void as production's arithmetic.** From 2026-12-24 09:43 to 2026-12-25 (short, busy and handover captures from 12-23 14:02) every capture server ran with `MLX_ENABLE_TF32=0`. The exact teacher needs that; the tool
imported the teacher's module and handed its own environment on. The arms compared with each other had the same value, so what was equal is equal, but the numbers in this chapter marked with those dates (neutral arms, planted losses, caps, the
anchor's table) are not those of the installed server and are being measured again.

### Every number must be there

A capture with a missing number is refused, whichever arm it is in: NaN or inf in any record (only the last position of a text has no next token), a record with gaps, one that is shorter than its text or its
forced reply, or two arms that scored different positions (that path is INCONCLUSIVE, the others are judged). The noise check and the comparison with the anchor may compare what both arms
computed, at least half of the smaller one. Until 2026-12-25 such positions were left out, up to 2 % of them without a word, and both arms cut at the same place passed. "Bit-identical" now means every
recorded field: the listed tokens, their log-probabilities and that of the true next token.

### Long prompts are judged by text

`long_prefill` was two texts, and its error came from blocks inside them. That error says how well the difference on *these two texts* is known, not whether another text would show it. So
a sound arm failed. Since 2026-12-25 (rule 4; rule 3 was the same without caps) the path is judged by text:

* **14 texts**: the 17K and the 65K window, and twelve of 16,000 tokens (`scripts/data/quality_long.jsonl`): four of code, three agent transcripts, two Chinese, two of prose, one of tables.
* **One value per text**, log(KLD of the candidate / KLD of the base), and the change of its top-1 agreement. Every text weighs the same. By a mean over tokens the three agent transcripts would
  decide alone: their KLD is about 0.36, that of the others 0.003 to 0.016.
* **The error is the spread between the texts** (Student, 14 texts). FAIL: worse by at least 0.3 % with t above 3.5. PASS: no FAIL, and the 95 % range stays under 10 % KLD and 1.0 top-1 point. No limit
  changed.
* **A cap on every part.** A mean over 14 texts hides a loss that sits in one kind of text, or behind token 16,384, where one text alone reaches. So no part may be measured worse by more than its
  cap: 10 % KLD and 1.0 top-1 point for a kind of text (code, agent, Chinese, prose, tables, the two windows) and for a position band (below 4K, 4K to 16K, above 16K, and the last 2,048 tokens of every text, which other kernels compute and where answers come from), 25 % and 2.0 points for a
  single text. These are the margins of the prefill and of the decode paths, no new numbers. Beyond the cap the path does not PASS; it is a FAIL when the loss is also above t 3.5 by blocks inside
  the texts, else INCONCLUSIVE. A loss below the cap in one part alone passes. Every verdict checks this on the base's records: another first choice on 2 % of the tokens behind 16,384 only must not PASS.
* **The probability of the true next token** is a third value per text beside KLD and top-1. It can FAIL the path and has no margin.
* **The report prints every text beside the mean**, by kind, and the bands.
* **The two windows by blocks are a second condition**, until there are more texts of each kind. A PASS needs both. When the rule by text passes and the windows do not, the path is INCONCLUSIVE and the
  report says that the two rules disagree: a sound arm (`n-hc-stock`) fails the windows, so they take a PASS away but give no FAIL.
* **What still passes: a loss under 10 % in one kind of text alone.** `c-proj=5` in the three agent transcripts only (+8 % there) and `c-proj=6` (+3 %) PASS. The second condition does not catch them either: the
  two windows hold no agent text and are identical there. More texts would: sound arms differ by about 4 % from text to text inside a kind (prose 6 %, agent 2 %), so eight texts of each kind, 40 in place
  of 12, would fail a loss of about 6 % in one kind four times in five (prose about 9 %). It would cost about 3.5 GPU minutes more per arm. Proposed, not built.
* On a checkpoint without an exact teacher (Flash-Next) the path keeps the two windows and the block rule.

What it can see, simulated on the stored captures of Qwen4-35B-A3B by adding an **even** loss: 3 % fails in about 36 % of cases, 5 % in 79 %, 8 % in 98 %. The others PASS: about 64 % of the cases at 3 %
and 21 % at 5 %. The report's "smallest loss this run would have failed" holds for even losses only; for a loss in one part the cap is the limit.

`apc_long_prefill` and `apc_ssd_prefill` still stand on the two windows and the block rule. They have the same weakness; the neutral arms pass there today.

**Planted losses, written down with the rule and before any of them was captured on these texts** (2026-12-25, Qwen4-35B-A3B, base `5ea63a255`). If one gets through, the rule is not used.

| arm | what it does | what must come out |
| --- | --- | --- |
| `c-int8` | MLX's int8 activations in the prefill (`YUNSHU_MLX_INT8_QMM=on`), 28 % more KLD on `prefill` in an earlier measurement | FAIL on `prefill` and on `long_prefill` |
| `n-ulp1` | one unit in 1/64 of the unpacked weights, 6 to 10 % on the two windows | no PASS on `long_prefill` |
| `c-proj=6`, `c-proj=5` | the mixer's output projection of every fourth layer, its scales and biases rounded a second time to 6 or 5 bits (bf16 has 7). Two strengths, because the size of the loss is not known; one should lie near 5 % | no PASS on `long_prefill` when the measured loss is 5 % or more. Below that the verdict shows the power and decides nothing |

**Result** (the same day, before the caps). None got through, and the noise check holds on Qwen4-35B-A3B:

| arm | KLD on `long_prefill`, 14 texts | t | verdict | `prefill` |
| --- | --- | --- | --- | --- |
| `c-int8` | +42 % | 11.1 | FAIL | FAIL, +37 % |
| `c-proj=5` | +34 % | 8.0 (top-1 9.3) | FAIL | FAIL, +28 % |
| `c-proj=6` | +12 % | 6.7 | FAIL | FAIL, on the Chinese texts |
| `n-ulp1` | +4.8 % | 4.3 | FAIL | PASS, t 3.2 |
| `n-hc-stock`, `n-chunk1024`, `n-qsa-dense` | -1.3, -2.2, -1.9 % | -1.1, -1.8, -2.4 | PASS | PASS |

**What this does not show.** The three neutral arms were captured before the rule was fixed, so their PASS confirms nothing; only the four FAILs do. All three are better than the base. Compared the other way
round, with a neutral arm as the base, t reaches 2.4, so the room to the limit of 3.5 is about 1.1.

The caps came later the same day, after a review: with `c-int8` behind token 16,000 only, the rule without caps gave a PASS (t 0.1) where the two windows are 34 % worse, and the same with `c-int8` in the three
agent texts only. The review had already listed the largest differences between sound arms by kind of text (up to 9.2 %), so the caps were not chosen blind. Three neutral arms captured after the caps were
committed have to confirm them: `n-chunk768`, `n-chunk1536` (prompts cut at other places) and `n-prefill-lanemm` (the row-invariant matmul in the place of MLX's). Each must move at least half of the tokens and
must PASS `long_prefill`; if one does not, no cap is moved.

**Two of the three confirm the caps, the third says nothing** (2026-12-25). `n-chunk768` and `n-chunk1536` moved 99.8 % of the tokens. On `long_prefill` they PASS as candidate and as base, by text, by the two windows and under every cap
(largest difference of a kind or band +8.9 %, prose, at a cap of 10), and they FAIL no other path either way. `n-prefill-lanemm` moved nothing: the setting has no effect on Qwen4, whose prefill keeps MLX's matmul. An arm that does not
move is no evidence, and the two others are of one kind. In its place, named before its capture: **`n-gdn-chunked`**, the recurrence of a prompt by MLX's `gated_delta_update` in the place of the per-token kernel. It is the same recurrence in
float32; the MLX release 0.32.4 read its decay in bf16 and was wrong, which the pinned build no longer does. What must come out is the same: more than half of the tokens moved, PASS on `long_prefill` and no cap exceeded, both ways, no FAIL
elsewhere. If it fails, the rule does not go in.

**Result: it does not meet this, so the rule is not in use and no cap was moved** (2026-12-25). `n-gdn-chunked` ran the other kernel, moved 99.9 % of the tokens, and as a candidate it passes `long_prefill` with no cap exceeded. The way
back, with it as the base, prose is 10.1 % worse at a cap of 10 %, and the path is INCONCLUSIVE. It has no FAIL on any path in either direction. Over all 42 ordered pairs of the seven sound arms this is the only one beyond a cap, and the
five closest are all prose. Prose is two texts whose differences vary by about 6 % from text to text, so their mean varies by about 4 %: a cap of 10 % stands only a little above what sound arms do. The remedy is more texts, not
another cap.

The loss near 5 % turned out to be `n-ulp1`; `c-proj=6` is larger than expected. The agent transcripts react least: 3 to 17 % where the code texts lose 6 to 56 %.

**The tool prompts do not see such losses.** With int8 activations on, 160 tool prompts gave no more missing and no more wrong calls than without (all four differences inside the margins of 5 and 3
points). So "no worse on the tool prompts" says that decisions hold, not that the arithmetic is as exact; only the KLD paths say that.

### Short prompts: a restore against the same prompt in one span

The other cache paths restore 832 tokens or more of plain text and compute about 1,000 behind the cut. An everyday turn restores a system prompt or a tool list and computes 1 to
300 tokens. There a prompt computed in two spans gave another first token than in one span, in every version, and every verdict was a PASS: a verdict compares two
versions, and both had it. `scripts/kldcap/qshort.py` asks 96 conversations of three turns (`scripts/data/quality_short.jsonl`, 80 to 3,800 tokens, half with tool definitions),
once cold and once through a prefix cache set up as in production: each turn, then the same turn again. The server chooses the cuts. They are judged twice:

* **candidate against base**: `short_cold`, `short_restore` (the same prompt again), `short_turn` (the next turn), `short_decode`, `short_reject`, `short_busy`;
  and `short_cold:answer`, `short_restore:answer`, `short_turn:answer`, the first token of each answer alone: a restore that ruins it in 5 % of the prompts hardly shows among
  the tokens behind the cut;
* **each arm against itself**: what was computed behind a cut against the same positions in one span, both against fp32. `:span` is the mean over all tokens behind the cut
  (margin 25 % / 2 points), `:answer` the first token of the answer alone (25 % / 7 points), where such a defect shows and a mean dilutes it. The bootstrap resamples
  conversations. A FAIL the base does not have fails the PASS; one the base has too is printed as a standing defect and stops a release.

**When this suite runs.** For a release, and for a change of cache restore, cancel, eviction or draft rollback. Every other change uses `--skip-short`: the suite takes about 17 GPU
minutes per arm on Qwen4-35B-A3B, the main paths 6.

**What it decides.** A FAIL of one of its paths, or one reply of the handover cell with foreign state, fails the change like a main path. What it could not decide is printed under `SHORT SUITE, READ BY
HAND`; `--level release` refuses that too. A capture of it that fails is listed there and stops nothing. What only its captures ran is no evidence that the change ran: the report names those blocks and asks for their tests.

**A change of cache restore, cancel, eviction or draft rollback needs tests of its own and a second review**, whatever the verdict says. The busy cell covers cancel and eviction only,
and the handover cell the serve from an unfinished write.

**Rejected drafts.** The `spec` path drafts the true text, so every draft is accepted there. Here each reply is decoded once more with one wrong token in every draft: the
server verifies the window, keeps the rows before that token and takes back the rest, and every later token is scored, against the reference and against the same arm's
decode without drafts (`short_reject:decode`). Every second conversation decodes its three turns in one batch, so rows of one step keep different lengths. A capture with
fewer than 200 such windows fails. The drafts come from the text, not from the MTP or DFlash head: how often a real head is right is a matter of speed, not of accuracy.

**Which ways a cell took.** The report ends with the engagement counters each request group moved, and those of the files it ran that no cell moved (`NOT ENTERED`). A green cell says nothing
about a way that is not in its line.

**Calibration** (2026-12-24, Qwen4-35B-A3B oQ4e, base `5ea63a255`, `--paths short --calibrate`). The base captured twice is bit-identical on every path except `short_reject` and `short_busy`,
where the two runs lie at most 2.0 bootstrap errors apart; the factor 1.6 covers that. An arm with one unit changed in 1/64 of the unpacked weights fails no path. On the handover cell four sound captures
gave 96 replies and none was called broken; one of the four was the base again, with the same tokens.

**A handover** (`scripts/kldcap/qhand.py`). Two faults are covered: a prefix taken out of an unfinished disk write, and the next turn taking over the last turn's checkpoint in place. Both need long prefixes
and a request that follows at once. This cell uses the 17K and 65K windows, and its disk writes start 2 s late: two concurrent prompts behind a checkpoint that lives only in its write (0.1 GiB of cache), a next turn
sent at once, then a killed server and a restore of the files written meanwhile. Its captures fail when the code has one of the two ways and its counter stayed 0. One exception: where every next turn finds its checkpoint in memory with less room than its prompt needs, no takeover can happen (Qwen3.8-27B and Qwen3.5-9B on 2026-12-27; on Qwen4-35B-A3B a checkpoint is stored with room for 32,768 more tokens). This cell sets `YUNSHU_APC_REFERENCE_MIN_GB=0.05`, so that its 9K to 57K prompts are stored this way; with the default of 4 GiB, as in production, it begins on Qwen4 at 209,715 tokens. A takeover seen here is therefore no evidence that a prompt of this length is taken over in production. The report then says NOT REACHED and the rest is judged; a candidate that lost a takeover its base has is no PASS. The tokens are
scored against the teacher, the base, and the arm's own cold run. `--paths hand` runs it alone.

A reply is also judged on its own: more than 0.05 nats and 3 times above the same tokens of its arm's cold run is a FAIL, because foreign state ruins single replies and a mean over all of
them cannot tell. **What is proven** (2026-12-24, Qwen4-35B-A3B): the serve from an unfinished write. The commit with the first fault gives 4.00 and 3.00 nats in two of eight replies, the
repaired one at most 0.017. **What is not:** the takeover in place. Its requests run, and the defective commit gave the same tokens there as the repaired one. A change of cache restore, cancel,
eviction or draft rollback therefore still needs tests of its own and a second review.

**A busy cache.** A third server has room for a few checkpoints only; before anything is scored, texts of their own fill it until checkpoints are evicted. The three turns of a conversation arrive at once, beside a request that continues the conversation and
whose client leaves, once after the first text of its reply (a keep-alive during a long prompt is none) and once while its long prompt is computed (orphan adoption is off here, so leaving is a cancel); then the three turns are asked again. Their replies are scored against the reference and
against the same reply decoded alone (`short_busy:decode`). A capture
without 24 rows dropped in a reply, 24 in a prompt, 24 evictions and restores in half of the second requests fails. A capture that is started again begins anew, because the proof is what the whole load did.

The errors of this suite are wider than the bootstrap says: Student's tails for 96 conversations, and 1.6 for `short_reject` and `short_busy`, whose concurrent rows
join at another step in every run (the factor of `rows`). The short paths keep 25 % / 2 points at `--level release` too. The replay of a repeated prompt's last tokens, which
production uses, is switched off in this suite: a fault there is not seen here.

**The teacher** also runs every window of this suite with the input moved by one float32 unit. Where that alone moves the first answer token by more than 0.02 nats, the model does not fix the answer and no
arithmetic is right: the prompt is left out of the `:answer` paths, and the report says how many were. With fewer than 60 prompts left there is no verdict on them. On
Qwen4-35B-A3B-oQ4e-mtp these are 16 of 288 prompts, with and without a thought alike: exact float32 fixes almost every answer, in one span or in two. The served bf16 arithmetic is what
moves them. It costs about 0.13 nats and 14 % of the first choices at the first answer token, against 0.02 nats and 5 % on plain text.

`yunshu-verify quality MODEL --base REF --paths short --calibrate` captures the base twice and three fp32 reduction arms. It says whether sound arms pass and how far two runs of one commit
lie apart.

`scripts/kldcap/qask.py` holds everything that changes a capture of this suite (texts, groups, settings, drafts, when a client leaves). Its source is the fingerprint: after an edit
both arms are captured again.

Three more capture jobs per arm and two for the teacher, in directories of their own: the captures of the other paths are not repeated.

### The change must have run

A verdict over captures that never entered the change says nothing about it: one change passed 13 of 13 paths, 12 bit-identical, while neither of its two
new code paths ran once. The capture servers therefore record, per request group, every source line of the candidate's packages they ran and every
engagement counter (`_ran.json`, `scripts/kldcap/ran.py`; what loading and the warm-up request ran is kept apart), and the verdict holds the diff
between the two trees against it (`python/yunshu_verify/diffrun.py`). PASS becomes INCONCLUSIVE when:

* the change adds engagement counters and one of them is 0 (all of them: the change did not run; some: name the test of each with `--covered-elsewhere`), or
* a changed block never ran. A block is the changed statements of one suite: a function's body, one branch of an `if`, a loop's body. This needs no
  counter, so it is also the rule for a change that adds none. A block counts as run when any of its changed statements did. New suites that only
  raise, return a constant or log, and `except` handlers, are listed in the result file and not required; a changed `return` is. A changed constant or setting needs a function that names it to have run; a changed file that is not Python counts
  only when a scored path differs from the base; or
* the change holds something executed lines cannot show. The report lists each as `not judged`: statements in another order or under another branch, a
  name imported from another module, a class's bases, another `except` type or a new handler around old code, a function, constant or file taken away,
  a new module-level call; or
* the candidate changes no engine code at all: there is nothing to judge.

`--covered-elsewhere FUNCTION=tests/unit/test_x.py` (repeatable) names the test that covers what the captures cannot:

* a block the gate's requests do not reach: another modality, an eviction under memory pressure;
* code that runs only while the server loads or warms up: kernel installers, builders that cache their result, a body `mx.compile` traces once. Loading
  never counts as run, because the load probes and the warm-up request score nothing; the report says `ran only while loading or warming up`;
* every `not judged` change. A name the candidate no longer has is written `module:name`, and the test must mention the module.

The candidate can carry these tests in `python/yunshu_verify/quality_coverage.json`, keyed by exact
`<package>/<file>.py:<qualified_function>` with a list of pytest node-ids. The gate runs the selected tests on CPU with a fresh
`HOME`; only passing tests that execute the changed block count. Skips, xfails, collection failures, and a test that merely
mentions a function leave the block uncovered. Constants need an executed reader. The result stores the tests and their executed
lines. Changed gateway and console functions also need this evidence when captures do not reach them; idle engagement counters remain
unanswered even when another block has a passing test. Explicit `--covered-elsewhere` entries remain available for manual review.

The file must exist in the candidate and mention the function. It is printed and stored with the verdict, and it never excuses counters that are all 0. Comments, docstrings, formatting and a function moved unchanged are not changes. FAIL stands whatever ran.

A candidate captured by an older tool has records but no trace: it is captured again beside them, in `<key>.ran`. The old directory is never changed
(it can be another verdict's base), and bases and references are reused as they are. Every result file names the model, both commits, the plan, the noise check and the time.

### Calibration, power, cost

The rule is `scripts/kldcap/qrule.py`. Measured on stored captures of Qwen4-35B-A3B oQ4e (12-05 to 12-22).

| | significance | margin of a PASS (KLD / top-1 points) |
|---|---|---|
| prefill-type paths | t > 3.5 (`long_prefill`: the error between texts) | 10 % / 1.0 |
| single-row decode paths, each | t > 3.5 | 25 % / 2.0 |
| single-row decode paths that differ, together (`decode_pooled`) | t > 3.5 | 10 % / 1.0 |
| `rows` | t > 3.5 with the SE x 1.6 | 15 % / 1.5 |

* **3.5.** About 110 cells at a 5 % false-FAIL rate need 3.3 if they are normal. In practice a change that moves every token fails about 1 time in 10 without being
  worse (0.1 to 2.7 % per path), one that moves few tokens almost never. On 420 ordered pairs of 21 neutral arms per path, 18 of 3,780 path comparisons fail (at
  most 8 of 420 on one path, `apc_prefill`), and all 43 stored neutral captures pass every path against their base.
* **SE x 1.6 for concurrent rows.** Which decode step the four rows join varies from run to run: 101 captures that agree bit for bit on the other paths hold 50 different
  `rows` records, and two source trees captured twice gave two records each. The spread of their differences is up to 1.6 times the bootstrap SE. Of 2,450 such pairs none
  fails and 84 are INCONCLUSIVE.
* **What a PASS on one decode path means: no broad loss of 25 %.** A loss that sits in a few texts can hide: with a true loss at the margin a path still passes in 9 to 18 %
  of cases when it is all in 1 % of the tokens, and in 19 to 41 % when it is all in one stretch of text in ten (prefill paths 0 to 9 %). What the texts do not
  contain cannot be seen. The decode paths together (6 and 14 %) and the release level (more texts) are the protection.
* **The margins are a decision**, not a measurement: what a PASS promises. For scale, one middle layer's scales rounded to 3 mantissa bits costs 22 to 43 % KLD and 0.3 to 1.4 points.

Until 12-22 the threshold was a critical value taken from the neutral arms: the largest `t` of any pair, times a factor computed from that same pair. One `rows` record that
happened to score better than usual, used as the base, gave 4.81 x 1.79 = 8.63 for every path; this guide still said 2.77. Of the 26 PASS verdicts given at 8.63 none had a cell
above 2.67, and all of them pass the statistics of the present rule.

What a change that perturbs every token (another attention kernel, another numeric path) must lose to be failed four times in five, with the present number of tokens:

| path | tokens | KLD | top-1 points |
|---|---|---|---|
| `long_prefill` | 14 texts, 272,000 | 5 % | 0.3 |
| `apc_long_prefill`, `apc_ssd_prefill` | 40,462 | 5 to 6 % | 0.3 |
| `prefill` | 53,732 | 8 % | 0.4 |
| `chunk` | 24,564 | 12 % | 0.5 |
| `apc_prefill` | 13,044 | 18 % | 0.7 |
| `rows` | 8,192 | 17 % | 1.1 |
| `spec` | 4,608 | 17 % | 1.1 |
| `decode` | 3,584 | 34 % | 1.5 |
| `long_decode` | 1,536 | 28 % | 2.1 |
| `apc_decode` | 1,536 | 37 % | 2.4 |
| `decode_pooled` | the above that differ | 10 to 13 % | 0.8 |

A change that only reorders a reduction moves far fewer tokens and is seen at well under 1 %. More decode tokens (more windows, not more steps of the same two texts) are what
lowers the decode rows of this table.

**Two levels.** `--level release` scores 6,000 to 20,000 decode tokens per path (more steps, more windows, the 65K window cut at five depths) and holds every single decode
path to 10 % / 1 point. It costs about 15 GPU minutes per arm on Qwen4-35B-A3B instead of 7; the reference serves both levels.

**The long-term anchor.** Each change is compared with the one before it, so losses under the limit could add up. Every verdict therefore also compares the candidate
with one arm that does not move (`scripts/data/quality_anchor.json`), on the positions both scored, at no GPU cost: every path, and `long_prefill` by text, kind and position band. Worse than the anchor means
no PASS. A release needs the comparison, and it must exclude a loss too. The anchor's records are checked against a digest; moving the anchor is a commit, and the file keeps the one before it.

The anchor of Qwen4-35B-A3B oQ4e was moved on 2026-12-26 from 2026-12-10 (`b783ed4f9c84`) to `48ddd373d`, the server installed that day, because the engine had become so much closer to the teacher that a loss of about 30 % would
have fitted in between. (A first move, to `048d49b9d` on 12-25, held captures with `MLX_ENABLE_TF32=0`; it is undone.) A reset forgives what was lost until then, so this is what had changed. Nothing was lost on any path the old anchor has:

| path | tokens | KLD 12-10 | KLD `48ddd373d` | change | top-1 % 12-10 | top-1 % `48ddd373d` |
|---|---|---|---|---|---|---|
| `prefill` | 53,732 | 0.0205 | 0.0144 | -30 % | 94.6 | 95.6 |
| `decode` | 3,584 | 0.0226 | 0.0133 | -41 % | 94.9 | 96.2 |
| `rows` | 8,192 | 0.0173 | 0.0116 | -33 % | 95.4 | 96.3 |
| `chunk` | 24,564 | 0.0185 | 0.0129 | -30 % | 95.3 | 95.9 |
| `long_prefill`, the two windows | 80,462 | 0.0112 | 0.0079 | -30 % | 96.2 | 96.8 |
| `long_decode` | 1,536 | 0.0191 | 0.0128 | -33 % | 92.5 | 93.9 |
| `spec` | 4,608 | 0.0190 | 0.0124 | -35 % | 95.3 | 96.1 |
| `apc_prefill` | 13,044 | 0.0166 | 0.0119 | -28 % | 95.7 | 96.5 |
| `apc_decode` | 1,536 | 0.0213 | 0.0132 | -38 % | 94.3 | 96.0 |
| `long_spec` | 1,536 | not captured | 0.0128 | | | 93.9 |
| `apc_long_prefill`, `apc_ssd_prefill` | 40,462 | not captured | 0.0080 | | | 96.7 |
| `apc_long_decode`, `apc_ssd_decode` | 1,536 | not captured | 0.0127 | | | 93.9 |

Where the old anchor has no capture, nothing is known about what was lost before. No other model has an anchor. For scale, `48ddd373d` on Qwen3.5-9B 4-bit: KLD 0.0010 on `prefill` and `long_prefill`, 0.0013 on `chunk`, 0.0021 on
`apc_prefill`, 0.0011 on the long restored prefills, 0.0005 to 0.0007 on the decode paths; top-1 97.6 to 98.7 %.

| positive control | paths FAILed |
|---|---|
| logits x 0.97 | 6 of 9, and pooled |
| logits scaled per path | the three prefill paths: x 0.97 on `prefill` (3.2 % of the KLD against a floor of 1.4 %), x 0.97 on `chunk` (3.4 % / 1.4 %), x 0.975 on `long_prefill` (4.3 % / 2.5 %) — FAILs all three |
| tie order reversed on equal top logits | `prefill`, `chunk`, `long_prefill`, and pooled |
| logits rounded to a 0.25 grid | 9 of 9 |
| one middle layer's scales / biases rounded to 3 mantissa bits | 8 of 9; `apc_decode` INCONCLUSIVE |
| every norm eps 1e-3 | 9 of 9 |

`--calibrate` checks the rule on another model: no neutral arm may FAIL, and at least one must move half of its tokens, or the model's noise is unknown and its verdicts are
INCONCLUSIVE. `python -m kldcap.qrule` does the same on captures that are already stored. On Qwen3.8-Flash-Next the check does not hold yet (one arm, dense QSA prefill,
fails `prefill` at t 3.6): it needs more neutral arms before that model can PASS. A synthetic Monte Carlo of the statistics is `scripts/kldcap/qmontecarlo.py`.

Cost on a 35B-A3B: six capture jobs per candidate; the statistics take about ten seconds of CPU.

### CPU fault audit of existing captures

`kldcap.qfaults` reads stored captures without changing them and runs the same CPU score and verdict functions against faults injected into memory. It reports Gaussian noise at several strengths, a wrong input token or canonical position, NaN, truncation, a row assigned to another position, corruption confined to decode or to one long text, and the reverse comparison. A permutation that preserves each row's canonical position is a sound control. Noise is an approximation over the retained top-K logits plus one residual-probability bucket; full-vocabulary logits are not stored. Small losses within the published margins may PASS. A substantial planted loss that unexpectedly PASSES is flagged as a finding; the script changes no threshold.

```bash
HOME=$(mktemp -d) PYTHONPATH=python:scripts scripts/dev/cputest /path/to/venv/bin/python -m kldcap.qfaults \
  --base "$YV_KLD_CACHE/qgate/anchors/Qwen4-35B-A3B-oQ4e-mtp-20261226" \
  --ref "$YV_KLD_CACHE/qgate/teacher-main-5295f9a6f205cba8" \
  --texts-ref "$YV_KLD_CACHE/qgate/teacher-texts-06942008ca60a3b0" \
  --out /tmp/quality-faults.json
```

The reference and base must score the same checkpoint and tokens. `--texts-ref` includes the forty stored long texts and judges the single-text fault together with the two long windows. The JSON records source directories, seed, bootstrap count, rule version and verdicts; stdout is the fault / strength / verdict table. This audit checks the verdict's detection behavior, not the quality of a new engine revision.

### Rules

* PASS needs every path PASS. FAIL when any path fails. INCONCLUSIVE (does not ship) on a loss that is not excluded, a missing or failed job, a missing or failed
  noise check, a path that did not engage, too few tokens, or a reference that is missing. Exit codes 0 / 1 / 2 (3: jobs still pending with `--no-wait`).
* Cost: six capture jobs per arm (A: plain / rows / chunk, B: long / spec, C: apc, D / E / F: the long APC cells above), each under 20 minutes; the reference (5 shards) and the base are cached
  per (source key, checkpoint, runtime, corpus) and the noise check per (model, corpus), so a warm candidate pays only its own three jobs.
* A candidate that is a patch of the base (a probe) is passed as `--cand base-ref --cand-mode MODE` (`scripts/kldcap/qhooks.py`).
* The corpus is `scripts/data/quality_corpus.jsonl` (`scripts/data/build_quality_corpus.py`): 28 windows of 2,048 tokens and two long windows.


Calibration defaults to `n-rms2`, `n-rms4`, and `n-rms8`: different splits of fp32 RMS sums, keeping products, partial sums,
normalization and weights in fp32. They patch the fast RMS operation used by dense/GDN paths and Qwen4's grouped, zero-centered
RMS factory. CPU tests measure their error against fp64, including odd widths. The captures still have to demonstrate movement
on the checkpoint in three arms on every moved path; a precision test is not calibration. The hook implementation participates in these arms' cache keys.
Legacy `n-ragged64`/`n-ragged256` are explicit alternate-precision diagnostics, and `n-ulp*` change weights; neither certifies noise.
The gate refuses a base that is not an ancestor of the candidate before scheduling any captures. Near-zero KLD reports include
absolute nats alongside percentages; the existing 0.0002-nat size floor, significance threshold, and margins are unchanged.
