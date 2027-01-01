# Verification

`scripts/dev/yunshu-verify` checks a change to Yunshu and records what happened. Use this page to run a check and to read its verdict.

A shorter introduction is in the web documentation: [Verification](../../frontend/docs/developers/verification.mdx). Why the rules are what they are, with the measurements behind them, is in [VERIFICATION_EVIDENCE.md](VERIFICATION_EVIDENCE.md).

## Which check to run

| You changed | Run |
|---|---|
| A setting, route or command | `scripts/dev/yunshu-verify coverage` and `scripts/dev/yunshu-verify run` |
| Anything that can change output | `scripts/dev/yunshu-verify quality <model> --base <ref> --cand <ref>` |
| Speed, memory or behaviour | `scripts/dev/yunshu-verify ab --base <ref> --cand <ref> --model <id> --suite quick --label <name>` |
| A refactor meant to be lossless | `scripts/dev/yunshu-verify ab --base <merge-base> --cand <commit> --model <id> --suite identity,apc --refactor --label <name>` |
| A release | `scripts/dev/release_check <ref>` |

- Every command takes `--help`, and `--help` is the authority on flags.
- Only `PASS`, `N/A` and `EXCLUDED` are green. `INCONCLUSIVE` does not ship.
- Anything that loads a model on the GPU goes through the GPU queue, `scripts/dev/gpuq`.

## Quality gate: `yunshu-verify quality`

Bit identity (speculation on == off, solo == concurrent, prefix-cache hit == cold) is not a gate. Quality is. A change ships when it lowers quality on **no** serving path. A change that only reorders arithmetic (another reduction split, chunking or kernel of the same math) must not fail.

```bash
yunshu-verify quality <model-dir> --base <git ref> --cand <git ref or checkout>
yunshu-verify quality <model-dir> --base <ref> --calibrate    # neutral arms: does the rule hold on this model
yunshu-verify quality <model-dir> --base <ref> --controls     # positive and negative controls: detection power
```

### Read the verdict

| Exit code | Meaning |
|---|---|
| 0 | `PASS`: every path passed |
| 1 | `FAIL`: at least one path failed |
| 2 | `INCONCLUSIVE`: does not ship |
| 3 | Jobs still pending (with `--no-wait`; run the same command again) |

`INCONCLUSIVE` means one of these: a loss that is not excluded, a missing or failed job, a missing or failed noise check, a path that did not engage, too few tokens, or a missing reference.

Read these lines of a report too:

- `IDENTICAL`: every judged path was captured and every recorded field equals the base's. The change must still have run.
- `READ THIS VERDICT BY HAND`: fewer than three neutral arms move this model.
- `NEAR THE LIMIT`: a path passed with less than 5 % of a limit to spare.
- `OLDER REFERENCE`: the exact reference was too large for this checkpoint. Read a `FAIL` by hand.
- `SHORT SUITE, READ BY HAND`: what the short-prompt suite could not decide.

Captures are queued with `--serving-ok`: teacher-forced logits do not depend on timing, so they run beside production traffic. Memory is still admitted by `--mem-gb`. A capture that gpuq marked contended is counted in the verdict's totals and does not make it `INCONCLUSIVE`. Only speed measurements (`--quiet`) wait for an idle server.

### What is compared

Each arm (base, candidate, and the reference) is captured teacher-forced: the true continuation is forced at every draw. Every scored position carries:

- KLD(reference || arm);
- the regret `nll_arm - nll_ref` of the true next token;
- whether the top-1 equals the reference's.

Candidate and base are compared on the same tokens. Tokens of one window are correlated, so the bootstrap resamples blocks of 256 consecutive positions, stratified by text domain. A window or a single token is never the unit. The measured autocorrelation of the per-token KLD is reported per run.

Cells are means, not worst cases. Per path they are:

- the mean KLD difference;
- the mean regret difference (the per-token NLL delta);
- the top-1 agreement;
- the paired difference of the rate of tokens above the base's own p99 and p99.9 of KLD and of regret;
- the per-domain means of KLD and regret.

A cell exists only when the tokens behind it can decide it: means need 1,500 tokens, p99 needs 8,000, p99.9 needs 50,000, and all need at least 6 blocks. A path without a testable cell is `INCONCLUSIVE`.

### The rule

Each cell is standardized: `t = difference / bootstrap SE`. The worse direction is positive, so an improvement passes.

- **FAIL**: a cell is worse by `t > 3.5` **and** by at least 0.3 % of the path's mean KLD. `t` alone says nothing about size.
- **PASS**: no cell fails, the 95 % upper limit of the loss in mean KLD and in top-1 agreement is under the path's margin, and the single-row decode paths that differ also pass together under a tighter one. Every verdict prints both limits: what it excludes, and the smallest loss it would have failed four times in five.
- A path whose records are bit-identical to the base's passes.

| Paths | Margin of a PASS (KLD / top-1 points) | Significance |
|---|---|---|
| prefill-type | 10 % / 1.0 | t > 3.5 (`long_prefill`: error between texts) |
| each single-row decode | 25 % / 2.0 | t > 3.5 |
| decode paths that differ, together (`decode_pooled`) | 10 % / 1.0 | t > 3.5 |
| `rows` | 15 % / 1.5 | t > 3.5 with the SE x 1.6 |

The SE of `rows` is scaled by 1.6 because which decode step the four concurrent rows join varies from run to run.

**A loss must have a size.** On every path and model, a loss of KLD, or of the probability of the true next token, counts only from **0.0002 nats** per token. It then still has to pass the shares above. A margin or a cap below 0.0002 nats is raised to it. This is a mean over tokens: a loss on few tokens can be larger there, which is what the bands, kinds and tails are for.

**Positive controls.** Every verdict computes its own from the base's stored records, at no GPU cost, and they must FAIL. If one does not, the comparison could not have seen such a loss, and the verdict is `INCONCLUSIVE`.

- Logits scaled down on three prefill paths. Each path walks the scales 0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96 and takes the first whose own KLD cost reaches 1.5 x that path's floor. The report prints the scale, its cost and the floor.
- Logits x 0.97 on three prefill paths, and logits x 0.95 on the decode paths together (+10 % KLD, the margin).
- Another first choice on 2 % of the tokens, on the prefill paths and on the decode paths together.

Concurrent rows and the cache paths have no control of their own. Only the margin protects them.

**What a PASS on one decode path means: no broad loss of 25 %.** A loss that sits in a few texts can hide. The texts do not contain everything either. The decode paths together and the release level are the protection. With a true loss at the margin a decode path still passes in 9 to 18 % of cases when it is all in 1 % of the tokens, and in 19 to 41 % when it is all in one stretch of text in ten (prefill paths 0 to 9 %).

### Paths

Every path must pass. "Tokens" is per arm.

| Path | What is scored | Tokens |
|---|---|---|
| `prefill` | cold single-row prefill of 28 windows x 1,919 positions (7 per domain: prose, code, math, zh) | 53,732 |
| `decode` | the same requests' forced decode steps through the one-row decode kernels | 3,584 |
| `rows` | four rows (one window per domain) decoding in one batch, seven times | 14,336 |
| `chunk` | cold prefill of the 28 windows in 512-token chunks instead of 2,048 | 57,316 |
| `long_prefill`, `long_decode` | a 17K and a 65K window: cold prefill, then 768 forced steps each past the 16K keys where the decode attention kernel changes. The prefill is judged with forty more texts of 16,000 tokens | about 274,000 prefill + 1,536 decode |
| `spec` | verify windows of T = 2, 3, 4, 6, 8 with an oracle draft: the true continuation is fed as the draft, so no drafter is needed and only the target's logits are scored | 10,752 |
| `long_spec` | the same on the long windows | 1,536 |
| `apc_prefill`, `apc_decode` | after a prefix-cache restore (a seed request, then the full prompt): the prefill of the uncached suffix and the decode behind it, scored against the cold reference | about 30,000 prefill + 3,584 decode |
| `apc_long_prefill`, `apc_long_decode` | the same behind a RAM-tier restore of an 8K and a 32K prefix of the two long windows (at least 4,096 tokens restored), and of the first half of the forty long texts, whose second half is scored | about 360,000 prefill + 1,536 decode |
| `apc_ssd_prefill`, `apc_ssd_decode` | the same behind an SSD-tier hit: the seeds run on one server, which persists its checkpoints when it stops, and the requests on a second server on the same HOME. Every reply must report `cache.tier = ssd` and at least 4,096 cached tokens | same |

The engagement checks (rows really sharing a batch, verify windows with T > 1, restored prefixes) must show that the path ran, or it is `INCONCLUSIVE`. The long cache paths are judged on what each request's own reply reported it restored. Of the neutral arms only `n-ragged64` and `n-ragged256` capture the long cache servers; the others are declared equal to the base there.

### The reference

The reference is the checkpoint with every floating parameter in float32, including the scales and biases of the packed weights, run through the stock `mlx_vlm` forward (`scripts/kldcap/teacher.py`). It runs none of the engine, fails when a layer returns another type, and sets `MLX_ENABLE_TF32=0`, because an M5 computes a float32 matmul in reduced precision by default. One capture per checkpoint serves every verdict on it. Every path joins it by window and absolute position, and the input token must equal the reference's.

A checkpoint whose teacher would need more than 96 GB (Flash-Next) keeps the older reference: the base tree's engine with dense fp32 attention and an exact fp32 GatedDeltaNet recurrence. The report says so in its second line, a `FAIL` there is read by hand, and the short prompts are left out. The noise check is kept per reference.

**One model's verdict is not another's.** Models react very differently to a change of arithmetic. Judge a shared change on Qwen4 **and** on another family, and carry no number from one model to the other.

### The noise check

A neutral arm computes the same weights another way: another order, width or kernel. The rule must not FAIL it. An arm with other weights (`n-ulp*`) is not neutral.

`--calibrate` captures the base and the neutral arms of a model. The default arms are `n-rms2`, `n-rms4` and `n-rms8`: different splits of fp32 RMS sums that keep products, sums, normalization and weights in fp32. `--neutral` names other arms. `n-ragged*` and `n-ulp*` are diagnostics and certify no noise. No neutral arm may FAIL, and at least one must move half of its tokens, or the model's noise is unknown and its verdicts are `INCONCLUSIVE`.

State on 2026-12-27: the noise check holds on Qwen4-35B-A3B. Qwen3.5-9B has none in the installed server's arithmetic yet, and neither do other models; on Qwen3.8-Flash-Next it does not hold (the dense QSA prefill arm fails `prefill` at t 3.6), so it needs more neutral arms before that model can PASS. Even on Qwen4 a sound change that moves tokens usually comes out `INCONCLUSIVE` on `decode` and is read by hand: what the tool decides alone is a `FAIL` and identical records. `python -m kldcap.qrule` runs the same check on stored captures, and `scripts/kldcap/qmontecarlo.py` is a synthetic Monte Carlo of the statistics.

A noise check counts for the paths a candidate moves, and only for them. A path moves when any recorded field differs from the base's. A path that was not captured counts as moved.

| Situation | Verdict |
|---|---|
| Nothing moves and nothing is missing | `PASS` as far as the numbers go, printed as `IDENTICAL` |
| Some paths move, and no neutral arm FAILs one of them | the rule decides |
| A neutral arm FAILs a moved path, or none was judged on it, or the model has no noise check | `INCONCLUSIVE`, names the path, read by hand. A `FAIL` stands |

A verdict needs at least three neutral arms that move the model before it stands alone. A noise check holds only for the requests it was made with: after a change of `qplan.py`, run `--calibrate` again.

### Rows that decode together

`rows` cannot be identical on every model: the four rows join the batch at another step in every run. So the base's rows are captured twice for every candidate, and the report prints the distance between those two beside the candidate's. If the two base captures are identical and the candidate is not, it is the change. The verdict on the path is still the SE x 1.6 and the margin.

### Every number must be there

A capture with a missing number is refused, whichever arm it is in: NaN or inf in any record (only the last position of a text has no next token), a record with gaps, one shorter than its text or forced reply, or two arms that scored different positions (that path is `INCONCLUSIVE`, the others are judged). The noise check and the comparison with the anchor compare what both arms computed, at least half of the smaller one. "Bit-identical" means every recorded field: the listed tokens, their log-probabilities and that of the true next token.

### Long prompts are judged by text

`long_prefill` is judged by text: the 17K and 65K windows and forty texts of 16,000 tokens (`scripts/data/quality_long.jsonl`, eight each of code, agent transcripts, Chinese, prose and tables).

- Each text gives one value, log(KLD of the candidate / KLD of the base), and the change of its top-1 agreement. Every text weighs the same. The error is the spread between the texts (Student, 42 texts, 95 % factor 2.02).
- **FAIL**: worse by at least 0.3 % with t above 3.5.
- **PASS**: no FAIL, and the 95 % range stays under 10 % KLD and 1.0 top-1 point.
- **A cap on every part.** No kind of text (the five kinds and the two windows) and no position band (below 4K, 4K to 16K, above 16K, and the last 2,048 tokens of every text) may be worse by more than 10 % KLD or 1.0 top-1 point. No single text may be worse by more than 25 % or 2.0 points. Beyond a cap the path does not PASS: it is a `FAIL` when the loss is also above t 3.5 by blocks inside the texts, else `INCONCLUSIVE`.
- The probability of the true next token is a third value per text. It can FAIL the path and has no margin.
- The two windows, judged by blocks, are a second condition, and a PASS needs both. When the rule by text passes and the windows do not, the path is `INCONCLUSIVE` and the report says that the two rules disagree.
- Every verdict checks on the base's records that another first choice on 2 % of the tokens behind 16,384 does not PASS.
- The report prints every text beside the mean, by kind, and the bands.

`apc_long_prefill` also computes the second half of each long text behind a restored first half, and is judged by text with the same caps and second condition. If one text was not captured, or was restored at another place than in the other arm, this path alone has no verdict. `apc_ssd_prefill` uses the two windows only. So do `long_decode`, `long_spec` and the replies behind the long restores; they are the weakest paths.

On a checkpoint without an exact teacher, `long_prefill` uses the two windows and the block rule.

A kind above its cap is a `FAIL` only above t 3.5, else `INCONCLUSIVE`. A ratio on a text with a tiny KLD can be large while its size in nats is nothing, so a candidate that changes where a prompt is cut can come out `INCONCLUSIVE` or `FAIL` on `apc_long_prefill` for that alone. Then read the kind in nats, text by text.

### Short prompts

An everyday turn restores a system prompt or tool list and computes 1 to 300 tokens behind it. The other cache paths do not cover that. `scripts/kldcap/qshort.py` asks 96 conversations of three turns (`scripts/data/quality_short.jsonl`, 80 to 3,800 tokens, half with tool definitions): once cold, and once through a prefix cache set up as in production (each turn, then the same turn again). They are judged twice:

- **Candidate against base**: `short_cold`, `short_restore` (the same prompt again), `short_turn` (the next turn), `short_decode`, `short_reject`, `short_busy`, and `short_cold:answer`, `short_restore:answer`, `short_turn:answer` (the first token of each answer alone).
- **Each arm against itself**: what was computed behind a cut against the same positions computed in one span, both against fp32. `:span` is the mean over all tokens behind the cut (margin 25 % / 2 points); `:answer` is the first token of the answer alone (25 % / 7 points). The bootstrap resamples conversations. A FAIL that the base does not have fails the PASS. One that the base has too is printed as a standing defect and stops a release.

**When it runs.** For a release, and for a change of cache restore, cancel, eviction or draft rollback. Every other change uses `--skip-short` (refused with `--level release`).

**What it decides.** A FAIL of one of its paths, or one reply of the handover cell with foreign state, fails the change like a main path. What it could not decide is printed under `SHORT SUITE, READ BY HAND`, and `--level release` refuses that too. A capture of it that fails is listed there and stops nothing. Blocks that only its captures ran are no evidence that the change ran: the report names them and asks for their tests.

**A change of cache restore, cancel, eviction or draft rollback needs tests of its own and a second review**, whatever the verdict says.

Details of the suite:

- **Rejected drafts.** Each reply is decoded once more with one wrong token in every draft, so the server keeps the rows before it and takes back the rest. Every later token is scored against the reference and against the same arm's decode without drafts (`short_reject:decode`). Every second conversation decodes its three turns in one batch. A capture with fewer than 200 such windows fails.
- **A busy cache.** A third server has room for a few checkpoints only, and texts of their own fill it until checkpoints are evicted before anything is scored. The three turns of a conversation arrive at once, beside a request that continues the conversation and whose client leaves, once after the first text of its reply (a keep-alive during a long prompt is not text) and once while its long prompt is computed (orphan adoption is off here, so leaving is a cancel); then the three turns are asked again. A capture without 24 rows dropped in a reply, 24 in a prompt, 24 evictions and restores in half of the second requests fails. A capture that is started again begins anew. Replies are scored against the reference and against the same reply decoded alone (`short_busy:decode`).
- **A handover** (`scripts/kldcap/qhand.py`) covers a prefix taken out of an unfinished disk write, and the next turn taking over the last turn's checkpoint in place. It uses the 17K and 65K windows, starts disk writes 2 s late, sends two concurrent prompts behind a checkpoint that lives only in its write (0.1 GiB of cache) and a next turn at once, then kills the server and restores the files written meanwhile. Its captures fail when the code has one of the two ways and its counter stayed 0. Exception: when every next turn finds its checkpoint in memory with less room than its prompt needs, no takeover can happen; the report says `NOT REACHED` and the rest is judged. A candidate that lost a takeover its base has is no PASS. The cell sets `YUNSHU_APC_REFERENCE_MIN_GB=0.05` (production default: 4 GiB), so a takeover seen here is no evidence about that prompt length in production. `--paths hand` runs it alone.
- A reply is also judged on its own: more than 0.05 nats and 3 times above the same tokens of its arm's cold run is a `FAIL`.
- **Errors** are wider than the bootstrap says: Student's tails for 96 conversations, and x 1.6 for `short_reject` and `short_busy`. The short paths keep 25 % / 2 points at `--level release`. The replay of a repeated prompt's last tokens, which production uses, is switched off here, so a fault there is not seen.
- **Unstable prompts.** The teacher also runs every window with the input moved by one float32 unit. Where that alone moves the first answer token by more than 0.02 nats, the prompt is left out of the `:answer` paths and the report says how many. With fewer than 60 prompts left there is no verdict on them.
- The report ends with the engagement counters each request group moved, and those of the files it ran that no cell moved (`NOT ENTERED`).
- `yunshu-verify quality MODEL --base REF --paths short --calibrate` captures the base twice and three fp32 reduction arms.
- `scripts/kldcap/qask.py` holds everything that changes a capture of this suite. Its source is the fingerprint: after an edit both arms are captured again.
- The suite adds three capture jobs per arm and two for the teacher, in directories of their own. It takes about 17 GPU minutes per arm on Qwen4-35B-A3B (the main paths 6).

Tool prompts alone do not show arithmetic losses. "No worse on the tool prompts" says that decisions hold, not that the arithmetic is as exact; only the KLD paths say that.

### The change must have run

A verdict over captures that never entered the change says nothing. The capture servers record, per request group, every source line of the candidate's packages they ran and every engagement counter (`_ran.json`, `scripts/kldcap/ran.py`). The verdict holds the diff of the two trees against it (`python/yunshu_verify/diffrun.py`). `PASS` becomes `INCONCLUSIVE` when:

- the change adds engagement counters and one is 0 (all of them 0: the change did not run; some: name the test of each with `--covered-elsewhere`); or
- a changed block never ran. A block is the changed statements of one suite: a function's body, one branch of an `if`, a loop's body. A block counts as run when any of its changed statements did. New suites that only raise, return a constant or log, and `except` handlers, are listed in the result file and not required; a changed `return` is required. A changed constant or setting needs a function that names it to have run. A changed file that is not Python counts only when a scored path differs from the base; or
- the change holds something executed lines cannot show. The report lists each as `not judged`: statements in another order or under another branch, a name imported from another module, a class's bases, another `except` type or a new handler around old code, a function, constant or file taken away, or a new module-level call; or
- the candidate changes no engine code at all.

`--covered-elsewhere FUNCTION=tests/unit/test_x.py` (repeatable) names the test that covers what the captures cannot:

- a block the gate's requests do not reach (another modality, an eviction under memory pressure);
- code that runs only while the server loads or warms up (kernel installers, builders that cache their result, a body `mx.compile` traces once). Loading never counts as run;
- every `not judged` change. A name the candidate no longer has is written `module:name`, and the test must mention the module.

The file must exist in the candidate and mention the function. It is printed and stored with the verdict, and it never excuses counters that are all 0.

The candidate can also carry these tests in `python/yunshu_verify/quality_coverage.json`, keyed by exact `<package>/<file>.py:<qualified_function>` with a list of pytest node ids. The gate runs the selected tests on CPU with a fresh `HOME`; only passing tests that execute the changed block count. Skips, xfails, collection failures and tests that merely mention a function leave the block uncovered. Constants need an executed reader. Changed gateway and console functions need this evidence too when captures do not reach them.

Comments, docstrings, formatting and a function moved unchanged are not changes. A `FAIL` stands whatever ran. A candidate captured by an older tool has records but no trace and is captured again beside them; old directories are never changed.

### Levels and the long-term anchor

The default level is `change`. `--level release` scores 6,000 to 20,000 decode tokens per path (more steps and windows, the 65K window cut at five depths) and holds every single decode path to 10 % / 1 point. It costs about 15 GPU minutes per arm on Qwen4-35B-A3B instead of 7. The reference serves both levels.

Each change is compared with the one before it, so losses under the limit could add up. Every verdict therefore also compares the candidate with one fixed **anchor** arm (`scripts/data/quality_anchor.json`) on the positions both scored, at no GPU cost. Worse than the anchor means no `PASS`. A release needs the comparison, and it must exclude a loss too. The anchor's records are checked against a digest. Moving the anchor is a commit, and the file keeps the one before it. Only Qwen4-35B-A3B has an anchor.

### What a run can detect

For a change that perturbs every token (another attention kernel or numeric path), the loss it fails four times in five:

| Path | Tokens | KLD | Top-1 points |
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

The token counts of this table are those of the stored captures it was computed from, which differ from the path table above. A change that only reorders a reduction moves far fewer tokens and is seen at well under 1 %. A loss under a cap in one kind of text alone can pass.

### Cost and caching

Each candidate needs its own capture jobs: one per server (plain / rows / chunk, long / spec, cache restores, the two long cache servers) and one for the long texts. Each job is under 20 minutes. The reference (5 shards) and the base are cached per (source key, checkpoint, runtime, corpus), and the noise check per (model, corpus).

A candidate that is a patch of the base is passed as `--cand <base ref> --cand-mode MODE` (`scripts/kldcap/qhooks.py`). The base must be an ancestor of the candidate, or the gate refuses before scheduling anything. The corpus is `scripts/data/quality_corpus.jsonl` (built by `scripts/data/build_quality_corpus.py`): 28 windows of 2,048 tokens and two long windows. Near-zero KLD reports show absolute nats beside percentages.

### What changes a capture key

The dependency boundary is `scripts/kldcap/qidentity.py`. A judge-only commit or uncommitted judge edit shares its captures with the original serving source. Runtime, checkpoint, effective switches, mode, corpus and plan still count.

| Class | Files | Effect on the key |
|---|---|---|
| Serving source | `python/yunshu_engine`, `yunshu_gateway`, `yunshu_cli`, `yunshu_common`, legacy `yunshu_kv`, `pyproject.toml`, `uv.lock` | file content, including dirty edits, additions and deletions; not the commit id or the `yunshu_verify` tree. Own-interpreter wheel receipts stay part of the arm identity |
| Corpus and request plan | `qplan`, `qlevel`; capture definitions in `qask`, `qbusy`, `qhand`, `qlong`; `scripts/data/quality_{corpus,short,long}.jsonl` | only the suites and roles that use each corpus and definition change; comments, docstrings and unused imports are ignored |
| Forward and recording | `qhooks`, numerical, tokenizer and architecture helpers of `capture`, `exactgdn`, `teacher`, `teacher_long` | invalidates their users; teachers also depend on `qhooks.topk_rows`, not on engine-only installation hooks |
| Scheduling and parameters | `qrun.run_group`, `give_up`, `fill_cache`, `request_body`, server settings; busy-only `qleave` | invalidates arm captures; plain HTTP response handling is outside the key |
| Mode arithmetic | `qneutral` for `n-rms` arms | only the neutral mode's key |
| Judging and reporting | `qjudge`, `qrule`, `qstats`, `qshort`, `qhandover`, `qfaults`, `metrics`; judging functions of mixed modules; `yunshu_verify.quality*` reports | rejudges stored records, no capture invalidation |
| Transport and evidence | `qrun.ask`, `outputs`, `note_cells`, `long_cell_check`, drivers; `capture.ask/run`; `qswitches`, `ran`, `qauth`; `Recorder.note*`; `yunshu_verify` queue, target, report and judging code | not hashed. A transport edit that changes the workload must move that change into the plan or scheduling definitions |

`qidentity_baseline.json` and `qidentity_projection.json` are fixed maps, not version counters, and are not regenerated after capture edits. Older capture directories are left intact; no capture files or completion markers are renamed or rewritten.

### A capture server computes like the installed one

It starts from the environment launchd gives the installed server (`yunshu_cli.service.launch_env`), not from the shell's. Every `YUNSHU_*`, `MLX_*`, `METAL_*`, `MTL_*` and `AGX_*` variable the server has once a prompt has run is written to `_env.json` beside the records. Arms whose servers had other values are refused unless an arm asks for the value by name. The place of Qwen4's n-gram table is treated the same way. A server started twice with settings of its own has one record per part (`_env.json`, `_env.1.json`), compared with the same part of the base.

- Variables whose names contain `TOKEN`, `KEY`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL`, `BEARER` or `AUTH` are recorded as presence plus an HMAC-SHA-256 digest, never their value. A setting registered as nonsecret is kept in full. Arms and shards share the cache's 0600 `_switch_salt`; the key is never written into a record, and changing a secret changes the comparison. The tool version stays at 2, so stored arm keys remain valid.
- Each server part also writes `_settings.json` (with CLI overrides and defaults; secrets as digests). The verdict reads the installed service's plist and its `--config` or `config.toml` in its own `YUNSHU_HOME`, and prints the differences as `installed_settings`. Values are shown only for registered numbers, switches and fixed choices; paths, URLs, free text, unregistered settings and secrets are named without values. This is what was measured, not an instruction to inherit the installation's state. A missing record is reported once per arm as "not recorded"; unreadable evidence costs the note, never the verdict.

### Audit the verdict with planted faults

`kldcap.qfaults` reads stored captures without changing them and runs the same scoring and verdict functions against faults injected in memory: Gaussian noise at several strengths, a wrong input token or position, NaN, truncation, a row assigned to another position, corruption confined to decode or to one long text, and the reverse comparison. A permutation that keeps each row's position is a sound control. Noise is approximated over the retained top-K logits plus one residual bucket. A substantial planted loss that unexpectedly passes is flagged. The script changes no threshold.

```bash
HOME=$(mktemp -d) PYTHONPATH=python:scripts scripts/dev/cputest /path/to/venv/bin/python -m kldcap.qfaults \
  --base "$YV_KLD_CACHE/qgate/anchors/Qwen4-35B-A3B-oQ4e-mtp-20261226" \
  --ref "$YV_KLD_CACHE/qgate/teacher-main-5295f9a6f205cba8" \
  --texts-ref "$YV_KLD_CACHE/qgate/teacher-texts-06942008ca60a3b0" \
  --out /tmp/quality-faults.json
```

The reference and base must score the same checkpoint and tokens. `--texts-ref` adds the forty long texts. The JSON records the source directories, seed, bootstrap count, rule version and verdicts.

## A/B runs

`yunshu-verify ab` is the merge-decision tool: it measures a candidate against a base on one model and ends in one verdict.

```bash
scripts/dev/yunshu-verify ab --base REF --cand REF --model ID --suite quick --label NAME [--priority 3] [--detach]
```

- **Arms.** `--base` and `--cand` take a git ref (a commit gets a pinned worktree under a `trees` directory of the build root) or a checkout directory (used as it is; its uncommitted changes are hashed into the arm's key). The base must be an ancestor of the candidate unless `--base-not-ancestor-ok` is passed. `--base merge-base` picks the branch point. `--model` is a catalog id or a checkpoint directory. The harness runs from a frozen copy of this checkout's HEAD (`--no-snapshot` runs it from the checkout); only the server's tree differs per arm.
- **Own-venv arms.** An arm whose checkout holds `.verify-own-venv` and `.venv/bin/python` runs its server on that interpreter: a dependency-upgrade A/B. Its key carries a fingerprint of the venv's wheel receipts, so a rebuilt wheel never reuses another build's verdict. `.yv-own-venv` is accepted too. Arms without the marker use the harness's interpreter.
- **Rounds.** One gpuq job is one round: base, candidate, and candidate with `YUNSHU_DRAFT=off` (while its speculation is engaged) load one after the other, in an order that alternates. Captures (greedy digests, teacher-forced scores) are deterministic and taken in round 0 only; every round measures the speed cells. `--reps` sets the rounds (default 4, minimum 4). A round whose job was CPU-contended or paused is not a measurement: its timing cells are rerun at most twice, and a round still rejected makes the speed stage `INCONCLUSIVE`. A job that ends without its `complete` record is rerun whole.
- **Environment.** `--env K=V` applies to both arms, `--cand-env` and `--base-env` to one. These are restart-class settings and are parsed by each arm's own settings registry on the CPU first.

### Suites

| Suite | Stages |
|---|---|
| `quick` (`--quick`) | smoke, probe, identity, apc, kld, speed |
| `decode` | smoke, probe, identity, apc, speed |
| `prefill`, `scheduler` | smoke, identity, apc, kld, speed |
| `tiny` | smoke, identity, apc, speed, memory (a dry run of the tool on a small model) |
| `tiny-correctness` | smoke, identity, apc (what `--device m3` can run) |
| `memory` | smoke, identity, memory |
| `full` | smoke, identity, apc, quality, kld, speed, memory |
| `long` | identity, apc, speed_long, memory_long, longqa, conc |
| `long-gate` | identity, apc, conc |
| `long-speed` | speed_long |
| `ttft-long` | speed_ttft_long |
| `zh` | identity, speed (Chinese prompts are in the identity set) |
| `console-identity` | identity, apc |
| `spec` | gspec_identity, gspec_speed (speculation on the generic layer) |
| `probe`, `proxy`, `agentic`, `modal`, `round_profile` | the stage of that name |
| `quality`, `quality-think` | quality (MMLU-Pro, 200 items; `quality-think` 300 items with 16K-token thinking replies) |
| `kld`, `kld-ref`, `kld-decode` | kld, kld_ref, kld_ref_decode |

A comma list of stages (`--suite identity,speed`) runs them in this order: `smoke probe proxy agentic modal identity apc quality kld kld_ref kld_ref_decode speed speed_long speed_ttft_long conc memory memory_long longqa gspec_identity gspec_speed round_profile`. A name this tool does not run is refused (exit 2), never skipped.

The long trend run (base against candidate at 32K and 128K) is `python -m yunshu_verify.longtrend plan|run --base <ref>`. It wraps `ab --suite long-speed` with base reuse on, `--chunk-min` 120 (resume with the same command), memory declared from the peaks of earlier jobs, and the planned GPU minutes per model printed first.

### Stages

| Stage | What it does | Passes when |
|---|---|---|
| `smoke` | both arms serve and answer a short greeting. `--engaged log:REGEX` or `spec:MODE` proves the candidate path ran | the arms answer and every `--engaged` check matched |
| `probe` | short cold greedy decodes per arm; round counters (tokens per round with the acceptance histogram, nodes per round, rounds) and ms per round | counters match and timings are within `--probe-ms-tol` (default 3 %). An arm with no counters is `INCONCLUSIVE` when the suite runs `speed`, otherwise `FAIL` |
| `identity` | greedy digests of eight prompts (arithmetic, code, prose, two Chinese, 1K, 2K and 8K of reference notes; the 2K and 8K ones also run a follow-up turn): text, reasoning, tool calls, finish reason, token count. The candidate with drafting off must equal it with drafting on, unless `--no-spec-off` | base and candidate digests and prompt-token counts equal; speculation on == off bit for bit; the log says `draft=off` for the off arm |
| `apc` | the warm request (served from the prefix cache) against the cold one | equal, with `cached_tokens > 0` |
| `quality` | paired MMLU-Pro (`scripts/research/accuracy/paired_eval.py`), one job per arm and round, up to six rounds; each arm uses its own interpreter (or `PAIRED_PY`) and the stage refuses when it lacks dependencies | every item scored in both arms and the net difference in correct answers within the stage's bound of one (`--mmlu-n`, `--quality-thinking`). A larger gap is triaged: a few near-tie flips both ways with no broken output and identity holding pass; a systematic drop or broken output (truncation, garbage, repetition) is a bug |
| `kld` | teacher-forced top-k logprobs of five short windows | KL and top-1 agreement within the cell's `max_kld` and `min_top1` |
| `kld_ref`, `kld_ref_decode` | captures against an fp32 reference (base tree with dense fp32 attention) over 15 windows of 8K and 32K real documents: prefill, or decode through the served decode kernels; cached under `$YV_KLD_CACHE` | `KLD(ref\|\|cand) <= KLD(ref\|\|base) x 1.1 + eps` and the candidate's top-1 agreement not lower than the base's beyond the noise (`scripts/kldcap/noise.json`: eps 0.002, top-1 noise 0.001). An incomplete window fails. The prefill reference is for Qwen3.5 and Qwen4 only; elsewhere the stage is `INCONCLUSIVE` (`--arith-change-ok` makes it `FAIL`) |
| `speed` | paired resident servers in one job: cold, warm and prefix-hit TTFT (prefix from 3,072 tokens) at the `--ctx` sizes, decode on prose, code and Chinese prompts, and recorded agent requests when present | see [Speed verdicts](#speed-verdicts) |
| `speed_long` | arm sessions at 32K and 128K: TTFT, a 2,048-token decode, a follow-up after a 12 s pause | as `speed` |
| `speed_ttft_long` | only the cold TTFT of `speed_long` | as `speed` |
| `conc` | one stream and N simultaneous streams (`--conc-streams`, default 1,2), each from a warm 8K prompt | no regression beyond 5 % |
| `memory`, `memory_long` | a context ladder of 8K and 32K, or 32K and 128K: Metal peak, footprint, idle excess | at most 3 % + 0.25 GiB more than the base on each metric (see [Memory gates](#memory-gates)) |
| `longqa` | needle retrieval: four shelves at 32K and four at 128K, each cold | net difference in correct items within the bound of one, and no missing item (a larger gap is triaged as for `quality`) |
| `gspec_identity`, `gspec_speed` | speculation on the generic layer, including concurrent rows | identity and speed against the base |
| `proxy`, `agentic`, `modal` | draft depth pinned for a deterministic accepted length; teacher-forced agent transcripts and grammar validity; a fixed text corpus embedded and compared by cosine (embedding models only) | compared between arms |
| `round_profile` | candidate only, diagnostic: the Metal trace of a round in gaps and stages modes | the evidence is complete. Not a speed or identity verdict |

An arm's stage that reports nothing usable is `INFRA`; a stage that cannot decide is `INCONCLUSIVE`. Both print their numbers.

### Exit codes of `ab`

| Code | Meaning |
|---|---|
| 0 | `PASS` |
| 1 | `FAIL` |
| 2 | `INFRA_ERROR`: the tool, git, the queue, a missing arm, a refused parameter, or a stage that did not run. It always names its cause |
| 3 | `INCONCLUSIVE` |
| 4 | no verdict (nothing to run) |
| 5 | `CANCELLED`: the operator cancelled a job in gpuq. Never resubmitted |

Any stage with `INFRA` makes the run `INFRA_ERROR`, never a regression. `ab-wait` returns the same codes.

### Flags

| Flag | Meaning |
|---|---|
| `--label NAME` | required: names the run directory |
| `--reps N`, `--speed-tol PCT`, `--ctx T1,T2` | speed rounds (default and minimum 4), tolerance (default 2 %), TTFT sizes in tokens (default 1024,8192,32768; about 14.6 tokens per fact) |
| `--short` | cheaper plan with 1K and 8K only. The verdict says `SHORT-ONLY`, as does an explicit `--ctx` without a size of 32K or more |
| `--long-pairs N` | pairs of every long TTFT cell (a developer run takes 4 to 5; the public bar needs 10) |
| `--engaged SPEC` (repeatable) | smoke must see the candidate path: `log:REGEX` or `spec:MODE` |
| `--engaged-na REASON` | the change is not behind an engaged path |
| `--engaged-stage STAGE` | judge `--engaged log:REGEX` on that stage's candidate logs (a multi-row feature shows only in `conc`). Refused when the stage is not in the suite; fails closed when it left no log |
| `--no-spec-off` | skip the candidate's drafting-off arm |
| `--followup-drift-ok` | turn-2 digests may differ when token counts are equal |
| `--input-change-ok` | prompts with another token count are listed instead of failing identity (a deliberate tokenization change) |
| `--arith-change-ok` | base and candidate digests may differ; the run then requires `kld_ref` and `kld_ref_decode` to pass |
| `--spec-mode-change-ok` | the arms engage different speculative modes on purpose: candidate on == off is still checked |
| `--allow-underpowered`, `--drop-underpowered` | run, or skip, speed cells that history says cannot reach significance (otherwise the submission is refused) |
| `--refactor`, `--no-refequiv` | force or skip the [refactor equivalence](#refactor-equivalence-refequiv) gate |
| `--device m5\|m3\|auto` | `m3` runs only `smoke identity apc` of an allowlisted tiny checkpoint on the helper Mac; `auto` (default) picks it when allowed |
| `--no-ref-cache`, `--no-base-reuse`, `--base-reuse-h H` | do not reuse stored base captures or timing results |
| `--chunk-min N` | stop after N GPU minutes (exit 75); the same command resumes |
| `--budget-min M` | queue no more rounds after M GPU minutes; the verdict is `INCONCLUSIVE` |
| `--priority P`, `--detach`, `--models-dir`, `--results` | queue priority (default 3), run in the background (follow with `ab-status` and `ab-wait`), directories |

**Engagement is required.** A suite with a timing stage (`speed`, `speed_long`, `speed_ttft_long`, `gspec_speed`, `conc`, `round_profile`) must give `--engaged`, or change files that name exactly one speculative mode (a `dflash`, `mtp`, `ngram` or `draftlm` file of `python/yunshu_engine`), or give `--engaged-na`. Otherwise it is refused at submit. If the path did not run, the run ends `FAIL` ("feature not engaged") before any timing. An A/A run is exempt.

### Runs, state and results

- **Labels.** Each gpuq job is `ab-<short>-<key>`: the label itself up to 30 characters, else its first 21 characters, `-` and 8 hex digits of the SHA-1 of the label. Reusing a label with other parameters (base, cand, env, suite, model, reps) is refused, and gpuq refuses a second active job with the same label.
- **Files.** `<store>/ab/<label>-<candidate key>/` holds `state.json`, the event files, `verdict.json`, `verdict.md` (a Chinese summary and an English trend block) and `ab.log` for a detached run. Rerunning the same command re-attaches to a live job and reuses finished rounds.
- **Refusals.** A refused submission (no `--suite` or `--quick`, fewer than 2 paired reps, other parameters under the label, an underpowered plan) submits nothing, ends its output with `REJECTED: nothing was submitted to gpuq (...)` and exits 2. A run with no PASS or FAIL verdict prints `NO VERDICT: <reason>` and exits 4.
- **Spec suites.** A suite mixing `gspec_identity` / `gspec_speed` with other stages becomes two runs, `<label>` and `<label>-spec`. Both names are printed and the exit code is the first non-zero.
- **Orphans.** Every run writes `resume.json` before its first job. A detached orchestrator survives the shell that started it. `ab-orphans` lists runs with no verdict, a dead orchestrator and unfinished jobs (exit 1 when there are any); `ab-orphans --resume NAME` relaunches one. `ab-reprioritize RUN P` moves a run's queued jobs.
- **Same tree.** When base and candidate are the same git tree, `refequiv` is skipped with `refequiv skipped: same tree`; speed stages still run.
- **Trend log.** Nightly housekeeping appends a short entry to `docs/reports/PERF_TREND.md` for each merged A/B run that has a measured speed or concurrency verdict (once per run, 14 days back). Runs with infrastructure errors, undecided stages or probe- or identity-only failures are skipped.
- The result store gets a run of tier `ab` (arm cells as variants `<arm>.r<round>`, comparisons as `ab:<stage>`, GPU seconds and loads as `ab:budget`).

### Speed verdicts

A regression is worse than `max(--speed-tol, noise)` (default 2 %) on the paired per-round deltas, with all but one round agreeing, and at least 5 ms for a time metric. Regressions are confirmed with two more rounds and robust statistics. A metric whose noise is above 5 % makes the stage `INCONCLUSIVE`.

Floors, beside the percent interval:

- A time metric whose median moved by less than 0.5 ms is never a regression.
- A warm TTFT (`ttft_warm`) also has an 8 ms floor: a cell whose whole interval half-width is under it is `ok` and sampling stops; a decided percent regression or improvement still wins. The same floor applies to `speed_ttft_long` and to the underpowered check.

A trend that both arms share is not a void cell. When both drift and the ratio's growth from the first half to the second stays under the tolerance and under half of either arm's growth, the pairs decide and the row carries `common_mode_drift`. One arm drifting alone, or both at different rates, still voids or fails the cell. For warm TTFT, both arms drifting with the pair ratio moving under 8 ms is noise.

Other rules of the speed stage:

- **Long cells are the default.** Without `--ctx` there is a 32K cell: cold, warm and prefix-hit TTFT and `decode_ctx@32k`. Long cells take 4 to 5 pairs.
- `ttft_prefix` cells take up to 240 pairs; a decided cell stops early.
- A model that cannot hold two copies alternates arms per residency, 6 samples a swap, with a decode cap of 180 samples and a budget of 3,000 s.
- Every prompt is checked to fit the model window at plan time (prompt, generation, a follow-up's first reply and new turn, plus 512; named prompts, `tokens` and `facts` lists (23 tokens per fact) and paired sizes alike). What does not fit is dropped and listed (`numbers.window_dropped`); the smallest size is always kept.
- A decode sample gets its length from the prompt, never from `min_tokens` (which turns off the pipelined decode). It must complete 80 %. A single-stream sample of 8 or more steps with no pipelined step, on a model with no drafter, is `NotPipelined`: the cell is `INFRA`.
- Results report `copied`, the share of reply tokens in runs of at least eight tokens that match the prompt or an earlier reply (`approximate (retokenized)` or `not known` when there are no exact ids). Short-instruction code, prose and Chinese prompts ask for at least 300 tokens and report copied shares separately; verdict rules are the same.
- Catalog `streamed_giant` models (GLM-5.3, DeepSeek-V4) have their own profile: `decode:prose`, `decode:code` and cold `ttft_cold@1k`, 8 samples per cell per arm per residency block in A B | B A order. Group count and budget are planned from earlier runs and printed at submit. The cap is 2 hours; a tolerance it cannot reach is refused unless `--allow-underpowered`, which runs 6 groups and states the detectable effect. The tolerance is never widened.
- Catalog `speed_profile = "residencies"` models (Qwen3-Omni), whose speed differs from one server process to the next, restart both arms every residency (load order alternating), 8 samples per cell per arm, cells `decode:prose`, `decode:code`, `ttft_warm@8k`. The cap is 1 hour, and an unreachable tolerance is refused unless `--allow-underpowered`.
- A catalog row may declare `bringup_timeout_min`, the bringup session cap for that model. It never lowers the tier cap.
- A catalog trait `reasoning_cannot_disable` marks models that always reason first. The client adds the model's measured reasoning length (three probe prompts x 1.5, clamped to 256 to 4096) to every JSON request's output limit, unless the cell sets `max_tokens_exact = true`, and judges a `FAIL` whose answers were empty, cut off and reasoning only as `INCONCLUSIVE` with a `BUDGET:` reason.
- A speed `FAIL` needs an effect above the tolerance plus the minimum detectable effect. A deliberate 4 % slowdown of every decode step (2x the tolerance) is detected; a true effect near the tolerance is `INCONCLUSIVE`.

### Memory gates

`memory` and `memory_long` gate the Metal peak and Metal active bytes during the request, and the state after idle release: active bytes, other, every owner, and the idle footprint with a flat 0.5 GiB limit. The footprint and allocator cache right after a request are reported under `numbers.not_gated` and never gated.

### Keep timing measurements clean

- **CPU-heavy work** (a full Playwright run, a vite build, a test fan-out) goes through `scripts/dev/cpu-heavy [--label NAME] -- COMMAND`. It runs at nice 10 and macOS background QoS, which gpuq does not count as foreign load. `--wait-for-measuring` waits while a timing job runs and exits 75 after `--max-wait-min`.
- A Playwright command runs in two passes (`--no-split` disables). Specs listed in `frontend/browser/timing-specs.ts` run as a quiet gpuq job (1 GB, `--timing-timeout-min` default 30, `--priority` default 5); without a queue it waits as above. The rest runs at background QoS. `PLAYWRIGHT_PASS=timing` or `rest` runs only that pass; another value exits 2.
- **Contention.** A timing job is contended by sustained foreign load, not by a peak. The baseline (capped at half the bound) is subtracted; the job is contended when polls at or above `GPUQ_MEASURE_CPU_PCT` (default 25 % of the cores) cover at least 5 % of the elapsed window (decided from the first minute), or the mean excess stays at 40 % of the bound over at least five minutes. 90 % saturation flags at once. `ab` reruns a contended speed job up to twice; one still contended is void as `ENV:` (`INCONCLUSIVE`, never `FAIL`), and the measured verdict is kept in `numbers.measured_verdict`.
- **Canary.** The speed job times a matmul and a copy before its servers load and after they stop, so a rerun is judged against its own canaries.
- **One frozen tree.** A subcommand that can queue a job re-runs itself from the run's snapshot (`python/yunshu_verify/harness.py`), so the planner and its jobs run the same code and uncommitted edits are in neither. Read-only views and in-job workers are exempt. A new subcommand is a harness command by default. A submission is parsed by its own tree before it is queued, and the speed stage also checks its workload spec there, so an unknown command, flag or workload kind is an `INFRA` error at plan time. The worker checks the kinds again before loading a model, and every start imports all modules.

### Cold references

A speed cell in a session stands for a fresh process's first request only if the two agree. `yunshu-verify cold-ab --model ID` checks this as one job: three fresh servers, each timing one prompt as the process's first request, after an unrelated request and a clear of every cache tier, and behind a new nonce prefix. It passes when the median session and nonce TTFT are within `max(5 %, half the spread of the process samples)` of the process median, no tokens were cached, and the greedy tokens are identical.

### Other job facts

- A session job writes its closing record first and exits 0 (green), 1 (a cell failed), 4 (inconclusive) or 3 (a cell never ran).
- `scripts/dev/m3run --repeat N -- CMD` runs N real helper runs and ends with `REPEAT N runs: a passed, b failed, c invalid`.
- `ab` runs the refequiv gate first, and skips speed pairs when dispatch traces and host time match, when every engine-touching non-merge commit of `base..cand` declares itself lossless (`Lossless: yes` trailer or `refactor` subject; `Lossless: no` overrides). One undeclared engine commit means the gate is not the default, and `ab` prints why.
- Every commit that touches engine code says `Lossless: yes` (same tokens and dispatch) or `Lossless: no`. Commits to docs, tests, scripts and the verify tool need nothing. `scripts/dev/commit_lossless_check.py` is the commit-msg check, run by the maintainer's hooks directory (`core.hooksPath`).
- The refequiv gates run at the A/B's priority, print the queue state every 5 minutes while they wait, and declare a timeout learned from the model's finished refequiv jobs (p95 x 1.5 + 3 min).

## Refactor equivalence (`refequiv`)

A lossless refactor changes how the engine is written, not what it computes. It is judged first by what the GPU is asked to do, then by what the host spends asking.

```bash
yunshu-verify refequiv --base 75b35eade --cand fa794931f --model qwen3.8-27b-oq4e-mtp   # modes: mtp (+ dflash when the model has the trait)
```

One job starts a worker per tree (the real engine and checkpoint, under the Metal interposer `libmetalrt_trace6.dylib`, source `scripts/research/metalrt_trace.mm`). It hooks the decode and prefill steps from outside.

1. **Dispatch trace**: the ordered Metal dispatches of one decode round and one prefill span (pipeline, grid, threadgroup, binding count). `PASS` only when both are identical; a difference reports the first differing dispatch.
2. **Host overhead per round**: the MLX thread's CPU time on the same decode steps, the two engines alternating ABAB, with a bootstrap interval. The ignore threshold is the base-vs-base spread of alternate reps (2x its half-width, never below 20 us). Exact Python call counts are compared too.
3. **Speed pairs** (`ab --suite speed`) are needed only when 1 fails or 2 is slower or unclear. Otherwise the report says "no speed pair needed".

It exits 1 on `FAIL` (a trace differs, or the host is clearly slower). A trace difference from an intended change is a real finding to read. The interposer also dumps the bytes each dispatch binds, and `refequiv/cost.py` prices the round. A trace that differs only in launch shapes, with no kernel added, removed or replaced, a predicted time that moves under 1 % and host time in the noise, skips speed pairs. A changed kernel name always runs them.

`ab` runs `refequiv` first for a candidate commit whose subject starts `refactor` or that carries `Lossless: yes` (`--refactor` forces it, `--no-refequiv` skips it). A `FAIL` ends the run; a `PASS` that needs no speed pairs drops the speed stages. Without a declaration, a suite with a speed stage still runs one probe: identical traces, host time in noise and no kernel source, lock or native file difference skip the speed stages.

Both arms run in the harness interpreter, so base and candidate must run on the same MLX. Draft depth is pinned in the worker.

## Per-block performance contracts (`blocks`)

`python/yunshu_verify/block_contracts.json` (page: `docs/reports/BLOCK_ROOFLINE.md`) holds, per model, mode and context, one decode round and one prefill span attributed to blocks (embed, attention, gdn, mlp, moe, norm_residual, head, sampler): dispatches, bound bytes and GPU time.

```bash
yunshu-verify blocks --run                      # 27B and Flash-Next: submit what is missing, wait, check; exit 0 only when every planned cell holds
yunshu-verify blocks --run --model qwen2.5-7b-instruct-4bit --priority 1
yunshu-verify gate --stages blocks              # the same as an optional gate stage, for a kernel or performance change
yunshu-verify blocks --tree <ref> [--rep N]     # submit captures only; --rep N>=1 repeats a commit into <commit>-rN
yunshu-verify blocks --check [--commit C]       # check finished captures; submits nothing
yunshu-verify blocks --noise --commit C         # GPU-time spread of each block between repetitions 0 and 1
yunshu-verify blocks --write [--commit C]       # re-baseline the contract and the page (say why in the commit)
```

A run is resumable, one job per model; `--fresh` captures again. The check **fails closed**: a planned cell with no usable capture or no contract row, an empty dump, a round that does not split into layers, more than 3 % of GPU time in no block, or layer counts that are not the checkpoint's `config.json` all fail. So do a contract phase the capture lacks, a block the contract lacks, more dispatches than the contract and an unfinished command buffer. Flash-Next has no prefill rows.

Tolerances (`refequiv/blocks.py`): GPU time 10 % and 30 us, bound bytes 5 %. Dispatches, layers and bound bytes are deterministic for one commit; only GPU time carries noise.

## Release gate

```bash
scripts/dev/yunshu-verify gate --ref REF --priority P --root /path/to/gate \
  --stages install,serve-27b,families,agent-sessions,long,soak-mmlu,soak-realistic
```

The gate is `scripts/release/gate.sh` run through gpuq, one job per stage. The stage table is `python/yunshu_verify/gate_stages.toml`. The default stages are the seven above; `soak` is short for `soak-mmlu,soak-realistic`; `blocks` is optional.

- A stage passes when its check rows are all `PASS`. A `FAIL`, a non-optional `SKIP`, `CONTENDED`, a missing row or an unfinished job fails it.
- The `long` stage is the quality gate, `yunshu-verify quality <M> --base <newest release tag> --cand <commit>`, and passes only on its `PASS`. Spec-on/off bit identity is not judged.
- A failed stage does not stop the later ones. A rerun on the same commit skips stages that passed with the same evidence fingerprint (the env read, checkpoint identity, long reference and uncommitted diff), except that every stage but `long` runs again unless the install marker under the gate root names this commit. `--fresh` reruns everything.
- `--waive STAGE=REASON --waived-by WHO` records that a stage is not run for that commit. The verdict lists every waiver, and `--fresh` drops them.
- `--ref REF` pins the commit. Without it the gate runs the current tree and warns about tracked changes. `--priority` defaults to 0. `--root` (or `GATE_ROOT`) is the install and cache root, by default `gate-root` beside the result store; use an external directory. `--cell-timeout-min` caps the gate.sh jobs.
- The stage checks are written in `gate.sh`, with `scripts/release/gate_checks.py` (`sdk`, `cancel`, `long`, `family`).

`scripts/dev/release_check [REF]` is the release wrapper. It runs `ci-local` through gpuq; when that passes it launches the gate (at priority 2), `m3sweep`, `agentcompat` and `agentbench` (priority -3, non-blocking, collected later) together, and writes `verdict.json` under `<store>/release-check/<sha>/`.

Results are in `<store>/gate/gate-<sha12>/`: `verdict.json` (`overall`, `exit_code`, each stage with status, reasons and job), `verdict.md` (a Chinese summary), `<stage>.jsonl` and `gate-<stage>/results-*.jsonl`. Exit 0 means `overall` PASS, exit 1 a failed stage (or `long` without its checkpoint, `M` in `scripts/research/local.env` of the main checkout). An error before a verdict raises `InfraError`, writes none and exits 1. A missing verdict is never a pass.

## Comparison (`fullcmp`)

`yunshu-verify compare --batch B1|B2|B4 [--manifest M] [--priority P]` runs one competitor batch of `scripts/research/fullcmp_run.py` as one gpuq job. It is fail closed (`python/yunshu_verify/compare.py`):

| Verdict | When |
|---|---|
| `INFRA` | the job is not `done` with rc 0, or its log lacks the line `<batch>: N jobs done, audit clean`, or the audit manifest was not written |
| `FAIL` | a record the manifest expects is missing, or the audit exits nonzero |
| `PASS` | neither |

The batches are hours of GPU and are run by hand. The procedure is in [FULLCOMPARE.md](FULLCOMPARE.md).

## Manifest, coverage and cells

1. Everything that must be verified is read from the code's own registries, never from a hand-kept list: settings and their values, the path matrix and API matrix, routes, CLI commands, engine kinds, architecture families, diffusion pipelines, custom kernels, console pages and client functions, catalog models and every check of every old tool.
2. Every item is mapped (a test covers it), excluded (a written exclusion says why) or in the baseline of known gaps. Anything else fails `tests/unit/test_verify_manifest.py`.
3. **The baseline only shrinks.** A new setting, route or feature can never be added to it; test or exclude it in the same change.
4. Statuses are `PASS`, `FAIL`, `INFRA`, `INCONCLUSIVE`, `NOT_RUN`, `N/A` and `EXCLUDED`. A failed check is `FAIL`; an error in the tool or environment is `INFRA`; a model lacking a required trait is `N/A` with the trait named; a session that did not come up leaves cells `NOT_RUN`. A run with nothing in it is `NOT_RUN`, never `PASS`.
5. A new test is a TOML cell for a generic executor, not a script.

`yunshu-verify` replaces the older tools (`route_checks`, `scripts/verify/verify_*.py`, the M3 sweep, the release gate scripts and the comparison harness) one step at a time. An old check is deleted only after the new system covers it.

### Commands

```sh
# the manifest and the coverage guard
scripts/dev/yunshu-verify coverage                  # per-source table; exit 1 on a problem (also lints cells and parity rows)
scripts/dev/yunshu-verify coverage --list STATUS    # mapped excluded legacy baseline unmapped
scripts/dev/yunshu-verify coverage --json
scripts/dev/yunshu-verify coverage --shrink-baseline
scripts/dev/yunshu-verify coverage --init-baseline  # refused when baseline.json exists
scripts/dev/yunshu-verify manifest                  # every item: id, source file, detail
scripts/dev/yunshu-verify migrate-status [--table]  # old checks taken over by cells

# cells: in process, or one model's server session
scripts/dev/yunshu-verify run [--tier quick|merge|release|nightly|bringup] [--only GLOB]... [--cost 0|1|2]
scripts/dev/yunshu-verify run --model ID [--device m3] [--no-lock] [--models-dir DIR]
scripts/dev/yunshu-verify gpu --model ID [--tier T] [--only GLOB] [--priority 3] [--timing] [--record-golden]
scripts/dev/yunshu-verify session --model ID --run-id RID   # what m3run and the gpuq job invoke (--events FILE, --skip-done to resume)
scripts/dev/yunshu-verify nightly [--day auto|all|mon..sun] [--budget-min 120] [--priority -1] [--dry-run] [--report]
scripts/dev/yunshu-verify cold-ab --model ID [--reps 3]
scripts/dev/yunshu-verify m3sweep [--only KEY,...] [--commit REF] [--dry-run]

# candidate against base
scripts/dev/yunshu-verify ab ...                    # see A/B runs
scripts/dev/yunshu-verify ab-status RUN / ab-wait RUN / ab-reprioritize RUN P / ab-orphans [--resume NAME]
scripts/dev/yunshu-verify quality MODEL --base REF --cand REF
scripts/dev/yunshu-verify refequiv --base REF --cand REF --model ID
scripts/dev/yunshu-verify blocks [--run]            # see Per-block performance contracts
scripts/dev/yunshu-verify contracts [--model ID]    # per-block contract against docs/reports/BLOCK_CONTRACTS.json
scripts/dev/yunshu-verify train [--m3] --branch B1 --branch B2 ...   # merge train, see below

# other gates and probes
scripts/dev/yunshu-verify preflight --base REF --cand REF   # CPU only: changed python/ modules with no unit test
scripts/dev/yunshu-verify gate [--ref REF] [--stages LIST]
scripts/dev/yunshu-verify release [--dry-run] [--models focus|all] [--retry-failed] [--waive JOB=REASON --waived-by WHO]
scripts/dev/yunshu-verify probe NAME [--cand REF] [--model DIR]
scripts/dev/yunshu-verify compare --batch B1|B2|B4
scripts/dev/yunshu-verify impact --base REF --cand REF
scripts/dev/yunshu-verify optmatrix [--gaps] [--strict]
scripts/dev/yunshu-verify refactor-parity [--base REF] [--cand REF] [--symbols]
scripts/dev/yunshu-verify followups [--verdict FILE]
scripts/dev/yunshu-verify hol-probe
scripts/dev/yunshu-verify tiers

# results
scripts/dev/yunshu-verify runs [--limit 10]
scripts/dev/yunshu-verify reindex                   # rebuild the sqlite index from the event files
scripts/dev/yunshu-verify costs [--ledger 7] [--causes 7]   # GPU minutes by purpose and the top causes of lost minutes
scripts/dev/yunshu-verify recalibrate-est --model ID
```

`release` runs the release tier as one resumable plan (model sessions plus the gate's `serve-27b` and `soak`); `--dry-run` lists jobs, GPU minutes and memory. `train` merges branches in order into a private worktree (a conflicting one is dropped and named). With `--m3` one full unit-suite run on the helper covers the whole stack, a failure drops the first breaking branch and reruns the rest, and ssh drops, stalls or a missing pytest summary are `INFRA` (retried once); without `--m3` it gates the GPU refequiv set.

Exit codes: `run`, `gpu`, `nightly` and `cold-ab` exit 0 only for `PASS`. `session` exits as described in [Other job facts](#other-job-facts); its verdict is read from the events. `probe` exits 0 `PASS`, 1 `FAIL`, 2 `INFRA`. `preflight` exits 1 when a changed module has no test and is not allowlisted. `coverage` exits 1 on any problem. Usage and tool errors exit 2.

### Verification tiers

A cell's `cost` field names the cheapest tier that can catch its bug:

| Tier | `cost` | What runs |
|---|---|---|
| T0 | 0 | a CPU proof in process, no model |
| T1 | 1 | a tiny architecture checkpoint built from the family's config, on the CPU or the helper Mac |
| T2 | 2 | the real model on the GPU through gpuq (default for a cell that needs a server) |

Run the cheapest tier that can see the bug first. Only a T2 result says something about a real checkpoint. A change that can move output is decided by the quality gate; a refactor that claims an identical dispatch trace by `refequiv`.

### Item ids and levels

| Source | Id | Read from |
|---|---|---|
| setting | `setting:YUNSHU_X=<value>` | `python/yunshu_engine/settings.py` (bool: true/false; enum: each choice; numbers: default and bounds) |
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

An item is `mapped` when a spec covers it, `excluded` when an exclusion or its source says so (a matrix cell marked `na`, a documented gap with an owner, an engine kind recognised but not served), `legacy` when only an old tool covers it, and `baseline` when it is a known gap. `legacy` protects nothing once the old tool is deleted, so the new test must exist first.

A mapped item needs a level: `L0` contract (parsing, round trips, rejection of bad values, help text), `L1` engaged (the path ran and answered), `L2` quality or performance. Performance settings (speculative, engine, cache, kernels, text-engine, memory), routes, features, console pages and kernels need more than `L0`. Client functions (`ui:api/`) and CLI commands need `L0`.

### Write a test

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
| `http_case` | a sequence of requests with expectations, in process or on a server | `step`: `method path json data files params headers stream expect save poll over_context`; `${name}` uses a saved value, `${model}` is the served model id; `poll = {until, field, every, within}` repeats a GET until terminal; `over_context = {var, ratio}` saves a prompt of the context length times `ratio` words |
| `settings_contract` | parse, bounds, rejection of bad values, override > environment > config file > default, `applies` class, and that `docs/CONFIGURATION.md` is generated | none; settings come from `covers` |
| `cli_help` | every covered command answers `--help` and lists its subcommands | none |
| `node_test` | `node --test` on console tests; every covered `ui:api/` function must be named | `files` |
| `playwright` | one browser spec on one project (`INFRA` without the console's dependencies) | `spec`, `project` |
| `sdk_case` | calls through the official `openai` / `anthropic` SDKs | `sdk`, `step`: `call args expect save join sum error bytes` |
| `reasoning_split` | content and reasoning of a thinking model against evidence the server's parser did not make; stream == plain; Anthropic and Responses reasoning items | `prompt`, `max_tokens`, `budget` |
| `card_probe` | each model-card flag against a probe, both directions (claimed but broken, or working but unclaimed, fails) | `probe`: `name flag contains trait step success` |
| `tool_parse` | tool-call count, finish reason, ids, argument JSON against the schema, no raw markup, stream == plain | `tools`, `case` |
| `identity` | `mode = apc`: a hit and a partial hit equal a cold run token for token, proven by `cached_tokens`; the cold reference clears every cache tier first, and a reference that still hits is `INCONCLUSIVE`. `mode = concurrent`: n requests together equal their solo runs | `mode`, `n`, `max_tokens` |
| `error_sweep` | every probe is refused with 400/422 in the API family's error object (a 404 for an unknown model does not count); `served = true` probes run on a server | `path`, `family`, `probe` |
| `speed` | cold and warm TTFT, decode rate, concurrent throughput, next turn of a conversation. The first request is a discarded warm-up; a cold request reports `cached_tokens` 0 and a warm one above 0; noise above `max_noise` adds repeats, then `INCONCLUSIVE`; always `timing = true` | `mode` (`ttft decode concurrent followup`), `facts`, `reps`, `n`, `max_tokens`, `min_tokens`, `think_s` |
| `golden` | greedy digests (`digest`) or teacher-forced top-k scores (`logprobs`) against a golden recorded on an accepted build, in `$YUNSHU_VERIFY_GOLDEN` (default `<store>/golden`); no golden is `INCONCLUSIVE`, and `--record-golden` records one | `mode`, `prompt` / `window`, `k`, `max_kld`, `min_top1` |
| `capmatrix` | one group of `scripts/dev/capmatrix.json`; rows the model cannot serve are `N/A` | `group` |
| `memory_ladder` | a context ladder: each rung a reply or a memory refusal (a 5xx, empty reply or crash fails); Metal peak and footprint, logged admission estimate, idle release, `memory-census` (unowned > 1 GiB fails) and a follow-up | `rungs`, `margin`, `unowned_gib`, `idle_slack_gib`, `cache_slack_gib`, `pool_return_gib`, `idle_s` |
| `needle` | retrieval from a context of `facts` notes (2300 = 32K, 9200 = 128K), each a cold request; passes when every item is correct | `facts`, `items` |
| `long_ladder` | 64K to 1M and the card's window: cold and warm TTFT, decode rate, recall, memory, idle release. A rung above the window is `N/A` | `rungs`, `decode_tokens`, `idle_s`, `unowned_gib`, `idle_slack_gib`, `timeout_base_s`, `timeout_per_ktok_s` |
| `soak` | `minutes` (default 10) of mixed load with cancels and follow-ups: no 5xx, clean replies or refusals, p99 TTFT per size class against its first minute (`ttft_factor`), one answer afterwards, memory after idle. Too few samples or no cancel or follow-up is `INCONCLUSIVE` | `minutes`, `concurrency`, `first_s`, `ttft_factor`, `cancel_p`, `followup_p`, `idle_s` |
| `agent_session` | a scripted tool-using chat: each call names the expected file, the final reply recalls every needle, and each request after the first reports `cached_tokens` of at least 85 % of the previous prompt when a prefix cache is claimed | `files`, `file_tokens`, `gap_s`, `rules` |
| `agent_eval` | generated multi-turn tool tasks (`tasks`, `chains`), judged fail closed; pass rate, valid call rate, leaked markup, chain order, TTFT, cached share. A cell with `YUNSHU_KV_PRECISION=int8` is a separate cell with `@kv8` metric names | `mode`, `tasks`, `depths`, `chains_per_depth`, `pad_tokens`, `min_pass`, `min_valid`, `seed` |
| `probe` | engine round counters from the server log of a few cold decodes; no counter line is not an error (`no_counters`) | `prompts`, `max_tokens` |
| `round_profile` | candidate only: the round driver's own profile from the log; `PASS` means complete evidence | `facts`, `max_tokens` |
| `modality` | embeddings, rerank, TTS, ASR, OCR on small checkpoints | `mode`, `phrase`, `expect`, `locale` |
| `chat_contract` | token accounting and streamed usage, `n` choices, JSON mode | `mode` (`usage n_choices json_mode`) |

The other executors are in `python/yunshu_verify/executors/`.

An expectation has one subject (`status`, `json` path, `header`, `text`) and any number of operators: `eq ne type nonempty contains not_contains matches in gt gte lte len_gte len_eq absent joined_contains joined_matches joined_nonempty each_has increasing all_null null_except_last`, plus `eq_sum` (sum of other paths), `joined_eq_path`, `when` (a condition) and `distinct_words_gte`. A streamed step (`stream = true`) is read as server-sent events, with body `{events: [...], done: bool}`. Every operator has a failing example in `tests/unit/test_verify_runner.py`. Malformed cells fail `coverage`.

An **exclusion** is an `[[exclude]]` in `python/yunshu_verify/exclusions.toml` with `kind`, a one-sentence `reason`, an `owner` and an `expires` date. Expired, ownerless or reasonless entries and patterns that match nothing fail. A **model** is a `[[model]]` in `python/yunshu_verify/catalog/models.toml` (id, name, engine, family, devices, and for sessions `dir` and `traits`).

Cells judge by the served model's card, so one cell serves every catalog model: a missing trait is `N/A` or skipped with the trait named, and `!trait` requires its absence. `parity.toml` maps the old checks: `map` rows count as migrated, `partial` rows list the gap, `later` rows say what they wait for, `unit` rows name a test function that must exist, and `command` rows a `yunshu-verify` subcommand that must exist. A row is `unit` only when the test would fail on the old check's bad input.

## Sessions

A session is one server load for one model; every server cell of that model runs against it, with one server per distinct `env` group. `run --model ID --device m3` runs it on the helper Mac through `scripts/dev/m3run` (it waits for the helper's lock and runs this exact tree). `--no-lock` skips the lock; use it only while a CPU-only job holds it and nothing else uses the helper's GPU. Only small allowlisted models run there, and it judges correctness only. A server that does not come up, or a helper run that ends early, is `INFRA`. The in-process target (`run` without `--model`) starts the app once on a throwaway HOME with auth off and no model.

### Hermetic server environment

A verification server never inherits the caller's Yunshu configuration (`python/yunshu_verify/hermetic.py`).

- Every variable starting with `ANTHROPIC_`, `OPENAI_`, `CLAUDE`, `CODEX` or `YUNSHU_` is dropped (`hermetic.DROP_PREFIXES`).
- A server (`target.py`) then gets `HOME` (a caller's, else a throwaway directory removed on stop), `NO_PROXY=127.0.0.1`, `HF_HUB_OFFLINE=1` and the cell's `env`. Only the cell's `YUNSHU_*` keys become `--set` arguments. Without `--models-dir`, `YUNSHU_MODELS_DIR` is the model's library root. `HF_HOME` is not pinned: a model in the default cache needs it in the cell `env`.
- Refequiv workers also pin `HF_HOME` to the caller's cache and always disable the disk tier of the prefix cache.
- The tree preflight drops the same prefixes, sets `PYTHONPATH` to the tree and checks that each package resolves inside it.

Two checks fail closed: after a server is ready, a setting whose source is `file` or `env` that the cell did not declare is an error, and the refequiv runner checks its workers the same way. The non-default settings that remain are recorded in the verdict.

## M3 sweep

`yunshu-verify m3sweep` is the helper Mac's correctness sweep. It runs fourteen keys (`PLAN` in `python/yunshu_verify/m3sweep.py`), each one job of `scripts/research/m3sweep_jobs.py`: `env`, `wire-q25-3b`, `wire-q35-08b`, `wire-q35-9b`, `routes`, `omni-gemma`, `routes-speech`, `routes-ocr`, `routes-image`, `routes-embed`, `routes-embed2`, `agent-q35-2b`, `agent-q25-3b`, `units`. `--only` takes keys; `--commit REF` (default HEAD) sweeps a clean worktree of that commit.

- Each key is one `scripts/dev/m3run --committed` session. Checkpoints are synced by m3run and refused unless on the helper's allowlist.
- `PASS` needs exactly one `VERIFY-M3SWEEP` record, a job exit of 0, complete output with `pass` true, and device m3. A missing record, nonzero exit, incomplete or failed output or another device is `FAIL`. A stall (m3run 124), a dropped ssh (255) or the time limit is `INFRA`.
- Route coverage (every served route has a passing check) is judged only when all six routes keys run.
- The M3 is portability and correctness evidence only: no tok/s, no timing verdict. There is no queue priority, label or memory admission, and a run is synchronous.
- Output is `<build>/<sha7>-<time>/verdict.json` (`verdict`, `sha`, `jobs` with status and problems, `known_gaps`, `env_versions`, `note`), and a store run of tier `m3`. `--dry-run` prints each key's argv.

`m3run` cancels the remote run when it is killed; `m3run --cancel [JOB]` does it by hand. The census chains (`test_fullcmp_e2e*`, about 2 hours) are skipped on the bench machine unless asked for with `-m fullcmp_e2e`.

## GPU sessions

`yunshu-verify gpu --model ID` queues one job (priority 3): one server load, every server cell of the model, events ending in a `complete` record. A job that ends without it is queued once more and resumes at the first unfinished cell; a session that still does not complete leaves its cells `NOT_RUN` and is `INFRA`. A model that fails to load fails the session at once.

- `--timing` queues with `--quiet`; a contended job turns the `PASS` of every `timing = true` cell into `INCONCLUSIVE`.
- GPU caps per tier: quick 20, merge 45, release 150, nightly 120, bringup 25 minutes. Over the cap makes a passing run `INCONCLUSIVE`. A session over its estimate x 1.5 records `budget_drift_s`.
- Cells that need different restart-class settings cannot share a job; the command refuses them.
- The job runs from a frozen checkout of HEAD (uncommitted changes are not in it, and the command says so). The server must import that tree or the session fails.
- The `bringup` tier runs every served cell; with `--record-golden` it records a new model's goldens.

## Nightly

The nightly tier runs the catalog models marked `nightly = true`, one gpuq job each at priority -1 (it starts only when serving is idle), one after another. `--day auto` picks today's weekday (`nightly_days` in `catalog/models.toml`; no `nightly_days` runs every night); `--day all`, the default for a manual run, ignores days. The rotation: Monday the 27B full option sweep (`qwen3.8-27b-oq4e-mtp`, about 39 minutes); Tuesday Flash-Next; Wednesday DeepSeek-V4-Flash; Thursday GLM-5.3; Friday Qwen3-Omni-30B plus ASR, TTS, OCR and image; Saturday and Sunday the small families (Qwen3.5 9B, 2B and 0.8B; Qwen2.5-3B, Gemma-4 E4B and E2B; about 38 minutes each).

- A model whose estimate would pass `--budget-min` (default 120) is skipped and named, never half-run. `--dry-run` prints the plan.
- The 27B estimate stays under 40 minutes because `memory_ladder` is not in the nightly tier (it runs in quick, merge, release and bringup). The 128K ladder is not a nightly cell; `ab_memory_long` runs only under `yunshu-verify ab`.
- `scripts/dev/verify-nightly-install` renders the LaunchAgent and prints the `launchctl` commands; `--apply` installs it, `--uninstall` removes it. It runs `yunshu-verify nightly --day auto --priority -1` at 02:30 with output in `$YUNSHU_VERIFY_RESULTS/nightly.log`. The external disk must be mounted then.
- `yunshu-verify nightly --report` compares each model's latest run with the one before it, cell by cell, and prints the commits between. A `PASS` that is now `FAIL` or `INFRA` is a regression (exit 1). A `PASS` now `INCONCLUSIVE`, `NOT_RUN` or missing is `weakened` and does not change the exit code. No finished nightly run prints `NOT_RUN` and exits 1.

## Result store

Only results are kept, no server logs or raw captures. The default root is `verify-results` under the build root (`$YV_BUILD_ROOT`); `YUNSHU_VERIFY_RESULTS` or `--results` overrides it, and the same variable is how the console finds the store. `runs/<run_id>/events.jsonl` is append-only and the source of truth; `index.sqlite` holds `runs`, `sessions`, `cells`, `metrics`, `coverage` and `baselines` and can be rebuilt with `reindex`. Every run records the worst status of each manifest item's cells (`NOT_RUN` when none ran): one content-hashed default set per run, kept once in `coverage_sets/`, plus rows for the items that differ. Readers go through `yunshu_common/coverage_view.py`. The schema is `python/yunshu_verify/store/schema.py`.

The engine serves the store read-only for the console's Verification tab (`#/qa`, under Diagnostics). Every route needs `admin`. With `YUNSHU_VERIFY_RESULTS` unset, or an empty directory, each answers 404; a malformed query is a 400.

| Route | Answers |
|---|---|
| `GET /v1/yunshu/qa/runs?tier=&commit=&limit=` | recent runs with cell counts per status |
| `GET /v1/yunshu/qa/runs/{run_id}` | one run and its sessions |
| `GET /v1/yunshu/qa/runs/{run_id}/cells?status=` | its cells with reasons and probe summary |
| `GET /v1/yunshu/qa/runs/{run_id}/sessions` | its server sessions (load seconds, loads) |
| `GET /v1/yunshu/qa/coverage` | latest known status per manifest item over the last 30 runs |
| `GET /v1/yunshu/qa/coverage/trend?runs=` | item counts by status per run, oldest first (default 20) |
| `GET /v1/yunshu/qa/ab/{run_id}` | an A/B run: candidate, base, suite, comparison per stage, arm cells (404 for a run that is not tier `ab`) |
| `GET /v1/yunshu/qa/trend?cell=&metric=&model=&ctx=&limit=` | one metric over recent runs |
| `GET /v1/yunshu/qa/trends` | every (cell, metric, model) series |

The A/B route reads the base commit, label and suite from the run's `events.jsonl`. A trend point is one run and context length; a run that recorded a metric more than once gives the mean, and `samples` says how many.

## Probe scripts that run directly

`yunshu-verify probe NAME` runs the candidate-only probes `console`, `toolparse`, `lane_bandwidth`, `qwen4_mtp`, `searchrank`, `telemetry`, `telemetry-tiny` and `client_compat`, one gpuq job each. `python/yunshu_verify/yv_retired.toml` says where every old `yv` stage went.

The scripts below have no `probe` name. Run each as one gpuq job, from the main checkout's `.venv` with `PYTHONPATH=<cand>/python` where needed (`scripts/dev/gpuq run --help` lists the flags). `<cand>` is the candidate checkout and `M` a model directory. Each writes its own verdict; the check is noted when it is not in the script.

| Stage | Script | Command (flags after the script) |
|---|---|---|
| phaseb-identity, phaseb-speed | `scripts/research/phaseb_conc.py` | `--mode identity\|speed --ctx-tokens N --rep R --arms base cand --scenarios S --shapes greedy seeded --out f`, one job per cell; `validate_records`, `speed_verdict` |
| jump_forward | `scripts/research/probe_jump_forward.py` | `--base-src B --cand-src C --model M --reps 3 --out f`; `validate_records` |
| round-golden | `scripts/research/round_driver_golden.py` | tiny cell `--layer L --device gpu --out f`; checkpoint cell with `--model M` only after the tiny cell passed; `validate` |
| ngram | `scripts/research/probe_ngram.py` | `--src C --model M --expect engaged --reps 3 --out f` |
| ssd_ttft | `scripts/research/ssd_ttft_probe.py` | four cells in series (base r0, cand r0, cand r1, base r1), each with its own `YUNSHU_APC_DISK_DIR` and `YUNSHU_APC_MEMORY_GB=18` |
| ssd_ttft_profile | `scripts/research/ttft_warm_probe.py` | `--warm 1 --spill-context 131072 --max-tokens 512 --followup-tokens 512 --rehearse --cleanup-apc --calls --no-stacks --tag T --out f`, per (ctx, kind, arm) |
| ttft_profile | `scripts/research/ttft_warm_probe.py` | `--warm 3 --calls --no-stacks --tag T --out f`, per cell (diagnostic) |
| snapshot | `scripts/research/bench_snapshot.py` | no single command; its planner `plan_pilots` / `plan_cells` is the entry point |
| deployment | `scripts/research/deploy27b_segment.py` | pilot `--pilot`; hour-1 `--minutes 60 --seed 171`; resident load `--pilot --resident-load-gib 16`; all with `--model M --output f`; device m5, priority 0, no retries |
| deployment-idle | `scripts/research/deploy27b_segment.py` | `--model M --output f --minutes 15 --seed 17 --diagnostics` |
| service_deploy | `scripts/research/deploy27b_service.py` | `--python PY --wheel WHL --launch-method bootstrap --model M --output f` |
| respfeat | `scripts/research/respfeat_routes.py` | `--model M --tree-sha $(git rev-parse HEAD^{tree}) --device m5 --out f`, run from `<cand>`; `judge` |
| priorart | `scripts/research/priorfix_runtime_parity.py`, `priorfix_diffusion_timing.py`, `priorfix_capabilities.py` | `--kind retrieval\|classifier\|omni`; fetch the pinned reference server (commit cfe20b0) by hand first |
| evals | `scripts/research/evals_verify.py` | `--model M --src C --out f` (`HF_HUB_OFFLINE=1`, device m5, priority -1, mem 6 GB) |
| rerank | `scripts/research/rerank_reference.py`, `rerank_parity.py` | CPU oracle `nice -n 15 .venv/bin/python scripts/research/rerank_reference.py MODEL --items items.json --out ref.json`, then `rerank_parity.py --model MODEL --reference ref.json --out f` |
| embedding | `scripts/research/priorfix_embedding_parity.py` | `--model ROOT/NAME --reference REF --out f` |
| modelprobe | `scripts/research/bigmoe_probe.py` | `--model M --src C --out f` |
| websearch | `scripts/research/websearch_probe.py` | base `--baseline`; cand `--embedding-model /path/to/Qwen3-Embedding-0.6B --eval-snapshot scripts/research/data/websearch_adversarial.jsonl`; `--src ARM --model M --out f` |
| multimodal | `scripts/research/multimodal_apc.py` | per-arm cells (reps 3), then the paired-quality cell with `--parity-items` |

## Receipts

`python -m yunshu_verify.receipts ...` prints tables from the result store: `model-support` (one row per catalog model), `family-support` (per architecture family, each cell the worst newest status; no verdict is `NOT_RUN`), `compare A B` (speed by commit) and `accuracy [--model ID]` (KLD mean and p99, top-1 agreement and perplexity delta per A/B label and KLD stage).

## Not covered yet

- No on-device engagement counter: use of the ANE FFN split is read from its log lines.
- No stored speed baselines across commits: the `baselines` table exists and nothing writes it; the A/B speed stage compares one run's arms.
- No generation-quality cells for image and video, and no Realtime voice-session cells (only wire-contract cells).
- No receipts view in the console.
- `scripts/verify/verify_*.py` are still in the repository.

Coverage numbers come from `yunshu-verify coverage`.
