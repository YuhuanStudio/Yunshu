# Model family bring-up

This guide is the step-by-step path for bringing a new model family onto the round driver, as the code stands on
main at `8f9b2c48c` (release 0.1.8, 2026-12-07; line numbers below were last checked at `81c73c0f2` and may have moved). Every claim names a file and a symbol; line numbers are given only where stable. Where the code does not do what a principle says,
the gap is listed in section 5. Record results in [MODEL_SUPPORT](MODEL_SUPPORT.md), which also holds the tier definitions (first tier, tier 1, generic)
and the family x feature matrix generated from `path_matrix.json`; this page holds no receipts. A family brought up here
is generic-tier until it has its own packed layer and measured drafter choice.

## 1. Principles

**One path.** Every mlx-vlm model is a row of the round driver. The engine builds one `RoundDriver` per model with a
layer chosen by `LayerRegistry.select` (`python/yunshu_engine/round_driver/layer.py`, class `LayerRegistry`, order
`FlashNextLayer`, `PackedLayer`, `DenseLayer`, `GenericLayer`; the first whose `supports` holds wins). The generic
layer always supports the model, so every family has a layer. Text-only checkpoints are rows of the same driver, loaded
through mlx-vlm's text model classes like every other checkpoint (`LoadMixin._setup_text_only` adds their LoRA bank,
embedder and per-model settings); there is no separate loading or single-request path. See
[ROUND_DRIVER](ROUND_DRIVER.md).

**Families are declared data, not branches.** A family is an arch package, `python/yunshu_engine/arch/<name>/`,
whose module-level declarations are read through `python/yunshu_engine/arch/registry.py`:

| Declaration | Where | Read by |
|---|---|---|
| `MANIFEST: dict[Feature, Support]` (every feature, `yes(detail)` or `no(reason)`) | `arch/manifest.py` | `caps_view` (the layer's `LayerCaps`), `registry.is_spec_model_type` (SPEC_MTP / SPEC_DFLASH) |
| `BLOCKS: dict[Block, Support]` (shared kernels, by structure) | `arch/manifest.py` | `scripts/dev/arch_blocks.py`, `test_arch_manifest.py` |
| `CHECKPOINT_ALIASES` | arch package | `checkpoint_keys.checkpoint_aliases_for` (`checkpoint_keys.py:82`) |
| `PREFILL_ONLY_CACHES` | arch package | `GenericLayer.__init__` via `registry.declaration` (`layer.py:343`) |
| `TRAITS: dict[str, Traits]` (chat encoder, message adapter, thinking default, name hints, assistant drafter) | arch package | `registry.traits()` |
| `defer_cache_types()` (cache classes whose APC checkpoints are captured lazily) | arch package | `apc_manager._extra_defer_types` (`apc_manager.py:937`) |
| `single_image_only_types()` | arch package | `engine` image intake (`engine.py:~4823`) via `registry.collect` |

**The engine-wide family guard.** `tests/unit/test_family_branch_guard.py` scans all of `python/yunshu_engine` and
`python/yunshu_gateway` for code-level family references (identifiers, imports, non-docstring strings). Family
names come from the registry's `model_type` values, the installed `mlx_vlm` / `mlx_lm` model directories (the test
needs `mlx_vlm`, so it is skipped where that is absent), and a few stems (`STEMS`, line 42). Modules whose job is one
family are exempt by path (`FAMILY_OWNED`, line 27: `arch/`, `_vendor/`, `kernels/`, `blocks/`, `round_driver/`,
`qwen4_*`, ...). Nothing else is allowed: `ALLOW` is empty and stays empty.
The allowlist is shrink-only: a new reference fails, and so does a stale entry (`test_family_references_outside_the_registry_only_shrink`,
line 233). Adding a family therefore means declaring it in its arch package and asking the registry, not adding a
branch in engine code. A new entry in `ALLOW` needs a reason and a reviewer's reason to exist.

**Shared blocks are chosen by structure.** A block is a kernel or helper in `python/yunshu_engine/blocks/`. Every arch
declares all eight `Block` values (`validate_blocks`). A block engaged by one arch only is an outlier
(`manifest.outliers`). Choose a block only when the layer has the structure that block assumes; a `no` needs a reason.

**Lossless default, lossy is an option.** A change that alters output quality is a user setting with a lossless
default (for example `YUNSHU_KV_PRECISION`). A lossless optimization (layouts, kernels, schedulers; accuracy unchanged) may become the default once `yunshu-verify quality` is PASS against the base; bit identity is not the gate (user decision 2026-12-05). Experimental flags are
temporary (`CLAUDE.md`).

**Prior art first.** Read the upstream source before writing code. Local reference clones are under
`/Volumes/Micron/yunshu-reference/` (heads in `REFSYNC.md` there, refreshed by `scripts/dev/refsync.sh`, repos in
`scripts/dev/refsync_repos.txt`). For the upstream model code use `mlx-vlm/mlx_vlm/models/<model_type>/`, for the
APC plan `mlx_vlm/apc.py` (`model_apc_plan`), for speculative drafters `mlx_vlm/speculative/`. For published MLX
checkpoints, `scripts/dev/prior_art_check.py` searches without importing MLX or downloading weights.

## 2. Step-by-step bring-up

### (a) Does mlx-vlm load it as-is?

1. Check the upstream model directory exists (`mlx-vlm/mlx_vlm/models/<model_type>/`). The engine serves what mlx-vlm
   loads; there is no Yunshu-side loader for a family upstream does not have.
2. The engine loads the checkpoint in `Engine.load` (`python/yunshu_engine/engine.py`). Preflight runs first:
   `_preflight_memory` (`engine.py:~2446`) refuses a load whose weights leave no room, before the weights are read.
   `moe_pack.unsupported_pack_reason` refuses packs with a custom expert codec, so they fail at load.
3. Receipt: the `load` cell of `scripts/research/model_family_check.py` (step 1 of section 3).

### (b) Checkpoint aliases as data

Layout differences between a checkpoint and upstream's model class are declared, not coded. Example from the GLM-5.3
oQ2e checkpoints (`python/yunshu_engine/arch/generic/__init__.py`, `CHECKPOINT_ALIASES`):

```python
CHECKPOINT_ALIASES = {
    "glm5_next": CheckpointAliases(rules=(
        (r"\.self_attn\.forget_gate\.(A_log|dt_bias|f_a_proj|f_b_proj)\b", r".self_attn.\1"),
        (r"\.self_attn\.conv1d\.weight$", ".self_attn.qkv_conv.conv.weight"),
        (r"^vision_model\.", "vision_tower."),
    )),
}
```

- Rules are ordered regex substitutions (`checkpoint_keys.py:109`, `checkpoint_key_remaps`). A rule that matches nothing
  is a no-op, so a rule set retires itself once upstream's layout matches. Two names that collide raise.
- `checkpoint_aliases_for` (`checkpoint_keys.py:82`) resolves the `model_type` through the registry, so a family with
  aliases needs an entry in `ENTRIES` (`arch/registry.py:31`, step (c)). The generic arch claims `glm5_next` there.
- `lenient_extras_load` (`checkpoint_keys.py:53`) allows extra tensors (for example an embedded MTP head) and still
  refuses a model parameter with no tensor. It is used by `mlxvlm_mtp.py`, not by the generic VLM load.
- Tests: `tests/unit/test_checkpoint_keys.py`.

### (c) Arch entry, manifest, traits

1. **Registry entry.** `ENTRIES` (`arch/registry.py:31-36`) maps names to packages: `qwen35` (by `model_type`), `qwen4`
   (live `qwen4_family.QWEN4_MODEL_TYPES`), `generic` (claims `glm5_next` for its aliases and slots), `dense`
   (claims no `model_type`; chosen structurally by `dense.supports`). `resolve` matches the exact `model_type`, a
   `(model_type, architecture)` pair, or the `_text` form. A family with no entry resolves to `None` and still gets
   the generic layer; it can declare traits (below) through the generic package's `TRAITS`, which is read for every
   config. `arch.load` imports a package only when asked; `test_registry_imports_no_arch_package` checks that.
2. **Manifest.** `MANIFEST` must declare every `Feature` (`arch/manifest.py`, the enum at the top). `validate` rejects a
   missing feature, an unsupported one without a reason, and a supported one with a reason
   (`test_arch_manifest.py::test_every_manifest_is_valid`). `caps_view` derives the layer's `LayerCaps`, and
   `test_manifest_matches_the_layer_caps` checks that the layer and the manifest agree (the `LAYERS` dict at
   `test_arch_manifest.py:20`). The features a new family usually decides:
   - `SPEC_MTP`, `SPEC_DFLASH`, `SPEC_NGRAM`: which drafters it takes. **These are the speculation selection.**
     `registry.is_spec_model_type` returns true when SPEC_MTP or SPEC_DFLASH is supported. `engine` asks it
     (`Engine.is_spec_model_type`, `engine.py:~2371`; `spec_family` at `~2835`). `_SPEC_MODEL_TYPES` no longer exists.
   - `KV_INT8`, `SPLIT_INVARIANT_PREFILL`, `REPLAY_SLOTS`, `SLOT_DECODE`, `LAZY_HEAD`, `PER_TOKEN_ROWS`, `ROW_ADAPTERS`, `UPSTREAM_ROWS`:
     what the packed layers rely on. The generic layer declares most of them `no` (`arch/generic/__init__.py`).
3. **Blocks.** `BLOCKS` declares all of `Block` (`manifest.py`, `validate_blocks`). Current declarations: generic engages
   none (`arch/generic/__init__.py`); qwen35 engages all eight; qwen4 engages
   `FUSED_HEADS` and `ROUTED_MOE`; dense engages lane matmul, slot KV and int8 KV. Print the matrix with `PYTHONPATH=python python3 scripts/dev/arch_blocks.py`.
4. **Traits.** `TRAITS` (a dict keyed by a `model_type` prefix; longest prefix wins) declares per-family behaviour
   (`arch/manifest.py`, `Traits`):
   - `chat_encoder`: a module inside the arch package that declares the Traits, resolved by
     `registry.chat_encoder(model_type)`. It exposes `install(tokenizer, processor)` (the engine installs it at load,
     `engine.py:~1056`), `render` and `CARD_TEMPLATE` (what the model card reads when a checkpoint ships no
     template, so it must declare only what `render` supports). DeepSeek-V4 names `deepseek_v4_chat`, which lives at
     `arch/generic/deepseek_v4_chat.py`.
   - `adapt_messages`: `False` skips the generic message adapter when the encoder owns message shaping
     (`engine.py:~4468`). DeepSeek-V4 sets it.
   - `thinking_default`: reasoning default when the request does not set one (`engine.py:~3780`). Gemma 4 sets `False`.
   - `name_hints`: model-name substrings that select the traits when no `model_type` matches. Only for a checkpoint that
     declares nothing else (Qwen3 embedding conversions); never use it when the config or chat template tells.
   - `assistant_setting`: names the setting that selects the family's assistant drafter (Gemma 4: `YUNSHU_GEMMA4_ASSISTANT`).
   - `mtp_head`: the checkpoint's own MTP head (`MtpHead`), loaded as a row drafter by `YUNSHU_GENERIC_HEAD` (GLM-5.3).
   - `joint_head`, `embedding_instruction`, `prefill_step_setting`, `draft_block_offset`: see `Traits`.
   Today `TRAITS` in `arch/generic/__init__.py` declares `qwen3-embedding`, `qwen3_5`, `deepseek_v4`, `gemma4` and
   `glm5_next`; `arch/qwen4/__init__.py` declares the Flash-Next ones (prefill step setting, draft block offset 1).
5. **Single-image models.** `single_image_only_types()` (arch package) lists `model_type`s whose processor takes one image.
   `engine` keeps the first image for them (`engine.py:~4823`). Add the family there, not in engine code.
6. **Which layer serves it.** `GenericLayer.supports` is always true (`round_driver/layer.py`, the fallback). A family
   needs no new layer. It is served by the generic layer unless its structure matches the packed (Qwen3.5 / Qwen4) or
   dense (`dense.supports`, a structural probe, `round_driver/dense.py`) layers. A new layer class needs
   `caps = LayerCaps(**caps_view(arch_registry.load(name).MANIFEST))`, a registry entry, and an entry in the `LAYERS`
   dict of `test_arch_manifest.py`.
7. **Speculation.** Packed and Flash-Next layers own their drafters (MTP head, DFlash batch, `FlashNextHead`). The
   generic layer takes no head: `GenericLayer.drafters` (`round_driver/layer.py`) raises when it is given one. Its drafters are the per-row ones in section (f). The packed path is selected only when
   `is_spec_model_type` is true and `_round_driver_wanted` holds (`engine.py:~2835-2850`); otherwise the generic
   layer runs with spec off and logs that speculation is not available.

### (d) Caches: APC, SSD tier, prefill-only slots

**Prefix cache admission.** `prefix_cache_admitted(language_model)` (`apc_manager.py`) is true when
`prefix_cache_refusal` finds nothing: mlx-vlm's `model_apc_plan(lm).restorable` holds and one fresh cache of every class
the model makes clones through the clone every store uses (a class that labels itself restorable but cannot clone, such as
mlx-lm's own `RotatingKVCache`, refuses the model at load instead of failing each request). A sliding window alone is not a
reason to refuse. There is no model-name check. Each cache class must have an exact snapshot and restore
contract: a rotating window cache snapshots its window, absolute offset and ring index; a pooling cache its remainder
buffer, pooled rows and ratio; a composite (`CacheList`) each part. A class with no contract makes APC off for that
model, which is the fail-closed direction.

**Deferred copies.** A cache whose checkpoint must be copied lazily declares its class in its arch package:
`defer_cache_types()` (`arch/qwen4/__init__.py`, Flash-Next's `QSAKVCache`), collected by
`apc_manager._extra_defer_types` through `registry.collect`. A new family with such a cache adds its own function there.

**SSD tier.** `check_loaded_cache` (`apc_manager.py:301`) checks every layer of a checkpoint read back from disk: each
`CacheList` part, offsets and token count, and a keys-only cache with an empty value tensor. A corrupt or foreign file
fails and the request runs cold.

**Prefill-only slots.** Some families keep a cache that only prefill reads. Declare its sub-cache slots as data
(`PrefillOnlyCaches(slots=...)`, `arch/manifest.py`; example `arch/generic/__init__.py`, GLM-5.3 expanded MLA K/V at
slot `-1`). `GenericLayer.__init__` reads the declaration (`layer.py:343`). Then, in `round_driver/generic.py`:

- when a row's prompt ends, `release_prefill_only` (`:164`) releases those arrays;
- they are left out of APC snapshots: `apc_view` (`:176`), called by `GenericLayer.apc_view` (`layer.py:418`);
- while the prompt still prefills they grow only to the gate's room: `fit_prefill_only` (`:193`);
- the model re-expands them from its compact cache when needed (the model's own fallback).

**Per-row state.** `PromptFeatures` keeps the prompt's embeddings and kwargs per span, and `RowState` keeps the
language model's mRoPE attributes per row (`round_driver/generic.py`). Decode is `GenericBatch`: one upstream call per
row per step, so a row's output does not depend on which rows share the round.
Tests: `tests/unit/test_prefill_only_caches.py`, `tests/unit/test_round_driver_generic.py`,
`tests/unit/test_apc_window_pooling.py`, `tests/unit/test_dflash_apc_window.py`.

### (e) Chat template, tool format, reasoning markers

- **Template.** The tokenizer's own template, unless `Traits.chat_encoder` names an encoder (section (c)4).
  A family that ships no template keeps its adaptation in its arch package: `arch/generic/deepseek_v4_chat.py` is the
  pinned official encoder for a V4 checkpoint that ships no template (vendored code stays in `_vendor/deepseek_v4`).
  An empty `chat_template` counts as no template.
- **Format detection.** `tool_format.native_format(tokenizer)` reads the template text through mlx-vlm's registry first,
  then Yunshu's own markers (`_OWN_TEMPLATE_MARKERS` in `tool_format.py`). `<arg_key>` selects GLM; the DSML marker
  selects `DSML_V4`. Without a native format the fallbacks are `INJECTED_JSON` and `JSON_MESSAGE`.
- **Readers.** Pure parsers, never executing model code: `tool_family_parsers.py` (`glm`, `dsml`, ...); the V4 reader
  tries the official encoder first (`arch/generic/deepseek_v4_chat.parse_calls`).
- **Forced `tool_choice`.** `tool_family_grammar.build_native_grammar` compiles the envelope per family. A new
  envelope needs a branch there.
- **Reasoning.** `reasoning_parser.py` selects a parser by family (`<think>` tags, Gemma-4 channel tokens, Harmony).
  `tool_thinking.py` holds GLM tool calls that trail a reasoning block.
- **Evidence.** `docs/guides/TOOL_FORMATS.md` says families without a local checkpoint are fixture-tested, not claimed
  as real-model validated. Parser tests: `tests/unit/test_tool_family_parsers.py`,
  `tests/unit/test_tool_family_parsers_behavior.py`.

### (f) Drafters through the generic layer

Generic drafters are per row and optional, built by `engine._generic_row_drafters` (`engine.py`) through
`round_driver/draftlm.build_row_drafters` (`draftlm.py:166`):

- the model-free n-gram drafter (`round_driver/ngram.py`), enabled by `YUNSHU_NGRAM_DEFAULT` or a per-request
  `spec_decode` ;
- `DraftLMDrafter` from `YUNSHU_DRAFT_MODEL`, an ordinary mlx-lm checkpoint with the target's
  vocabulary (it raises on a mismatch);
- `AssistantDrafter` from `YUNSHU_GEMMA4_ASSISTANT`, used only where `Traits.assistant_setting` names it;
- the checkpoint's own head through `YUNSHU_GENERIC_HEAD` (a stable option, default `off`; `request` drafts for requests with `spec_decode`, `default` for every greedy row):
  `arch/deepseek/dspark.py` loads the DSpark head of DeepSeek-V4-Flash (three MoE stages over target layers 40-42), and
  `round_driver/mtp_head.py` loads the one-layer MTP head that a family declares in `Traits.mtp_head` (GLM-5.3).
  `draftlm.py` (`:221`) picks the head up when `checkpoint_head` is requested.
  `off` stays the default by measurement: on DeepSeek-V4-Flash the windows are not bitwise T=1 on stock kernels and free
  prose is slower (decode -13.9% at acceptance 0.38), while copy-heavy text gains about 40% (`path_matrix.json`,
  `draft_family_coverage`).

**Scope and failure.** Greedy rows only (the draft LM and assistant drafters draft a lone row; the n-gram and checkpoint-head
drafters also draft concurrent rows, see their settings). Every kept token is the verifier's top-1 over the
window, so a drafter changes speed, not which tokens are output. `build_row_drafters` raises `RuntimeError` when a requested drafter
fails to load (`draftlm.py`), and `engine._generic_row_drafters` has no handler: a requested drafter that cannot
load stops the load, it does not run silently without the drafter.

**Matrix.** `python/yunshu_engine/path_matrix.json` records each feature's generic cell (`engaged`, `na`, `partial`,
`missing`, with an owner and reason). `tests/unit/test_path_parity.py` enforces it. Update the row when a drafter is wired.

### (g) Memory: measured admission and the APC reserve

The generic layer's memory numbers are measured on the real model, not read only from the config.

- **Load preflight.** `Engine._preflight_memory` (`engine.py:~2446`) asks `memory_admission.plan_load`
  (`memory_admission.py:272`) whether weights, the OS reserve and a minimum KV fit.
- **Probes.** `Engine._build_memory_gate(measure=generic_layer)` (`engine.py:~2406`, called at `~3140`) runs,
  only when the generic layer serves the model:
  - `generic.measure_cache_cost` (`round_driver/generic.py:216`): two short prefills; bytes per token that stay for decode,
    and bytes per token of the prefill-only slots;
  - `generic.measure_prefill_workspace` (`:261`): chunked prefills; fixed bytes and bytes per context token of a chunk.
  A probe that raises logs a warning and the gate uses the config geometry instead.
- **Gate.** `memory_admission.build_gate` (`:624`) takes KV bytes per token from the measured value when present, else
  from the config (`kv_bytes_per_token`). `MemoryGate.estimate` (`:447`) = KV for prompt plus `max_tokens`, plus the
  prefill-only expansion, plus the chunk workspace.
- **Decision.** `MemoryGate.decide` (`:549`): with no active row, refuse when the estimate exceeds the free Metal working
  set; otherwise hold while headroom is short, pressure is critical, or swap grew by more than `SWAP_GROWTH_BYTES`
  (`:43`, 512 MiB). An idle server follows the same rule; a shortage other programs cause ends in `503` `memory_busy` after 5 s. Refusals carry `memory_limit` / `prompt_too_long`.
- **APC reserve from the same numbers.** Unless `YUNSHU_APC_RESERVE_GB` is set, the gate's
  `apc_reserve_bytes` (`:468`) sets the store reserve: the next request's estimate at the checkpoint's context, less the
  checkpoint's own KV. It is None when the workspace was not measured, and the static reserve applies.
- **Fail-open.** An exception inside the gate logs and admits the request. The memory receipt in section 3 must show
  that this did not happen.

### (h) The verification catalog and cells

A new family is verified through yunshu-verify (`python/yunshu_verify/`, CLI `scripts/dev/yunshu-verify`, guide
[VERIFICATION](VERIFICATION.md)). The catalog is data, one `[[model]]` per checkpoint in
`python/yunshu_verify/catalog/models.toml`; `sources/models.py` requires `id`, `name`, `engine`, `family`, `devices`.

```toml
[[model]]
id = "glm-5.3"
name = "GLM-5.3"
engine = "VLM"
family = "glm5_next"
devices = ["m5"]
dir = "GLM-5.3-Flash-oQ2e-mtp"         # directory under the models dir; without it the model is not loadable yet
mem_gb = 115                            # measured verify-job peak + 3; absent: queue.mem_gb derives it from file sizes
traits = ["chat", "vision", "parallel_tools"]
nightly = true
note = "generic layer via the glm5_next arch alias"
```

- **Traits** are what the model is declared to serve, and are read by the cells. A cell with `requires = ["vision"]`
  is N/A for a model without that trait, and the report names the trait (`spec.py`, `runner.py:38-53`). Declare a
  trait only when the card advertises it (`card_probe` checks card claims against measurements in both directions).
  DeepSeek-V4-Flash declares `chat` and `parallel_tools` but not `vision`, which matches its card (section 4).
- **`mem_gb`** reserves the job's memory. Set it from a measured peak after the first run (the catalog comments give
  the rule), not from the checkpoint size.
- **Which cells a new family must pass.** Cells are declared in `python/yunshu_verify/specs/*.toml`. A server cell
  runs in the `bringup` tier unless it lists its own tiers (`spec.py`, the `tiers` default). For a new family the
  minimum set is:
  - `model_behaviour.toml`: `served_model_ready`, `card_vs_measured`, `tool_call_parse` (`requires = ["chat"]`),
    `apc_hit_equals_cold`, `solo_equals_concurrent`, `reasoning_split_oracle`, `usage_accounting`, `n_choices_contract`,
    `json_mode_object`, `grammar_choice_regex`, `greedy_repeat_identical`, `prompt_logprobs_echo`; `vision_colour`
    only with the `vision` trait;
  - `quality.toml`: `identity_digest`, `logprob_drift`;
  - `memory.toml`: `memory_ladder` (section 3, gate 2);
  - `performance.toml`: `speed_ttft`, `speed_decode`, `speed_concurrent4` (tiers `merge`, `release`, `nightly`, `bringup`);
  - the `capmatrix_*` cells in `capmatrix.toml` for the API surface of the served model.
  A cell that a family fails is a finding: record it, do not change the cell to N/A unless the trait is absent.
- **Coverage.** `scripts/dev/yunshu-verify coverage` maps every manifest item (including each catalog model, as
  `model:<id>`) to a test or an exclusion and exits 1 on a problem. `tests/unit/test_verify_manifest.py` runs the same check.

## 3. Acceptance checklist

A family is "supported" only when every row passes for its checkpoint. GPU rows go through gpuq (no GPU outside gpuq).
Replace `<model>`, `<sha>`, `<label>`.

| # | Gate | Command | Passes when |
|---|---|---|---|
| 0 | Catalog entry and coverage | edit `python/yunshu_verify/catalog/models.toml`; `scripts/dev/yunshu-verify coverage` | exit 0; the model has `dir`, `traits`, `mem_gb` |
| 1 | Receipt: load, chat, stream, tools, vision | `GPUQ_DIR=/Volumes/P5Plus/yunshu-gpuq python3 scripts/dev/gpuq.py submit --label realcheck-fam-<model> --priority 3 -- python3 scripts/research/model_family_check.py --model <DIR> --out <receipt.json>` | every cell `pass`, or `untested` with a reason (`judge()`); vision is untested unless the card advertises image input |
| 2 | Verification session | `scripts/dev/yunshu-verify gpu --model <id> --tier bringup` (queues one gpuq job, stores results); `yunshu-verify runs` shows the verdicts | every cell in section 2(h) passes or is N/A with a named trait; INCONCLUSIVE is not a pass |
| 3 | Memory ladder 1K / 8K / 32K | `scripts/dev/yunshu-verify ab --base <sha> --cand <sha> --model <id> --suite memory --label <label>` | the `memory` stage reports peak per size with no regression beyond its limit; a request beyond what fits is refused (`memory_limit`), and swap did not grow |
| 4 | APC hit equals cold, token ids | `scripts/dev/yunshu-verify ab --base <sha> --cand <sha> --model <id> --suite apc --label <label>` | the `apc` stage reports 0 token mismatches and `cached_tokens > 0` on the warm request |
| 5 | Identity probe: solo vs concurrent, spec on vs spec off where a drafter exists (a regression probe, not the ship gate; rule 6 is) | `scripts/dev/yunshu-verify ab --base <sha> --cand <sha> --model <id> --suite identity,apc --label <label>` (add `--cand-env YUNSHU_DRAFT_MODEL=<path>` or the assistant to test a drafter) | the `identity` stage passes per spec mode; `conc` passes |
| 6 | Quality gate | `scripts/dev/yunshu-verify quality <model-dir> --base <ref> --cand <ref>` (once per model and corpus: `--calibrate`); the older `ab --suite kld` stage stays as a cheaper check | PASS on every serving path (per-token KLD / regret / top-1 against an fp32 reference, paired with the base; see [VERIFICATION](VERIFICATION.md#quality-gate-yunshu-verify-quality)); INCONCLUSIVE does not ship |
| 7 | Speed | `scripts/dev/yunshu-verify ab --base <sha> --cand <sha> --model <id> --suite quick --label <label>` | numbers appended to `docs/reports/PERF_TREND.md` (append-only) |
| 8 | Model support row | edit `docs/guides/MODEL_SUPPORT.md` | one row per checkpoint with the cells from gate 1; `not run` where nothing ran |
| 9 | Path matrix decided | edit `python/yunshu_engine/path_matrix.json`; `scripts/dev/m3run -- uv run pytest tests/unit/test_path_parity.py -q` | every feature's `generic` cell is `engaged`, `na`, `partial` or `missing`, with a reason |
| 10 | Unit guards | `tests/unit/test_arch_manifest.py`, `test_family_branch_guard.py`, `test_checkpoint_keys.py`, `test_prefill_only_caches.py`, `test_memory_admission.py`, `test_spec_select.py`, `test_verify_manifest.py` | all pass (the guard needs `mlx_vlm`) |

Every engine commit also runs `scripts/dev/yunshu-verify ab --base <parent> --cand <commit> --model <id> --suite probe` before merge
(`docs/guides/VERIFICATION.md`, A/B runs, probe).

## 4. Worked examples

A family that needs no packed layer is the generic case below (GLM-5.3-Flash, DeepSeek-V4-Flash). The official Qwen4-35B-A3B (`qwen4_moe`) is
the other way: it shares the `qwen4` arch with Flash-Next (`arch/registry.py`, layer `arch/qwen4/flashnext.py`), has its own catalog row
(`qwen4-35b-a3b-oq4e-mtp`, family `qwen4_moe`) and serves as a first-tier model with the checkpoint's MTP head (`spec_select.MEASURED_DRAFT`
has no measured entry for it yet). Verification tiers for a new family: a T0 CPU proof and a T1 tiny architecture checkpoint first, the real
model (T2) last; see [VERIFICATION](VERIFICATION.md#verification-tiers).

### Generic family: GLM-5.3-Flash and DeepSeek-V4-Flash

Both were added in `da8a08b68`. The numbers below are what that commit message and `CHANGELOG.md` record. They were
not re-run for this guide. The CHANGELOG labels the 8K DeepSeek figure as TTFT; check the 32K figure against a receipt
before quoting it.

### GLM-5.3-Flash (oQ2e, `model_type` `glm5_next`)

- **Declared.** Checkpoint aliases for the forget-gate tensors, the conv name and the vision prefix
  (`arch/generic/__init__.py`); the `glm5_next` entry in `ENTRIES` (`arch/registry.py`); prefill-only slot `-1`, the
  expanded MLA K/V (about 704 KiB per token over the layers, per the commit); traits `chat`, `vision`, `parallel_tools`
  in the catalog; the GLM tool format (`tool_format.py`, `tool_family_parsers.glm`).
- **Recorded result.** 8K peak 109.1 to 104.0 GiB; 32K fits at 106.3 GiB; 64K is refused. APC: a 32K follow-up went
  from 80.3 s to 2.9 s with the measured reserve (`CHANGELOG.md`, Unreleased).
- **Open.** No optimized blocks (generic engages none). No MTP or DFlash drafting: `glm5_next` is not a spec family
  (its manifest declares SPEC_MTP and SPEC_DFLASH `no`); its one-layer checkpoint MTP head loads as an opt-in row drafter
  (`YUNSHU_GENERIC_HEAD`, `Traits.mtp_head`, `round_driver/mtp_head.py`). Vision alias exists but no receipt has a GLM row
  (`docs/guides/MODEL_SUPPORT.md`). No real-model tool-call receipt.

### DeepSeek-V4-Flash (`model_type` `deepseek_v4`)

- **Declared.** No arch entry, no aliases, no prefill-only slots; it runs on the generic layer with empty declarations.
  Traits in the generic package (`TRAITS["deepseek_v4"]`): `chat_encoder="deepseek_v4_chat"` (module `arch/generic/deepseek_v4_chat.py`), `adapt_messages=False`.
  Catalog traits `chat` and `parallel_tools` (no `vision`: the card does not advertise image input). Tool format: DSML V4.
  Prefix cache: admitted by the snapshot contract (`prefix_cache_admitted`), with no model-name check.
- **Optional drafter.** The DSpark head behind `YUNSHU_GENERIC_HEAD` (`arch/deepseek/dspark.py`), an opt-in option, default `off`. On a 128 GB machine the head is memory-blocked: the load refuses when it does not fit under the memory reserve (`dspark.py:124`).
- **Recorded result.** The commit and CHANGELOG record the 8K follow-up going from 25.5 s to 2.1 s, and the 32K
  follow-up from 104.7 to 2.1 (units as noted above), with token ids equal to a cold run.
- **Open.** No optimized blocks. Speculation is off by default (the DSpark head is an opt-in option). Vision and the full receipt
  have not run (`docs/guides/MODEL_SUPPORT.md`).

## 5. Open items in the code

- The family guard's `FAMILY_OWNED` list is still large and `KERNEL_ALLOW` still names 19 kernel files with Qwen3.5 /
  Flash-Next classes; both only go down.
- A new `Feature` needs a `LayerCaps` field in `caps_view` (`arch/manifest.py`) and a check in `test_arch_manifest.py`;
  otherwise the manifest and the layer can drift apart without a failing test.
- `YUNSHU_GENERIC_HEAD` is a stable opt-in option (default `off` by the measurement above); whether it becomes the
  default is decided in `settings.py` and the path matrix, not by this guide.
- `arch/__init__.py`'s docstring says the engine does not read the arch packages yet. `round_driver/layer.py` and
  `checkpoint_keys.py` do read them. The docstring is stale.
- `known_gaps` in the catalog header comment is documented but not read by any code path (`grep known_gaps python/yunshu_verify`).
