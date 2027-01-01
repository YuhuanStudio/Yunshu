# Add a model family

This page takes a new model family from "mlx-vlm loads it" to "supported". Each step names the file and symbol to read. The tiers and the family x feature matrix are on the [model support page](../../frontend/docs/guides/model-support.mdx). A family brought up this way is generic-tier until it has its own layer and a measured drafter choice.

## Rules to keep

- **One serving path.** Every mlx-vlm model is a row of the [round driver](../../frontend/docs/developers/round-driver.mdx). Text-only checkpoints are rows too, loaded through mlx-vlm's text model classes. There is no second loading or single-request path.
- **Families are declared data, not branches.** A family is a package `python/yunshu_engine/arch/<name>/`, read through `arch/registry.py`. `tests/unit/test_family_branch_guard.py` scans the engine and gateway for family names in code. The exceptions it lists (`ALLOW`, and per-file tables for `kernels/` and `blocks/`) can only shrink. A new family is declared in its package and asked for through the registry, not added as a branch.
- **Lossless by default.** A change that alters output quality is a user setting with a lossless default. A lossless optimization may become the default once `yunshu-verify quality` is PASS against the base. Bit identity is not the gate. Experimental flags are temporary.
- **Read upstream first.** Reference clones are listed in `scripts/dev/refsync_repos.txt` and refreshed by `scripts/dev/refsync.sh`. For the model code read `mlx-vlm/mlx_vlm/models/<model_type>/`, for the prefix-cache plan `mlx_vlm/apc.py`, for drafters `speculative/`. `scripts/dev/prior_art_check.py` searches published MLX checkpoints without loading anything.

## How a layer is chosen

`registry.select_adapter` asks four family adapters in the order `qwen4`, `qwen35`, `dense`, `generic`. The first whose `probe` claims the model wins. A probe looks at structure, never at `model_type`. The generic adapter is the fallback, so every family has a layer. An adapter is data: a `FamilyAdapter` with stage functions (`arch/adapter.py`), run by `round_driver/composed.py`.

## Bring-up steps

### 1. Check that mlx-vlm loads it

The engine serves what mlx-vlm loads. There is no Yunshu loader for a family upstream does not have. A load refuses before reading weights when they leave no room (`Engine._preflight_memory`), and refuses packs with a custom expert codec (`moe_pack.unsupported_pack_reason`).

The receipt is the `load` cell of `scripts/research/model_family_check.py`.

### 2. Declare checkpoint aliases, if the names differ

A checkpoint whose tensor names differ from upstream's classes declares rules instead of code. The GLM-5.3 example is `CHECKPOINT_ALIASES` in `arch/generic/__init__.py`:

```python
CHECKPOINT_ALIASES = {
    "glm5_next": CheckpointAliases(rules=(
        (r"\.self_attn\.forget_gate\.(A_log|dt_bias|f_a_proj|f_b_proj)\b", r".self_attn.\1"),
        (r"\.self_attn\.conv1d\.weight$", ".self_attn.qkv_conv.conv.weight"),
        (r"^vision_model\.", "vision_tower."),
    )),
}
```

- Rules are ordered regex substitutions (`checkpoint_keys.checkpoint_key_remaps`). A rule that matches nothing does nothing, so a set retires itself when upstream changes. Two names that collide raise.
- `checkpoint_keys.checkpoint_aliases_for` finds them through the registry, so the family needs a registry entry (step 3).
- Tests are in `tests/unit/test_checkpoint_keys.py`.

### 3. Write the arch package

Register the package in `ENTRIES` (`arch/registry.py`). It maps a `model_type` (or a `model_type` and architecture pair, or a `_text` form) to a package. A family with no entry still runs on the generic layer and can declare traits in the generic package's `TRAITS`.

| Declaration | Read by | Meaning |
|---|---|---|
| `MANIFEST: dict[Feature, Support]` | `caps_view`, `registry.is_spec_model_type` | every feature, `yes(detail)` or `no(reason)` |
| `BLOCKS: dict[Block, Support]` | `scripts/dev/arch_blocks.py` | every shared block |
| `CHECKPOINT_ALIASES` | `checkpoint_keys` | name rules (step 2) |
| `PREFILL_ONLY_CACHES` | the generic layer | cache slots only prefill reads |
| `TRAITS: dict[str, Traits]` | `registry.traits` | per-`model_type` behaviour |
| `defer_cache_types()` | `apc_manager` | cache classes whose checkpoints are copied lazily |
| `single_image_only_types()` | `engine_media` | models that take one image |

**The manifest.** It must declare every `Feature` in `arch/manifest.py`. A missing one, a `no` without a reason or a `yes` with one fails `tests/unit/test_arch_manifest.py`. The speculation features `SPEC_MTP`, `SPEC_DFLASH` and `SPEC_NGRAM` say which drafters the family takes. `registry.is_spec_model_type` is true when `SPEC_MTP` or `SPEC_DFLASH` is supported.

**Blocks.** A block is a kernel or helper in `python/yunshu_engine/blocks/`. Every package declares all of `Block`. Choose a block only when the layer has the structure it assumes, and give a reason for a `no`. A block used by one package only is reported as an outlier. Print the matrix with:

```bash
PYTHONPATH=python python3 scripts/dev/arch_blocks.py
```

**Traits** (`Traits` in `arch/manifest.py`) are keyed by a `model_type` prefix, longest match wins. The ones a new family most often needs:

- `chat_encoder`: a module in the package with `install(tokenizer, processor)` that replaces the chat template (DeepSeek-V4 names `deepseek_v4_chat`). `adapt_messages=False` then skips the generic message adapter.
- `thinking_default`: the reasoning default when a request does not set one.
- `name_hints`: name substrings that select the traits, only for a checkpoint that declares nothing else.
- `assistant_setting`, `mtp_head`: the setting or head that drafts for the family (step 6).
- Video and prompt details (`frame_time_pattern`, `video_as_frames`, `prefill_step`, `draft_block_offset`, ...) are documented on the class.

A new layer class is needed only when the structure matches none of the packed (Qwen3.5), Flash-Next or dense layers and the generic layer is not enough.

### 4. Make the prefix cache work

`prefix_cache_admitted(language_model)` (`apc_manager.py`) is true when `prefix_cache_refusal` finds nothing: mlx-vlm's `model_apc_plan` holds and one fresh cache of every class the model makes clones through the clone every store uses. There is no model-name check.

- Each cache class needs an exact snapshot and restore. A rotating window cache keeps its window, offset and ring index; a pooling cache its remainder, pooled rows and ratio; a composite each part. A class with no contract turns the prefix cache off for that model.
- A cache whose checkpoint must be copied lazily is named in `defer_cache_types()` (`arch/qwen4/__init__.py` is the example).
- A cache read only by prefill is declared as `PrefillOnlyCaches(slots=...)` (GLM-5.3 uses slot `-1`). `round_driver/generic.py` then releases it when a row's prompt ends (`release_prefill_only`), leaves it out of snapshots (`apc_view`) and grows it only to the memory gate's room (`fit_prefill_only`).
- The disk tier checks every layer read back (`check_loaded_cache`); a corrupt or foreign file makes the request run cold.

Tests: `test_prefill_only_caches.py`, `test_round_driver_generic.py`, `test_apc_window_pooling.py` and `test_dflash_apc_window.py` in `tests/unit/`.

### 5. Chat template, tool calls, reasoning

- **Template**: the tokenizer's own, unless `chat_encoder` names an encoder. An empty template counts as none.
- **Tool format**: `tool_format.native_format(tokenizer)` reads the template through mlx-vlm's registry, then Yunshu's own markers (`_OWN_TEMPLATE_MARKERS`). Without one the fallbacks are `INJECTED_JSON` and `JSON_MESSAGE`.
- **Readers** are pure parsers that never execute model code: `tool_family_parsers.py` (the V4 reader tries the official encoder first).
- **Forced `tool_choice`**: `tool_family_grammar.build_native_grammar` compiles the envelope per family. A new envelope needs a branch there.
- **Reasoning**: `reasoning_parser.py` picks a parser by family.
- Tests: `tests/unit/test_tool_family_parsers.py` and `test_tool_family_parsers_behavior.py`. A family with no local checkpoint is fixture-tested only; do not claim more.

### 6. Drafters

The generic layer takes no MTP or DFlash head. Its drafters work per row and are built by `Engine._generic_row_drafters` through `round_driver/draftlm.build_row_drafters`:

- the n-gram drafter (`round_driver/ngram.py`), with `YUNSHU_NGRAM_DEFAULT` or a request's `spec_decode`;
- a separate draft model from `YUNSHU_DRAFT_MODEL` (same vocabulary);
- a Gemma assistant from `YUNSHU_GEMMA4_ASSISTANT`, where `assistant_setting` names it;
- the checkpoint's own head with `YUNSHU_GENERIC_HEAD` (`off`, `request`, `default`): DeepSeek-V4-Flash's DSpark head (`arch/deepseek/dspark.py`) or a declared `mtp_head` (`round_driver/mtp_head.py`, GLM-5.3).

A requested drafter that cannot load stops the load; the server never runs silently without it. A drafter changes speed, not which tokens come out, because each kept token is the verifier's top-1. `YUNSHU_GENERIC_HEAD` is off by default because measured gains depend on the text: copy-heavy text got faster and free prose slower (`path_matrix.json`, `draft_family_coverage`).

Record each feature's cell in `python/yunshu_engine/path_matrix.json` (`engaged`, `na`, `partial` or `missing`, with owner and reason). `tests/unit/test_path_parity.py` enforces it.

### 7. Memory

The generic layer measures its memory on the real model, in addition to reading the config.

- `measure_cache_cost` runs two short prefills for the bytes per token that stay, and `measure_prefill_workspace` measures a chunk's workspace (`round_driver/generic.py`). A probe that fails warns and the gate uses the config geometry.
- `memory_admission.build_gate` uses measured values when present. A request is refused when it exceeds the free Metal working set, and held while headroom is short, pressure is critical or swap grew by more than 512 MiB (`SWAP_GROWTH_BYTES`). A shortage caused by other programs ends in `503` `memory_busy`.
- Unless `YUNSHU_APC_RESERVE_GB` is set, the prefix cache's reserve comes from the same numbers.
- The gate fails open: an exception logs and admits. The memory receipt below must show that did not happen.

### 8. Add the model to the verification catalog

Verification is [yunshu-verify](VERIFICATION.md). Add one `[[model]]` per checkpoint to `python/yunshu_verify/catalog/models.toml`:

```toml
[[model]]
id = "glm-5.3"
name = "GLM-5.3"
engine = "VLM"
family = "glm5_next"
devices = ["m5"]
dir = "GLM-5.3-Flash-oQ2e-mtp"   # under the models dir; without it the model cannot be loaded
mem_gb = 115                     # measured peak plus 3
traits = ["chat", "vision", "parallel_tools"]
nightly = true
```

- **Traits** are what the model is declared to serve. A cell that requires a missing trait is `N/A` and the report names it. Declare only what the model card advertises.
- **`mem_gb`** is a measured peak after the first run, not the file size.
- The minimum cells for a new family: `served_model_ready`, `card_vs_measured`, `tool_call_parse`, `apc_hit_equals_cold`, `solo_equals_concurrent`, `reasoning_split_oracle`, `usage_accounting`, `n_choices_contract`, `json_mode_object`, `grammar_choice_regex`, `greedy_repeat_identical`, `prompt_logprobs_echo` (`vision_colour` with the `vision` trait), `identity_digest`, `logprob_drift`, `memory_ladder`, `speed_ttft`, `speed_decode`, `speed_concurrent4` and the `capmatrix_*` cells. A failing cell is a finding; do not turn it into `N/A` unless the trait is absent.
- `scripts/dev/yunshu-verify coverage` must exit 0.

Start with the cheapest tier: a CPU proof and a tiny checkpoint before the real model ([verification tiers](VERIFICATION.md#verification-tiers)).

## Acceptance checklist

A family is supported only when every row passes for its checkpoint. Every GPU row goes through `gpuq`.

| # | Gate | Command | Passes when |
|---|---|---|---|
| 0 | catalog and coverage | `scripts/dev/yunshu-verify coverage` | exit 0; the model has `dir`, `traits`, `mem_gb` |
| 1 | receipt: load, chat, stream, tools, vision | `python3 scripts/dev/gpuq.py submit --label realcheck-fam-<model> --priority 3 -- python3 scripts/research/model_family_check.py --model <DIR> --out <receipt.json>` | every cell `pass`, or `untested` with a reason |
| 2 | verification session | `scripts/dev/yunshu-verify gpu --model <id> --tier bringup` | every cell above passes or is `N/A` with a named trait; `INCONCLUSIVE` is not a pass |
| 3 | memory ladder | `scripts/dev/yunshu-verify ab --base <sha> --cand <sha> --model <id> --suite memory --label <label>` | no regression beyond the limit; a request that does not fit is refused; swap did not grow |
| 4 | cache hit equals cold | `... ab ... --suite apc --label <label>` | 0 token mismatches and `cached_tokens > 0` on the warm request |
| 5 | identity (a regression probe, not the ship gate) | `... ab ... --suite identity,apc --label <label>` (add `--cand-env YUNSHU_DRAFT_MODEL=<path>` to test a drafter) | `identity` passes per speculation mode |
| 6 | quality gate | `scripts/dev/yunshu-verify quality <model-dir> --base <ref> --cand <ref>` (once per model: `--calibrate`) | PASS on every serving path; `INCONCLUSIVE` does not ship |
| 7 | speed | `... ab ... --suite quick --label <label>` | numbers appended to `docs/reports/PERF_TREND.md` |
| 8 | support row | edit the [model support page](../../frontend/docs/guides/model-support.mdx) | one row per checkpoint; `not run` where nothing ran |
| 9 | path matrix | edit `path_matrix.json`, run `tests/unit/test_path_parity.py` | every `generic` cell decided, with a reason |
| 10 | unit guards | `test_arch_manifest.py`, `test_family_branch_guard.py`, `test_checkpoint_keys.py`, `test_prefill_only_caches.py`, `test_memory_admission.py`, `test_spec_select.py`, `test_verify_manifest.py` | all pass (the guard needs `mlx_vlm`) |

Every engine commit also runs `yunshu-verify ab --base <parent> --cand <commit> --model <id> --suite probe` before merge ([A/B runs](VERIFICATION.md#ab-runs)).

## Worked examples

**GLM-5.3-Flash** (`glm5_next`, oQ2e) is a generic family:

- checkpoint aliases for the forget-gate tensors, the convolution name and the vision prefix, and a `glm5_next` entry in `ENTRIES`;
- a prefill-only slot `-1` for the expanded MLA keys and values;
- the GLM tool format, and an MTP head that loads with `YUNSHU_GENERIC_HEAD`;
- no shared blocks, no DFlash drafting.

**DeepSeek-V4-Flash** (`deepseek_v4`) has no registry entry or aliases. It runs on the generic layer with empty declarations and its traits in the generic package: `chat_encoder="deepseek_v4_chat"` and `adapt_messages=False`, tool format DSML V4. Its catalog traits are `chat` and `parallel_tools`, not `vision`, which matches its card. Its optional DSpark head does not load when it does not fit under the memory reserve.

**Qwen4-35B-A3B** (`qwen4_moe`) is the other kind: it shares the `qwen4` package and layer with Flash-Next.

## Things that can drift

- A new `Feature` needs a `LayerCaps` field in `caps_view` (`arch/manifest.py`) and a check in `test_arch_manifest.py`, or the manifest and the layer can disagree without a failing test.
