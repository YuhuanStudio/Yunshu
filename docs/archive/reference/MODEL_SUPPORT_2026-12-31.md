# Historical model validation reference

Retained during consolidation. Dates, test scope, contention and memory caveats below qualify each recorded measurement. Current support is described in the frontend Model support guide.

# Model support and validation


> Console docs: the maintained, translated version of this page is `/docs/guides/model-support` (source `frontend/docs/guides/model-support.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/guides/model-support.mdx`](../../../frontend/docs/guides/model-support.mdx)); this file is its GitHub-facing counterpart.

Yunshu loads text and vision-language models through
mlx-vlm. Upstream loadability does not certify every Yunshu endpoint or feature.
The server's `/v1/models` capability contract describes the loaded model; check it
before using tools, structured output, logprobs or media. See
[API surface](../../guides/API_SURFACE.md) and [agent compatibility](../../guides/AGENT_COMPAT.md).

| Tier | Models | What it means | Evidence / limits |
|---|---|---|---|
| First tier | Qwen3.8-27B (oQ4e-mtp), Qwen3.8-Flash-Next (`qwen4_exp`, default checkpoint oQ2.5e-mtp) and the official Qwen4-35B-A3B (`qwen4_moe`, oQ4e-mtp) | Fully tuned: own packed layer, MTP and DFlash2 drafting, split-invariant prefill, exact prefix cache; a change to any of these ships only through the [quality gate](../../guides/VERIFICATION.md#quality-gate-yunshu-verify-quality) | Dated decode, TTFT and correctness evidence in BENCHMARKS; do not transfer numbers to other quantizations |
| Tier 1 | The rest of the Qwen3.5 family (`qwen3_5`, `qwen3_6`, `qwen3_5_moe`: dense and MoE, any size) | Same packed layer, drafting and prefix cache as the first tier; exact feature support depends on checkpoint and backend | Per-checkpoint receipts below |
| Generic | Every other mlx-vlm model (Gemma 4, Qwen3-Omni, DeepSeek-V4, GLM-5.3, Inkling-2-Mini, ...) and every text-only model mlx-vlm can load | The model's own upstream forward, one call per row, on the round driver: prefix cache, sampling, constrained decoding, tools, concurrency; no packed kernels, no MTP / DFlash | Upstream support alone is not an endpoint certification; model-specific media, template and capability restrictions apply |
| Decisions | Clef / Clef-flash MLX joint schema head | Separate forward-only engine; [guide](../../guides/DECISIONS.md); other decision heads are rejected | |
| Fish Audio voice (user-supplied, converted locally) | Realtime1-Mini-ATD (turn detection), Drama-3 (speech, voice cloning), Realtime1-Mini-Thinker (hears audio; experimental) | Switched on per part; not bundled, never a default | [Realtime guide](../../guides/TRANSPORTS.md), Fish Audio Community License |
| Other modalities | Audio, embeddings, image/video generation | Optional extras and model-specific routes; see API and configuration docs | |

## Supported families and example checkpoints

| Family | Example checkpoint | Notes |
|---|---|---|
| Qwen3.8-27B | `Jundot/Qwen3.8-27B-oQ4e-mtp` | Tuned. Speculative decoding with the MTP head, or a DFlash2 drafter if one is installed. |
| Qwen4-35B-A3B | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | Tuned. Official release, 35 GB on disk, images work, 1M-token conversations. |
| Qwen3.8-Flash-Next | `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` | Tuned. 77 GB on disk; needs a large-memory Mac. `yunshu prepare` speeds up cold starts. |
| Other Qwen3.5 / 3.6 models | `mlx-community/Qwen3.5-9B-MLX-4bit` | Same engine and cache; speculative decoding if the checkpoint has an MTP head. |
| GLM-5.3, DeepSeek-V4-Flash | | Large models. Prefix cache works; optional expert streaming from SSD. |
| Gemma 4, Qwen-VL, Qwen-Omni and other mlx-vlm models | | Images, audio and video where the model supports them. |
| MiniCPM-o 5.5 | `openbmb/MiniCPM-o-5_5`, converted on this Mac | Chat with text, pictures and recordings; spoken answers in Chinese and English. No live two-way talk yet. Convert with `scripts/convert_minicpm_o.py` and `scripts/convert_minicpm_voice.py` from a source checkout. |
| MiniCPM5 and MiniCPM-V | `mlx-community/MiniCPM-V-4.6-4bit` | Tools and thinking; MiniCPM-V 4.6 and 4.7 also take pictures and video. |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` | Image generation, reference edits and RGBA ([install](../../guides/IMAGE.md#install); Qwen Research License). See [IMAGE.md](../../guides/IMAGE.md). |
| FLUX.2-klein-4B and SeedVR2-3B | `mflux-community/flux2-klein-4b-mflux-q4` | Image generation and instruction edits (FLUX.2 klein), upscaling (SeedVR2), see [install](../../guides/IMAGE.md#install). |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3` (8-bit bundle) | Text-to-video **with stereo audio** on `/v1/videos` (create, poll, MP4; optional 4-8 step Turbo LoRA). MiniMax H3 Community License: not for the EU, UK, South Korea or US. See [VIDEO.md](../../guides/VIDEO.md). |
| Text models from mlx-lm | | Tools, JSON schema and logprobs. |
| Speech to text: Whisper, Qwen3-ASR, Cohere Transcribe 2 and Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | `/v1/audio/transcriptions` through mlx-audio. A long clip runs in slices, so the main model keeps decoding meanwhile. Cohere Transcribe 2 covers 14 languages, detects the language and returns word times. |
| Fish Audio voice (you supply the checkpoints) | `realtime1-mini-atd`, `drama-3`, `realtime1-mini-thinker`, converted on this Mac | Turn detection, speech with voice cloning, and a chat model that hears. Fish Audio Community License: personal and research use free, no hosted service without Fish's licence. See [TRANSPORTS.md](../../guides/TRANSPORTS.md). |

## Serving layer per family

One serving path exists: every request is a row on the round driver ([round driver](../../guides/ROUND_DRIVER.md)). The family decides
the layer that runs the row. The table is read from the architecture registry (`python/yunshu_engine/arch/registry.py`);
the per-architecture feature manifests are generated in [architectures](../../ARCHITECTURES.md).

| Config `model_type` | Architecture | Layer that serves it | Drafting |
|---|---|---|---|
| `qwen3_5`, `qwen3_6`, `qwen3_5_moe` | `qwen35` | Packed Qwen3.5 layer (`arch/qwen35/forward.py`): row-invariant lane projections, ragged slot KV, tree verify | Checkpoint MTP head or DFlash2 drafter |
| `qwen4_exp` (Flash-Next), `qwen4_moe` (Qwen4-35B-A3B) | `qwen4` | Flash-Next layer (`arch/qwen4/flashnext.py`, `flashnext_dflash.py`): hyper-connection, QSA attention, GDN and routed-MoE kernels, own row caches | Checkpoint MTP head or DFlash2 drafter |
| `glm5_next` (GLM-5.3, GLM-5.3-Flash) | `generic` (declared alias) | Generic layer | Optional checkpoint MTP head (`YUNSHU_GENERIC_HEAD`) |
| `inkling2_loop` (Inkling-2-Mini, Thinking Machines) | `generic` (fallback; output framing and tool format declared in `arch/generic` Traits) | Generic layer: the loop (middle 12 of 24 layers, three passes) and the windowed / global attention run as upstream's own forward; one cache per layer application | None by default (the DSpark head in `mtp.safetensors` is not wired); n-gram / suffix opt-in |
| Any other vision-language `model_type` | `generic` (fallback) | Generic layer: the model's upstream forward per row | n-gram / suffix, draft LM, Gemma-4 assistant, DeepSeek-V4 DSpark head: all opt-in |
| Text-only model | `dense` (chosen by structure) when its probe accepts the model and the KV is bf16 or int8, else `generic` | Dense layer (shared slot-buffer decode) or generic layer | n-gram / suffix, draft LM: opt-in |

A Qwen3.5-family checkpoint serves on the generic layer instead (no drafter) when the packed layer cannot run it: its
attention computes in a dtype other than bf16 (the `packed_layer_dtype` fallback; `Qwen35Hooks.wants_round_driver` logs
"packed layer needs bf16 attention" and `GET /debug/kernel-fallbacks` lists it, with `YUNSHU_DEBUG_ROUTES=1`), or the
lane arithmetic self-test fails on a quantized checkpoint. The `/v1/models` capability contract of the loaded model says
what its layer supports.

### Speculative drafters

`spec_select.choose` picks the drafter for the Qwen3.5 family and Flash-Next. Order: `YUNSHU_DRAFT` (a DFlash drafter
directory, `mtp`, or `off`), else the arch's measured choice (`MEASURED_DRAFT`, each entry cites its A/B run), else the
checkpoint's MTP head, else a DFlash2 drafter found in the models directory or the Hugging Face cache (it must match the
target's hidden size and layer count), else plain decode. Today the measured choices are:

- `qwen3_5` (Qwen3.8-27B): DFlash2 when a matching drafter is on disk, else MTP.
- `qwen4_moe` (Qwen4-35B-A3B): the checkpoint's MTP head (block 2). Measured on an M5 Max against the RadixArk DFlash2 drafter (`YUNSHU_DRAFT=<drafter dir>`): DFlash2 is about 10% faster on math and on 8 concurrent rows, 6-16% slower on prose and code; `dmtp` and MTP blocks 3 and 4 gave no gain.
- `qwen4_exp` (Flash-Next): the MTP head (it measured faster than DFlash2 with the current per-row verify cost; the entry
  says to re-measure it).
- `qwen3_6`, `qwen3_5_moe`: no measured entry, so the MTP head when the checkpoint has one, else a matching DFlash2 drafter. A Qwen3.5-35B MoE checkpoint with a native MTP head measured 8K code decode 84.3 to 133.3 tok/s and 32K code 68.2 to 124.5 with cold TTFT unchanged (CHANGELOG, verify runs `moe35-graft-sm-ok`, `mtpdefer-35b2`); the catalog's `Qwen3.5-35B-A3B-4bit` carries no `mtp.*` tensors, so it has no drafter.

To pick the mode by measurement, run `yunshu tune spec <model>` (`python/yunshu_cli/tune.py`): it times spec off, the MTP head and a DFlash2 drafter (those the checkpoint offers) on the same short workload through a normal `yunshu serve` server, and `--write` saves the winner as `YUNSHU_DRAFT`. On Flash-Next `YUNSHU_DRAFT=dmtp` runs the MTP head and a matching DFlash2 drafter together.

Draft block size: unset `YUNSHU_MTP_BLOCK_SIZE` means 2 for Flash-Next MTP (one draft per row, the packed verify takes
two positions), 6 for other MTP, the drafter's trained block for DFlash. Verify uses row-invariant kernels, so a row's verify window does not depend on the other rows in the step; whether a drafting change lowers quality is decided by the [quality gate](../../guides/VERIFICATION.md#quality-gate-yunshu-verify-quality), not by bit identity. The generic layer takes no MTP / DFlash drafter; its opt-in drafters are listed in
the matrix below.

### Qwen4 long-prompt prefill

The QSA indexer scores and selects blocks for prompt rows on the tensor units (`YUNSHU_QSA_ZEN_SELECT`, on by default; `0` = the previous matmul path). A 128K-token cold prompt starts about 7% sooner with the same output; shapes it does not take (under 64 rows, bf16-only) keep the old path.

### Split-invariant prefill

Split-invariant prefill (a cache hit equals a cold prefill at every cut) is installed by the family's `LoadHooks`:
the packed Qwen3.5 layer (27B included) and Flash-Next (on NAX devices only: without NAX its spans keep the stock prefill). The generic layer does not have it: it was
measured and deleted (warm TTFT cost, `path_matrix.json`), so its checkpoints use the stride grid and its mid-prompt cuts
keep the model's own span arithmetic.

### Prefix cache

One prefix cache (the APC) serves every family whose caches can restore exact checkpoints. The generic layer admits it
whenever the model's cache plan says every component snapshots and restores (`apc_manager.prefix_cache_refusal`); windowed
(sliding-window), pooled and composite caches count, so Gemma 4 and DeepSeek-V4 are served with it and a family whose
plan is not restorable runs without. Details and tiers: [KV cache](../../guides/KV_CACHE_MATRIX.md).

### KV precision

The default is lossless bf16. Lossy options are user settings, never a default: `YUNSHU_KV_PRECISION=int8` (packed
Qwen3.5 layer; the generic layer stores int8 codes and hands the model bf16, which saves memory only; Flash-Next refuses
at load with an error naming the setting) and, for text-only models, `YUNSHU_KV_PRECISION=auto|q2|q3|q4`.
See [KV cache](../../guides/KV_CACHE_MATRIX.md#kv-precision-options).

### Big mixture-of-experts models

Models whose routed experts do not fit resident (Flash-Next, DeepSeek-V4-Flash, GLM-5.3) stream the cold experts from the
checkpoint. The default decides at load from the memory budget: [expert streaming](../../guides/EXPERT_STREAMING.md). Roughly 40 tok/s
on DeepSeek-V4-Flash and GLM-5.3 without swap is a comfort reference for what a home machine should feel like, not a
pass/fail gate and not a published result.

### Long context by YaRN

`YUNSHU_YARN_FACTOR` (default 1, the checkpoint's native rope) extends the window of Qwen3.5 / Qwen3.5-MoE checkpoints by YaRN at load time (`python/yunshu_engine/arch/qwen35/yarn.py`; factor 4 takes Qwen3.8-27B from 262144 to 1048576 tokens). It is a lossy quality option, never a default; see [YaRN](../../guides/YARN.md).

### Family x feature matrix

Generated from `python/yunshu_engine/path_matrix.json` by `scripts/gen_model_docs.py`; a test fails when this table and
the matrix differ. `engaged` is wired and checked, `na` has a stated physical reason, `partial` and `missing` are open
gaps; the reason of every cell is in the matrix.

<!-- BEGIN model-table:serving -->
| feature | Qwen3.5 family (packed layer) | Flash-Next (Qwen4) | Other families (generic layer) |
|---|---|---|---|
| prefix cache (APC) (`apc_prefix_cache`) | engaged | engaged | engaged |
| cache hit equals cold prefill (stride rule) (`prefill_stride_rule`) | engaged | engaged | engaged |
| split-invariant prefill (`split_invariant_prefill`) | engaged | engaged | na |
| KV precision option (int8 / quantized) (`kv_precision`) | engaged | na | engaged |
| drafter families beyond MTP / DFlash (`draft_family_coverage`) | na | engaged | partial |
| speculative decode with concurrent rows (`spec_under_concurrency`) | engaged | engaged | engaged |
| n-gram speculation (`ngram_spec`) | na | na | engaged |
| jump-forward (constrained decoding) (`jump_forward`) | engaged | engaged | engaged |
| per-request LoRA (`lora_adapters`) | na | missing | engaged |
| image / audio / video input (`media_input`) | engaged | engaged | engaged |
| MoE expert streaming (`expert_stream`) | engaged | engaged | engaged |
| PLE rows from SSD (`ple_ssd_rows`) | engaged | engaged | engaged |
<!-- END model-table:serving -->

Options that choose between them (defaults read from the settings registry):

<!-- BEGIN model-table:settings-models -->
| setting | default | choices | stability |
|---|---|---|---|
| `YUNSHU_DRAFT` | unset |  | stable |
| `YUNSHU_MTP` | `True` |  | stable |
| `YUNSHU_MTP_BLOCK_SIZE` | unset |  | stable |
| `YUNSHU_DRAFT_BITS` | `8` |  | stable |
| `YUNSHU_GENERIC_HEAD` | `off` | `off`, `request`, `default` | stable |
| `YUNSHU_NGRAM_DEFAULT` | `False` |  | stable |
| `YUNSHU_PLE_STORAGE` | `auto` | `auto`, `ssd`, `ssd-rows`, `memory` | stable |
| `YUNSHU_YARN_FACTOR` | `1.0` |  | stable |
<!-- END model-table:settings-models -->

Refused at load (a clear `ModelLoadError` in the model card `error` field and the server start-up reason, no weights loaded):
diffusion language models (`model_type` `diffusion_gemma`, `llada2_moe`, `nemotron_labs_diffusion`, `sdar`) because Yunshu
decodes autoregressively and would emit garbage; image checkpoints in a flat layout without a `transformer/` directory
(Lance / Wan) because the image engine loads only the Z-Image pipeline layout.

Z-Image-Turbo runs on mflux's model code and loads mflux copies (`filipstrand/Z-Image-Turbo-mflux-4bit`, or a copy
made with `mflux-save`) and the original weights; the former `Z-Image-Turbo-MLX-4bit` packing is refused at load with
the name to pull instead (see [IMAGE.md](../../guides/IMAGE.md)).

For a new validation result, record exact model repository/revision, quantization,
upstream versions, Yunshu SHA, chip/macOS, tested routes, tools/schema/streaming/
stop/logprobs/cancel, and cold/partial/full prompt reuse. Mark each case passed,
failed or untested and link its receipt. A capability advertised by code and a
feature proven on hardware are distinct. The release gate supplies acceptance
checks; this page does not invent results for untested checkpoints.

To bring up a new family, follow [model family bring-up](../../guides/MODEL_BRINGUP.md).

## Per-checkpoint receipts (real server, 2026-10-24)

One `yunshu serve` per checkpoint on the M5 (default settings), then through the `openai` SDK: load, a chat completion, a stream with usage, a forced function call, and (when the model card advertises image input) a solid-red image the model must name. `untested` means the card does not advertise the capability; `not run` means no receipt exists. Script: `scripts/research/model_family_check.py`, gpuq jobs labelled `realcheck-fam-<model>`.

| Checkpoint | Family and path | Load | Chat | Stream | Tools | Vision | Notes |
|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B oQ4e-mtp` | qwen3_5 (round driver, tuned) | not run | not run | not run | not run | not run | not run: the gpuq job was cancelled before it started (27B jobs waited behind higher-priority work) |
| `Qwen3.8-27B MLX-4bit (third-party build)` | qwen3_5 (round driver) | not run | not run | not run | not run | not run | not run: the gpuq job was cancelled before it started (27B jobs waited behind higher-priority work) |
| `qwen3.8-27b-4bit (kapitsa)` | qwen3_5 (round driver) | not run | not run | not run | not run | not run | not run: the gpuq job was cancelled before it started (27B jobs waited behind higher-priority work) |
| `openjev-MLX-4bit` | qwen3_5 (round driver) | pass | pass | pass | pass | untested | vision: the model card does not advertise image input |
| `Qwen3.5-9B-MLX-4bit` | qwen3_5 (round driver, tuned family) | pass | pass | pass | pass | pass |  |
| `Qwen3.5-2B-MLX-bf16` | qwen3_5 (round driver, tuned family) | pass | pass | pass | pass | pass |  |
| `Qwen3.5-0.8B-MLX-bf16` | qwen3_5 (round driver, tuned family) | pass | pass | pass | pass | pass |  |
| `Qwen2.5-3B-Instruct-4bit` | qwen2 (text-only, round driver) | pass | pass | pass | pass | untested | vision: the model card does not advertise image input |
| `gemma-4-e4b-it-bf16` | gemma4 (round driver) | pass | pass | pass | pass | pass | forced `tool_choice` refused with 400; `auto` call parsed |
| `gemma-4-e2b-it-4bit` | gemma4 (round driver) | pass | pass | pass | FAIL | pass | tools: BadRequestError: Error code: 400 - {'error': {'message': "Cannot guarantee forced tool_choice for this model a |
| `Qwen3-Omni-30B-A3B-Instruct-4bit` | qwen3_omni_moe (round driver) | pass | pass | pass | pass | pass |  |
| `Nemotron-3-Nano-Omni-30B-A3B-4bit` | nemotron_h_nano_omni (round driver) | pass | pass | pass | pass | pass |  |
| `d1-3B` | lfm2_vl (round driver) | pass | pass | pass | pass | pass |  |
| `d1-3B-MLX-8bit` | lfm2_vl (round driver) | pass | pass | pass | pass | pass |  |
| `Lance-3B-bf16` | qwen2_5_vl image specialist | FAIL | untested | untested | untested | untested | load: RuntimeError: server not ready after 174s; :     127.0.0.1:62413 - "GET /v1/yunshu/status HTTP/1; chat: load failed; stream: load failed; tools: load failed; vision: load failed |
| `MiniCPM5-2B-mlx-4Bit` | `llama` (generic layer, an OpenBMB model) | pass | pass | pass | pass | untested | 2026-12-30 receipt: 42 of 51 rows applicable, all pass; image / video / audio / embeddings `na` — the card advertises no vision tower |
| `MiniCPM-V-4.6-4bit` | `minicpmv4_6` (generic layer) | pass | pass | pass | pass | pass | 2026-12-30 receipt: 49 of 51 rows applicable, all pass, one picture, three, a document page, a video, a picture in a later turn |
| `MiniCPM-V-4.7-1B-4bit` | `minicpmv4_7` (generic layer) | pass | pass | pass | pass | pass | 2026-12-30 receipt: 49 of 51 rows applicable, all pass, same vision set as 4.6 |

`Lance-3B-bf16` is an image-to-image specialist, not a chat checkpoint: the server never became ready within 174 s (the reason was not captured; not re-run). Qwen3.5-4B (broken Hugging Face cache link), DeepSeek-V4-Flash and Qwen3.8-Flash-Next were not run.

**Gemma 4 E4B at 4 bits and audio: put the text before the recording.** The engine keeps the order of the message's parts.
With the audio part before the text part this checkpoint often repeats the instruction instead of transcribing (word error rate
0.126 on 40 LibriSpeech clips, against 0.052 with the text first). Plain mlx-vlm does the same (0.126 / 0.051), so it is the 4-bit
checkpoint, not the engine; the bf16 checkpoint and E2B at 4 bits hold up in both orders.

## Inkling-2-Mini (Thinking Machines, `inkling2_loop`)

A looped mixture-of-experts model: 24 layers whose middle 12 (layers 6 to 17) run three times per token (48 layer applications, one KV cache per application), 128 experts with 8 routed per token, 26.4B parameters of which 3.4B are active per pass. Twenty layers attend over a 1024-token window and four (5, 11, 17, 23) are global; context is 1,048,576 tokens. Text and images in, text out. Apache-2.0 plus the vendor's acceptable-use policy. It runs on the generic layer with no family code in the engine; the output framing, tool format and reasoning ladder come from the checkpoint's own template.

- **Checkpoint:** the vendor's own `thinkingmachines/Inkling-2-Mini` (19.5 GB, NVFP4 experts in layers 0-19, MXFP8 experts in 20-23, bf16 attention, embeddings and vision tower), the lossless reference. mlx-vlm 0.8.1 loads it as it is. The community MLX conversions use other tensor layouts (oMLX `model.layers.N.attn.in_proj`, mlx-lm `model.language_model.*`) that mlx-vlm 0.8.1 does not map; they are not served.
- **Output:** every reply is a sequence of framed messages (`<|message_model|>` ... `<|end_message|>`): a thinking message, then the answer, or a JSON tool call. The server splits them into `reasoning_content`, `content` and `tool_calls`; frame markers never reach the text.
- **Reasoning:** on by default (effort 0.9). `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; `none` / thinking off renders the template's lowest rung. The vendor notes the minimum does not fully disable reasoning, and that the model can loop in long reasoning: set `max_tokens`.
- **Sampling:** the card gives no recommendation; the checkpoint's `generation_config.json` says temperature 1.0.
- **Prefix cache:** RAM and SSD tiers; checkpoints past the 1024-token window validate (windowed layers store their last 1024 rows).
- **Speculation:** none by default. The checkpoint ships a 3-layer DSpark-style draft head (`mtp.safetensors`) that is not wired in.
- **Memory:** the famcheck server peaked at 27.6 GB (M5 Max).
- **Receipt (real server, 2026-11-30, gpuq `1130-091729-00-inkling2-famcheck-merged`):** load, chat, stream, tools, reasoning and vision all pass.
- **A loading bug found here:** the engine's VLM load skipped NVFP4 outer scales and served garbage for this model until 2026-11-30; a dropped scale tensor now refuses the load, and `tests/unit/test_load_model_mirror.py` guards the loader against upstream steps it does not mirror.

## MiniCPM (OpenBMB)

Three ready MLX builds of OpenBMB's small models, all Apache-2.0, all served on the **generic layer** — the model's own
upstream forward per row, no family code in the engine. The output framing, tool grammar and reasoning split come from
each checkpoint's own chat template.

- **Checkpoints:** `mlx-community/MiniCPM5-2B-mlx-4Bit` (1.3 GB, `model_type: llama`, text only),
  `mlx-community/MiniCPM-V-4.6-4bit` (2.0 GB, `minicpmv4_6`) and `mlx-community/MiniCPM-V-4.7-1B-4bit` (2.5 GB,
  `minicpmv4_7`). The two V builds take images, several pictures in one conversation, a document page and a video;
  MiniCPM5-2B has no vision tower, so every image, video, audio and embedding row is `na`, not a failure.
- **Naming:** MiniCPM5-2B's converter exports a `llama` architecture, so the family is taken from the card's
  `base_model: openbmb/MiniCPM5-2B`, not from `model_type`; all three are reported as OpenBMB / MiniCPM.
- **Speculation:** none. The checkpoints carry no MTP head (0 `mtp.*` tensors) and the vendor's DSpark drafters
  (`openbmb/MiniCPM5-2B-DSpark`, `openbmb/MiniCPM-V-4.7-1B-DSpark`) are separate 5-layer models whose keys
  (`dspark_target_layer_ids`, `mtp.<n>.*`) no local checkpoint declares, so our draft path refuses them at
  `spec_select` with "model family has no speculative path". N-gram speculation is what the generic layer offers here.
- **Receipt (real server, 2026-12-30, gpuq jobs `1229-233816` … `1230-000048`):** chat, stream, tools (auto, forced,
  named, parallel, two calls in one turn), JSON schema, regex and grammar, thinking on and off, a 32K prompt, ten
  prefix-cache turns, four concurrent requests and a mid-stream cancel all pass on all three.
- **Speed against stock mlx-vlm 0.8.0 (2026-12-30, M5 Max, one resident server per prompt size, `enable_thinking=false`
  sent explicitly to both servers so they do the same work):** ours is faster on every prefill and every prefix-reuse
  cell of all three, and decode is level or better. Time to first token on a cold short prompt, milliseconds
  (1K / 8K / 32K): MiniCPM5-2B **42 / 28 / 29** against stock's 212 / 198 / 310, MiniCPM-V-4.6 **34 / 25 / 24**
  against 178 / 177 / 180, MiniCPM-V-4.7 **33 / 26 / 25** against 195 / 194 / 214. The same three sizes of cold
  document prompt: 2B **93 / 656 / 3742 ms** against 234 / 1310 / 6600, 4.6 **46 / 301 / 1438** against 167 / 535 /
  1816, 4.7 **50 / 301 / 1426** against 162 / 505 / 1948. Decode tok/s on a 512-token code prompt: 2B
  **258 / 262 / 259** against 260 / 246 / 253, 4.6 **313 / 283 / 278** against 304 / 217 / 204, 4.7 **292 / 285 /
  285** against 287 / 213 / 185. Prefix reuse is the widest gap: the same document a second time costs
  **16 / 23 / 177 ms** on the 2B against stock's 169 / 364 / 931, **15 / 21 / 40** against 116 / 137 / 218 on 4.6 and
  **13 / 21 / 42** against 116 / 173 / 219 on 4.7. **Two caveats:** every timing job came back `contended` from gpuq
  (a foreign process held CPU for the window), and the 32K cold cell is cold on neither engine — the 8K document is an
  exact prefix of the 32K one and both servers share one APC tier per run, so 6144 tokens are already resident on
  ours *and* on stock's. `scripts/research/s179_speed.py` reproduces the table.
- **Memory, two different numbers.** The engine's own live peak — the largest buffer the round driver held over a whole
  51-row capability run — is **10.2 GiB** (MiniCPM5-2B), **6.2 GiB** (4.6), **6.6 GiB** (4.7). The process-tree
  footprint gpuq measures over the same run is higher, **22.3 / 7.9 / 7.8 GiB**, because the engine raises the Metal
  wired limit for generation (capped to the live load room — 46.5 GiB on the 2B) and the pool grows toward it. Over a
  speed run the footprints are **5.8 / 6.2 / 7.3 GiB** against stock's 5.4 / 4.0 / 4.5. The catalog rows carry no
  `mem_gb`: no verify job has run these yet.
- **Blocks (counters from the speed runs' status pages and each server's `Layer blocks` line):** MiniCPM5-2B is a
  text-model load and serves on the **dense** layer (42 layers), where it binds the native GQA and SwiGLU blocks
  (`plain_gqa_native`, `swiglu_dense_native`, 2184 calls each), the prefill window (902), ragged KV (18) and the
  write-behind APC tier (`apc_persist_deferred`, 20); the bind self-check reports `plain_gqa` at a relative
  difference of `0.00e+00`. The two V builds serve on the **generic** layer (24 layers) and bind SwiGLU (39360) and
  the prefill window (598), but their attention steps down to upstream for the gated-delta step
  (`layer_native:attention:gated_delta`, 18 calls on each, with `dense_layer_unsupported` once per run) and the media
  prefix probe is refused once per run on each (`media_prefix_probe_refused`). None gets a **split-invariant prefill**
  — the generic layer does not install one — and none reports a drafter alarm. All three log one
  `apc_capacity_unmeasured` fallback per run: the APC capacity probe measures nothing on these families, so the engine
  admits every prompt through the upstream path.
- **Thinking follows each template's own default — the engine stays neutral:** MiniCPM-V-4.7's chat template opens a
  think block unless `enable_thinking` arrives explicitly false, 4.6's template sets the variable to false, and
  MiniCPM5-2B's emits nothing. That spread is the documented rule (`sampling_defaults.request_mode`): a model whose
  template opens a think block thinks unless asked not to, as vLLM does, so no engine-wide `enable_thinking=false` is
  added for this family. Stock mlx-vlm fills `False` into the template kwargs itself (lines 972-975 of the `prompt_utils` module of
  0.8.0), so a caller that compares the two servers must send the flag explicitly to **both**, or the two render
  different prompts and 4.7 spends its whole budget on reasoning. `scripts/research/s179_speed.py` does exactly that
  (both spellings on every cell, 512 tokens on the thinking cell). A per-checkpoint override is still available in
  `model_settings.json`'s `enable_thinking`.

## Qwen3.8-Flash-Next under 80 GB (qwen4_exp)

Concurrent Flash-Next decode rows keep the sparse QSA attention a solo request uses: each row selects its own key blocks and the batch runs one padded attention launch, so a row's attention does not depend on the other rows (judged by the quality gate on the concurrent-rows path). Rows the padded kernel does not cover fall back to the per-row path.

Routed experts can be streamed from disk to lower resident memory (`YUNSHU_ESTREAM_RESIDENT`, automatic by default): [expert streaming](../../guides/EXPERT_STREAMING.md).

Default Flash-Next checkpoint (2026-11-09): `Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp` (77 GB on disk, PLE read from the SSD), chosen for the smaller footprint and more concurrent headroom. `Jundot/Qwen3.8-Flash-Next-oQ3e-mtp` (86 GB) stays a supported higher-precision alternative.

`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` is 106 GB on disk, of which 32 GB is the per-layer n-gram embedding (PLE). Yunshu reads PLE rows from the SSD instead of loading the table, which leaves 74.3 GB of resident weights (the 1.5 GB MTP head included).

1. Serve the pack as it is: `yunshu serve -m <pack>`. Since 2026-10-28 the PLE table is read from the pack's own files by default (`YUNSHU_PLE_STORAGE=ssd`): the first load builds a small row manifest under `~/.yunshu/cache/ple/`, nothing is copied and the pack is untouched. Measured on Jundot oQ2.5e-mtp: peak memory 82.9 → 54.5 GB, identical text, speed unchanged (DFlash2 81.6, MTP 84.3 tok/s against 82.4 / 85.4 with a hand-built view, 3 interleaved reps). `YUNSHU_PLE_STORAGE=memory` loads the table like any weight.

   **Faster cold starts (optional, one time):** `yunshu prepare <model>` repacks the table into one 100-byte record per row (`YUNSHU_PLE_STORAGE=ssd-rows`), so a cold row costs one disk read instead of three. Cold TTFT -22..-26% at 1K and -5..-9% at 8K (Qwen3.8-Flash-Next oQ2.5e). It costs about 32 GB of disk and a few minutes, written under `~/.yunshu/cache/ple` (`YUNSHU_PLE_ROWS_DIR` moves it, e.g. to an external disk). The command checks free space first (table plus a margin of the larger of 10 GiB and 5%) and refuses with the numbers when short, shows progress with an ETA, skips a model that is already prepared and rebuilds a partial one. Undo with `yunshu prepare <model> --remove`. No setting is needed afterwards: `YUNSHU_PLE_STORAGE` defaults to `auto`, which uses the repack when it matches the checkpoint (same path, index size and mtime; a torn or foreign file is never used) and `ssd` otherwise; `ssd` forces it off. The load log says which storage is in use and why, and suggests `yunshu prepare` once per load when the model is not prepared. The console's model page has the same action ("Prepare (faster cold start)") with a prepared / not-prepared badge, the storage in use, progress, cancel and remove, over `GET|POST|DELETE /v1/yunshu/models/{id}/prepare`.
2. A hand-built external-PLE view (`python scripts/research/flashnext80_prepare_view.py <pack> <pack>-ple-ssd`, hard links on the same volume) still works and is used as it is. The MTP head is used automatically (one draft per round); the APC SSD tier is on by default.

With a memory ceiling set, Yunshu keeps the freed-buffer pool at 0.5 GiB and leaves the vision tower unloaded until the first image request. Both are lossless; set `YUNSHU_PREFILL_BUFFER_CACHE_GB` to override the pool.

Historical external-PLE prototype measurements (including pre-fused-kernel runs), not current release speed or an 80 GB served-peak guarantee. The 0.1.5 snapshot measures Flash-Next at 32K / 64K: 67.050 / 56.750 tok/s; cold TTFT 33.243 / 68.247 s, warm 0.132 / 0.229 s, immediate follow-up 2.474 / 2.918 s. [Current evidence](../../BENCHMARKS.md#where-yunshu-stands).

| Context (M5 Max 128 GB, MTP on, whole-system memory delta) | Steady | Cold-prefill peak | Decode |
|---|---:|---:|---:|
| 1K | 75-76 GB | 77 GB | 70 tok/s |
| 8K | 77 GB | 79 GB | 66 tok/s |
| 32K | 75 GB | 80 GB | 37-38 tok/s (before the fused kernels) |
| about 169K, SSD APC hit (second request) | 75 GB | 81 GB | 22 tok/s, first token in 1.2 s |
| about 169K, cold | 75 GB | 84-85 GB | 21 tok/s |

A cold prefill beyond roughly 32K needs about 83-85 GB at its peak (the extra is prefill working memory); the same prompt served from the SSD prompt cache stays near 81 GB. Decode uses fused hyper-connection and router/expert Metal kernels (vendored lane matmul kernel, MIT; see THIRD_PARTY_NOTICES.md), 65 tok/s without speculation at 1K and 55 at 8K; MTP adds 8% at 1K and 20% at 8K because every extra verify row reads more experts. Thinking-mode MMLU-Pro (300 questions, greedy): 261/300 = 0.870 (0 parse failures; the 27B oQ4e gate protocol gives 0.833).

## Picture models: what the maker promises and is not done here

Sizes, options and limits per model: [IMAGE.md](../../guides/IMAGE.md).

| Model | The maker's card says | Not done here |
|---|---|---|
| FLUX.2-klein-4B | drawing and instruction editing in one model, several reference pictures, consumer GPUs of about 13 GB | LoRA, masks / inpainting, halfway previews, guidance and negative prompts; more than 4 references; sides past 2048 |
| SeedVR2-3B | one-step restoration of **video** at high resolution (image upscaling is not on the maker's card) | video: single pictures only; the 7B and the "sharp" weights, and FP8, are not loaded; sides past 2048. The maker warns that it can over-sharpen lightly degraded input |

## Omni (audio, image, video in; speech out)

| Checkpoint | Serves | Real-server evidence (2026-10-06, `omnismall` jobs; M5 until the M3 allowlist reaches the queue daemon) |
|---|---|---|
| `mlx-community/gemma-4-e2b-it-4bit` (3.3 GB, allowlisted for the M3) | audio, image, video in; text out | `real 2026-10-06 gemma-4-e2b-it-4bit`: spoken "pineapple" (Qwen3-TTS) answered on chat (stream and not), responses and `audio_url`; image + audio in one message ("red", "pineapple"); video (OpenCV frames; neither machine has ffmpeg); Realtime voice cascade with Qwen3-ASR + Qwen3-TTS on `/v1/realtime` and `/realtime`. Exact window checkpoints now reuse the prefix: M5 and M3 `apcomni-gemma-smoke-*` on `57bcba0e` hit 8,458/8,459 tokens beyond the 512-token window, including follow-up raw-ID parity; image-block Anthropic `cache_control` creates/reads 262 tokens. These are correctness receipts, not a general vision-quality score. |
| `Qwen3-Omni-30B-A3B-Instruct-4bit` (20 GB, M5 only) | audio, image, video in; text + speech out | `real 2026-10-06 Qwen3-Omni-30B-A3B-Instruct-4bit`: `/v1/omni/speech/stream` (text, audio-in, image-in), native speech-to-speech on both Realtime sockets, repeated audio hits the prefix cache (112 of 113 tokens). Repeated-image APC fixed with complete dense checkpoints: M5 `apcomni-omni-smoke-1007d` (`d0497e10`) hits 104/105 tokens and 96/127 on a follow-up; raw IDs equal cold and baseline. Image-block Anthropic `cache_control` creates/reads 54 tokens. Image+audio together remains unverified by this cache fix. |
| Qwen2.5-Omni | not served | mlx-vlm 0.7.6 has no `qwen2_5_omni` model; there is no small speech-out omni checkpoint Yunshu can serve, so speech out stays on the M5 with Qwen3-Omni. |

2026-10-07 cache receipts live in the verification runs store, outside the repository (`verify/runs/apcomni-*`);
long-context timing and the 200-item image-conditioned cache gate are recorded separately.
