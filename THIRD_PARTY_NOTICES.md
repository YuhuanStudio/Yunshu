# Third-party code

`vendor.json` lists every piece of code Yunshu copied (`vendored`), rewrote from specific upstream files
(`derived`), reimplemented from an upstream idea (`inspired`) or monkeypatches at runtime (`patches`), with the
upstream repo, paths, base commit and license; `just vendor-check` reports what changed upstream since
(see `docs/guides/UPSTREAM_TRACKING.md`). Each such source file starts with an `# Upstream` / `# Patches upstream`
comment. Summary of upstreams and licenses:

| Upstream | License | Used as |
|---|---|---|
| jundot/omlx | Apache-2.0 | vendored `kernels/omlx/`; derived `arch/qwen4/kernels/omlx_decode.py` (Qwen4 HC v2 and routed MoE decode kernels); derived `ragged_attention.py` tile kernel; inspired `spec_prefill.py`, `depth_table.py`, `arch/qwen4/flashnext_dflash.py` (draft sureness cap), `routers/decisions.py` (route design only), `model_settings.py`, `mrope.py`, `mlx_executor.py`, `prefill_progress.py`, `yunshu_kv/mlx_cache.py` |
| ashhart/TensorFold | MIT | vendored `kernels/tensorfold/`; derived `lane_linear.py`, `int_code_linear.py`, `kernels/qsa_sparse_prefill.py` (Flash-Next tensor-unit sparse prefill attention, Apache-2.0), `copy_drafter.py`; inspired draft vocabulary, DFlash/tree drafting, tree verify, ordered chunk merge |
| ZenCompute/ZenQSA-Metal | Apache-2.0 | derived `arch/qwen4/kernels/qsa_zen_select.py` (Qwen4 QSA indexer prefill: the 64-row shared-key tensor-unit block score and the 2-pass ballot top-k select) |
| mflux-community/mflux | MIT | derived `mflux_decode.py`: the walks of the Z-Image and Qwen-Image VAE decoders, with pauses |
| aigc-apps/VideoX-Fun | Apache-2.0 | inspired `mflux_layer.py`: the Z-Image ControlNet's refiner hints also enter the main transformer |
| Blaizzy/mlx-vlm | MIT | patched (speculative verifier, Qwen4 sampled-verify logit stash and row QSA, DFlash/MTP rounds, batch generator, audio patches, APC checkpoint policy and lookup provenance, `ArraysCache.update_window` interior-checkpoint capture); derived `vision_steps.py` (the GLM-OCR vision tower as a generator, one engine task per slice of blocks); inspired `round_driver/generic.py` (single-row prefill / decode call recipe); derived `kernels/qwen4_qsa/source.py`, `dflash_context.py`, patched `penalty_context.py`, `dflash_apc_window.py`, `dflash_copy.py`, `mtp_tree.py`, `kernels/vision_head_pad.py`; tool-format registry, DFlash chain depth, structured-output wiring |
| Blaizzy/mlx-audio | MIT | patched `audio_patches.py` (Whisper `no_speech`, Kokoro voices, Qwen3-ASR per-chunk language); the Drama 3 frame loop is wrapped in `tts_engine.py` to stop a reply whose client left; derived `asr_steps.py`, `whisper_steps.py`, `cohere_steps.py` and `tts_steps.py` (the Qwen3-ASR, Whisper and Cohere Transcribe 2 transcription and Qwen3-TTS VoiceDesign / CustomVoice synthesis call paths as generators, one engine task per step); Cohere Transcribe 2 / Nano (`cohere_asr_v2`) is served through mlx-audio's own model code |
| ml-explore/mlx-lm | MIT | tool parsers; derived `rope_scaling.py` (`rope_scaling` on the stablelm, phi, starcoder2, gemma and cohere text classes, mlx-lm c99e51b) |
| ml-explore/mlx | MIT | patched `nn.QuantizedLinear.__call__` for batch-invariant decode; derived native NAX prefill loader (`nax_prefill.py`) and fixed-tile NAX dense bf16 matmul (`nax_dense.py`); inspired multi-row bf16 GEMV with the one-row accumulation order (`row_lockstep.py`); inspired one-row 4-bit vector projection on the lane layout (`lane_qmv.py`, qmv's nibble trick) |
| vllm-project/vllm, vllm-omni | Apache-2.0 | derived `gemma4_assistant.py`; inspired Qwen3 reasoning ends at a tool-call marker (`engine.py`), `structured_outputs` request field and entrypoint request-validation / route checks (`schemas/structured_outputs.py`, `scripts/research/route_checks_vllm.py`), n-gram / suffix proposers, block pool, mRoPE state |
| Cloudflare/clef (model + reference `joint_schema_model.py`) | Apache-2.0 | derived `decision_engine.py` (joint schema head and record encoding re-implemented in MLX) |
| Qwen/Qwen4-35B-A3B (official release files) | Apache-2.0 | vendored `_vendor/qwen4/encoding.py` (the chat protocol encoder); derived `arch/qwen4/qwen4_chat.py`; inspired `arch/qwen4/tokenizer_compat.py` (tokenizer.json from tiktoken.model) |
| huggingface/transformers | Apache-2.0 | inspired EmbeddingGemma 2 text tower (`embedding_gemma2.py`; the vision / audio towers are imported from mlx-vlm gemma4); patched `remote_code.py` (checkpoint code is imported only with `YUNSHU_TRUST_REMOTE_CODE`), `template_limit.py` (time limit on chat-template rendering) |
| ggml-org/llama.cpp | MIT | inspired n-gram hash pool |
| BurntToastGPT/mlx-vlm (branch `minicpm-o-5.5-live`), after OpenBMB/MiniCPM-o-5_5 | MIT (Copyright © 2025 Prince Canuma, the mlx-vlm license) AND Apache-2.0 (Copyright 2026 The OpenBMB Team) | derived `arch/minicpm_o/duplex.py`: one-second slot protocol, streaming mel, listen/speak and concurrent tool-call state, from `mlx_vlm/models/minicpmo5_5/duplex.py` at e172004a1a37 |
| waybarrios/vllm-mlx | Apache-2.0 | inspired warm-prompt preloading (`warm_prompts.py`) |
| incoai/splash | Apache-2.0 | inspired lossless (batch-invariant) speculative decoding; credited inside the vendored oMLX kernels |
| bstnxbt/dflash-mlx, youssofal/MTPLX | Apache-2.0 | credited inside the vendored oMLX kernels |
| raullenchai/Rapid-MLX | Apache-2.0 | derived `kernels/moe_prefill.py`, `kernels/moe_grouped_gemm.py`, `arch/qwen4/kernels/qwen4_moe_prefill.py` (Qwen4 MoE prefill: counting sort, fused combine, M5 grouped GEMM for the affine q4 experts) |

Release builds also distribute `mlx` wheels (MIT, Apple copyright; the wheel carries mlx's own LICENSE) built unmodified from the upstream commit pyproject.toml pins, by `scripts/release/pinned_wheels.py`; no source patch is applied by the build.

`nax_prefill.py` reuses installed MLX 0.32.3 Metal headers (Apple copyright, MIT) at tag `v0.32.3`, including `quantized_nax.h` and `steel/gemm/nax.h`. It preserves their dequantizer, NAX MAC and K accumulation, replacing only the global input loader for the lane layout and choosing measured M tiles. Runtime expansion preserves the original header copyright notices; source provenance is recorded in `vendor.json`.

## oMLX — `python/yunshu_engine/kernels/omlx/`

Qwen3.5-family MTP verify kernels (`qwen35_verify_qmm.py`, `qwen35_gdn_prework.py`,
`qwen35_gdn_verify_fused.py`, `qwen35_verify_sdpa_split.py`, `qwen35_packed_linear.py`,
`qwen35_verify_linear.py`, `row_exact_qmv.py`, `module_cache.py`, `moe_verify_gather.py`) are
copied from https://github.com/jundot/omlx (`omlx/patches/`, per-file commits in `vendor.json`),
licensed under the Apache License 2.0. The names above are the upstream file names; in Yunshu the `qwen35_` prefix is dropped
(`verify_qmm.py`, `gdn_prework.py`, `gdn_verify_fused.py`, `verify_sdpa_split.py`, `packed_linear.py`, `verify_linear.py`).
Only intra-package imports were changed, except
`qwen35_packed_linear.py`, which Yunshu modified (2026-09-28) to route 5/6/8-bit
projections to the TensorFold integer-code matmul (the default when projections are packed); its 4-bit
kernels are unchanged. The files
carry their own upstream credits (MTPLX, dflash-mlx, Splash — Apache-2.0).

`python/yunshu_engine/arch/qwen4/kernels/omlx_decode.py` is derived from oMLX's Qwen4 decode stack
(Apache-2.0; `omlx/patches/qwen35_moe_routed_decode.py`, `qwen35_moe_router.py`,
`moe_verify_gather.py` and `mlx_vlm_qwen4_exp_compat/.../qwen4_exp/hc_fused.py` and `hc_projection.py`):
the Metal sources and wrappers for the HC v2 decode and the one-token routed MoE decode are copied at oMLX
8b153658, with NAX and prefill left out (affine formats only; the dense bf16 HC decode is copied but unused unless
the projections are dense). The verify-window MoE pieces (window gate+up/down heads and kernels, routed_window)
are copied from the same oMLX file at 8b153658; the window top-k routing is composed MLX ops, not oMLX's kernel. Its header carries the upstream commits.

The token-tile partial kernel in `python/yunshu_engine/kernels/ragged_attention.py` (`_TILE`) is
adapted from oMLX's tensor-op verify attention (`_GQA_PARTIAL` in `qwen35_verify_sdpa_split.py`,
Apache-2.0): same MetalPerformancePrimitives matmul/online-softmax structure, with Yunshu's fixed
512-key chunks, per-row lengths, cache slots and a fixed 8-token row tile.

The exact source commit and our intended local changes for every vendored file are listed in
`vendor.json`; `just vendor-check` reports what changed upstream since.

## TensorFold — `python/yunshu_engine/kernels/tensorfold/`

`lane_qmm.py`, `lane_widen.py` (from `src/tensorfold/kernels/qwen/dense/v1/`) and `inputs.py`
(from `src/tensorfold/kernels/`) are copied from https://github.com/ashhart/TensorFold at commit
`34bae79ac97da6c3ab3fe10159cf49633ce8112a`. Only intra-package imports were changed. Yunshu calls
their integer-code tensor-unit matmul from `python/yunshu_engine/kernels/int_code_linear.py`
(the default for 5/6/8-bit projections when packed) and from `python/yunshu_engine/blocks/linear.py`
(row-invariant projections for the speculative lane).
TensorFold's own notices credit MLX (MIT) for code it derives.

```
MIT License

Copyright (c) 2026 TensorFold contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## llguidance — runtime dependency (`python/yunshu_engine/tool_call_grammar.py`)

Tool-call constrained decoding builds a Lark grammar (structural tag: free text, then
the call body) and runs it with llguidance's token-mask matcher and MLX bitmask apply.
Used as a library, not copied. Copyright (c) Microsoft Corporation, MIT license.
https://github.com/guidance-ai/llguidance

## Trafilatura

Web research uses the unmodified Python dependency trafilatura 2.1.0, licensed under
Apache-2.0. Source and license: https://github.com/adbar/trafilatura/tree/v2.1.0 .
No source is vendored. Earlier versions before 1.8 are not used.

## Yunshu Console

The console imports the package `@yuhuanowo/yunui` (Apache-2.0), built from one commit of its public
repository and kept in `frontend/vendor/` (the commit and the checksum are in its README). It and all other frontend dependencies are locked with their checksums by
`frontend/pnpm-lock.yaml`. No oMLX dashboard source was copied into this
frontend. YunUI includes MIT-licensed Beautiful UI adaptations.

The build ships YunUI's license, upstream notices and retained Beautiful UI MIT
text under `console_static/licenses/yunui/`; Vite generates the bundled dependency
license catalogue at `console_static/licenses/bundled-dependencies.md`. The local
Geist and JetBrains Mono font assets carry their OFL texts under `console_static/fonts/`.

Simplified Chinese is turned into Taiwan's wording in the browser with the unmodified package opencc-js 1.4.2
(MIT and Apache-2.0; it carries OpenCC's dictionaries): https://github.com/nk2028/opencc-js .

## Agent Client Protocol

The console talks to coding agents with the unmodified Python dependency agent-client-protocol 1.2, licensed under
Apache-2.0: https://github.com/agentclientprotocol/python-sdk . The agents and their connectors are not shipped;
each person installs them.

## vLLM / SGLang — idea only (`python/yunshu_engine/gc_policy.py`)

Collecting once and calling `gc.freeze()` on the startup heap after model load follows vLLM's
`freeze_gc_heap` (vllm/utils/gc_utils.py, Apache-2.0) and SGLang's `freeze_gc`
(python/sglang/srt/utils/common.py, Apache-2.0). No code is copied; the code is written independently.
## cohere-asr-mlx — idea only (`python/yunshu_engine/cohere_steps.py`)

Submitting the next decoder step before the last token is read, and evaluating the encoder once, follow ninehills/cohere-asr-mlx
(MIT, https://github.com/ninehills/cohere-asr-mlx, read at 0fabd5f). No code is copied.

`python/yunshu_engine/stt_segment.py` is a shortened rewrite of its `segmenter.py` (pause cuts chosen by dynamic
programming), under its license:

```
MIT License

Copyright (c) 2026 Tao Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## mlx2 telemetry

`python/yunshu_engine/telemetry/apple.py` is derived from pierre427/mlx2
`src/mlx2/apple_telemetry.py`, revision `92ada04cc7a59c3263e214b0a1127924fedd52db`,
under Apache-2.0. Upstream NOTICE: “mlx2 is licensed under the Apache License, Version 2.0 (see LICENSE).”
The unrelated third-party adaptations listed in upstream NOTICE are not used by this telemetry module.
Source: https://github.com/pierre427/mlx2. Yunshu changes ownership cleanup and reporting integration.

## macmon Apple telemetry compatibility

`telemetry/clpc.py` derives the macOS 27 driver/counter catalog and scalar IOReport
descriptor format from vladkens/macmon `src/clpc.rs` / `src/sources.rs`, revision
`7df49f55d9a1b9072e31fc8ba991abda84593563`. `telemetry/apple.py` uses channel-family
and MTR sensor naming knowledge from `src/metrics.rs`. Source: https://github.com/vladkens/macmon.
Native lifetime handling is rewritten in Python; unknown OS/driver catalogs are rejected.

MIT License

Copyright (c) 2024 vladkens

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Qwen4 native MTP integration

`python/yunshu_engine/arch/qwen4/mtp.py` uses the MIT-licensed mlx-vlm
Qwen4Exp MTP head and family-specific verifier directly (Blaizzy/mlx-vlm).
Prior art and reviewed revisions are recorded in `vendor.json`; no TensorFold
or Strata implementation was copied into this integration.
`python/yunshu_engine/arch/qwen4/ple_parallel.py` replaces mlx-vlm's (MIT)
`QuantizedMMapNGramEmbedding._read_rows` with a parallel `pread` version that returns
the same bytes (monkeypatch recorded in `vendor.json`).
`python/yunshu_engine/arch/qwen4/ple_scale.py` applies the per-table `ngram_embedding.weight_scale` that mlx-vlm
drops (rows scaled in float32, rounded once to bf16; recorded in `vendor.json`).
`python/yunshu_engine/arch/qwen4/ple_device.py` replaces mlx-vlm's (MIT) `ShardedEmbedding.__call__` host-synced lookup with
a gather from one stacked quantized table (same rows, same dequantize; monkeypatch recorded in `vendor.json`).

## aiortc — optional WebRTC dependency

The `webrtc` extra uses unmodified aiortc (BSD-3-Clause) and PyAV (BSD-3-Clause).
Their source and binaries are not vendored in Yunshu. The reviewed macOS arm64
PyAV 17.1 wheel links shared FFmpeg libraries whose `avcodec_license()` reports
"LGPL version 3 or later". FFmpeg and codec licensing remains part of the separate
installed dependency distribution; Yunshu does not bundle or relink those binaries.
Sources and dependency licenses: https://github.com/aiortc/aiortc and
https://github.com/PyAV-Org/PyAV . The SDK protocol adapters are independent code
checked against openai-python (Apache-2.0) and anthropic-sdk-python (MIT).

## mflux — independent image reference probe

The priorfix_mflux_reference probe uses the unchanged loader cache, HF mapper
and weight applier APIs of mflux-community/mflux (MIT, reviewed commit
465df30a3965b38c9c64fa853e26df140ddd5c55). The probe decodes downloaded diffusers
affine4 tensors before mapping; its reference uses floating arithmetic. No mflux
source is copied and the serving engine does not import this bridge.
https://github.com/mflux-community/mflux

## TensorFold flash_next v1 kernels — `python/yunshu_engine/arch/qwen4/kernels/tf_flash_next/`

`base.py`, `hc.py`, `experts.py` (from `src/tensorfold/kernels/qwen/flash_next/v1/`), `threads.py` and `inputs.py`
(from `src/tensorfold/kernels/`) are copied from https://github.com/ashhart/TensorFold at commit `17c73e1`
(v0.6.1), which is licensed under the Apache License, Version 2.0 (releases before 0.6.0 were MIT). Only
intra-package imports were changed and a credit line was added at the top of each file; the full license
text is at https://www.apache.org/licenses/LICENSE-2.0 and in TensorFold's `LICENSE`. TensorFold's NOTICE:
"TensorFold. Copyright 2026 TensorFold contributors. https://github.com/ashhart/TensorFold".

## ZenQSA-Metal QSA block indexer — `python/yunshu_engine/arch/qwen4/kernels/qsa_zen_select.py`

`qsa_zen_select.py` ports `qsa_indexer_score_tiled64` and `qsa_indexer_select_2pass` (with their helpers
`qsa_load_index_keys`, `qsa_score_tile_matmul`, `qsa_store_scores_vec4`, `qsa_radix_threshold`,
`qsa_fast_threshold` and `qsa_emit_bitmap_fallback`) from `kernels/qsa_block_indexer.metal` of
https://github.com/ZenCompute/ZenQSA-Metal at commit `f9e3325`, under the Apache License, Version 2.0. Modified for
Yunshu: the paged index storage is dropped (our pooled keys are one contiguous array, so a block is an offset and
the page table goes with it), the query is transposed to `[B, T, heads, D]` contiguous on the host, the select writes
each row's picked block indices ascending with `-1` left padding instead of a bitmap for a tile-union block list (and
drops the causal tail bit), and exact ties at the cut are taken from the highest block index down where upstream takes
them from the lowest up. Upstream's `q8q` sparse attention, its block-list builder and its `verify8` / `verify16`
score kernels are not ported. The Apache-2.0 license text is at https://www.apache.org/licenses/LICENSE-2.0 and in
ZenQSA-Metal's `LICENSE`; its notice is "ZenQSA-Metal — Standalone Metal 4 MPP QSA Block Indexer & 2-Pass Ballot
Select, Copyright (c) 2026 ZenCompute Contributors".

## Splash native ANE runtime (1.4.0)

`python/yunshu_engine/ane/native/{Program.hpp,Program.mm,Handoff.hpp,Handoff.mm}`
are adapted from [incoai/splash](https://github.com/incoai/splash), commit
`1482f6bbc2abf12375332725302019594150b6cb`, under Apache License 2.0.
`Support.hpp` adapts its awake-time clock semantics and `mil.py` derives the
IOSurface MIL ABI from `runtime/ops/AneFfn.cpp`. Modified for Yunshu: standalone
clang/ctypes runtime, explicit cache, local Metal adapter, constant slice weights
and fp16 underflow scaling. The upstream files had no per-file copyright header.
`ane/encoder_program.py` and `ane/qwen3_program.py` are original layer builders that reuse its MIL idioms and the
`Blob` / surface helpers of `mil.py`.
The Apache-2.0 license is reproduced in this repository's LICENSE.
This research runtime is not enabled in serving.

The optional native ANE MLX bridge (`ane/native/Bridge.mm`) uses the installed
MLX 0.32.3 C++ Metal command encoder and Python DLPack contracts (Apple, MIT;
tag `v0.32.3`). Its C ABI, watchdog and ownership implementation is Yunshu's;
no MLX implementation source is copied. The coupling is recorded in vendor.json.

`ane/native/ProgramInstrumentation.hpp` also adapts Splash's Apache-2.0
test-only fault declarations. Production builds do not expose the arming API.

## Splash ANE FFN split (1.4.0)

`python/yunshu_engine/ane/{ffn_program.py,ffn_kernels.py,ffn_split.py,ffn_calibration.py,ffn_startup.py}`
are a Python/MLX port of the dense-FFN Neural Engine split of
[incoai/splash](https://github.com/incoai/splash), commit
`1482f6bbc2abf12375332725302019594150b6cb` (`runtime/ops/AneFfn.{hpp,cpp}`,
`AneFfnCalibration.*`, `AneFfnMeasurement.cpp`, `runtime/engine/AneFfnStartup.cpp`,
`runtime/metal/kernels/prefill/ane_ffn.metal`, `runtime/metal/abi/AneFfn.h`), under Apache
License 2.0: the W8A8 MIL program with 2560-channel segments and a block-Hadamard
intermediate rotation, the GPU rotate/pack/weight-staging/join kernels, the double-buffered
one-layer-ahead weight staging, the timing model, share choice, least-chunk rule and breaker.
Modified for Yunshu: MLX custom kernels over MLX affine and Yunshu tiled quantized weights, an
MLX-stream shared-event bridge, calibration kept in a file. Enabled only by
`YUNSHU_ANE_FFN_SPLIT=splash` (off by default; lossy). The Apache-2.0 license is reproduced in
this repository's LICENSE.
## oMLX Qwen4 kernels — `python/yunshu_engine/kernels/omlx_q4/`

`module_cache.py`, `moe_verify_gather.py`, `qwen35_gdn_prework.py`, `qwen35_gdn_verify_fused.py`, `qwen35_verify_qmm.py`
and `row_exact_qmv.py` (Yunshu names: `gdn_prework.py`, `gdn_verify_fused.py`, `verify_qmm.py`) are copied verbatim from https://github.com/jundot/omlx at commit `125ca6819ed78212cacdf70fbbbfb25c25dd5f3f`
(`omlx/patches/`), licensed under the Apache License, Version 2.0 (SPDX-License-Identifier: Apache-2.0 in each file; some
kernels credit mlx-serve and the mlxfast-challenge in their headers). Yunshu calls the Qwen4 fused GDN verify plan and
deferred rollback from `python/yunshu_engine/arch/qwen4/kernels/qwen4_gdn.py`.

## oMLX Qwen4 hyper-connection prefill — `python/yunshu_engine/kernels/omlx_q4/hc_prefill_nax.py`, `python/yunshu_engine/arch/qwen4/kernels/hc_prefill.py`

`hc_prefill_nax.py` is a copy of `hc_prefill_nax.py` from `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/` of
https://github.com/jundot/omlx at commit `f7a8136f5166d33813c5a663e4cd8fbfc7806c01` (Apache License, Version 2.0), with the
quantized-dot Metal header of `hc_projection.py` inlined. It transcribes MLX's NAX fragment / quantized-matmul helpers (MIT, Apple
Inc.; notice kept in the file header). `hc_prefill.py` takes the NAX prefill route of `hc_fused.prefill_forward` and the deferred
residual write of `Qwen4ExpDecoderLayer` / `Qwen4ExpModel` from the same tree, rewritten for Yunshu (a monkeypatch of mlx-vlm's
`Qwen4ExpModel.__call__`; tracked in `vendor.json` as `derived` and `patches` entries).

## oMLX QSA indexer storage — `python/yunshu_engine/arch/qwen4/kernels/qsa_index_capacity.py`

The capacity-backed raw indexer key / position buffers of `QSAKVCache` (stepped growth, in-place append, `[:offset]` views,
setters that adopt an external array, completed pooled blocks kept across a trim) are derived from `_QSAIndexerCache` in
`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py` of https://github.com/jundot/omlx at
commit `f7a8136f5166d33813c5a663e4cd8fbfc7806c01`, licensed under the Apache License, Version 2.0. Rewritten for Yunshu
(monkeypatch of mlx-vlm's `QSAKVCache`; tracked in `vendor.json` as a `patches` entry).

## MiniMax-H3 video engine — `python/yunshu_engine/h3/`

The DiT (`dit.py`), request layout / schedule (`layout.py`) and denoise loop (`pipeline.py`) are rewritten from
huggingface/diffusers' MiniMax-H3 files (Apache-2.0, Copyright 2025 The MiniMax Team and The HuggingFace Team, commit
396d7a46: `transformer_minimax_h3.py`, `modular_pipelines/minimax_h3/*`, `scheduling_minimax_h3.py`), ported from PyTorch to
MLX. The video VAE, audio VAE and their loader (`video_vae.py`, `audio_vae.py`, `vae_weights.py`) are PipeNetwork/minimax-h3-mlx
(Apache-2.0, commit b2f7e4d) with the modifications listed in each file's docstring and in `vendor.json`.

The model weights (`MiniMaxAI/MiniMax-H3`) are **not** under these licences: they are under the MiniMax H3 Community
License Agreement (Copyright © 2026 MiniMax. All Rights Reserved.), territory worldwide excluding the European Union, the
United Kingdom, the Republic of Korea and the United States of America; the text-encoder is Qwen3-VL-32B (Apache-2.0).
See `docs/guides/VIDEO.md` for what the licence asks of an operator. `appautomaton/mlx-h3` (no licence file) was used only as
a numerical oracle in a parity script and no code of it is in this repository.

## Rapid-MLX MoE prefill — `python/yunshu_engine/kernels/moe_prefill.py`, `moe_grouped_gemm.py` and `arch/qwen4/kernels/qwen4_moe_prefill.py`

Derived from https://github.com/raullenchai/Rapid-MLX (Apache-2.0; per-file commits in `vendor.json`):
`rapid_mlx/kernels/qwen4_moe_prefill.py` @ ebfc1dcc (the 256-bin counting sort that replaces the
double argsort grouping MoE prefill tokens by expert, and the fused scatter / score-weighted /
top-k-sum / gated-shared-expert combine kernel) and @ 270ea4bf (the admission that runs the routed
experts on an M5 grouped GEMM reading X through the counting-sort row map), and
`rapid_mlx/kernels/moe_grouped_gemm.py` @ 270ea4bf (the bit-exact affine q4 group 64 grouped GEMM
on the tensor units, its tile builder and its `mx.gather_qmm` probe). The Metal sources are copied
verbatim. Local changes: the seam is `install()` wrapping `Qwen4ExpSparseMoeBlock.__call__` — the
raw model layer loop's `self.mlp(mixed)`, the same place upstream patches `SparseMoeBlock._routed_output`
— wired by `hooks.install_kernels`. The fused path engages only when every routed projection passes
the grouped-GEMM admission (NAX-qualified M5-class hardware, bf16, affine q4 group 64, at least 16
routes, a window past the stock decode-block width); every other device and every decline reason
runs the original stock block call byte for byte. Upstream's NVFP4 / inkling2 variants,
sorted-gather fallback, FP32 combine and environment kill switches are not ported. The router,
shared expert and gate-logit calls are the very calls the stock block makes.

## Licenses of model and data sources in `vendor.json` (MS-160)

Inventory as of 2026-12-04. Model-card licenses were read from the Hugging Face pages; a model card is not a
copy of the upstream license text.

| Entry (`vendor.json`) | What it is | License | Source |
|---|---|---|---|
| `tests/fixtures/priorfix/qwen3_reranker.jinja` (line 373), `reference/Qwen3-Reranker-0.6B-4bit` (line 3968) | `mlx-community/Qwen3-Reranker-0.6B-4bit`: MLX 4-bit conversion of Qwen/Qwen3-Reranker-0.6B; the vendored file is its `chat_template.jinja` | Apache-2.0 | `vendor.json` entry field; Hugging Face model card `License: apache-2.0` (both repos) |
| `https://huggingface.co/openjev/openjev-MLX` (line 4313) | `openjev/openjev-MLX`: 8-bit MLX conversion of openjev/openjev, text-only, about 27 GB | cc-by-nc-4.0 (non-commercial) | `vendor.json` entry field; model card `License: cc-by-nc-4.0`. Kind `discovery-only`: nothing is copied into the repo |
| `tests/fixtures/chat_templates/glm_ocr.json` | the `chat_template.jinja` of `mlx-community/GLM-OCR-bf16` (MLX conversion of zai-org/GLM-OCR), in the fixture JSON | MIT | `vendor.json` entry field; Hugging Face model card `license: mit` |
| spark-bench | no source in the repo or `vendor.json` | unknown | none. The owner must name the upstream (task row: find the upstream, then add it to `vendor.json` with its license) |

The Qwen3-Reranker license (Apache-2.0) is reproduced by the upstream repository; the vendored chat template keeps its
upstream license in `vendor.json`. OpenJev is non-commercial and is not redistributed by this repository.

## Yunmo-Next — `python/yunshu_engine/arch/yunmo_next/model.py`

MLX port derived from the PyTorch model code shipped with yuhuanstudio/Yunmo-Next-1B-Instruct (`code/yunmo_next/model.py`, `attention.py`, `attn_res.py`, `reference_recurrent.py`, `config.py`), licensed under the Apache License 2.0 (https://huggingface.co/yuhuanstudio/Yunmo-Next-1B-Instruct).

## OpenCC (character table)

`python/yunshu_engine/data/zh_simplified.txt` holds the one-to-one pairs of OpenCC's `TSCharacters.txt`
(https://github.com/BYVoid/OpenCC, Copyright Carbo Kuo and contributors, Apache License 2.0), taken from
opencc-python-reimplemented 0.1.7; the first choice of each entry, written as two characters a line.

## MiniCPM-o 5.5 voice — `python/yunshu_engine/arch/minicpm_o/causal_hift.py`, `voice_stream.py`

Taken from `live/causal_hift.py` and `live/voice_stream.py` of
[ahoybrotherbear/MiniCPM-o-5_5-MLX-4bit](https://huggingface.co/ahoybrotherbear/MiniCPM-o-5_5-MLX-4bit) (Apache License 2.0),
an MLX port after OpenBMB's MiniCPM-o 5.5 code and
[llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni). The model, its voice weights and its reference recordings are
OpenBMB's (Apache License 2.0).
