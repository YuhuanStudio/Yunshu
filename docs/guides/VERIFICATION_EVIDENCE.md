# Verification evidence

The records behind [VERIFICATION.md](VERIFICATION.md), which holds the rules. This page has three parts:

- [what real model sessions showed](#what-real-model-sessions-showed) for the cells a scripted engine cannot judge;
- [the history of the verification rules](#history-of-the-verification-rules);
- [two scheduling exceptions of the GPU queue](#queue-starvation-exception-and-speed-windows).

## What real model sessions showed

These are the cells that `tests/unit/test_verify_wire_cells.py` lists as `MODEL_ONLY`, as run on 2026-11-16 on the helper Mac (`--device m3`). Each row names the catalog model and the run id in the result store (`scripts/dev/yunshu-verify runs`). The statuses are those of that day, not of the current code. The store keeps no server logs or raw responses, so the failure reasons below are the probe reasons.

### Counts

85 cells that run in a server session (the 85 MODEL_ONLY cells minus the 15 A/B-only cells):

| Status | Count |
|---|---|
| PASS | 73 |
| FAIL | 5 |
| N/A (trait) | 4 |
| INCONCLUSIVE | 3 |
| INFRA | 0 (`containers_lifecycle` is recorded FAIL; see the analysis below) |

Plus 15 A/B-only cells: NOT_RUN (listed below).

### Sessions

| Model | Traits used | Cells in the session | Run id |
|---|---|---|---|
| qwen3.5-9b-mlx-4bit | chat, vision, parallel_tools | every chat/vision cell (N/A for the rest) | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit (FAIL, 71 cells) |
| qwen3.5-9b-mlx-4bit, re-run of four corrected cells | same | request_id_echo, prompt_logprobs_echo, embeddings_hidden_state_fallback_on_chat_models, vision_image_input_dialects | 20261116-144939-c6fc68e9-qwen3.5-9b-mlx-4bit (PASS, 4) |
| qwen2.5-3b-instruct-4bit | chat, text_engine | forced_tool_uncompilable, vision_refused_by_text_models | 20261116-135914-6887ef04-qwen2.5-3b-instruct-4bit (PASS, 2) |
| qwen3-asr-1.7b-bf16 | asr, multilingual | asr_spoken_words, asr_spoken_chinese, media_asr_garbage_audio_refused | 20261116-144730-74468c0f-qwen3-asr-1.7b-bf16 (PASS, 3) |
| qwen3-tts-1.7b-voicedesign-bf16 | tts | tts_wav_length, media_tts_http_wire, media_tts_sdk_speech | 20261116-144755-74468c0f-qwen3-tts-1.7b-voicedesign-bf16 (PASS, 3) |
| glm-ocr-bf16 | ocr | ocr_drawn_text | 20261116-144927-c6fc68e9-glm-ocr-bf16 (PASS, 1) |
| qwen3-embedding-0.6b | embedding | embeddings_dimensions_and_batch_order, embeddings_geometry, embeddings_scoring, media_embedding_route_shapes | 20261116-144651-6887ef04-qwen3-embedding-0.6b (PASS, 4) |
| qwen3-reranker-0.6b-4bit | rerank | rerank_relevance_order, media_rerank_top_n_documents | 20261116-144709-74468c0f-qwen3-reranker-0.6b-4bit (PASS, 2) |

The first 9B launch (20261116-135846-6887ef04-qwen3.5-9b-mlx-4bit) was cut short by a missing log directory and is
INFRA; it is superseded by the full session above and is not evidence.

### Per-cell status

| Cell | Model | Status | Date | Run id | Note |
|---|---|---|---|---|---|
| agent_anthropic_client_tools | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| agent_custom_tool_formats | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| agent_document_citations | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| agent_http_video_url | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| agent_local_shell_tool_search | qwen3.5-9b-mlx-4bit | FAIL | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | ENGINE gap: forced built-in tool_choice was not enforced on 2026-11-16 (`_forced_by_grammar`, since removed from responses.py; not re-run) |
| anthropic_tool_round_trip | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| anthropic_tool_use_wire | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| apc_hit_equals_cold | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| asr_spoken_chinese | qwen3-asr-1.7b-bf16 | PASS | 2026-11-16 | 20261116-144730-74468c0f-qwen3-asr-1.7b-bf16 |  |
| asr_spoken_words | qwen3-asr-1.7b-bf16 | PASS | 2026-11-16 | 20261116-144730-74468c0f-qwen3-asr-1.7b-bf16 |  |
| capmatrix_anthropic | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_cache | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_core | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_embeddings | qwen3.5-9b-mlx-4bit | N/A | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | trait: every row of group embeddings is N/A for this model (features ['thinking', 'visi |
| capmatrix_media | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_meta | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_ollama | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_reasoning | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_responses | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_stream | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_structured | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| capmatrix_tools | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| card_vs_measured | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| chat_serial_tool_call | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| console_cache_entries_after_request | qwen3.5-9b-mlx-4bit | FAIL | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | engine candidate: clear 409 right after a completed request (not reproduced) |
| console_data_after_request | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| console_manage_served_views | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| containers_lifecycle | qwen3.5-9b-mlx-4bit | FAIL | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | environment: 503 sandbox_unavailable (no srt on the helper, not verified); INFRA by analysis |
| context_overflow_refused | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| embeddings_dimensions_and_batch_order | qwen3-embedding-0.6b | PASS | 2026-11-16 | 20261116-144651-6887ef04-qwen3-embedding-0.6b |  |
| embeddings_geometry | qwen3-embedding-0.6b | PASS | 2026-11-16 | 20261116-144651-6887ef04-qwen3-embedding-0.6b |  |
| embeddings_hidden_state_fallback_on_chat_models | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-144939-c6fc68e9-qwen3.5-9b-mlx-4bit | cell fixed: chat models answer /v1/embeddings (documented); re-run PASS; decision for lead |
| embeddings_scoring | qwen3-embedding-0.6b | PASS | 2026-11-16 | 20261116-144651-6887ef04-qwen3-embedding-0.6b |  |
| evals_run_poll | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| forced_tool_uncompilable | qwen2.5-3b-instruct-4bit | PASS | 2026-11-16 | 20261116-135914-6887ef04-qwen2.5-3b-instruct-4bit |  |
| grammar_choice_regex | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| identity_digest | qwen3.5-9b-mlx-4bit | INCONCLUSIVE | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | no golden recorded for this checkpoint; not recorded here |
| json_mode_object | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| logprob_drift | qwen3.5-9b-mlx-4bit | INCONCLUSIVE | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | no golden recorded for this checkpoint; not recorded here |
| media_asr_garbage_audio_refused | qwen3-asr-1.7b-bf16 | PASS | 2026-11-16 | 20261116-144730-74468c0f-qwen3-asr-1.7b-bf16 |  |
| media_embedding_route_shapes | qwen3-embedding-0.6b | PASS | 2026-11-16 | 20261116-144651-6887ef04-qwen3-embedding-0.6b |  |
| media_image_generation_wire | qwen3.5-9b-mlx-4bit | N/A | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | trait: image |
| media_rerank_top_n_documents | qwen3-reranker-0.6b-4bit | PASS | 2026-11-16 | 20261116-144709-74468c0f-qwen3-reranker-0.6b-4bit |  |
| media_tts_http_wire | qwen3-tts-1.7b-voicedesign-bf16 | PASS | 2026-11-16 | 20261116-144755-74468c0f-qwen3-tts-1.7b-voicedesign-bf16 |  |
| media_tts_sdk_speech | qwen3-tts-1.7b-voicedesign-bf16 | PASS | 2026-11-16 | 20261116-144755-74468c0f-qwen3-tts-1.7b-voicedesign-bf16 |  |
| memory_ladder | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| model_and_introspection_routes | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| n_choices_contract | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| ocr_drawn_text | glm-ocr-bf16 | PASS | 2026-11-16 | 20261116-144927-c6fc68e9-glm-ocr-bf16 |  |
| ollama_management_verbs_refused | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| ollama_native_routes | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| omni_image_messages_colour | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| omni_speech_stream_text | qwen3.5-9b-mlx-4bit | N/A | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | trait: omni_speech |
| prompt_logprobs_echo | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-144939-c6fc68e9-qwen3.5-9b-mlx-4bit | cell fixed (choices.0.prompt_logprobs path); re-run PASS |
| reasoning_split_oracle | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| request_id_echo | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-144939-c6fc68e9-qwen3.5-9b-mlx-4bit | cell fixed (x_yunshu.latency path); re-run PASS |
| rerank_relevance_order | qwen3-reranker-0.6b-4bit | PASS | 2026-11-16 | 20261116-144709-74468c0f-qwen3-reranker-0.6b-4bit |  |
| respfeat_citations_stream | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| respfeat_computer_vision | qwen3.5-9b-mlx-4bit | FAIL | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | ENGINE gap: forced computer tool_choice is not enforced (same path) |
| responses_ignore_eos | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| responses_input_tokens | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sampled_top_p_contract | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_anthropic_file_document | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_anthropic_wire | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_openai_conversations | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_openai_evals_lifecycle | qwen3.5-9b-mlx-4bit | FAIL | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | engine question: cancel of an already completed run answers 200 completed |
| sdk_openai_responses | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_openai_stored_completions | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| sdk_openai_tools_schema | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| seed_differs | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| solo_equals_concurrent | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| speed_concurrent4 | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | PASS on the helper is not timing evidence (helper policy) |
| speed_decode | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | PASS on the helper is not timing evidence (helper policy: no timing claims) |
| speed_ttft | qwen3.5-9b-mlx-4bit | INCONCLUSIVE | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | helper is not a timing lane; INCONCLUSIVE from noise |
| speed_ttft_long | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | PASS on the helper is not timing evidence (helper policy) |
| text_arithmetic_answer | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| tokenizer_wire | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| tool_call_parse | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| tts_wav_length | qwen3-tts-1.7b-voicedesign-bf16 | PASS | 2026-11-16 | 20261116-144755-74468c0f-qwen3-tts-1.7b-voicedesign-bf16 |  |
| usage_accounting | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| vision_colour | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |
| vision_image_input_dialects | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-144939-c6fc68e9-qwen3.5-9b-mlx-4bit | cell fixed (fresh image for the Messages step; cache reads are outside input_tokens); re-run PASS |
| vision_image_prefix_cache | qwen3.5-9b-mlx-4bit | N/A | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit | trait: image_apc |
| vision_refused_by_text_models | qwen2.5-3b-instruct-4bit | PASS | 2026-11-16 | 20261116-135914-6887ef04-qwen2.5-3b-instruct-4bit |  |
| web_fetch_loopback_refused | qwen3.5-9b-mlx-4bit | PASS | 2026-11-16 | 20261116-141444-6887ef04-qwen3.5-9b-mlx-4bit |  |

### A/B-only cells (NOT_RUN here)

These 15 cells run only inside `yunshu-verify ab --base REF --cand REF --model ID --suite SUITE`, which compares two commits.
They are not reachable from `yunshu-verify run` (the runner skips A/B-only cells), so no status is claimed here. Since then `ab_speed_conc`, `ab_speed_decode`, `ab_speed_followup` and `ab_speed_ttft` no longer exist as cells: the `speed` and `conc` stages run through the paired resident-server runner (`python/yunshu_verify/pairedspeed.py`).

| Cell | Model | Status | Date | Run id | Note |
|---|---|---|---|---|---|
| ab_identity | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_kld | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_memory | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_memory_long | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_needle | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_probe | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_round_profile | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_smoke | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_conc | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_decode | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_decode_long | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_followup | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_followup_long | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_ttft | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |
| ab_speed_ttft_long | - | NOT_RUN | - | - | A/B-only cell: `yunshu-verify run` skips it; judged by `yunshu-verify ab` (base vs candidate) |

### Needs the M5 lane

These cells need a trait that only an M5-only model could serve, or that no catalog model declares yet. They were not run.
Each command below runs on the GPU queue and will answer N/A until the catalog declares the trait (the catalog is the maintainer's call).

- `scripts/dev/yunshu-verify gpu --model qwen3-omni-30b-a3b-instruct-4bit --only omni_speech_stream_text` (trait `omni_speech`; the catalog entry declares no traits)
- `scripts/dev/yunshu-verify gpu --model z-image-turbo-mlx-4bit --only media_image_generation_wire` (trait `image`; the catalog entry declares no traits)
- `scripts/dev/yunshu-verify gpu --model qwen3.8-27b-oq4e-mtp --only vision_image_prefix_cache` (trait `image_apc`; no catalog model declares it, so the cell is N/A everywhere until it is declared)

### FAIL analysis

| Cell | Reason (probe) | Decision |
|---|---|---|
| request_id_echo | x_yunshu.durations_ms absent | CELL wrong: the timings are under `x_yunshu.latency` (x_yunshu.py latency_breakdown). Fixed; re-run PASS. |
| prompt_logprobs_echo | top-level prompt_logprobs absent | CELL wrong: completions puts `prompt_logprobs` per choice (routers/completions.py). Fixed; re-run PASS. |
| embeddings_hidden_state_fallback_on_chat_models | /v1/embeddings answers 200 on a chat model | CELL contradicted the documented contract: a chat model answers with hidden-state embeddings (routers/embeddings.py fallback; docs/guides/API_SURFACE.md). The refusal step is now the documented 200 answer; the empty-input 400 stays. Lead decision: confirm this contract, or make the engine refuse. Re-run PASS. |
| vision_image_input_dialects | Messages input_tokens = 1 | CELL wrong: Anthropic input_tokens excludes cache reads and the image was already cached by the Chat step. The Messages step now uses a fresh image. Re-run PASS. |
| sdk_openai_evals_lifecycle | cancel of the run answers status completed, not canceled | OPEN. The tiny run finishes before the cancel, so the cell races; but a 200 "completed" answer to a cancel of a terminal run may also be an engine semantics issue. Needs a decision and a reproduction. |
| console_cache_entries_after_request | POST /v1/yunshu/cache/clear 409 "cannot be proven idle" | OPEN, engine candidate: the clear follows a completed non-stream request. Not reproduced; the store has no server log. |
| agent_local_shell_tool_search | forced local_shell tool_choice gives a message, not local_shell_call | ENGINE BUG (gap) when written: `_forced_by_grammar` in routers/responses.py recognized only function tools, so a forced built-in tool choice was not enforced. Read from code; not reproduced at runtime. That function no longer exists (the Responses path was split afterwards); the cell has not been re-run, so the current status is unknown. |
| respfeat_computer_vision | forced computer tool_choice gives a message, not computer_call | ENGINE BUG (gap): same path as local_shell. |
| containers_lifecycle | POST /v1/containers 503 | ENVIRONMENT, not a cell or engine verdict by analysis: `gate()` in routers/containers.py answers 503 sandbox_unavailable when YUNSHU_CODE_EXECUTION is on without srt. The helper's srt presence is not verified. Should be INFRA when srt is absent. |

Engine bugs found: two confirmed by reading code (forced built-in tool_choice for local_shell and computer, responses.py); one
open candidate (cache clear 409 after a completed request). Engine files were not edited.

### Cell corrections

Committed on `line-verify2-evidence` (see git log). Each corrected expectation has a negative control in
`tests/unit/test_verify_evidence_cells.py` (3 passed on the helper). The wire-cell unit file still runs the cells that are not MODEL_ONLY.

### Timing and goldens

- The speed cells (`speed_*`, `speed_ttft_long`) ran on the helper; the helper is not a timing lane, so their PASS is NOT timing evidence.
- `identity_digest` and `logprob_drift` have no golden for these checkpoints and are INCONCLUSIVE; no golden was recorded.

## History of the verification rules

The rules in force are in [VERIFICATION.md](VERIFICATION.md). The text below records the experiments, incidents and numbers behind them, with their dates. Where it differs from VERIFICATION.md (a text count, a proposed change), VERIFICATION.md is the current rule.

### Why the quality gate is built this way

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

### How models differ in sensitivity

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

### Neutral arm experiments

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

### Noise check state, December 2026

State on 2026-12-27: on Qwen4-35B-A3B it holds. Qwen3.5-9B has none in the installed server's arithmetic yet. Every other model has none.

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

### Where the size floor comes from

*Where the number comes from.* What a user notices is another decision: another word, a call that is not made. By Pinsker's inequality a KLD of *d* at a token changes the chance of anything decided there by at most
the square root of *d* / 2, and a loss of *d* on top of any KLD adds at most that much. The gate already lets a prefill path PASS with up to 1.0 point less top-1 agreement. The KLD that can cost no more than this one
point is 2 x 0.01² = 0.0002. For scale: this gate's tool prompts can tell 3 to 5 points apart, which would be 0.0018 to 0.005 nats.

*What it lets through.* On a model with a very small KLD a large share is still nothing: on Qwen3.5-9B, whose `decode` lies 0.00045 nats from the teacher, a decode that is evenly 30 % worse (0.00014 nats) PASSES, and so does an
`apc_prefill` 5 % worse. A loss of top-1 agreement is caught there as before.

*What it does not say.* It is a mean over tokens: a loss that sits on few tokens can be larger there, which is what the bands, the kinds and the tails are for. And over a long answer small changes add up. The number was fixed on
2026-12-25 before the three fresh neutral arms were captured, but after the Qwen3.5-9B arms had been read, and it was not fitted to them: single texts of `n-prefill-lanemm` there still go beyond it. On Qwen4-35B-A3B it changes next to nothing
(1.3 % of the KLD on `prefill`).

### Captures that are void

**Captures before this are void as production's arithmetic.** From 2026-12-24 09:43 to 2026-12-25 (short, busy and handover captures from 12-23 14:02) every capture server ran with `MLX_ENABLE_TF32=0`. The exact teacher needs that; the tool
imported the teacher's module and handed its own environment on. The arms compared with each other had the same value, so what was equal is equal, but the numbers in this chapter marked with those dates (neutral arms, planted losses, caps, the
anchor's table) are not those of the installed server and are being measured again.

### The long-prompt rule: history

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

### Short prompts: calibration and what is proven

The suite was built because a prompt computed in two spans gave another first token than in one span, in every version, and every verdict was a PASS: a verdict compares two versions, and both had it. The other cache paths restore 832 tokens or more of plain text and compute about 1,000 behind the cut; an everyday turn computes 1 to 300.

Calibration (2026-12-24, Qwen4-35B-A3B oQ4e, base `5ea63a255`, `--paths short --calibrate`): the base captured twice is bit-identical on every path except `short_reject` and `short_busy`, where the two runs lie at most 2.0 bootstrap errors apart; the factor 1.6 covers that. An arm with one unit changed in 1/64 of the unpacked weights fails no path. On the handover cell four sound captures gave 96 replies and none was called broken; one of the four was the base again, with the same tokens.

Handover, what is proven (2026-12-24, Qwen4-35B-A3B): the serve from an unfinished write. The commit with the first fault gives 4.00 and 3.00 nats in two of eight replies, the repaired one at most 0.017. Not proven: the takeover in place. Its requests run, and the defective commit gave the same tokens there as the repaired one. On 2026-12-27 no takeover could happen on Qwen3.8-27B and Qwen3.5-9B; on Qwen4-35B-A3B a checkpoint is stored with room for 32,768 more tokens, and with the production default of 4 GiB the reference storage begins on Qwen4 at 209,715 tokens.

Unstable prompts on Qwen4-35B-A3B-oQ4e-mtp: 16 of 288, with and without a thought alike. Exact float32 fixes almost every answer, in one span or in two. The served bf16 arithmetic is what moves them: about 0.13 nats and 14 % of the first choices at the first answer token, against 0.02 nats and 5 % on plain text.

### The change that never ran

One change passed 13 of 13 paths, 12 of them bit-identical, while neither of its two new code paths ran once. The check that the change ran came from this.

### Calibration, anchor and positive controls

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

### A/B speed rules: measurements behind them

The warm TTFT floor of 8 ms is the measured noise of shared-nonce A/As of one commit on both arms (warm@8k levels moved 17 to 27 ms, one arm 7 ms above the other for ten blocks, MDE 34 % = 7.8 ms; warm@1k +-0.5 ms). A 27B warm TTFT at 8K is 13 ms server-side, 6 to 8 ms of it the CPU cache lookup.

Cold references, 27B oQ4e-mtp, 2026-11-15, 3.4K-token prompt: process TTFT 4.51 s, session 4.41 s, nonce 4.48 s (band 0.23 s) with identical tokens, so the speed cells run inside one session. One prompt size and one model were measured; re-run it for another family.

The result store's compact coverage format took a real store from 488 to 106 MB with the same per-item status for all 1097 runs.

* **Planner and harness are one frozen tree** (`python/yunshu_verify/harness.py`, one helper for every command). `cli_parser.main` re-executes any
  subcommand that can queue a job from the run's snapshot (`YV_HARNESS_TREE`; a detached `ab` child and every `ab-wait` resume reuse the tree pinned in
  `<run>/harness.json`), so the code that plans a run is the code its jobs run, and uncommitted edits of the live checkout are in neither. Only the
  read-only views and the in-job workers are exempt (`harness.NO_HARNESS`, pinned by a test): a new subcommand is a harness command by default.
  `Gpuq.submit` parses every queued `yunshu-verify <sub> ...` job with its own tree's parser (`--parse-only`) before queueing, and the speed stage also
  validates its spec in the harness tree (`speed-pairs-worker --check`): an unknown command, flag or workload kind, or a tree too old to answer, is an
  INFRA error at plan time. The worker validates the kinds again before loading a model, and every start imports all modules (`cli.pin_modules`).
  (fixpath6: the planner emitted `decode_ctx` into a spec its older snapshot could not run, and the job died hours later.)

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

## Queue starvation exception and speed windows

Ordinary aging keeps a job's declared priority. The retained bounded starvation admission in
`scripts/dev/gpuq_policy.py::starved_job` is an explicit exception: after `AGE_STARVE_S` (default two hours),
one waiting p>=0 job per lane per `AGE_STARVE_WINDOW_S` (one hour) may tie the waiting top in `_pick`.
Thus a starved p0 can pass a fresh p2. At the effective-priority tie, gate jobs precede non-gates,
then the starvation candidate, then raw priority and the ordinary fairness rules. Completed/running
admission stamps bound reuse across daemon restarts. This prevents an endless higher-priority stream
from parking interactive work forever; it is not a strict no-inversion policy.

The separate p<0 backlog share waits four hours and reaches priority 2 at most, once per lane per six hours.
Neither share changes raw preemption eligibility (p>=0 can pause backlog, never running p>=0 work),
or bypasses memory admission/drain reservations. Both shares are suspended
while M5 window jobs wait. The unit tests for aging, starvation, drain reservations and window order pin
these exceptions with synthetic queue records; they make no production timing claim.

In a speed window, `WINDOW_FIRST` alone grants the first group's order. Remaining jobs use their saved
`own_priority` and submission age to distinguish new work from backlog (with a bounded backlog turn).
`gpuq reprioritize ID 10` changes the pending priority but does not add ID to `WINDOW_FIRST`, and says so.
A lead that wants first-group order must edit the configured `window_first` file (default `$GPUQ_DIR/WINDOW_FIRST`).
