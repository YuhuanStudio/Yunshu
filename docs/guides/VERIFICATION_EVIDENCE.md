# Verification evidence: MODEL_ONLY cells on real models

Evidence for the cells that `tests/unit/test_verify_wire_cells.py` lists as MODEL_ONLY (a scripted engine cannot judge them).
Every row names the catalog model whose real session produced the status and the run id in the result store
(`scripts/dev/yunshu-verify runs`). Sessions ran on the helper Mac (`--device m3`, branch `line-verify2-evidence`, base `line-verify2-all`).

Statuses: PASS, FAIL, N/A (the model lacks the trait named), INFRA, INCONCLUSIVE, NOT_RUN. The store keeps no server logs
or raw responses, so the FAIL reasons below are the probe reasons, not captures.

## Counts

85 cells that run in a server session (the 85 MODEL_ONLY cells minus the 15 A/B-only cells):

| Status | Count |
|---|---|
| PASS | 73 |
| FAIL | 5 |
| N/A (trait) | 4 |
| INCONCLUSIVE | 3 |
| INFRA | 0 (`containers_lifecycle` is recorded FAIL; see the analysis below) |

Plus 15 A/B-only cells: NOT_RUN (listed below).

## Sessions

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

## Per-cell status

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

## A/B-only cells (NOT_RUN here)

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

## Needs the M5 lane

These cells need a trait that only an M5-only model could serve, or that no catalog model declares yet. They were not run.
Each command below runs on the GPU queue and will answer N/A until the catalog declares the trait (the catalog is the maintainer's call).

- `scripts/dev/yunshu-verify gpu --model qwen3-omni-30b-a3b-instruct-4bit --only omni_speech_stream_text` (trait `omni_speech`; the catalog entry declares no traits)
- `scripts/dev/yunshu-verify gpu --model z-image-turbo-mlx-4bit --only media_image_generation_wire` (trait `image`; the catalog entry declares no traits)
- `scripts/dev/yunshu-verify gpu --model qwen3.8-27b-oq4e-mtp --only vision_image_prefix_cache` (trait `image_apc`; no catalog model declares it, so the cell is N/A everywhere until it is declared)

## FAIL analysis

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

## Cell corrections

Committed on `line-verify2-evidence` (see git log). Each corrected expectation has a negative control in
`tests/unit/test_verify_evidence_cells.py` (3 passed on the helper). The wire-cell unit file still runs the cells that are not MODEL_ONLY.

## Timing and goldens

- The speed cells (`speed_*`, `speed_ttft_long`) ran on the helper; the helper is not a timing lane, so their PASS is NOT timing evidence.
- `identity_digest` and `logprob_drift` have no golden for these checkpoints and are INCONCLUSIVE; no golden was recorded.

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
