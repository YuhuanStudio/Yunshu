"""The shipped server cells against the real routers with a scripted engine (CPU): proves the expectations are
consistent with the gateway's wire format before a model session spends time on them. Cells that need a real
tokenizer, template or model behaviour are left to the model sessions and listed in MODEL_ONLY."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

SERVER_CELLS = [c for c in load_cells() if "server" in c.target]
# A whitespace tokenizer and no chat template cannot answer these; a model session does.
MODEL_ONLY = {
    "tokenizer_wire",
    # a server started with the setting, and a model that repeats itself
    "setting_yunshu_repeat_stop_tokens_8",
    # countTokens renders the real chat template (generate / stream / error legs: tests/unit/test_gemini_api.py)
    "gemini_wire",
    "responses_input_tokens",
    # model behaviour: needs real template/tokenizer/reasoning, judged by a model session (executors: test_verify_behaviour.py)
    "vision_colour",
    "video_colours",
    "apc_video_hit_equals_cold",
    "apc_video_frames_hit_equals_cold",
    "card_vs_measured",
    "reasoning_split_oracle",
    "tool_call_parse",
    "apc_hit_equals_cold",
    "apc_media_hit_equals_cold",
    "apc_restore_p6",
    "solo_equals_concurrent",
    # the scripted engine cannot emit a tool call, a seed-dependent text or a guided choice: judged by a model session
    "anthropic_tool_use_wire",
    "seed_differs",
    "grammar_choice_regex",
    # timing and golden comparisons need a real stream and a model's scores (executors: test_verify_speed_golden.py)
    "forced_tool_uncompilable",  # needs the grammar compiler of a real text engine
    # the scripted engine has no embeddings route behind /api/embed
    "ollama_native_routes",
    "speed_ttft",
    "speed_decode",
    "speed_decode_ctx",
    "speed_concurrent4",
    "speed_concurrent8",
    "identity_digest",
    "logprob_drift",
    # real tokenizer / chat template (props.chat_template, input_tokens == usage, stored text)
    "model_and_introspection_routes",
    "sdk_openai_stored_completions",
    "sdk_openai_responses",
    "sdk_openai_conversations",
    "sdk_anthropic_wire",
    "sdk_anthropic_file_document",
}
# the A/B cells run once per arm inside `yunshu-verify ab` (tests/unit/test_verify_ab.py); a model's timing and scores are not a scripted engine's
MODEL_ONLY |= {c.id for c in SERVER_CELLS if c.tiers == ("ab",)}
MODEL_ONLY |= {
    c.id
    for c in SERVER_CELLS
    if c.cost == 1
    # T1 cells run on a tiny checkpoint of a real architecture, never on the scripted engine
}
# the engine's layer log line of the real Qwen3.5-MoE checkpoint (MS-143)
MODEL_ONLY |= {"moe_layer_packed"}
MODEL_ONLY |= {
    "apc_media_hit",
    "cache_optout_text",
    "cache_optout_media",
    "budget_strip_text",
}  # engagement counters of a real engine, not the scripted one
MODEL_ONLY.add(
    "console_backend_gaps_routes"
)  # response_format / grammar enforcement is a real engine's, not the scripted one's
# the matrix rows speak raw HTTP to a real port (their own client), which a TestClient does not have
MODEL_ONLY |= {c.id for c in SERVER_CELLS if c.kind == "capmatrix"}
# non-chat engines, token-accounting contracts and the memory ledger (real Metal counters) need the real model behind them (tests/unit/test_verify_modality.py has stand-ins)
MODEL_ONLY |= {
    c.id
    for c in SERVER_CELLS
    if c.kind in ("modality", "chat_contract", "memory_ladder")
}
# long context (64K-1M rungs), the mixed-load soak and the tool session need a real engine's memory, cache and recall
MODEL_ONLY |= {
    "long_ladder_64k_1m",
    "long_repeat_262k",
    "soak_mixed",
    "agent_session_read",
    "agent_eval_tasks",
    "agent_eval_chains",
    "agent_eval_chains_kv8",
    "speed_interleave",
    "speed_interleave_128k",
    "speed_decode_under_prefill",
    "speed_decode_under_prefill_4k",
    "speed_decode_under_prefill_mtp",
    "speed_followup_turn2",
}
# the client SDK opens a real websocket to the served port, which a TestClient does not have (tests/unit/test_ws_transport.py drives it over a real socket)
MODEL_ONLY.add("stream_client_chat")
# the scripted engine cannot emit a forced or serial tool call, nor the SDK tool / schema / logprob answers: a model session does
MODEL_ONLY |= {"chat_serial_tool_call", "sdk_openai_tools_schema"}
# the scripted engine honours neither min_tokens nor prompt_logprobs; the real engine is checked by these cells on a model
MODEL_ONLY |= {"sampled_top_p_contract", "prompt_logprobs_echo"}
# bench_realmodel cells judge real answers (the digit 5, a tool answer, ignore_eos to length) and real TTFT / cache timing: a model session does
MODEL_ONLY |= {
    "speed_ttft_long",
    "request_id_echo",
    "text_arithmetic_answer",
    "anthropic_tool_round_trip",
    "responses_ignore_eos",
}
# migrated route cells that need a real model or service: the scripted engine cannot emit tool calls, citations, JSON,
# audio, images, embeddings, rerank scores, a cancel window, a cache hit, a vision prompt or the sandbox (containers).
# Judged by a model session (yunshu-verify run --model ... --device m3); until one runs they are NOT evidence.
MODEL_ONLY |= {
    "ollama_management_verbs_refused",
    "embeddings_hidden_state_fallback_on_chat_models",
    "sdk_openai_evals_lifecycle",
    "console_data_after_request",
    "console_manage_served_views",
    "console_cache_entries_after_request",
    "agent_custom_tool_formats",
    "agent_local_shell_tool_search",
    "agent_anthropic_client_tools",
    "agent_document_citations",
    "agent_http_video_url",
    "media_tts_http_wire",
    "media_tts_sdk_speech",
    "media_asr_garbage_audio_refused",
    "media_rerank_top_n_documents",
    "media_embedding_route_shapes",
    "media_image_generation_wire",
    "omni_image_messages_colour",
    "omni_speech_stream_text",
    "vision_image_input_dialects",
    "vision_refused_by_text_models",
    "vision_image_prefix_cache",
    "respfeat_citations_stream",
    "respfeat_computer_vision",
    "containers_lifecycle",
    "web_fetch_loopback_refused",
}
# the over-window prompt is sized from the served model's card context length; the scripted card declares none
MODEL_ONLY |= {"context_overflow_refused", "context_truncation_reported"}
# quality_eval cells score real answers (MMLU-Pro letters, needle values, schema-valid JSON, tool arguments): a model session judges them (tests/unit/test_verify_quality_eval.py has the fake server)
MODEL_ONLY |= {
    "quality_mmlu_pro",
    "quality_needle",
    "quality_json_schema",
    "quality_tool_args",
}
# routes-b: an eval run needs a real model's completions and graders; the embedding route needs an embedding checkpoint (tests/unit/test_verify_routes_b.py)
MODEL_ONLY |= {"evals_run_poll", "embeddings_dimensions_and_batch_order"}
# upload/auth cells of routes_upload_auth.toml: a real ASR / token-checking app judges them, the scripted engine has neither
MODEL_ONLY |= {
    "transcription_refuses_corrupt_wav",
    "transcription_answers_silent_wav",
    "translation_accepts_multipart_wav",
    "models_load_admin_token",
    "console_reload_refused_without_token",
    "token_session_gates_models_listing",
    "mcp_client_tools_admin_read",
}
# routes_upstream (scripted search / MCP / page backends): the served cells judge a real model's tool calls and answers
MODEL_ONLY |= {
    "web_fetch_loopback_page_not_requested",
    "web_search_fake_searxng",
    "mcp_connector_fake_server",
}

# settings_engaged cells: the engagement proof is the real server log or a real cache route; the scripted engine has neither
MODEL_ONLY |= {
    "setting_quant_mode_nvfp4",
    "setting_quant_mode_mxfp4",
    "setting_vlm_apc_disk_gb_min",
    "setting_footprint_sample_ms",
    "setting_yunshu_gc_policy_freeze",
    "setting_yunshu_max_memory_gb_8",
    "setting_yunshu_next_turn_prefill_decode",
    "setting_yunshu_apc_warm_int8",
    "setting_vlm_apc_memory_gb",
    "setting_vlm_apc_warm_share",
    "setting_yunshu_cache_reserve_pct",
    "setting_yunshu_memory_reserve_gb",
    "setting_yunshu_prefill_buffer_cache_gb",
    "setting_yunshu_apc_persist",
    "setting_yunshu_quant_mode_mxfp8",
}

# spoken-WAV cells: a real ASR model judges what the speech fixture says
MODEL_ONLY |= {"transcription_spoken_formats", "translation_spoken_wav"}

# omni audio-in cells: a real omni model hears the spoken fixture
MODEL_ONLY |= {
    "omni_audio_in_chat",
    "omni_audio_in_responses",
    "omni_audio_in_cache",
    "omni_image_audio_in",
    "omni_speech_stream_audio_in",
    "omni_speech_stream_image_in",
    "omni_speech_stream_history_sampled",
    "translation_chinese_speech",
    "sdk_openai_translations_chinese",
    "console_logs_stream_opens",
    "console_models_local_loaded_complete",
    "apc_restart_restore",
    "apc_restart_after_crash",
    "apc_restart_restore_54k",
    "apc_restart_after_crash_54k",
    "apc_restore_identity_restart",
    "apc_restore_variant_refusal",
    "sampling_top_k_p_min_p_are_greedy_at_their_limits",
    "sampling_penalties_range",
    "sampling_logit_bias_and_suppress_tokens",
    "chat_stream_equals_plain",
    "chat_logprobs_shape",
    "tool_choice_forced_required_none",
    "tavily_routes_fake_backend",
    "mtp_rows_draft_by_default",
    "mtp_rows_with_logprobs_draft",
}

# multi-model cells: a --models-dir server with a model manager and a second checkpoint
MODEL_ONLY |= {
    "models_multi_load_unload",
    "ollama_management_multi",
    "console_fit_multi",
    "console_reload_multi",
    "realtime_lazy_load_multi",
    "console_registration_cancel_multi",
    "console_manage_vlm_cache",
    "console_manage_no_token_leak",
    "realtime_voice_cascade_multi",
    "ws_stream_apis_cancel_close",
    "ws_auth_token_server",
    "sdk_openai_responses_ws",
}


# K1 cells of w18: real-model answers (a stop cut, a ranked prompt logprob, a picked tool, XTC, a live cancel, a drawn colour, token-session keys, embedding-only refusals, mid-response socket closes)
MODEL_ONLY |= {
    "prompt_logprobs_ranking",
    "chat_stop_sequence_ends_early",
    "tool_call_distractor_and_empty_content",
    "sampling_xtc_changes_output",
    "cancel_live_request",
    "x_yunshu_headers_values",
    "auth_token_and_x_api_key",
    "api_key_enforcement",
    "vision_ollama_and_messages_image_round_trip",
    "ollama_image_refused_on_text_model",
    "ollama_tool_round_trip",
    "ollama_chat_refused_on_embedding_model",
    "pooling_route_types_differ",
    "ws_responses_close_mid_generation",
    "ws_realtime_close_mid_response",
    "sdk_openai_voices_create",
    "realtime_secret_opens_socket",
    "ocr_served_by_a_vision_chat_model",
    "ocr_refused_by_a_text_model",
    "api_output_modalities_audio_refused",
    "classify_trained_head",
    "mcp_sse_endpoint_event",
    "mtp_head_selected_at_load",
    "mtp_rows_report_spec_mode",
    "stream_prefill_progress_comments",
    "console_prepare_idempotent",
    "console_registration_hf_snapshot",
    "console_bundle_matches_manifest",
    "console_models_impact_multi",
    "sdk_vision_image_blocks",
    "realtime_transcription_only",
    "embed_gemma2_multimodal",
    "console_events_snapshot",
    "sdk_mcp_connector_fake_server",
    "sdk_anthropic_mcp_connector_fake_server",
    "sdk_web_search_fake_searxng",
    "mcp_client_stdio",
    "responses_compact_long_history",
    "model_cards_extension_fields_multi",
}


# sampling effects, the operator prefill cap and the drafter on/off restart need a real model or server (their judging runs on a toy server: test_verify_parity_cells.py)
MODEL_ONLY |= {
    "sampling_logit_bias",
    "sampling_penalties",
    "sampling_top_k_p_min_p",
    "prefill_guard_refuses_over_cap",
    "mtp_spec_identity",
}

# the lease routes answer only a caller on this machine's own network address, which the test client does not have
MODEL_ONLY |= {"job_leases", "job_beside_idle_model"}

# engagement cells read the real engine's counters, which the scripted engine does not have
MODEL_ONLY |= {c.id for c in SERVER_CELLS if c.kind == "engagement_case"}


# the voice-enrollment cell decodes the recording with soundfile (the yunshu[audio] extra), which ci-local and the release runner do not install
try:
    import soundfile  # noqa: F401

    NEEDS_AUDIO: set[str] = set()
except ImportError:
    NEEDS_AUDIO = {"voice_enrollment_multipart_wav"}


@pytest.fixture
def served(monkeypatch):
    from yunshu_gateway.routers import omni

    # a speaking model another test left with the router would answer here in place of the scripted one
    monkeypatch.setattr(omni, "_omni_engine", None)
    monkeypatch.setattr(omni, "_omni_source", None)
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    with client:
        yield client


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(
            c,
            marks=pytest.mark.skipif(
                c.id in NEEDS_AUDIO, reason="soundfile (yunshu[audio]) not installed"
            ),
        )
        for c in SERVER_CELLS
        if c.id not in MODEL_ONLY
    ],
    ids=lambda c: c.id,
)
def test_server_cell_holds_against_the_real_routers(cell, served):
    out, _ = runner.run_cell(cell, Ctx(client=served, vars={"model": "scripted"}))
    assert out.status == "PASS", out.reasons


def test_the_model_only_list_names_real_cells():
    assert {c.id for c in SERVER_CELLS} >= MODEL_ONLY


def test_every_in_process_cell_passes_on_the_real_app(monkeypatch):
    """What `yunshu-verify run` runs without a model, minus the console cells that need node or a browser."""
    from yunshu_gateway.routers.yunshu import icons
    from yunshu_verify import coverage as cov
    from yunshu_verify import manifest, session

    # an icon comes from the network on a fresh state directory; the unit tests have none
    monkeypatch.setattr(icons, "_lookup", lambda kind, name: (b"\x89PNG", "image/png"))

    items = manifest.build()
    cells = [
        c
        for c in load_cells()
        if c.kind not in ("node_test", "playwright", "op_parity")
        and c.id not in NEEDS_AUDIO
    ]  # op_parity runs kernels on the device (gpuq / m3run), not on the scripted app
    plan = runner.select(cells, target="inproc")
    events: list[dict] = []
    statuses = session.run_inproc(
        plan, lambda cell: cov.items_of(cell, items), events.append, run_id="t"
    )
    bad = [
        (e["cell_id"], e["reasons"])
        for e in events
        if e["t"] == "cell" and e["status"] != "PASS"
    ]
    assert not bad, bad
    assert len(statuses) == len(plan.run) > 10
