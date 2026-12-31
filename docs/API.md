# API reference


> Console docs: the maintained, translated version of this page is `/docs/api/overview` (source `frontend/docs/api/overview.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu exposes an **OpenAI/Anthropic-compatible** HTTP API plus a few Yunshu-specific
endpoints for the native-omni and retrieval surfaces. Base URL is `http://<host>:<port>/v1`
(default port 8000). Auth: inference endpoints are open by default; local model lifecycle
operations are gated by `YUNSHU_AUTH_TOKEN` (see [CONFIGURATION.md](CONFIGURATION.md)). The complete route-by-route
status, the parameter coverage, the removed list and the accepted-but-ignored fields are in [guides/API_SURFACE.md](guides/API_SURFACE.md); its
[Route matrix](guides/API_SURFACE.md#route-matrix) lists every served route and a test keeps it equal to the app.

For the standard OpenAI/Anthropic endpoints, use your existing SDK unchanged — the
shapes match the upstream spec. This page is a concise endpoint overview with non-standard examples; the linked
route matrix includes Files, Batches, Conversations, compaction and WebSocket details.

## OpenAI-compatible

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/chat/completions` | Chat. Tool-calling, JSON-schema/grammar (`response_format`), streaming, `logprobs`. Plus extras: `top_n_sigma`, `min_p`, `xtc_probability`/`xtc_threshold`, `spec_decode`. |
| GET/POST/DELETE | `/v1/chat/completions/{id}` | Retrieve, update metadata or delete a completion created with `store: true`; list at `GET /v1/chat/completions`, input messages at `GET /v1/chat/completions/{id}/messages`. |
| POST | `/v1/evals` | [Local Evals](guides/EVALS.md): definitions, runs, cancellation and output items. |
| POST | `/v1/realtime/client_secrets` | Ephemeral keys for the Realtime WebSocket; beta session routes are also served. `audio.input.transcription` (`{"model", "language"}`) is honoured: its `model` picks which loaded ASR engine transcribes committed audio (else the first one) and `language` is passed to engines that take a hint; native Omni realtime delivers the Thinker's transcript later as `conversation.item.input_audio_transcription.completed`. Transcription secrets (`?intent=transcription`) transcribe and never create model responses. |
| POST | `/v1/completions` | Legacy text completion. |
| POST | `/v1/responses` | Responses API (+ `GET /v1/responses/{id}`, `POST /v1/responses/{id}/cancel`, `DELETE /v1/responses/{id}`). Input content: `input_text`, `input_image`, `input_file`, and as extensions `input_audio` and `input_video` (`{"type": "input_video", "video_url": "data:video/mp4;base64,..."}`, or an http(s) URL; Chat Completions takes `video_url` and `input_video`). Another type is a 400. |
| POST | `/v1/embeddings` | Text **and multimodal** embeddings — see [below](#post-v1embeddings-multimodal). |
| GET | `/v1/models`, `/v1/models/{id}` | List / describe loaded models. |
| POST | `/v1/audio/transcriptions`, `/v1/audio/translations` | ASR (Whisper, Qwen3-ASR, Cohere Transcribe 2 / Nano through mlx-audio). `language` is an ISO code (`zh-CN` style codes are reduced to `zh`); Cohere models take 14 languages, answer 400 for another one, and with no `language` detect it and report it in the response. `timestamp_granularities=["word"]` returns word times (Whisper, Cohere). A call runs in slices so the main LLM keeps decoding; see [AUX_ENGINES](guides/AUX_ENGINES.md). |
| POST | `/v1/audio/speech` | TTS → audio. |
| POST | `/v1/images/generations` | Diffusion image gen (+ `edits`, `variations`, `generations/stream`). Inline `<lora:name:weight>` applies on every image route. |
| POST | `/tokenize`, `/detokenize` (also under `/v1`) | vLLM-schema tokenizer: `prompt` or chat `messages`; returns `count`, `max_model_len`, `tokens`. |
| POST | `/v1/responses/input_tokens` | Input token count for a Responses request. |

## Ollama-compatible

`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version` (NDJSON streaming),
Native MLX model `pull`, alias `copy` / `create`, and `delete` are supported; registry
upload (`push`) remains unsupported. GGUF imports and arbitrary Modelfiles are rejected.

## Anthropic-compatible

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/messages` | Anthropic Messages API (system/messages, streaming). |
| POST | `/v1/messages/count_tokens` | Token counting. |

## Gemini-compatible

| Method | Path | Notes |
|---|---|---|
| POST | `/v1beta/models/{model}` | The model path takes the Gemini action as a suffix: `:generateContent`, `:streamGenerateContent` (`?alt=sse` for server-sent events, a JSON array otherwise), `:countTokens`. |
| GET | `/v1beta/models`, `/v1beta/models/{model}` | Model list / card. |

The key goes in `x-goog-api-key`, `Authorization: Bearer` or (Gemini paths only) `?key=`, which is masked in every log line. Errors use Google's `{"error": {"code", "message", "status"}}`. `candidateCount` other than 1 is a 400; `safetySettings`, `cachedContent` and hosted tools are ignored. The coverage matrix is in [guides/API_SURFACE.md](guides/API_SURFACE.md#gemini-api-v1beta).

## Yunshu-specific

### POST `/v1/omni/speech/stream` — native speech-to-speech

Streams Qwen3-Omni Thinker text + Talker audio as Server-Sent Events. Uses a served Qwen3-Omni model or a separate model selected with
`YUNSHU_OMNI_MODEL`.

Native speech uses one turn implementation shared with Chat audio output and Realtime.
The MiniCPM-o 5.5 speaker implementation is awaiting real-model qualification; its
advertised served outputs remain text-only until that check passes. It requires
checkpoint-local voice assets prepared by `scripts/convert_minicpm_voice.py` from
the release's token2wav files and reference recordings. Missing assets produce an
explicit error. Its `zh` and `en` reference voices speak clauses as text arrives;
the displayed text stays as written, while speech omits Markdown code, tables and links.

For a qualified speech model, Chat accepts `"modalities": ["text", "audio"]` and
`"audio": {"voice": "…", "format": "pcm16"}`. Streaming replies carry text and
base64 PCM16 in `choices[].delta`; complete replies also accept `wav` and return
`message.audio` with the written transcript. Unsupported combinations (tools,
constrained output, logprobs, stop strings or explicit prompt-cache plans) return 400.

```jsonc
// request
{
  "text": "Say hello in one sentence.",  // text turn / system instruction
  "speaker": "Ethan",                     // optional; unknown speaker → 400 with the valid list
  "image_path": "scene.png",              // optional image input: local path, data: URI, or http(s) URL
  "audio_path": "question.wav",           // optional native speech-IN: local path, data: URI, or http(s) URL
  "video_path": "clip.mp4",               // optional video input (Qwen3-Omni), same forms
  "thinker_max_new_tokens": 128           // optional, 0-512: cap on the Thinker's text before the Talker speaks
}
```

SSE events: `{"type":"text","delta":"…"}`, `{"type":"audio","delta":"<base64 pcm16>","sr":24000}`,
`{"type":"done", …}`, then `data: [DONE]`. See [examples/quickstart.py](../examples/quickstart.py).

### WS `/v1/realtime` — OpenAI-Realtime voice

Bidirectional voice agent over WebSocket (OpenAI-Realtime event protocol). With
`YUNSHU_REALTIME_OMNI=1` it runs the native Thinker→Talker path (speech-in → speech-out);
otherwise an ASR→LLM→TTS cascade. Multi-turn conversation context is preserved.
Tool-calling works on **both** paths — a tool turn emits `function_call` items and the
spoken JSON is suppressed (the voice doesn't read the tool call aloud).
See [examples/talk.py](../examples/talk.py) for a live mic↔speaker client.

Extensions on `session`: `x_yunshu_speech_model` chooses the speech model of the cascade (it is loaded if needed), and
its own voice names are then accepted in `voice`. `session.created` / `session.updated` report
`x_yunshu_model` (`hears_directly`, `full_duplex` of the answering model), `x_yunshu_speech_model` and `x_yunshu_voices`.

### POST `/v1/decisions` — typed decisions (OpenAI Decisions API)

Answers user-defined questions about shared evidence with probabilities, not prose; one forward pass of a
decision model (Cloudflare Clef in MLX format), nothing is generated. Same shape as `client.decisions.create(...)`
in the `openai` SDK (3.26+).

```python
d = client.decisions.create(
    model="Clef-MLX-4bit",
    input="The forecast says heavy rain all day.",
    questions=[
        {"type": "predicate", "instructions": "Is it raining?", "name": "rain"},
        {"type": "choice", "instructions": "Pick the activity.", "choices": [
            {"value": "hike", "description": "outdoors"}, {"value": "museum", "description": "indoors"}]},
        {"type": "score", "instructions": "How wet?", "levels": [{"label": "dry"}, {"label": "wet"}]},
    ],
)
```

`answers` come back in question order: `predicate` (`probability`), `choice` (`choice`, `confidence`, per-value
`probabilities`; values keep their JSON type) and `score` (`score`, the probability-weighted level index, plus per-level
`probabilities`). A question whose logits are not finite is answered `{"type": "refusal"}`. `input` may hold inline
`input_image` parts (base64 data URLs only). The model sees choices sorted by value, so the order you send them in does
not move the probabilities. The input (state, images and schema) is limited to 16384 tokens; longer is a 400.
`POST /v1/systemone` takes the TypeSafe Jev / System One wire (`state`, map-keyed `questions` with `noul` / `choice` /
`score` and `criteria`) on the same engine.

### POST `/v1/rerank` — reranking

Cohere-style rerank. Uses a **true cross-encoder** when a `Qwen3-VL-Reranker` model is
loaded (joint query↔doc scoring), otherwise a bi-encoder cosine fallback.

```jsonc
// request — query/documents are str OR {text?, image?} objects (multimodal needs a cross-encoder)
{
  "model": "Qwen3-VL-Reranker-2B-8bit",
  "query": "What is the capital of France?",
  "documents": ["Paris is the capital of France.", {"image": "data:image/png;base64,…"}],
  "top_n": 3,
  "return_documents": true,
  "instruction": "Retrieve documents that answer the question."  // optional
}
// response: {"results": [{"index", "relevance_score", "document"?}], "usage": {…}}
```

### POST `/v1/embeddings` (multimodal)

Standard OpenAI embeddings, extended: `input` items may be `{text?, image?, instruction?}`
objects (image = url/path/data-uri) for a `Qwen3-VL-Embedding` model — text, image, and
cross-modal vectors land in one shared space. Optional top-level `instruction`. See
[examples/multimodal_embeddings.py](../examples/multimodal_embeddings.py).

**EmbeddingGemma 2** (`google/embeddinggemma-2`, 768-d, 8K tokens; text, image, audio, video and
mixes in one space). Extensions on the OpenAI request, all optional, SDKs keep working:

| Field | Meaning |
|---|---|
| `input` item `{text?, image?, audio?, video?, task?, instruction?}` | Media is a URL, file path or data URI (one value or a list; audio = PCM WAV, any rate, resampled to 16 kHz mono; `video` = a list of frames, sampled by the caller). `text` may carry `<\|image\|>` / `<\|audio\|>` / `<\|video\|>` markers that place each media item in order; without markers the order is the key order of the item. |
| `messages` | vLLM-style chat form, ONE embedding per request: content parts `text`, `image_url`, `input_audio` (base64 WAV), `audio_url`, `{"type":"video","frames":[...]}`. Use `input` or `messages`, not both. |
| `task` | A prompt of the model (`SearchQuery`, `Document`, `QuestionAnswering`, `FactChecking`, `CodeRetrieval`, `Classification`, `Clustering`, `SentenceSimilarity`); unset = the raw text, as `SentenceTransformer.encode` without a prompt. A per-item `task` wins. Applies to text only. |
| `instruction` | A literal text prefix instead of a named task. |
| `dimensions` | Matryoshka: the leading values, re-normalised (128, 256, 512, 768 are the trained sizes). |

`usage.prompt_tokens` counts the real sequence (text tokens plus image / frame / audio soft tokens;
280 per image, 25 per second of audio). More than 8192 tokens is a 400. The vision and audio towers
load on the first image / audio request (about 0.3 / 0.6 GB more), the text tower alone is 0.55 GB.

### Other

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/score`, `/v1/pooling`, `/v1/classify` | Similarity / pooled embeddings / zero-shot classification (`classify` is embedding-cosine + softmax, not a trained classifier). |
| POST | `/v1/ocr` | OCR (GLM-OCR via mlx-vlm). |
| POST | `/v1/cancel` | Cancel a generation by request id (`cancel_all: true` is admin only). See [API_EXTENSIONS.md](guides/API_EXTENSIONS.md). |
| GET/PATCH/DELETE | `/v1/requests/{id}` | Poll one generation by the `X-Request-Id` the client sent, say whether it can wait (`{"class": "background"}`), or cancel it. |
| GET | `/v1/requests`, `/v1/active-generations` | List the live generations. |
| GET | `/v1/yunshu/status`, `/v1/yunshu/memory`, `/v1/yunshu/host`, `/v1/yunshu/spec-decode`, `/v1/yunshu/history` | Live status, the memory ledger, host telemetry, speculative-decode counters and the request history. |
| POST | `/v1/yunshu/warmup` | Load a model, warm the kernels and seed the prefix cache with a prompt. |
| GET, POST | `/v1/yunshu/maintenance` | Pause serving without stopping the server: unload every model, answer inference with `503` + `Retry-After`; `/v1/models`, `/health` and the console keep working. |
| GET/POST | `/v1/yunshu/keys`, `/v1/yunshu/downloads` | Console backend: API keys with quotas, model downloads. The rest of the console backend (`config`, `cors`, `service`, `cache`, `logs`, `usage`, `models/*`, `qa/*`, `bundle`) is admin-authenticated and listed route by route in the API_SURFACE Route matrix. |
| POST | `/v1/mcp` | Model Context Protocol server (JSON-RPC) + client surface. |
| GET | `/v1/mcp/sse`, `/v1/mcp/tools` | MCP server-sent events and tool list. |

## Local model lifecycle and diagnostics

Without `YUNSHU_AUTH_TOKEN` (and without managed keys) these are open to a caller on this machine (the console, `curl` on
loopback) and denied to every other address; with a token they need it (the `admin` scope or the owner token), as does every
route except the public ones (`/health*`, `/version`, `/docs`, `/redoc`, `/openapi.json`, the console assets). `YUNSHU_AUTH_DISABLED=1` opens them to
everyone. They cover model lifecycle (`POST /v1/models/load`, `/v1/models/unload/{id}`; `pin` on load pins (true) or releases the pin (false) of a model) and the `/debug/*` diagnostics, which are only mounted with `YUNSHU_DEBUG_ROUTES=1`.

---

Responses stored with `store: true` (the default) live in memory: the 1024 most recent, gone after a
restart. A `previous_response_id` whose chain reaches a response that is no longer stored is a 404
`previous_response_not_found` naming the missing id (also from `POST /v1/responses/compact`); resend the history in `input` to continue. A queued or in-progress response is never evicted.
Health: `GET /health`. Prometheus metrics: `GET /metrics`. Endpoint shapes are verified against the
routers in `python/yunshu_gateway/routers/`.

## Web retrieval

Search and fetch server tools are described in [Web search](guides/WEB_SEARCH.md).
The Tavily-compatible API has its own `/tavily` base (no `/v1`); see [Tavily](guides/TAVILY.md).
