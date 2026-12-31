# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/api/gemini.mdx).

# Gemini and Ollama clients


Yunshu serves two more wire dialects next to OpenAI and Anthropic: the Gemini API under `/v1beta` and the Ollama
API under `/api`. Both run on the same chat route as `/v1/chat/completions`, so auth, quotas, model routing, the
prefix cache and constrained decoding behave the same. The per-route status tables are in
[API_SURFACE.md](../../guides/API_SURFACE.md). This guide covers how to point a client at them.

Both dialects use the server root as their base URL, with no `/v1` suffix: `http://127.0.0.1:8000`.
Use `yunshu serve --host 0.0.0.0 --auth-token <secret>` to reach the server from another machine.

## Gemini API

Routes:

- `POST /v1beta/models/{model}:generateContent`
- `POST /v1beta/models/{model}:streamGenerateContent` (add `?alt=sse` for SSE frames)
- `POST /v1beta/models/{model}:countTokens`
- `GET /v1beta/models` and `GET /v1beta/models/{model}`

Model names may carry the `models/` prefix. The key is read from `x-goog-api-key`, from `Authorization: Bearer`, or
from `?key=` on Gemini paths. Errors use Google's `{"error": {"code", "message", "status"}}` envelope.

`safetySettings` is accepted and ignored (no safety classifier runs, so no `safetyRatings` come back);
`cachedContent` is a 400 — the prefix cache is automatic.
Three hosted tools run on this server's own tools and answer in Gemini's shape: `googleSearch`
(`groundingMetadata`), `urlContext` (`urlContextMetadata`) and `codeExecution` (`executableCode` /
`codeExecutionResult` parts; it needs `YUNSHU_CODE_EXECUTION`). A streaming request answers after that loop
finishes, one chunk per part. Every other hosted tool — `googleMaps`, `fileSearch`, `computerUse`, `retrieval`,
`mcpServers` — is a 400 naming it. So is `candidateCount` other than 1. Any `generationConfig` key that is not a
sampling, stop, schema, logprobs or thinking field is ignored (the supported keys are in the API_SURFACE Gemini
table). Function calling, JSON-schema output, thinking config and usage metadata are supported.

### google-genai SDK

```python
from google import genai

client = genai.Client(
    api_key="local",
    http_options={"base_url": "http://127.0.0.1:8000", "api_version": "v1beta"},
)
r = client.models.generate_content(model="<model-id>", contents="Explain MLX in one sentence.")
print(r.text)
```

Use a model id from `GET /v1beta/models`.

### Gemini CLI

Gemini CLI reads its endpoint from `GOOGLE_GEMINI_BASE_URL`. Set `GEMINI_API_KEY` and select the API-key auth type
in its settings file (`~/.gemini/settings.json`):

```json
{"security": {"auth": {"selectedType": "gemini-api-key"}}}
```

```bash
GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8000 GEMINI_API_KEY=local gemini -m <model-id> -p "Hello"
```

## Ollama API

Routes (all under `/api`):

| Route | Purpose |
|---|---|
| `POST /api/chat` | Chat with `messages`, images, `tools`, `format`, `think` and `options`. |
| `POST /api/generate` | Single-prompt generation with `prompt`, `system`, `images`, `format` and `options`. |
| `POST /api/embed`, `POST /api/embeddings` | Embeddings, on embedding models. |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | Model listing, loaded models, model details and version. |
| `POST /api/copy`, `POST /api/create`, `POST /api/pull`, `DELETE /api/delete` | Model management for native models; see API_SURFACE.md for the admin and multi-model conditions. |

`POST /api/push` answers 501: registry uploads are not supported.

Streaming is on by default and is NDJSON. Set `"stream": false` for one JSON object. Auth is the app-wide token,
sent as `Authorization`. `options` accepts `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `num_predict`, `stop`, `repeat_penalty`,
`presence_penalty`, `frequency_penalty`, `typical_p`, `mirostat` (0 or 2), `mirostat_tau` and `mirostat_eta`. Every other
option, `num_ctx` included, is accepted and ignored. `num_predict` absent, -1 or -2 runs to 8192 tokens (Ollama would run to
the end of the context). `raw`, `suffix`, `template` and `context` on `/api/generate` are not supported.

```bash
curl -s http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model": "local", "stream": false, "messages": [{"role": "user", "content": "Hello"}]}'
```

Clients that default to Ollama's port need the base URL set to `http://127.0.0.1:8000`, since this server listens
on 8000. Model names are the ids that `GET /api/tags` lists.

## Related

- [CLIENTS.md](../../guides/CLIENTS.md): OpenAI and Anthropic SDK setup, and coding agents.
- [API_SURFACE.md](../../guides/API_SURFACE.md): the Gemini and Ollama route tables, with status and checks.
