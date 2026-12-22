# Connecting clients


> Console docs: the maintained, translated version of this page is `/docs/guides/clients` (source `frontend/docs/guides/clients.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu speaks the OpenAI API under `/v1` and the Anthropic Messages API at `/v1/messages`.
Anything that lets you set a base URL can use it.

| | Value |
|---|---|
| OpenAI base URL | `http://127.0.0.1:8000/v1` |
| Anthropic base URL | `http://127.0.0.1:8000` (the SDK appends `/v1/messages`) |
| API key | any string, unless the server was started with `--auth-token` (then that token) |
| Model name | in single-model mode (`yunshu serve -m ...`) any name maps to the served model; in multi-model mode (`--models-dir`) use an id from `GET /v1/models` |

With `--auth-token`, the key is accepted as `Authorization: Bearer <token>` (OpenAI clients) or
`x-api-key: <token>` (Anthropic clients).

`yunshu serve` binds `127.0.0.1` by default. To reach it from another machine or from a Docker
container, start it with `--host 0.0.0.0 --auth-token <secret>`.

Start a server and check it from the terminal:

```sh runnable
yunshu pull mlx-community/Qwen3.5-9B-MLX-4bit
yunshu serve -m mlx-community/Qwen3.5-9B-MLX-4bit    # in its own terminal
yunshu status
yunshu model list --url http://127.0.0.1:8000
yunshu complete 'Hello' --max-tokens 32
```

## curl

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hello"}]}'
```

## OpenAI Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Explain MLX in one sentence."}],
    # Passed to chat templates that support it (Qwen3.8: low / medium / xhigh).
    extra_body={"reasoning_effort": "medium"},
)
print(r.choices[0].message.content)
```

Streaming (`stream=True`), tools, `response_format` (JSON schema), `stop`, `logprobs` and `seed`
are supported; see [API.md](../API.md). Thinking output of reasoning models is streamed separately
from the answer (`delta.reasoning_content`).

## OpenAI JavaScript / TypeScript

```ts
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8000/v1", apiKey: "local" });
const r = await client.chat.completions.create({
  model: "local",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(r.choices[0].message.content);
```

## Anthropic Python

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="local")
msg = client.messages.create(
    model="local",
    max_tokens=512,
    messages=[{"role": "user", "content": "Hello"}],
)
print(msg.content[-1].text)
```

## Coding agents

`yunshu launch` is the short way. It reads the served model's card (context window, output limit,
reasoning levels) and starts the tool pointed at the running server:

```sh runnable
yunshu launch list                  # which tools are installed
yunshu launch claude --dry-run      # print what would be set, change nothing
yunshu launch codex --dry-run
yunshu launch opencode --dry-run
yunshu launch claude                # set the environment and start Claude Code
```

A launch changes only that session; your tools keep their own default provider and model:

- Claude Code gets environment variables; nothing under `~/.claude` is written.
- Codex gets `-c` overrides on its command line. The model catalog is written to
  `~/.yunshu/launch/codex-models.json`; nothing under `~/.codex` is written.
- opencode gets `OPENCODE_CONFIG_CONTENT`; `opencode.json` is not written.
- Pi has no per-launch provider option, so the `yunshu` entry under `providers` in
  `~/.pi/agent/models.json` is added or updated (the model is chosen with `--model`). Everything else in the
  file, comments included, is kept; the previous version is saved as `models.json.yunshu-bak`. A file that
  does not parse is left alone and the launch stops.

On a protected server pass `--api-key` or export `YUNSHU_API_KEY`; the launcher uses it and hands it to the
tool. For a server on this Mac `YUNSHU_AUTH_TOKEN` works too; it is never sent to another machine. A
`user:password@` in `--url` is refused. `--url` is passed on as written (`https`, a reverse proxy's path, IPv6).

Yunshu 0.1.9 and earlier wrote into the tools' own config files. If `codex`, `opencode` or `pi` started
without Yunshu still goes to it, restore the oldest backup next to the file (`config.<time>.bak`,
`opencode.<time>.bak`, `settings.<time>.bak`), or delete the lines Yunshu added: in
`~/.codex/config.toml` the `model*` and `web_search` keys above the first table, in `opencode.json` the
`model` key, in Pi's `settings.json` `defaultProvider` and `defaultModel`.

By hand:

- **Claude Code** (Anthropic API; the base URL has no `/v1`):
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=local claude`.
  Claude Code assumes a 200K window for a model id it does not know; `yunshu launch claude` also sets
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the real window.
- **Codex** (Responses API), in `~/.codex/config.toml`; the key comes from the environment variable
  named by `env_key`:

  ```toml
  model = "local"
  model_provider = "yunshu"

  [model_providers.yunshu]
  name = "Yunshu"
  base_url = "http://127.0.0.1:8000/v1"
  env_key = "YUNSHU_API_KEY"
  wire_api = "responses"
  ```

- **opencode** (Chat Completions), in `~/.config/opencode/opencode.json`:

  ```json
  {
    "$schema": "https://opencode.ai/config.json",
    "provider": {
      "yunshu": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Yunshu",
        "options": { "baseURL": "http://127.0.0.1:8000/v1" },
        "models": { "local": { "name": "local" } }
      }
    },
    "model": "yunshu/local"
  }
  ```

  Add `limit.context` / `limit.output` to the model entry so opencode knows the window; `yunshu launch
  opencode` fills them from the model card.
- **Cline / Roo Code**: provider "OpenAI Compatible", base URL `http://127.0.0.1:8000/v1`, any key,
  model `local`.
- **Continue**: a model entry with `provider: openai`, `apiBase: http://127.0.0.1:8000/v1`,
  `model: local`.

`yunshu launch claude` also sets the model's real context window and adds `yunshu statusline` (prefill
progress, decode speed, last cache hit) to Claude Code's status line unless you have your own. Server-side
`web_search` / `web_fetch`, the MCP connector and what each agent supports are in
[AGENT_COMPAT.md](AGENT_COMPAT.md).

Agents send long, repeated prompts. Yunshu's prefix cache reuses the shared part, so after the first
turn only the new tokens are prefilled.

## Ollama clients

Yunshu answers the Ollama API under `/api` on its own port, so a client that defaults to Ollama's port
needs its host set to `http://127.0.0.1:8000`:

```python
from ollama import Client

client = Client(host="http://127.0.0.1:8000")
r = client.chat(model="local", messages=[{"role": "user", "content": "Hello"}])
print(r["message"]["content"])
```

The Ollama command line reads `OLLAMA_HOST=http://127.0.0.1:8000`. Routes, limits and the `curl` form are in
[GEMINI_OLLAMA.md](GEMINI_OLLAMA.md#ollama-api); Gemini clients are on the same page.

## Gemini clients

Yunshu answers the Gemini API under `/v1beta` (`generateContent`, `streamGenerateContent`, `countTokens`, model listing)
with the server root as base URL. For the google-genai SDK use `http_options={"base_url": "http://127.0.0.1:8000", "api_version": "v1beta"}`;
Gemini CLI reads `GOOGLE_GEMINI_BASE_URL`. Examples and limits are in [GEMINI_OLLAMA.md](GEMINI_OLLAMA.md#gemini-api).

## Open WebUI

Settings → Connections → OpenAI API: URL `http://host.docker.internal:8000/v1` when Open WebUI runs
in Docker (start Yunshu with `--host 0.0.0.0 --auth-token <secret>` and use the secret as the key),
or `http://127.0.0.1:8000/v1` when it runs natively.

## Yunmo

Yunmo is a separate project that talks to OpenAI-compatible servers. Set the `base_url` of its `llm_adapter` to
`http://127.0.0.1:8000/v1`.

## Checking the server

| Endpoint | Auth | Use |
|---|---|---|
| `GET /health` | none | liveness + whether a model is loaded (`{"status": "ok", "engine": {"loaded": true}}`) |
| `GET /health/ready` | none | 200 while running with a loaded model or registered on-demand models, and active GPU memory below 95% of unified memory; otherwise 503 |
| `GET /version` | none | installed Yunshu version |
| `GET /v1/models` | token if set | served models |
| `GET /metrics` | token if set | Prometheus metrics |

`yunshu status` prints the same from the command line.

## Additional local APIs

[Decisions](DECISIONS.md), [Evals](EVALS.md), [web search/fetch](WEB_SEARCH.md) and
[Tavily-compatible clients](TAVILY.md) have dedicated guides. Stored chat completions
use `store=True` with the regular OpenAI SDK; list/retrieve/update/delete and input
message listing are documented in [API surface](API_SURFACE.md). Realtime client secrets
only authenticate the WebSocket.
