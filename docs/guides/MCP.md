# MCP


Yunshu takes part in the Model Context Protocol in three ways. It serves MCP itself, it connects to MCP tool
servers you configure, and it runs MCP servers that a request names. All three are optional. The JSON-RPC
method table and the full route list are in [API_SURFACE.md](API_SURFACE.md).

## 1. Serve MCP (`/v1/mcp`)

`POST /v1/mcp` is a streamable HTTP MCP endpoint. Versions served:

| Version | How it works |
|---|---|
| `2026-07-28` | No handshake, no session: every request carries its version and capabilities in `params._meta` and in the `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` headers. `server/discover` lists the server. |
| `2025-03-26` to `2025-11-25` | `initialize`, then an `Mcp-Session-Id` bound to the key; `DELETE /v1/mcp` ends it, an unknown one gets `404`. Requests without the header are served too. |
| `2024-11-05` | `initialize` without a session; or the HTTP+SSE form through `GET /v1/mcp/sse`, with replies on that stream. |

A version Yunshu does not serve is answered with `2025-11-25` by `initialize`, and refused with `-32022` by
`2026-07-28`. Methods: `initialize`, `notifications/initialized`, `ping` (handshake versions), `server/discover`
(`2026-07-28`), `tools/list`, `tools/call`, `resources/list`, `resources/read`, `resources/templates/list` (empty),
`prompts/list`, `prompts/get`.

- A tool call longer than half a second is answered as an event stream to a client that accepts
  `text/event-stream`, with `notifications/progress` when the request has a `progressToken`.
- Closing the response, or `notifications/cancelled` from the same key and session, stops the work.
- A foreign browser `Origin` gets `403` (local, same-origin and `YUNSHU_CORS_ORIGINS` pass). The check is on every
  `/v1/mcp` route, the `GET` reads included: a page that rebinds its own name to this machine would otherwise read
  the tool list without a credential. A caller with no `Origin` at all is not a page, and is not checked.
- A message without an `id` gets `202`. A JSON array (a batch) is not supported.
- Not offered: server-to-client requests, list-change and resource subscriptions, resumption of a broken stream,
  OAuth sign-in to this server.

The tools exposed are:

| Tool | Purpose |
|---|---|
| `generate` | Text generation. The `model` argument names the served model; every authenticated inference key shares the same model set. Output is capped at 8192 tokens. |
| `synthesize_speech` | Text to speech. |
| `generate_image` | Image generation. |
| `edit_image` | Change a picture (`image` base64, `prompt`, optional `mask`). An image-to-image model only redraws from it, and the result says so. |
| `transcribe_audio` | The words of an audio or video file (`audio` base64, `format`, optional `language`). |
| `read_image_text` | OCR of a picture (`image` base64). |

The media tools load a model of their kind when none is loaded; `model` names one. All are annotated read-only, not destructive, closed-world; `generate` also returns structured content (`text`, `finish_reason`, token counts). Connect with `claude mcp add --transport http yunshu http://127.0.0.1:8000/v1/mcp`, or a `[mcp_servers.yunshu]` `url` in Codex.

Auth follows the rest of the server: with `YUNSHU_AUTH_TOKEN` set, send `Authorization: Bearer <token>`. An
MCP permission or auth denial comes back as a JSON-RPC error object (with the denial's HTTP status), not an OpenAI-style error envelope.

Other read routes on the same surface:

- `GET /v1/mcp/tools` returns the same result as `tools/list`.
- `GET /v1/mcp/sse` opens the HTTP+SSE stream: an endpoint event, then the replies to the messages posted there.

Example:

```bash
curl -s http://127.0.0.1:8000/v1/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}'
```

## 2. Connect to MCP tool servers (`YUNSHU_MCP_CONFIG`)

Yunshu connects to MCP tool servers at boot. A request can select these servers by name; Yunshu offers their
allowed tools to the model, runs calls and feeds results back through the existing generation loop. Write the servers into `~/.yunshu/mcp.json` (`yunshu mcp add` does), point `YUNSHU_MCP_CONFIG` at another
JSON file, or pass them inline with `YUNSHU_MCP_SERVERS`. An existing file wins, including an empty server list. The inline
array is used only when the file does not exist. File changes apply within about two seconds without a restart.

```json
{
  "mcpServers": {
    "files": {
      "transport": "stdio",
      "command": "uvx",
      "args": ["mcp-server-filesystem", "/Users/me/notes"]
    },
    "remote": {
      "transport": "streamable_http",
      "url": "https://mcp.example.com/mcp",
      "headers": {"Authorization": "Bearer <token>"}
    }
  }
}
```

| Key | Meaning |
|---|---|
| `transport` | `stdio`, `sse` or `streamable_http`. Without it: `streamable_http` for an entry with a `url`, else `stdio`. `type`, as other programs write it, is read too. |
| `command`, `args`, `env` | stdio: the program, its arguments, and variables added to its environment. |
| `env_vars` | stdio: names of variables of the server's own environment to pass on, e.g. `["HTTPS_PROXY", "GITHUB_TOKEN"]`. A program gets only `PATH`, `HOME`, the user and shell, the locale, `TMPDIR`, certificate and cache locations, `env` and these. |
| `url`, `headers` | HTTP: the address and fixed headers. |
| `auth` | HTTP, optional: how to sign in, see below. |
| `enabled` | Default `true`. |
| `allowed_tools` | The only tools of this server that may be listed and run for a request. Default: all. |
| `timeout` | Seconds one call may take. Default: `YUNSHU_MCP_CONNECTOR_TIMEOUT`. |
| `auto_approve` | Operator ceiling: names allowed without approval. Default: none. A request cannot widen it. |
| `min_interval_s` | Minimum polling interval by tool name, e.g. `{"poll":15}`. Default: no interval. |
| `max_concurrent_calls` | Positive integer; default 4 calls in flight, shared across requests borrowing this server. |
| `max_result_chars` | Positive integer; default 16000 characters of each result enter model context. The client receives the complete original. |

The file may also use `servers` as its key, and a JSON array in place of the object. A mistake in one entry makes only
that server unusable; the log and the status name the key.

`YUNSHU_MCP_SERVERS` takes the same entries as a JSON array, with `id` or `name` as the server id.

```bash
YUNSHU_MCP_CONFIG=~/mcp.json yunshu serve -m /path/to/model
```

Your coding agent can also connect to such a server itself; see
[Remote MCP servers that need sign-in](../../frontend/docs/guides/agents.mdx#remote-mcp-servers-that-need-sign-in).

### Cancellation and recovery

The client sends `notifications/cancelled` for timed-out or cancelled stdio calls and for HTTP calls using
session protocol versions. It never cancels `initialize`. For `2026-07-28` HTTP, closing the response stream
is the cancellation signal, as specified by [MCP cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation).
Notifications are best effort and bounded: an unreachable server cannot hold up local cancellation.
A transport failure marks a configured HTTP connection disconnected; the next call opens it again and refreshes
its tool list. A call whose answer was lost is not automatically replayed, because its side effects may already
have happened. A late stdio answer is ignored by request id.

The client currently consumes tools and tool-list change notifications. The following additions would help
users, but are not implemented or advertised as client capabilities:

| Possible client feature | User benefit |
|---|---|
| Resources and subscriptions | Read a server's documents directly and refresh them when they change. |
| Prompts | Select server-maintained templates with validated arguments. |
| Progress | Show a long tool's reported completion instead of only a waiting indicator. |
| Elicitation | Ask the user for missing input or a consent step while a tool runs. |
| Tasks | Follow durable background work, reconnect to its result and cancel it explicitly. |

These are client limitations; Yunshu's MCP **server** serves its own resources and prompts as listed above.

### Servers that need a sign-in

A server that answers 401 and follows the MCP authorization specification (OAuth 2.1) needs no key in the file:

```bash
yunshu mcp add design https://mcp.example.com/mcp
yunshu mcp login design      # opens the browser and shows the link
yunshu mcp status            # connects to every server and says what it answers
yunshu mcp logout design     # tells the server and forgets the token
```

Yunshu finds the sign-in page from the server, registers itself, keeps the token in `~/.yunshu/mcp/` (readable by you
alone) and renews it. A running server goes on by itself within seconds. The server never opens a browser: until
somebody has signed in, its status is `auth_required` with the command to run. A server with an `Authorization` header
in `headers` keeps using that.

Only when the server needs it, `auth` holds `scopes` (a list; default: what the server asks for), `client_id` and
`client_secret` (a client you registered by hand), `redirect_port` (a fixed port for its return address) and `issuer`
(which authorization server, when there are several). Ask for less than everything where you can:
`"auth": {"type": "oauth", "scopes": ["files:read"]}`. A right that turns out to be missing is named in the status; it
is never added without you. A pre-registered `client_id` requires its matching `auth.issuer`; set both with
`yunshu mcp add design URL --client-id ID --issuer ISSUER`.

**From another machine.** The link works in a browser on any device: a laptop, a phone. Over SSH `yunshu mcp login`
opens no browser and shows the link. After you agree, the browser goes to an address on `127.0.0.1` that does not load
there; copy that address and paste it into the waiting command (it is not shown, because it holds a one-time code).
Where nobody can answer a question, for example when a coding agent runs the command, two commands do the same:

```bash
yunshu mcp login design --link                 # shows the link and ends
pbpaste | yunshu mcp login design --finish     # within ten minutes, with the address the browser ended on
```

What you let a model send to a remote server leaves this Mac, and what it does there may cost money on that account.

A plain client function remains the client's to run. Selecting an MCP server explicitly (section 3) makes its tools
server-side tools, with results fed back to the model. Discovery is at:

- `GET /v1/mcp/client/status` reports the connected server count and tool count and, to an admin key, each server's
  state (`connecting`, `connected`, `auth_required`, `failed`, `invalid`, `disabled`) with the reason. `GET /v1/mcp/client/tools`
  lists the discovered tools in MCP form and in OpenAI function form.

Servers connect in the background, so the engine does not wait for them. One that cannot be reached is tried again after
2 s, then at growing intervals up to 5 min, and at once when a request needs it. HTTP servers may speak MCP `2024-11-05`
to `2025-11-25` (a forgotten session is opened again) or `2026-07-28`. A tool call whose result is lost is reported as
unknown and never sent twice.

Stdio servers run on this machine with your user's rights. Keep `YUNSHU_MCP_CONFIG` and the headers in it
private; `YUNSHU_MCP_SERVERS` is a secret setting and is read-only over HTTP unless
`YUNSHU_ADMIN_WRITE_EXEC_SETTINGS` is set.

### Admin HTTP management

These routes need `is_admin`: an admin key or the local operator when authentication is not configured. Writes from another browser origin are refused even with an admin key. Through HTTP, adding, changing, removing or reconnecting a stdio server requires `YUNSHU_ADMIN_WRITE_EXEC_SETTINGS=true` on the host. Remote servers use the same configuration editor and sign-in implementation as `yunshu mcp`.

| Method | Route | Body / result |
| --- | --- | --- |
| GET | `/v1/yunshu/mcp/servers` | `servers`: name, transport, enabled, connection state, tool count, sign-in state, the address without user, query or fragment, `allowed_tools`, `auto_approve` the server's `tool_names` with `read_only`, and `editable`. |
| POST | `/v1/yunshu/mcp/servers` | `{"name":"design","config":{"url":"https://mcp.example.com/mcp"}}`; adds a server. |
| PUT | `/v1/yunshu/mcp/servers/{name}` | A complete replacement config object, such as `{"url":"https://mcp.example.com/mcp","enabled":false}`. |
| PATCH | `/v1/yunshu/mcp/servers/{name}` | Any of `url`, `enabled`, `allowed_tools` (`null` offers every tool) and `auto_approve`; the other fields, headers and auth settings among them, are kept. A `url` at another origin (scheme, host or port) is refused with 409 while the entry has `headers` or `auth.client_secret`, so a secret is never sent to a new address: give them again with `PUT`, or remove the server and add it. |
| DELETE | `/v1/yunshu/mcp/servers/{name}` | Removes the entry and its saved sign-in; revocation is attempted. |
| POST | `/v1/yunshu/mcp/servers/{name}/reconnect` | Tries connecting again now; returns the server's current state. |
| POST | `/v1/yunshu/mcp/servers/{name}/login` | `{}` or `{"scopes":["files:read"]}`; returns `url`, `id`, `state: "waiting"` and `expires_in: 600`. |
| GET | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}` | `state`: `waiting`, `completed`, `expired` or `not_waiting`. |
| POST | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}/finish` | `{"callback_url":"<the browser's final address>"}`; returns `completed` and the connection state. |
| DELETE | `/v1/yunshu/mcp/servers/{name}/login/{attempt_id}` | Cancels that attempt; returns `cancelled`. |
| POST | `/v1/yunshu/mcp/servers/{name}/logout` | Forgets credentials and pending sign-in; `revoked` says whether the remote server confirmed revocation. |

Open the returned `url` on any device, then paste the browser's final callback address into the finish request body. A browser on another machine cannot reach this Mac's `127.0.0.1`; an HTTP-started sign-in always uses paste completion. Its private waiting file survives an engine restart for up to ten minutes. A new attempt supersedes the old one. A wrong callback or id does not consume the current attempt; a finished, cancelled or expired attempt cannot be replayed (`409` when finishing). After cancel or sign-out, polling returns `not_waiting`.

Responses contain no header values, tokens or client secrets. The start response's browser link is the only authorization address returned. Keep the pasted callback out of URLs, logs and command history. File edits take effect immediately through HTTP and within about two seconds through the CLI. A malformed edited file keeps the last valid connections; the management API asks you to repair it. `PUT` replaces the entire entry, including optional headers and auth settings, so send all fields you want to retain. Files and backups are private; changes to an endpoint or auth settings forget the previous sign-in.

### Client ID Metadata Documents

An operator can host a public-client metadata document at an HTTPS URL and configure
`auth.client_metadata_url` plus a fixed `auth.redirect_port`:

```json
{"auth": {"client_metadata_url": "https://client.example/oauth/yunshu.json", "redirect_port": 32879}}
```

The hosted JSON must contain the exact URL as `client_id`, a nonempty `client_name`, and a `redirect_uris`
array including `http://127.0.0.1:32879/callback` (or the `localhost` equivalent). Set
`token_endpoint_auth_method` to `none`, or omit it. Keep the document publicly reachable so the authorization
server can fetch it. Yunshu validates the document through its checked HTTP transport before sign-in.

An explicit pre-registered `client_id` takes precedence. Otherwise Yunshu uses the document when the
issuer advertises `client_id_metadata_document_supported: true`; older issuers fall back to dynamic
registration. A supplied document that fails validation ends sign-in. Yunshu does not publish a document or
invent a public URL for a local installation. See [MCP authorization](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization#client-id-metadata-documents).

## 3. Use MCP tools in a conversation

Select configured servers without repeating their URL or credentials:

| API | Request field |
| --- | --- |
| Responses | `"tools":[{"type":"mcp","server_label":"design","require_approval":"never"}]` |
| Messages | `"mcp_servers":[{"type":"url","name":"design"}]` |
| Chat Completions | `"mcp_servers":["design"]` (Yunshu extension) |

All three support streaming and non-streaming, client function tools and web search together. Chat uses the same
Responses loop as `web_search_options`. Tool names given to the model are `<server>__<tool>`; collisions with client
tools get a distinct suffix. Borrowed connections stay open when a request ends.

Configured servers use the operator's credentials, so listing or running them requires `is_admin`: an admin key,
or the local operator when no authentication is configured. The outward/LAN tools gate also applies. A key with only
inference rights receives 403 saying that admin rights are required. `allowed_tools` in the configuration limits both
listing and execution; request filters can only narrow that list.

Responses keeps its default `require_approval: "always"`. Even `"never"` cannot exceed the configured `auto_approve`
list. Answer an `mcp_approval_request` with `mcp_approval_response` in a follow-up request. Messages and Chat have no
approval exchange: tools outside `auto_approve` are withheld and the answer explains how to use Responses for approval.

Work that takes minutes is usually started by one tool and asked about with another. When the model asks a read-only
tool the same question again and the last answer said that the work is still running, Yunshu does the waiting: it asks
again every 5 to 15 seconds and answers the model when the state changes, or after four minutes at most. The stream
keeps sending events meanwhile. `min_interval_s` sets a longer interval for a tool, and declares a tool to be such a
question when the server does not mark it read-only. A tool that starts something is never called again by itself.

A lost result from a possibly submitted action says it is unknown and “may have been carried out and charged”; the
loop will not send the same action again. Use a read-only status tool or inspect the server before deciding what to do.
A server's `isError` text, including missing permissions or rate limits delivered with HTTP 200, is passed through
without retrying. In the same request, an identical failed action is withheld unless the tool explicitly declares
`readOnlyHint: true`.

The model reads at most `max_result_chars` characters per configured-server result (default 16000), followed by an
explicit count of omitted characters and directions to the original result or a narrower tool query. URL servers use
16000 characters too (previously 100000 with a bare truncation marker). This is a character limit, not a token budget.
The client keeps the original: Responses `mcp_call.output` / `error`, `content` and the complete `result` payload;
Messages `mcp_tool_result.content` and `result`; Chat `x_yunshu.mcp` in the response or result chunks. Signed addresses
are therefore available without asking the model to copy them. HTTP transport replies still have the separate
`YUNSHU_MCP_CONNECTOR_MAX_BYTES` limit (8 MiB by default). URL servers have at most 4 simultaneous calls per server
per request; configured servers share their bound across requests.

While tools run, Responses emits `response.in_progress`, Messages emits `ping`, and Chat emits empty delta chunks
about every 10 seconds. A call still has the tool deadline below. Ollama and Gemini use the single-round chat pipeline,
which does not enter this loop; named MCP servers are not exposed there. Realtime session tools currently only emit
client function calls; they do not execute MCP tools.

### Servers given by URL

Anthropic `mcp_servers` (with the `mcp-client` beta and `mcp_toolset`) and OpenAI Responses `{type: "mcp"}` tools
are executed by this server. It connects to the named servers over streamable HTTP or SSE, lists their tools and
runs the calls inside the generation loop. Result blocks are `mcp_tool_use` and `mcp_tool_result`.

Settings that govern the connector:

| Setting | Default | Effect |
|---|---|---|
| `YUNSHU_MCP_CONNECTOR` | on | Serve the connector at all. |
| `YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE` | off | Off: only public addresses. On: private, loopback and link-local servers named in a request are reachable. Servers from `YUNSHU_MCP_CONFIG` are not affected. |
| `YUNSHU_MCP_CONNECTOR_TIMEOUT` | 30 s | Per connector call, DNS included. |
| `YUNSHU_MCP_CONNECTOR_MAX_BYTES` | 8 MiB | Largest single reply from a connector server. |
| `YUNSHU_SERVER_TOOL_DEADLINE` | 300 s | Total wall time for one server-side tool call. |

Keep `ALLOW_PRIVATE` off unless the servers in your requests are on your own network. With it off, an inference
caller cannot make this machine probe the LAN.

### A complete example: pictures and videos with a remote server

A model on this Mac asks a remote server for a picture, waits until it is finished and answers with its address. The
server here is Kling AI (`https://kling.ai/mcp/plugin`; accounts of China Mainland use
`https://klingai.com/mcp/plugin`); any other server that follows the MCP specification is set up in the same way.

**1. Name the server** in `~/.yunshu/mcp.json`. `allowed_tools` is what the model sees, and `auto_approve` what it may
run without asking you. Making a picture or a video uses credits of your account, so decide here whether that needs your
approval.

```json
{
  "mcpServers": {
    "kling": {
      "url": "https://kling.ai/mcp/plugin",
      "allowed_tools": ["who_am_i", "text_to_image", "text_to_video", "query_tasks"],
      "auto_approve": ["who_am_i", "text_to_image", "text_to_video", "query_tasks"]
    }
  }
}
```

**2. Sign in** once. Over SSH the command shows a link for any device.

```bash
yunshu mcp login kling
yunshu mcp status            # kling  connected  20 tools
```

**3. Ask.** With an admin key when the server has one:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-oQ4e-mtp",
    "mcp_servers": ["kling"],
    "messages": [{"role": "user", "content":
      "Make one picture of a small wooden robot watering a plant, model kling-image-v3_0, 1k, 1:1. Give me its address when it is finished."}]
  }'
```

With the Anthropic SDK, streamed:

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="local")
with client.messages.stream(
    model="Qwen3.8-27B-oQ4e-mtp",
    max_tokens=6000,
    messages=[{"role": "user", "content": "Make a 3 second video: a wooden robot waters a plant."}],
    extra_body={"mcp_servers": [{"type": "url", "name": "kling"}]},
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

What Qwen3.8-27B did on an M5 Max with the picture request:

| Call | Answer |
|---|---|
| `who_am_i` | the models and their settings |
| `text_to_image` | a `generationId`, state `QUEUING` |
| `query_tasks` | `QUEUING`, then `RUNNING`: Yunshu waits between two questions |
| `query_tasks` | `COMPLETED` with the address of the picture |

<img src="../images/mcp/kling-robot.jpg" alt="A small wooden robot waters a plant" width="320">

The complete answers of the server are in `x_yunshu.mcp` (Chat), `mcp_call` items (Responses) or `mcp_tool_result`
blocks (Messages). The addresses are the server's and may expire; download what you want to keep.

## Related

- [API_SURFACE.md](API_SURFACE.md): per-route status for `/v1/mcp` and the Anthropic and Responses connector shapes.
- [TAVILY.md](TAVILY.md): the Tavily-compatible `/tavily/mcp` endpoint, a separate MCP surface for search.
- [AUTH_AND_KEYS.md](AUTH_AND_KEYS.md): tokens, scoped keys and the admin-only settings writes.
