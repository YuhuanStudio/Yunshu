# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/auth-and-keys.mdx).

# Authentication, API keys, settings and CORS


> Console docs: the maintained, translated version of this page is `/docs/guides/auth-and-keys` (source `frontend/docs/guides/auth-and-keys.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu is a single-node, single-operator server. Access control has three layers, all local.

## Static token

Set `YUNSHU_AUTH_TOKEN` and every request except health, version and docs needs
`Authorization: Bearer <token>` (or `x-api-key`). With neither a token nor stored API keys, inference routes stay open and
operational routes (model load/unload, settings, keys, logs, diagnostics) answer only this Mac. The token is an
admin credential. `YUNSHU_AUTH_DISABLED=1` opens everything and is for local development only.

### Binding beyond this Mac

`yunshu serve --host 0.0.0.0` (or any non-loopback address) with no token and no API keys is refused at startup
(exit 2): anyone on the network could use the model. Set `--auth-token` (or `--auth-token auto`), create an API key,
or add `--allow-unauthenticated` to run open on purpose. The public `/health/ready` probe answers status, the checks
and a coarse `reason_code` (`model_not_found`, `out_of_memory`, `weights_damaged`, `load_timeout`, `load_failed`); the
full load error (model path, exception text) is only given to a loopback caller or one that presents the token or a key.

## API keys with quotas

Beyond the static token, the operator can create several keys, each with scopes (`infer`, `admin`),
an optional expiry and quotas (`requests_per_day`, `tokens_per_day`, `max_concurrent`). Manage them in
the console Keys page, with `yunshu keys list|create|revoke` in a terminal on this Mac (the way back when a key
is lost; a running server picks the change up within a second), or with the API (admin scope):

```bash
curl -s -X POST localhost:8000/v1/yunshu/keys -H "Authorization: Bearer $YUNSHU_AUTH_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"name":"laptop","scopes":["infer"],"quotas":{"requests_per_day":1000,"max_concurrent":2}}'
# the response carries "secret" once; only a hash is stored in ~/.yunshu/keys.json (0600)
curl -s localhost:8000/v1/yunshu/usage -H "Authorization: Bearer $YUNSHU_AUTH_TOKEN"
```

A key with `"class": "background"` (default `interactive`) is for batch jobs and worker agents: its requests run
only while no interactive request is served ([Request classes](../../guides/REQUEST_CLASSES.md)).

`PATCH`, `DELETE` and `POST /v1/yunshu/keys/{id}/rotate` edit, remove and re-issue a key; per-key daily
usage (requests, prompt, completion and cached tokens, errors) is under `GET /v1/yunshu/usage`.
Over a quota the answer is `429` in the route's own error dialect with `Retry-After`. Details:
[API surface](../../guides/API_SURFACE.md#api-keys-and-quotas).

Limits: keys are not tenants. An infer key sees only what it created (files, conversations, stored completions and responses, videos, evals; another key's object answers 404); the static token, auth-disabled mode and admin-scope keys see all. There is no RBAC. Loading, unloading and pinning a model (the load and unload routes, warmup, `keep_alive`) is for admins: from anyone else `keep_alive` is ignored and the request is served, and an Ollama unload request (`keep_alive: 0` with an empty prompt) is refused. On the Realtime WebSocket each response is a
request against the key's quotas, and so is each turn of a transcription session.

**Once an admin key exists**, writes that decide who may call the engine and what it runs ask for it on this Mac too: keys, settings, CORS origins, model registration and downloads. The console asks once per tab. `yunshu keys` and `yunshu config` write the files directly and need nothing, so a lost key is not a lockout. Without an admin key, the person at this Mac does these writes freely.

### Getting an admin key into the console

When the console needs an admin key it shows the command for the server it talks to (that install's own path, its
state directory when it is not `~/.yunshu`), with a copy button, and the engine's address. Run it on the Mac with the
server: `yunshu keys create console --scope admin --copy`. Only the key is printed on stdout; the console also takes
the `ysk-...` key out of pasted text. A refusal says why (unknown key, no admin scope, too many tries, another origin,
an engine without any key, which takes such requests only from its own Mac). The console process checks a key against
the engine it follows, so a key is good for that engine only.

### What a key can see and spend

- `tokens_per_day` is held while a request runs: chat, completions, Responses and Messages reserve their `max_tokens`
  (cut to the room left; `429` with `Retry-After` when none is left) and settle with the real count when the request ends,
  so concurrent requests cannot overshoot. Embeddings, speech and transcription text, and Tavily results count too
  (about four characters per token where there is no tokenizer). A background response is counted when it ends.
- Per-request metadata follows ownership like files and conversations: `/v1/yunshu/requests/recent` and the status route's
  request rows show a key its own requests (an admin key sees all; the status counts are the whole server's), a Tavily
  research task and `/tavily/logs` rows belong to the calling key, and the MCP client's server and tool names
  (`/v1/mcp/client/tools`, the detail of `/mcp/client/status`) are admin-only.
- `/debug/*` accepts the static token or an admin-scope key. Console reads (history, requests, logs and the engine proxy)
  need the token, an admin-scope key of the engine the console follows, or the local operator (a loopback caller); an
  infer-only key gets `403`. On an engine with no key or token, the network may read them, except the request history.
- The Files store refuses an upload that would take the disk under the cache free-space reserve
  (`YUNSHU_CACHE_RESERVE_PCT` / `YUNSHU_CACHE_RESERVE_GB`) with `507 insufficient_storage` (with the space still needed).

### If the key file is damaged

Once keys exist, `~/.yunshu/keys.configured` records it. If `keys.json` then cannot be read or is gone, authentication stays on and keys are refused (`401`) until it is repaired. On the Mac that runs Yunshu, the console's Keys page still opens: restore the file, or create a new key there or with `yunshu keys create` (a damaged file is kept as `keys.json.unreadable-<time>`). To run without keys, delete both `keys.json` and `keys.configured`. Deleting your last key in the console turns authentication off as before.

### Who counts as you, and a proxy or tunnel in front

Without a proxy, a program or a browser that connects from this Mac itself is treated as you: no key is needed for the console's pages, and settings and keys are writable until an admin key exists. That covers every account on the Mac. A request a proxy says it passed on (`Via`, `X-Forwarded-Proto` / `-Host`, a CDN header, `Forwarded`, or a remote address in `X-Forwarded-For`) is not.

A proxy or tunnel may add no header at all, so **do not put ports 8000 or 8100 behind a reverse proxy or tunnel without `YUNSHU_BEHIND_PROXY=1`**. With it, no address makes a caller the owner: keys, settings, model files and the console's coding agent ask for the admin token or an admin key from everywhere, and web search, code execution and MCP tools ask for a key. The coding agent then also needs `YUNSHU_AGENT_FROM_LAN=1`.

The engine, the console and the doctor command each print one line saying who counts as the owner.

### What other machines on your network can do

With the engine and console bound beyond this Mac:

- **With a token or keys.** An admin credential manages the server from anywhere. An `infer` key lists models, sends requests, reads its own requests and a status without the machine's details; memory, host state, history, downloads and the local model inventory answer `403`. The console's coding agent answers only this Mac, even to an admin key, unless `YUNSHU_AGENT_FROM_LAN=1`.
- **With neither (open mode).** A caller from the network can use the models, but what it stores is its own, not yours, and it cannot use paid web search, code execution or MCP tools unless `YUNSHU_OPEN_LAN_TOOLS=1`.

The console records history through its own routes with no key on this Mac, so there is no console admin key to lose. What it lends to a browser on the Mac and to the agent is an `infer` key.

## HTTPS

There is no TLS option. Keep the engine and console on `127.0.0.1`, set `YUNSHU_BEHIND_PROXY=1` and put `tailscale serve` or Caddy in front, as the console guide `/docs/guides/https` (source `frontend/docs/guides/https.mdx`) describes: it covers the keys, `YUNSHU_ALLOWED_HOSTS` and the forwarded headers.

## Writing settings

`GET /v1/yunshu/config` lists every setting with value, default, source and when a change applies
(`live`, `reload`, `restart`). `PATCH /v1/yunshu/config` validates and persists changes atomically (all
or nothing, file mode 0600); an environment or CLI value still wins and is reported as `overridden`.
Settings that need a restart are flagged so the console prompts; `POST /v1/yunshu/service/restart`
restarts the server only when it runs under launchd ([Service](../../guides/SERVICE.md)). `dry_run` previews a change.
The console Settings page does the same with a search box and per-setting controls.

## CORS

`GET`/`PATCH /v1/yunshu/cors` (and the console Settings page) edit the allowed origins live. Origins are
`scheme://host[:port]`, at most 50. A wildcard (`*`) needs an explicit confirmation, is never combined
with other origins and disables credentials: browsers that send cookies or authorization headers
must use explicit `YUNSHU_CORS_ORIGINS`. The same list is checked against the Realtime WebSocket
`Origin` header. Bind address and LAN exposure are read-only here.

## Host and Origin checks

A server bound to a loopback address checks the `Host` header, so a web page cannot reach it through DNS rebinding. Accepted: `localhost` (also `localhost.` and `*.localhost`), any `127.0.0.0/8` form (`127.0.0.1`, `127.1`), `[::1]`, and the unspecified address (`0.0.0.0`, `[::]`), with any port. Anything else gets `403` naming the header value and the setting. A server bound to `0.0.0.0` checks nothing unless `YUNSHU_ALLOWED_HOSTS` is set. The console (`yunshu console`) applies the same rule by its own bind address, not the engine's, and it treats a caller on this Mac as the local operator only when the `Host` it used is a loopback name, an IP address, this Mac's name or a listed host.

- A reverse proxy, `tailscale serve`, a cloudflared tunnel or `ssh -L` that forwards a public name as `Host` to a loopback server needs that name in `YUNSHU_ALLOWED_HOSTS` (comma-separated; `*` turns the check off).
- `host.docker.internal` is not accepted on a loopback bind: a container reaches the host's loopback only if the server listens beyond it (`YUNSHU_HOST=0.0.0.0`), and then the check is off anyway.
- A state-changing request with an `Origin` header and no credentials must come from loopback, the request's own origin, or `YUNSHU_CORS_ORIGINS`. For custom schemes list `scheme://*` (for example `vscode-webview://*`) or the exact origin (`app://.`). `Origin: null` is always refused. Requests that carry `Authorization` or `x-api-key` are exempt.

## Failed sign-ins

A non-loopback client address that presents a wrong credential 20 times within 60 seconds gets `429` with `Retry-After` for further wrong credentials. A correct token or key is always accepted and clears that client's count, and a request without any credential is answered `401` and not counted. When `YUNSHU_TRUSTED_PROXIES` lists the connecting proxy, the last `X-Forwarded-For` entry is the client address; otherwise the peer address is used.

## Other protections

- Code execution reads through an allowlist: the container, the request's files, the interpreter and read-only system
  roots (`/usr`, `/System`, `/Library`, `/dev`, `/etc`); the shared temp directories, `/opt` and the user areas are
  not readable. A container's `network_allow` entries must be host names (`example.com`, `*.example.com`, `host:443`).
- `yunshu service install` writes the LaunchAgent plists 0600 and refuses `--set` of a secret setting (token, API
  keys): save it with `yunshu config set` (the 0600 user config file) instead.

- Authorization, API-key and cookie headers are dropped when a model download redirects to another origin.
- Realtime ephemeral secrets (`ek_...`) and credentials in log lines are redacted; transcription secrets
  cannot create model responses.
- `web_fetch` blocks private, loopback and link-local addresses (also after redirects) unless
  `YUNSHU_WEB_FETCH_ALLOW_PRIVATE=1`; repository IDs with traversal are rejected before disk access.
- No usage analytics are sent; see [Telemetry](../../guides/TELEMETRY.md) for what is sampled locally.
