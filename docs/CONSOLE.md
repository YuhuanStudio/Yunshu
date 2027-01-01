# The Yunshu console

The console is Yunshu's workbench, a web app served from your own Mac. You chat, make pictures, speech and video, run a coding agent, keep notes, and watch and manage the engine in the browser.

This page is the repository-side reference: what each page does and how the console is built. The user documentation is in [the console guide](../frontend/docs/getting-started/console.mdx), and in the app under **Docs**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/overview-dark.webp">
  <img src="images/console/en/overview-light.webp" alt="Engine overview in the Yunshu console">
</picture>

## Open it

```bash runnable
yunshu serve -m <model>        # the engine on :8000, the console next to it on :8100
open http://127.0.0.1:8100/console/
```

- The console ships inside the `yunshu` package, so no build step is needed for an installed package.
- `http://127.0.0.1:8000/console/` (the engine's port) redirects to the console process, or says how to start it.
- The page itself is public so that you can enter a token. Inference, model operations, keys and settings need normal authorization ([Authentication](../frontend/docs/guides/auth-and-keys.mdx)). A token entered in Settings stays in page memory unless you choose to remember it on the device.
- Chats, presets, projects, groups, notes and works are kept in the browser, not on the server.
- The console does not own the engine process. Settings can ask for an engine restart only when the engine runs under launchd.

## The console process

`yunshu console` is a separate, light process (`python/yunshu_console/`). It never imports MLX, mlx-lm or mlx-vlm, so an engine crash cannot take it down. It does four things:

- **Serves** the web console and the docs at `/console/`.
- **Proxies** the engine API on one origin. Methods, bodies, `Authorization`, `x-api-key`, SSE streams and WebSockets are forwarded unchanged. When the engine is not reachable it answers `502` with `engine_unreachable` at once. A write from a page of another origin that carries no credential is refused.
- **Records history.** Every second (`YUNSHU_CONSOLE_POLL_S`) it reads `/v1/yunshu/status` and the finished requests (`/v1/yunshu/requests/recent?after_seq=`), and about every five seconds the host telemetry. It writes `~/.yunshu/console-history.sqlite` (`YUNSHU_CONSOLE_DB`).
- **Remembers outages.** While the engine does not answer, nothing is written, and the span is shown as a gap, never interpolated. Events record that the engine became unreachable or reachable, restarted, or loaded or unloaded a model, or failed to load one.

History keeps 1-second rows for an hour, 10-second rows for a day and 1-minute rows for 30 days (`YUNSHU_CONSOLE_RETENTION_DAYS`). The request log keeps id, model, route, status, timestamps, token counts, cached tokens, TTFT, decode speed and finish reason, never prompts or outputs. The file is capped at 64 MiB (`YUNSHU_CONSOLE_DB_MAX_MB`) and drops the oldest rows first. `YUNSHU_CONSOLE_HISTORY=0` or `--no-history` records nothing.

The console process answers its own history, so it works while the engine is down:

- `GET /v1/yunshu/metrics/history?since=&until=&step=`: columnar rows with `gaps` and `events`.
- `GET /v1/yunshu/requests/history?limit=&before=`: newest first, with a cursor.
- `GET /v1/yunshu/console`: the process's view of the engine.

Access follows the engine's rule: open on a default local setup, otherwise the token or an API key. The console process shares the engine's settings and key file.

### Start it

| Command | What runs |
|---|---|
| `yunshu serve -m <model>` | the engine and the console as a sibling. `--no-console` skips it, `--console-port` moves it. A console already on that port is reused. The sibling exits with the engine |
| `yunshu console --engine URL` | the console alone, for an engine on another machine (`--engine-token` when it needs one; `--host 0.0.0.0` with a token set to serve the network) |
| `yunshu service install` | two launchd jobs, engine and console, so recording continues while the engine restarts. `--no-console` installs the engine only; `yunshu service logs --console` shows its log |

The engine stays on port 8000 and the console uses 8100 (`--port` on `yunshu console`, or `YUNSHU_CONSOLE_PORT`). On SIGTERM or Ctrl-C open proxied streams get `YUNSHU_CONSOLE_DRAIN_TIMEOUT` seconds (5) to finish.

### HTTPS for other devices

Browsers give the microphone, camera and notifications of a page opened from another device only to HTTPS. When the console listens beyond this Mac it also answers HTTPS on the next port, with a certificate this Mac makes. `--https-port` or `YUNSHU_CONSOLE_HTTPS_PORT` moves it, and 0 turns it off. Other devices can download the certificate authority from `/console/authority.crt` to trust it.

### When the engine is down

- Monitoring pages keep their last data, dimmed and marked stale. Docs and settings work.
- A restart is routine, so it is shown calmly: how long the engine was up and how long it usually takes to come back (the median of the outages recorded in the last 24 hours). Only 60 seconds with no live engine becomes a warning with the engine list.
- If the gateway is up but the model failed to load, the page shows the error and keeps **Load model** usable.
- When the engine returns, the live feed resumes and the missed stretch is filled from the recorded history.

### Follow engines automatically

`yunshu console --engine auto` (or `YUNSHU_CONSOLE_ENGINE=auto`) keeps one console open while engines start and stop on different ports.

- Every `YUNSHU_CONSOLE_DISCOVER_S` seconds (2) it asks each candidate `GET /health` with a short timeout. A port counts only when the answer is a Yunshu engine's.
- `YUNSHU_CONSOLE_DISCOVER_PORTS=all` (default) takes every TCP port listening on this Mac, minus console processes. A list such as `8000,18990-18999` probes those ports on `127.0.0.1` only. A port that answered as something else is asked again after 60 seconds.
- The engine being followed is kept while healthy. After two missed probes the console moves to the most recently started one.
- The status island lists the live engines. **Use** pins one while it is live; **Follow the newest** unpins. Over the API, `GET /console/api/engines` lists them and `POST /console/api/engines` with `{"url": ...}` or `{"port": ...}` pins; `{"url": null}` unpins.
- The request history stores the engine URL and start time with each request, so a restart shows as a separate session.

### Pause for a measurement

Polling only one arm of an A/B would perturb it. While `YUNSHU_CONSOLE_PAUSE_FILE` names a file holding `{"pause": true, "until": <epoch or null>, "reason": "..."}`, the console sends nothing to any engine: no status polling, discovery or Ask AI. Requests you make yourself are still forwarded, and the status island shows the reason. The file stops counting after `until`, or two hours after its last write. `gpuq` writes `$GPUQ_DIR/console-pause.json` for timing jobs.

### Warnings about the deployment

The console raises a warning (one alert and one log entry on entry) when:

- the engine's process footprint grows more than 1 GiB per hour over 15 to 30 minutes;
- at least 5 % of 20 or more completed requests in the last minute failed (cancelled ones do not count);
- the engine reports a drafter that is accepted far less than usual.

A changed process or model resets the footprint baseline. Cache growth can raise the first warning, so look at the memory ledger before calling it a leak.

## Pages

The console opens on the chat. The sidebar has **New chat**, **Chat**, **Create**, **Projects**, **Agent**, **Groups** and **Notes**, then **Engine** and **Settings**. Engine holds Overview, Models, Downloads, Requests, Diagnostics, Logs, Verification and Cache. Settings holds the setting sections, API keys and API access. Every page has its own address, such as `#/downloads` or `#/qa`. Unused entries can be switched off under Settings, Features.

`⌘K` opens the command palette. `g` followed by a letter jumps to a page.

### Chat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/playground-dark.webp">
  <img src="images/console/en/playground-light.webp" alt="Chat page">
</picture>

- Answers stream with the reasoning shown separately. Web answers cite their pages as numbered links.
- Compare two to four models side by side, save presets, send images, PDFs and text files (up to eight per message), test tool calls and structured output, see per-token confidence and copy the request as curl or SDK code.
- `@` in the message box names a tool (image, web search, read a page, run code, read aloud, transcribe), a connector, a coding agent, a skill, a note or a file.
- Edit and resend, or regenerate: earlier versions stay and step with "2 / 3". Chats can be branched from any message.
- Live conversation, hands-free or push to talk, with captions, camera and screen. Only what the main model lacks (speech recognition, a voice) is asked for, filled from the default models.
- History is kept in this browser: search, rename, resume, export as Markdown or JSON and import JSON. Chats sent with `store: true` are listed under "Stored on the server"; an admin key sees every key's chats.
- Enter sends, Shift+Enter adds a line, Esc stops a reply, `?` lists the shortcuts.

### Create (Studio)

One section per modality, each with a model picker (an unloaded model loads when you run), progress, cancel and a history kept in this browser.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/studio-dark.webp">
  <img src="images/console/en/studio-light.webp" alt="Studio page">
</picture>

- **Image**: text to image with step previews, edit with up to ten reference images, optional transparent background.
- **Video**: text to video with sound. Jobs run for minutes and the list survives a reload.
- **Speech**: text to speech that plays while it generates, voices with previews, voice cloning from a recording with consent.
- **Transcribe**: record or upload, transcribe or translate to English, timestamps, export TXT, SRT and VTT.
- **Read**: image in, text out.
- **Search**: rank documents against a query by embeddings and by a reranker.
- **All works**: every picture, clip and transcript made here.

### Projects, groups and notes

A **project** keeps a folder path, a description and instructions sent first in its conversations. A **group** is several models in one conversation, with a lead or with everyone answering. **Notes** link with `[[title]]`, keep earlier versions and show how they connect. All three are kept in the browser.

### Agent

A coding agent works in a project folder on this Mac against the model you serve: opencode, Codex, Claude Code, pi, Qwen Code or Gemini CLI. You install the agent; the page shows the command. It asks before it changes a file or runs a command (**Allow**, **Allow edits this session** or **Deny**). Up to four files of 8 MB each go with a message. **Engine tools**, turned on before a session starts, let an agent ask the engine for a picture or speech.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/agent-dark.webp">
  <img src="images/console/en/agent-light.webp" alt="Agent page">
</picture>

A project must be inside `YUNSHU_AGENT_ROOTS` (default `~/Projects`). That is where the agent starts, not a wall around it. Only this Mac may drive an agent unless `YUNSHU_AGENT_FROM_LAN` is set. See the [Agent guide](../frontend/docs/guides/console-agent.mdx).

### Engine overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/overview-dark.webp">
  <img src="images/console/en/overview-light.webp" alt="Engine overview page">
</picture>

A health banner (memory, queue, error rate), the requests in each phase (queued, prefill, decode) with a prefill bar whose cache-hit segment shows what came from the prefix cache, decode and prefill speed, TTFT, prefix hit rate, Metal memory and throughput charts. A host panel adds power, GPU clock and die temperature when [telemetry](../frontend/docs/guides/telemetry.mdx) is on. With several models loaded, each one's activity and memory are shown.

### Models

Registered and loaded models with state, size and idle retention. Load, unload, warm up, try in the chat, check whether a model fits and what would be evicted, import a local or Hugging Face snapshot without copying weights, and cancel a load. On a Qwen3.8-Flash-Next model, **Prepare (faster cold start)** runs the one-time PLE repack, the same job as `yunshu prepare`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/models-dark.webp">
  <img src="images/console/en/models-light.webp" alt="Models page">
</picture>

Load and download cancellation and snapshot registration need the management token. Registration does not copy weights, and removing it does not delete them. A server pinned to one model rejects manager-only loads with a 400. The unload impact shown is advisory.

### Downloads

Pull a Hugging Face repository (revision, file patterns) with progress, rate, ETA, cancel, resume and free space. Finished downloads appear under Models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/downloads-dark.webp">
  <img src="images/console/en/downloads-light.webp" alt="Downloads page">
</picture>

### Requests

Live and finished requests: latency (time to first token or queue time, cold against warm by cache hit), P50 and P90 per group, speculative acceptance by draft depth, per-request detail and cancel, history from the metadata-only log, CSV export. Failed requests are left out of first-token latency.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/requests-dark.webp">
  <img src="images/console/en/requests-light.webp" alt="Requests page">
</picture>

### Logs

The engine's in-memory log ring (2,000 records, credentials redacted): level and text filter, follow or pause, copy and download. A restart clears it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/logs-dark.webp">
  <img src="images/console/en/logs-light.webp" alt="Logs page">
</picture>

### Diagnostics

Resource readouts, health checks from real responses, a Realtime WebSocket probe (no audio, no GPU) and the diagnostics bundle (`GET /v1/yunshu/bundle`), which is never uploaded and holds no prompts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/diagnostics-dark.webp">
  <img src="images/console/en/diagnostics-light.webp" alt="Diagnostics page">
</picture>

### Verification

The runs of the [verification system](guides/VERIFICATION.md): verdict, tier, device and cell counts, the cells of a run that are not green with their reasons, and the latest result per kind of item. It reads the engine's verification routes (`GET /v1/yunshu/qa/runs` and `/v1/yunshu/qa/coverage`) over the result store in `YUNSHU_VERIFY_RESULTS`; without that setting the page says how to set it. Nothing on the page writes to the store.

### Cache

The prefix cache per model: use and cap of the RAM, WARM and SSD tiers, entries, hit rate by tier, largest entries, and clear by tier. Clear is refused while a request runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/cache-dark.webp">
  <img src="images/console/en/cache-light.webp" alt="Cache page">
</picture>

### API keys and API access

**API keys**: create, edit, rotate, disable and delete keys with scopes, expiry and daily quotas (requests, tokens, concurrency), with usage over 7, 14 or 30 days. The secret is shown once.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/keys-dark.webp">
  <img src="images/console/en/keys-light.webp" alt="API keys page">
</picture>

**API access**: base URLs for the OpenAI and Anthropic dialects and ready setup for Claude Code, Codex, opencode, the SDKs and curl, for the chosen model. The terminal equivalent is `yunshu launch`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/api-dark.webp">
  <img src="images/console/en/api-light.webp" alt="API access page">
</picture>

### Settings

Default models, live conversation, appearance, features, connection, model retention, effective settings (every `YUNSHU_*` setting with value, source and when a change applies; changes that need a restart ask first, and restart only under launchd), the launchd service, network with a CORS editor, MCP, connectors, skills and shortcuts. Web search providers are listed with their terms, success rate and calls today, and a switch, key field and **Test** button ([Web search](../frontend/docs/guides/web-search.mdx)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/settings-dark.webp">
  <img src="images/console/en/settings-light.webp" alt="Settings page">
</picture>

### Status island

Floating pills at the bottom of a desktop page show the running model, memory, progress and active requests. Opening it shows each request's phase, Metal memory and pressure, and host power, GPU clock and temperature without leaving the page. On a phone it is one compact pill.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/island-dark.webp">
  <img src="images/console/en/island-light.webp" alt="Status island opened over the overview">
</picture>

## On a phone

Below tablet width the navigation becomes a drawer and cards stack.

<p>
  <img src="images/console/en/mobile-overview-dark.webp" alt="Overview on a phone" width="260">
  <img src="images/console/en/mobile-requests-dark.webp" alt="Requests on a phone" width="260">
</p>

## Docs and Ask AI

The **Docs** section renders `frontend/docs/` (MDX in English, 繁體中文 and 简体中文), compiled into the build, so it works offline and matches the installed version. `⌘K` searches it, and the API, Settings and Keys pages link to the page that explains them.

**Ask AI** in the docs header retrieves heading-level excerpts in the chosen language (BM25, no embedding model) and streams an answer from an already loaded text model on the attached engine. No cloud provider is used and nothing is loaded for it. With no engine or text model it shows the command to start one. Each tab has one answer in flight; Stop cancels the upstream stream. The caller's own credentials are forwarded.

| Route | Use |
|---|---|
| `POST /console/api/docs/ask` | `{question, language, tab_id, history}`; SSE events `sources`, `token`, `done`, `error`. A truncated stream is an error |
| `GET /console/api/docs/state` | availability and limits |
| `POST /console/api/docs/feedback` | `{ask_id, opinion: good\|bad}`, stored as `docs_ask_feedback` events, without prompts or answers (history must be on) |

Limits default to 2,000 characters per question and history message (`YUNSHU_DOCS_ASK_MAX_QUESTION`), 8 earlier messages (`YUNSHU_DOCS_ASK_MAX_HISTORY`) and 1,024 output tokens (`YUNSHU_DOCS_ASK_MAX_TOKENS`, also at most a quarter of the context). Hard caps are 16,000 characters, 32 messages and 8,192 tokens.

## Develop the console

The source is in `frontend/` (Node.js 22.18 or newer, pnpm 11.19.0). In a source checkout, `pnpm install --frozen-lockfile && pnpm build` writes `console_static/` once; without it `/console/` answers 404 and the API is unaffected. The console says when its build is older than the source.

For live reload, run the engine and console, then `pnpm dev` in `frontend/` and open `http://127.0.0.1:3971/console/`. Vite proxies the API and history to `http://127.0.0.1:8100` (`VITE_CONSOLE_PROXY` points elsewhere). You can also set another server URL in Settings, which needs [CORS](../frontend/docs/guides/auth-and-keys.mdx#web-pages-that-call-the-api).

The console reads only the engine's own routes: status, requests, host, memory, cache, logs, verification, keys, config, CORS, search providers and service (all the engine's own management routes), the model load, unload, warmup and download routes, and the authenticated `/debug/` diagnostics. See the [API surface](guides/API_SURFACE.md#single-operator-console-backend). Missing data is shown as unavailable, never as zero.

### Check your change

```sh
cd frontend
pnpm test
pnpm test:browser   # first run: pnpm exec playwright install chromium webkit
pnpm build
pnpm exec yunui doctor --strict
pnpm exec yunui audit --strict
cd ..
uv run pytest tests/unit/test_console_ui.py -q
```

Run browser suites through `scripts/dev/cpu-heavy` on a measurement machine ([Verification](guides/VERIFICATION.md#keep-timing-measurements-clean)). Fixture checks validate the UI without a model; model-backed checks go through `gpuq`.

Build the console before a wheel: the release workflow checks that `index.html` is in it. YunUI comes from npm at the exact version in `frontend/package.json`.

### What the numbers mean

- A chart's time selector filters what was observed since the page opened; no history is invented.
- Throughput plots the backend's rolling mean prefill and decode speed (five minutes), not a sum over overlapping windows.
- The request count uses `throughput.window_s` (60 seconds).
- Prefix reuse and TTFT refer to the latest finished request.
- Metal active, cache and peak are allocator figures, not free system memory or cache hits.

### Rules for live readouts

A busy engine must not make the page jump.

- A routine update changes text only: no count-up, flash or animated width or position. Text readouts redraw at most about 4 Hz and the tab title once a second. Bars and charts run at frame rate. Reduced motion draws every sample.
- A status pill is as wide as its text. A number holds its own digits: it grows at once and gives the room back only after it stayed narrower for 8 seconds (the hold doubles up to 8x when a shrink is soon undone).
- Digits are tabular and live tables have fixed column widths.
- Motion that data starts is rationed: at most 2 in 2 seconds, and a storm stays refused until quiet for 2 seconds.

The code is in `frontend/src/motion/`. Browser specs hold the rules: `live-animation-rate.spec.ts`, `live-jump.spec.ts`, `live-numbers.spec.ts`, `live-stability.spec.ts` and `hover-affordance.spec.ts`.

### Brand

One icon everywhere: the shared YuhuanStudio set (`favicon.ico`, `apple-touch-icon.png`, the maskable icons and `yuhuanstudio-logo.png`), copied from those projects. `frontend/scripts/brand-icons.mjs` writes `manifest.json` and pins their hashes (`--check` fails on drift). `frontend/browser/brand.spec.ts` checks the served files.

### Screenshots

The images are captured against a real engine with real requests, through gpuq, by `scripts/research/docs016_console.py --model <checkpoint> --out <receipt.json>` (`--pilot` checks the capture without replacing images) and converted by `scripts/docs/console_shots.py`. Desktop images are 2880 x 1800 and phone images 1206 x 2622. They are older than some current pages, for example there is no image of the Verification tab, and the text describes the current pages.
