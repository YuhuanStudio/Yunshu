# Yunshu console

> Console docs: the maintained, translated version of this page is `/docs/getting-started/console` (source `frontend/docs/getting-started/console.mdx`). This file stays as the repository-side reference read by tooling.
The console is a local web app for Yunshu. In the browser you can chat, create pictures and speech, run a coding agent,
keep notes, and see and manage the engine: its requests, models, prefix cache, API keys and settings.

It is a single-page app served by its own light process (`yunshu console`, see [The console process](#the-console-process)).
That process keeps running and recording while the engine restarts or crashes.
Conversations, presets, projects, groups, notes and works are kept in the browser, not on the server. The console does
not own the engine process; Settings can ask for an engine restart only when the engine runs under launchd.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/overview-dark.webp">
  <img src="images/console/en/overview-light.webp" alt="Engine overview in the Yunshu console">
</picture>

## Open it

```bash runnable
yunshu serve -m <model>        # the engine on :8000, the console process next to it on :8100
open http://127.0.0.1:8100/console/
```

The console ships inside the `yunshu` package, so a pip, uv tool or Homebrew install serves it with no build step.
`http://127.0.0.1:8000/console/` (the engine's port) still works for one more release. It redirects to the console
process, or tells you how to start it when nothing answers on port 8100.

The page itself is public, so you can enter a token. Inference, model operations, keys and settings still need
normal authorization ([Authentication](guides/AUTH_AND_KEYS.md)). If `YUNSHU_AUTH_TOKEN` is set, enter
it in Settings. It stays in page memory unless you choose to remember it on this device.

## The console process

`yunshu console` is a separate, light process. It never imports MLX, mlx-lm or mlx-vlm (a unit test checks this) and uses about
70 MiB of memory when idle. It starts instantly, and an engine crash cannot take it down. It does four things:

- **Serves** the web console and the docs (`/console/`).
- **Proxies** the engine API on one origin: every request the console makes goes to this process, which
  forwards it unchanged (methods, bodies, `Authorization` and `x-api-key`, SSE streams, WebSockets). When the
  engine is not reachable it answers `502` with `engine_unreachable` at once instead of hanging.
- **Records** the history. Once a second it reads the engine's status endpoint (`/v1/yunshu/status`), the finished
  requests (`/v1/yunshu/requests/recent?after_seq=`) and, every five seconds, the host telemetry. These are the same reads the
  console page makes. It writes them to `~/.yunshu/console-history.sqlite`, batched every ten seconds.
  Metrics keep 1 s resolution for the last hour, 10 s for 24 hours and 1 minute for 30 days (`YUNSHU_CONSOLE_RETENTION_DAYS`).
  The request log keeps the id, model, route, status, timestamps, token counts, cached tokens, TTFT, decode speed and finish reason.
  It never stores prompts or outputs. The file is capped at 64 MiB (`YUNSHU_CONSOLE_DB_MAX_MB`) and keeps the newest rows.
  The request cursor is `(boot_id, seq)`, so no request is skipped or repeated across polls, an engine restart or a console restart.
- **Remembers outages.** While the engine does not answer, no rows are written. That span is shown as a gap and is never
  interpolated. Events say what happened: the engine became unreachable or reachable again (and for how long), the engine restarted,
  a model was loaded or unloaded, or a model failed to load (with the message).

The history is served by the console process itself, so it works while the engine is down:
`GET /v1/yunshu/metrics/history?since=&until=&step=` (columnar rows, `gaps` and `events`; the finest table that
covers `since` and is no finer than `step`), `GET /v1/yunshu/requests/history?limit=&before=` (newest first, a
cursor) and `GET /v1/yunshu/console` (the process's own view of the engine). Access follows the engine's rule:
open on a default local setup, otherwise the token or an API key (the console process shares the engine's
settings and key file).

**Ports.** The engine stays on 8000. The console uses **8100** by default, which does not clash with the engine or with
common dev servers (3000, 5173, 8080, 8888). Change it with `--console-port` or `YUNSHU_CONSOLE_PORT`.

**Starting it.**

| How | What runs |
|---|---|
| `yunshu serve -m <model>` | the engine, and the console process as a sibling (`--no-console` to skip, `--console-port` to move it). If a console already answers on that port, such as the service's, none is started. The sibling exits with the engine. |
| `yunshu console --engine URL` | the console process alone: watch an engine on another machine or on the LAN (`--engine-token` when it needs one; `--host 0.0.0.0` to serve the network, with a token set). |
| `yunshu service install` | two launchd jobs: the engine, and the console as its own job (always kept alive), so recording continues while the engine restarts. `--no-console` installs the engine only; `yunshu service logs --console` shows its log. |

**When the engine is down** the console says so ("engine offline since 18:02:11, retrying in 4 s"; retries back
off with jitter up to about ten seconds and run at once when the tab regains focus or the network returns),
every monitoring page keeps its last data, dimmed and marked stale, and the docs and settings are unaffected.
If the gateway is up but the model failed to load, the page shows the error and keeps Load model usable. A
page that throws is contained by a per-page error boundary. When the engine returns, the live feed resumes and
the stretch that was missed is filled from the recorded history.

## Following engines automatically

`yunshu console --engine auto` (or `YUNSHU_CONSOLE_ENGINE=auto`) lets one console stay open while engines
start and stop on different ports. Every `YUNSHU_CONSOLE_DISCOVER_S` (2 s) it asks each candidate for
`GET /health` with a short timeout, without blocking the proxy. With `YUNSHU_CONSOLE_DISCOVER_PORTS=all`
(the default) the candidates are every TCP port listening on this Mac (refreshed every 10 s, read in-process),
minus console processes, which proxy `/health` and would look like the engine behind them; an explicit
list (`8000,18990-18999`) probes exactly those ports on `127.0.0.1`. A port counts only when `/health`
answers like a Yunshu engine; a port that answered as something else is asked again after 60 s. One engine
reached through several ports (a recording proxy in front of it) has one start time and is listed once,
on the port the engine process itself listens on.

- The engine being followed is kept while it is healthy. When it disappears (two missed probes) the console
  moves to the most recently started live engine (smallest uptime).
- The status island lists the live engines (port, model, uptime). **Use** pins one (it wins while it is
  live); **Follow the newest** unpins. Over the API: `GET /console/api/engines` lists them
  (`url`, `port`, `model`, `uptime_seconds`, `state`, `selected`, `pinned`), and
  `POST /console/api/engines` with `{"url": ...}` (or `{"port": ...}`) pins, `{"url": null}` unpins.
- With no live engine the island says "Waiting for an engine" and the console connects as soon as one
  starts. The poller and the reverse proxy (HTTP and WebSocket) follow the switch; a stream already open to
  the old engine is not cut.
- The request history stores the engine URL and start time with each request, so a restart shows as a
  separate session instead of mixing into the previous one, and a `engine_switched` event marks the move.

- A restart is routine here, so an unreachable engine is shown calmly: "Engine restarting… Was up 12m.
  Usually back in about 25 s." (the usual time is the median of the outages the console recorded in the last
  24 h, `outages` in `GET /v1/yunshu/console`), or "Switching to :18991" when another engine is live. Only
  60 s without any live engine becomes a warning with the engine list. No notification or health fault is raised
  for the calm states. The Requests list, its KPIs and the Overview chart keep showing the console's recorded
  history through the gap and mark where the engine restarted or was switched.

## Docs inside the console

The 文件 / Docs section renders the user documentation (getting started, API reference, guides,
developer pages) from `frontend/docs/` (MDX in English, 繁體中文 and 简体中文), compiled into the
console build, so it works offline and matches the installed version. `⌘K` searches it; the API,
Settings and Keys pages link to the page that explains them. These MDX pages are the source of
the user-facing guides; the same-named files in `docs/guides/` are their GitHub-facing counterparts
(each names its MDX page), and the configuration reference is generated from the settings registry
(`frontend/scripts/gen_docs_config.py`). Checks: `pnpm test` (links and heading anchors),
`tests/unit/test_docs_routes.py` (every route named in the docs is registered; generated pages are current).

## Status island

Separate floating status pills at the bottom of a desktop page show the live engine state: running model, memory, prefill or
decode progress and active requests. Opening it shows the current phase of each request, Metal memory and
pressure, and host power, GPU clock and temperature without leaving the page you are on. On a phone it
collapses to a single compact pill.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/island-dark.webp">
  <img src="images/console/en/island-light.webp" alt="Status island opened over the overview">
</picture>

### Live readouts (how numbers stay still)

Live figures follow one rule set so a busy engine does not make the page jump. Our data changes a lot in
short bursts, so the rules are about what is allowed to move when an update lands.

- **Values swap in place.** A routine update (a tick of tok/s, a count, a memory figure) changes text only: no
  count-up, no flash, no highlight, and never an animated width or position. Text readouts (`LiveNumber`,
  `src/motion/readout-core.ts`) redraw at most about 4 Hz; the tab title is written once a second. Bars and
  charts, which are not read digit by digit, run at frame rate. Reduced motion draws every sample as it arrives.
- **Hug, with a number holding its own digits.** A status pill is as wide as its text and no wider, and the
  width never animates. Each number in it (`HeldText`, `LiveNumber`, built on `HugWidth` and the pure
  `WidthRatchet` in `src/motion/hug-core.ts`) holds its own width: it grows at once when a digit is needed
  and gives the room back only after the number stayed narrower for 8 s (the hold doubles, up to 8x, when a
  shrink is undone soon after). So a count flickering at a digit boundary (9 / 10, 9.9 / 10.1) moves the pill
  by one digit, once, and a settled pill carries no dead room after its text. A new sentence (another phase,
  another state) starts over and hugs at once; the phase pill is last, so nothing after it is shoved.
- **Digits are tabular**, the unit sits right after its number, and a number that sits beside a bar or a
  flexible column keeps a slot (the prefill bar never changes length because a cache-hit count gained a digit).
- **Animations are rationed** (`BurstGovernor`, `src/motion/burst-core.ts`). A motion that data starts (a
  request row arriving or ending, the rows below sliding to make room, the island's prefill block, a fresh
  table row) asks first; the answer is yes only while the screen is calm: at most 2 in 2 s, and every ask
  counts, so a storm stays refused until it has been quiet for 2 s. A refused motion is not delayed or
  replayed: the change is drawn in place. What the page opened with is the baseline, not an arrival.
  Continuous motion that is not a reaction to an update (a chart sliding with the clock, a progress bar
  advancing at its observed rate) is separate and only moves `transform`.
- **Tables do not reflow.** Live tables use fixed column widths sized for the widest real value.

Held by browser specs that drive a storm feed (`browser/support/storm.ts`: a request starts and ends every
400 ms, every number changes on every poll, a finished request lands every 300 ms) and the recorded bursty
stream: `live-animation-rate.spec.ts` counts every CSS animation, transition and `Element.animate` the page
starts (a storm must start at most 2 in 20 s; the recorded burst at most 0.5 per second and 3 in any second),
`live-jump.spec.ts` records the box of every visible element every 50 ms (status pills do not go A, B, A,
change width at most 6 times in 20 s, layout shift stays under 0.02), `live-numbers.spec.ts` lists every
number whose text changes and fails on one without tabular digits or one that changes faster than 5 Hz,
and `live-stability.spec.ts` keeps the recorded-stream budgets. `hover-affordance.spec.ts` audits hover,
cursor and focus on every interactive element and asserts that static things show none.

## Brand

One icon everywhere: the shared YuhuanStudio icon set, byte-identical to Yunxin, YunUI's site and YunNEWS
(`favicon.ico`, `apple-touch-icon.png`, maskable `web-app-manifest-192x192.png` and `-512x512.png`,
`yuhuanstudio-logo.png`). The images are copied from those projects, not drawn; `frontend/scripts/brand-icons.mjs`
writes `manifest.json` and pins their hashes (`node scripts/brand-icons.mjs --check` fails on drift).
`index.html` declares them and the light and dark `theme-color`, which follows the console's theme switch.
The sidebar is YunUI's own `Sidebar` with `appName="Yunshu"` and `logoSrc` (the same block Yunxin uses: icon and
name are one link home, 36 px icon, 18 px semibold name, a hover wash, a collapse button after a hairline, the
whole rail leaves when collapsed). The icon also marks the docs title, the Ask AI dialog and the assistant's
avatar in chat (`src/BrandMark.tsx`). `browser/brand.spec.ts` measures the block and the served files.

## Pages

The console opens on the chat. The sidebar has **New chat**, **Chat**, **Create** (the Studio), **Projects**, **Agent**,
**Groups** and **Notes**; below them are **Engine** and **Settings**. Engine holds the tabs Overview, Models, Downloads,
Requests, Diagnostics, Logs, Verification and Cache; Settings holds the settings sections, Keys and API access.
Every page keeps its own address, so `#/downloads`, `#/cache`, `#/logs`, `#/qa`, `#/keys` and `#/api` still open.
Unused entries can be switched off under Settings, Features.

### Engine overview

With more than one model loaded, the loaded-models section moves up under the live card and shows each model's activity and memory.

One screen for how the Mac is handling inference right now: a health banner (memory, queue, error rate), live **request phases** (queued, prefill, decode) with a prefill progress bar whose **cache-hit segment** shows how many prompt tokens came from the prefix cache, decode and prefill tok/s, time to first token, prefix hit rate, Metal memory, and throughput charts. A host panel adds power, GPU clock and die temperature when host telemetry is available ([Telemetry](guides/TELEMETRY.md)). It samples every few seconds while the page is visible; Pause and Refresh are in the header.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/overview-dark.webp">
  <img src="images/console/en/overview-light.webp" alt="Engine overview page">
</picture>

### Requests and performance

Live and recently finished requests: latency distribution (time to first token or queue time, cold versus warm by cache hit), P50/P90 per group, speculative-decode acceptance by draft depth, per-request detail and cancel, request history read from the metadata-only serve log (no prompts), and CSV export. Failed requests are not counted in first-token latency.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/requests-dark.webp">
  <img src="images/console/en/requests-light.webp" alt="Requests and performance page">
</picture>

### Logs

The engine's in-memory log ring (2,000 records, credentials already redacted when emitted): level filter, text search, follow/pause, and copy or download of the visible lines. The buffer is cleared on restart.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/logs-dark.webp">
  <img src="images/console/en/logs-light.webp" alt="Logs page">
</picture>

### Verification

Results of the verification system ([Verification](guides/VERIFICATION.md)): the recent runs with their verdict, tier,
device and cell counts, the cells of the selected run that are not green with the reason each gave, and the latest
known result per kind of thing the manifest lists (settings, routes, commands, console pages ...). It reads
`GET /v1/yunshu/qa/runs`, `/runs/{run_id}/cells` and `/coverage`, which are read-only views of the result store in
`YUNSHU_VERIFY_RESULTS`; with the setting unset the page says how to configure it.

### Engine diagnostics

Resource readouts (CPU, unified memory, Metal), health checks derived from real responses, a Realtime connection probe (browser to engine WebSocket, no audio, no GPU), a preview of the support bundle, and copy or download of the diagnostics bundle (`GET /v1/yunshu/bundle`; nothing is uploaded and it never contains prompts).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/diagnostics-dark.webp">
  <img src="images/console/en/diagnostics-light.webp" alt="Engine diagnostics page">
</picture>

### Models

Registered and loaded models with state, size and idle retention; load, unload, warm up and test in the chat; a fit check that says whether a model fits and what would be evicted; import a local or Hugging Face snapshot without copying weights; models found on disk but not registered; cancel an in-progress load. On a Qwen3.8-Flash-Next model's page, "Prepare (faster cold start)" runs the one-time PLE repack in the background (prepared badge, storage in use, progress with ETA, cancel, remove); it is the same job as `yunshu prepare`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/models-dark.webp">
  <img src="images/console/en/models-light.webp" alt="Models page">
</picture>

### Downloads

Pull a Hugging Face repository (optional revision and file patterns) with progress, rate, ETA, cancel and resume, and free-space display. Finished downloads are registered and appear under Models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/downloads-dark.webp">
  <img src="images/console/en/downloads-light.webp" alt="Downloads page">
</picture>

### Cache

Prefix cache (APC) per model: usage and cap of the RAM, WARM and SSD tiers, entries, hit rate by tier, the largest entries, and clear by tier. Clear is refused while a request is running.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/cache-dark.webp">
  <img src="images/console/en/cache-light.webp" alt="Cache page">
</picture>

### Chat

Chat with a loaded model and watch the answer stream in, with the reasoning shown separately. Answers that used the web cite their pages as numbered links with one collapsed "N sources" list under the reply. You can compare two to four models side by side, save presets, send images to vision models, test tool calls, see per-token confidence, and copy the same request as curl or SDK code.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/playground-dark.webp">
  <img src="images/console/en/playground-light.webp" alt="Chat page">
</picture>

**What `@` does.** Typing `@` in the message box names a tool (image generation, edit picture, web search, read a page,
run code, read aloud, transcribe), a connector, a coding agent, a skill, a note or a file of the chat for that message.
A tool that cannot work now says why. An answer can be translated, read aloud or kept as a note, and a chat can be
branched from any message. The chat's tools hold saved prompts and presets, image to text, the tool-call and
structured-output tester and the side-by-side comparison.

<!-- when proved: live conversation (hands-free or push to talk, captions, camera and screen, background work) and spoken answers. -->

**Edit and resend.** The pencil under a sent message (or Up Arrow in an empty message box) opens it for editing; Save and send resends it. Cmd or Ctrl+Enter saves and Escape cancels.

**Versions.** Edit a message or press Regenerate and the earlier version stays. A "2 / 3" control under the message steps between versions; switching an earlier message brings back the replies that followed it.

**Several files.** Paste or drop images, PDFs and text files onto the message box, or pick several in the attach dialogs. Up to eight go with one message, and each can be removed before you send.

**History.** Finished chats are kept in this browser and listed in the sidebar. Search finds them by title and text, renames them (a name you type is kept), resumes them with their versions, and exports one chat as Markdown or JSON. The JSON imports back through Import.

**Shortcuts.** Enter sends, Shift+Enter adds a line, Esc stops a reply, and `?` opens the shortcuts sheet.

**Per model and on the server.** "Default for this model" keeps the generation settings of each model in this browser, and the exported conversations file carries them. Chat Completions sent with `store: true` appear in History under "Stored on the server", to resume or delete; an admin key sees every key's chats.

**Loading, evaluations, requests.** A load or unload dialog lists what it would cut short and offers to wait for running requests or stop them. The verification page's Quality tab creates evaluations and starts runs from JSON files. The request list marks background requests and says why a queued one waits. Diagnostics rows that report a problem link to the place that fixes it.

### Studio

The **Create** entry. A section for each modality, each a full flow with a model picker (only models of that kind, an unloaded one loads when you run), the request's real options, live progress, a cancel button, a result view and a history that stays in this browser (IndexedDB; **Clear history** empties it, and the page works without storage):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/studio-dark.webp">
  <img src="images/console/en/studio-light.webp" alt="Studio page">
</picture>

- **Image**: text to image (with step previews while it generates), edit with up to ten reference images (drop or paste), a transparent-background option shown on a checkerboard, size, steps, seed and count; any result can become a reference or get a variation.
- **Video**: text to video with sound on `/v1/videos`. Jobs run for minutes, so the job list is kept in the browser and checked again on reload; progress, time left, cancel and the Turbo toggle (about 8 times less computing, lower quality) are on each job. Remix is not offered: the engine answers 501.
- **Speech**: text to speech that plays while it generates (or a whole WAV/MP3), a voice list with previews, a waveform, and voice cloning from a recording with the consent step. The engine does not design voices from a prompt.
- **Transcribe**: record in the browser or upload, transcription or translation to English, segment and word timestamps, click a segment to jump there, export TXT, SRT and VTT.
- **Read**: an image in, text out through `/v1/ocr` (images only; the route returns text without boxes).
- **Search**: paste a query and documents and rank them by embedding similarity and by a reranker.

### All works

Every picture, clip and transcript made in the Studio, to search, reuse and delete. They are kept in this browser.

### Projects, groups and notes

A **project** keeps a folder path, a description and instructions that are sent first in its conversations. A **group**
is several models in one conversation, with a lead or with everyone answering. **Notes** link with `[[title]]`, keep
earlier versions and show how they connect. All three are kept only in the browser.

### Agent

A coding agent that works in a project folder on your Mac, against the model you are serving. Pick opencode, Codex, pi, Qwen Code, Gemini CLI, Goose, Claude Code, Kimi Code or Mistral Vibe, pick a project, say what to do, and watch it read, edit and run commands. Before it changes a file or runs a command it shows what it will do (a diff for edits) and waits for **Allow**, **Allow edits this session** or **Deny**. In Codex, **Deny** also ends the turn.

The console talks to every agent the same way, through the [Agent Client Protocol](https://agentclientprotocol.com). You install agents yourself; the page shows the command and the console downloads nothing. Each runs with a private home under the console's own directory, so your own agent settings are not read, and a project's settings cannot approve anything. The project's instruction file (`AGENTS.md`, or the agent's own such as `CLAUDE.md`) is read. opencode does not start in a project that declares opencode plugins, because it would run them without asking. Plan mode is offered by opencode, Codex, pi, Qwen Code and Gemini CLI.

You can attach up to four files of 8 MB each to a message. A file goes inside the message where the agent says it takes that kind, and otherwise as a link to a copy in the session's own folder; the page says which. Pictures and sound an agent sends back are shown; a web link is shown and not fetched. With **Engine tools** turned on before a session starts, opencode, Codex, pi, Qwen Code, Gemini CLI, Goose, Claude Code, Kimi Code and Mistral Vibe may ask the engine to draw a picture or speak, and each use asks first. Qwen Code and Gemini CLI offer it only in a project that carries no settings of their own to trust. This needs an engine that takes no credential, and the image model must already be loaded.

Under **Settings, General**, the step limit works with Gemini CLI, Qwen Code, Goose, Claude Code and Kimi Code; the sandbox with Claude Code and Qwen Code; turning subagents off with Codex, Claude Code, Qwen Code and Kimi Code; the repo map with Gemini CLI.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/agent-dark.webp">
  <img src="images/console/en/agent-light.webp" alt="Agent page">
</picture>

It only works inside the folders listed in Settings under `YUNSHU_AGENT_ROOTS` (default `~/Projects`). Any signed-in admin can use it from any device: open the page on another device and the running session follows live, and either device can answer an approval. The harnesses are installed by you; the page lists what it finds, and says when an agent is installed but the program that connects it (`codex-acp`, `claude-agent-acp`, `pi-acp`) is not. The default folder is created if it is missing, and the folder picker can make a new, empty one inside it. Full details are in the [Agent guide](guides/EMBEDDED_AGENT.md).

### API access

Base URLs for the OpenAI and Anthropic dialects and ready-to-paste setup for Claude Code, Codex, opencode, the SDKs and curl, generated for the selected model. The same wiring is available from the terminal with `yunshu launch`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/api-dark.webp">
  <img src="images/console/en/api-light.webp" alt="API access page">
</picture>

### API keys

Create, edit, rotate, disable and delete API keys with scopes, expiry and daily quotas (requests, tokens, concurrency), plus per-key usage over 7, 14 or 30 days. The secret is shown once. See [Authentication and keys](guides/AUTH_AND_KEYS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/keys-dark.webp">
  <img src="images/console/en/keys-light.webp" alt="API keys page">
</picture>

### Settings

General, default models (one for each job), live conversation, appearance, features, keyboard shortcuts, connectors, MCP and skills; then engine connection and token, appearance and language (English, Traditional and Simplified Chinese), model idle retention, **effective settings** (every registered `YUNSHU_*` setting with its value, source and when a change applies; edits that need a restart prompt, and a restart happens only under launchd), the launchd service state, network and a **CORS editor**, and keyboard shortcuts. The effective-settings section also lists the **web search providers**: each one's terms, whether it is on, its success rate and how many calls it took today, an on/off switch, a key field and a Test button ([Web search](guides/WEB_SEARCH.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/console/en/settings-dark.webp">
  <img src="images/console/en/settings-light.webp" alt="Settings page">
</picture>

## On a phone

The layout reflows below tablet width: the navigation becomes a drawer, cards stack and the status island
becomes a compact pill. Checked in WebKit at 402 px wide.

<p>
  <img src="images/console/en/mobile-overview-dark.webp" alt="Overview on a phone" width="260">
  <img src="images/console/en/mobile-requests-dark.webp" alt="Requests on a phone" width="260">
</p>

## What it connects to

Everything the console shows comes from the engine's own routes: `GET /v1/yunshu/status` (every few seconds),
`/v1/yunshu/requests/recent` and `/history`, `/v1/yunshu/host`, `/v1/yunshu/memory`, `/v1/yunshu/cache`,
`/v1/yunshu/logs`, `/v1/yunshu/qa/*` (verification results), `/v1/yunshu/keys`, `/v1/yunshu/config`, `/v1/yunshu/cors`, `/v1/yunshu/search/*` (search providers), `/v1/yunshu/service`, the model
load, unload, warmup and download routes, and the authenticated `/debug/*` diagnostics. See the
[API surface](guides/API_SURFACE.md#single-operator-console-backend). Missing data is shown as unavailable,
never as zero.

## Developing the console

The source is in `frontend/` (Node.js 22.18+, pnpm 11.19.0). A source checkout needs `pnpm install --frozen-lockfile && pnpm build` once to write `console_static/` (a built wheel already contains it); without it `/console/` returns an actionable 404 and the API is unaffected. With the engine and its console process running, run `pnpm dev` in `frontend/` and open `http://127.0.0.1:3971/console/`. Vite proxies the
API and the history endpoints to the console process on `http://127.0.0.1:8100` (`VITE_CONSOLE_PROXY` points it elsewhere), or set another server URL in Settings (cross-origin access needs CORS
configured, see [Authentication](guides/AUTH_AND_KEYS.md#cors)).

## Metric meanings

The graph's time selector filters observations collected since opening the page;
no historical values are invented. Throughput plots sample the backend's rolling
mean prefill/decode speed (currently five minutes), not an aggregate of overlapping
request-count windows. The request-count KPI uses `throughput.window_s` (currently
60 seconds). Prefix reuse and TTFT refer to the latest terminal request, not an
all-time mean. Metal active/cache/peak are allocator metrics, not OS free memory or
prefix-cache hit counters. Missing values remain unavailable rather than zero.

## Reproducing the screenshots

Run the capture harness through gpuq against the current built console, a real
engine and real request traffic. Use `scripts/research/docs016_console.py --model
<local-checkpoint> --out <receipt.json>` as the queued command; it allocates ports
from 18990–18999, isolates history/caches, verifies the original file set and sizes,
and stops only the processes it starts. `--pilot` first checks browser capture
without replacing the published images. No route mocks are installed.

## Validation and packaging

```sh
cd frontend
pnpm test
pnpm test:browser  # first run: pnpm exec playwright install chromium webkit
pnpm build
pnpm exec yunui doctor --strict
pnpm exec yunui audit --strict
cd ..
uv run pytest tests/unit/test_console_ui.py -q
```

Build the console before building a wheel; the release workflow checks that `index.html` is in it. Hatch includes generated `console_static`
assets when present; source distributions include the frontend. YunUI comes from npm at the exact version in
`frontend/package.json`; `frontend/pnpm-lock.yaml` holds its checksum.

Browser/API fixture checks validate the UI without model inference. Model-backed
acceptance checks on a shared machine belong in `gpuq` / `yunshu-verify`; see
[verification](guides/VERIFICATION.md).

## Screenshot provenance

The published images come from the docs016 capture (based on `9288ccc1`, main in the 0.1.6
development cycle). They predate later console changes, for example the Diagnostics Verification tab has no
image yet; the text above describes the current pages. The capture harness captures every image in English, 繁體中文 and 简体中文 against
the current console with a real Qwen3.8-27B engine and real requests, inside gpuq.
Empty downloads or API-key panels mean that the isolated capture session has no
downloads or configured keys; they are not populated with invented activity.
Desktop images retain 2880 × 1800 pixels and phone images 1206 × 2622 pixels.
`scripts/research/docs016_console.py` validates the file set, original dimensions
and complete real load requests. `scripts/docs/console_shots.py` converts the captures
without resizing. The screenshot session is not a performance benchmark.

## Model lifecycle controls

Model load and download cancellation and local/Hugging Face snapshot registration
require the configured management token. Registration does not copy weights; removing
a registration does not delete them. Fixed-model servers reject manager-only loads
with an explanatory 400. Unload impact is advisory. See the
[route contract](guides/API_SURFACE.md) for authentication and conflict responses.

The console recorder also watches deployment health. It records process footprint and its
15–30 minute regression slope, request error rate, and the existing restart/outage events in
its bounded history. A footprint slope above 1 GiB/hour or at least 5% failed requests among
20 or more completions in the last minute raises a console alert and one warning log/event
on entry. Cancellation is excluded from the error rate. Missing footprint or a changed
process/model resets the slope baseline. Cache growth can trigger this operational warning;
it is a reason to inspect the memory ledger, not a leak diagnosis. Keep the console running
for day-to-day history; longer release soaks run separately before a tagged release.

## Pausing for a measurement

A monitor that polls only one arm of an A/B perturbs the measurement. Set `YUNSHU_CONSOLE_PAUSE_FILE` to a
path; while that file exists and holds `{"pause": true, "until": <epoch or null>, "reason": "..."}` the
console sends no request to any engine: no status polling and no discovery probes. The proxy still forwards
requests you make yourself, and the status island shows "Paused for a measurement: <reason>". The file stops
counting after `until` (or two hours after its last write when `until` is null) and the console resumes by
itself when it is removed. `gpuq` writes `$GPUQ_DIR/console-pause.json` while a `--quiet` job or a job whose
label contains `-speed` runs, and removes it afterwards.

## Ask the docs with your local engine

Open **Ask AI** in the documentation header or command palette (⌘K / Ctrl+K).
The console retrieves heading-level excerpts from the selected documentation language,
then streams an answer from an already loaded text model on the attached Yunshu engine.
There is no cloud provider and retrieval never loads an embedding or reranking model.
Source cards open the cited page section; follow-up questions retain a short conversation.
Copy, stop and helpful/unhelpful controls are available beside each answer. Feedback is
stored as `docs_ask_feedback` events in the console history SQLite store (answer id and
opinion only, without prompts or generated answers). History must be enabled to save it.

If no engine or text model is running, the panel shows `yunshu serve -m /path/to/mlx-model`.
Ask AI sends no engine requests during the console measurement pause. A tab has at most
one answer in flight; closing the panel or pressing Stop cancels its upstream stream.
The console forwards the caller's credentials through the same proxy policy as other
engine requests, and does not substitute the history recorder's token.

`POST /console/api/docs/ask` accepts `{question, language, tab_id, history}` (history items
have `role: user|assistant` and `content`). Its SSE events are `sources` (`id`, `model`,
`sources`), `token` (`text`), `done` (`id`), or `error` (`code`). A truncated stream is an
error, never a completed answer. `GET /console/api/docs/state` reports availability and
limits; `POST /console/api/docs/feedback` accepts `{ask_id, opinion: good|bad}`.

The question/history-message limit defaults to 2,000 characters, history to eight prior
messages, and output to 1,024 tokens. Configure `YUNSHU_DOCS_ASK_MAX_QUESTION`,
`YUNSHU_DOCS_ASK_MAX_HISTORY` and `YUNSHU_DOCS_ASK_MAX_TOKENS` in the settings registry.
Transport hard caps are 16,000 characters, 32 messages and 8,192 output tokens. The prompt
uses a conservative UTF-8 byte budget within the model context (at most 16K), reserving
output and chat-template overhead and trimming history/excerpts as needed. Answers may
be incomplete or incorrect; check the linked sources.

The frontend build emits `docs-assets/ask-{en,zh-TW,zh-CN}.json` from the MDX pages,
with page URLs and heading anchors. Retrieval shares the docs Orama tokenizer, field
boosts and BM25 formula. Rebuild the frontend when changing documentation.
