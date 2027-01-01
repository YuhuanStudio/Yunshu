# Changelog

All notable changes to Yunshu are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/). Versions go up in small steps: a patch
(0.1.1, 0.1.2, …) for fixes and improvements, a minor (0.2.0) only for a real capability jump.
Release steps: [RELEASING.md](RELEASING.md).

## [0.2.0] - 2027-01-01

One place on the Mac to talk, work, draw and speak with local models. The console is new, agents work in your project
folders, and one more model sees, hears and speaks. Under it, long conversations are reused and restored much faster,
and a long prompt no longer silences the replies beside it.

### Upgrade notes / breaking changes

**From 0.1.x to 0.2.0**, in short (the details follow below):

- macOS 15 or newer. 0.1.9 is the last version for macOS 14.
- The console is new. Chats that the 0.1.x console saved in the browser do not appear in it. To keep them, before you
  update, open the Playground's history and press **Export**; you get a `yunshu-playground.json` file.
- Coding agents are driven through the Agent Client Protocol. Codex, pi and Claude Code each need a small adapter that
  you install once: `npm install -g @agentclientprotocol/codex-acp`, `npm install -g pi-acp`,
  `npm install -g @agentclientprotocol/claude-agent-acp`. DeepSeek Harness is no longer offered.
- A stdio MCP server that Yunshu starts no longer gets the whole environment of the server: name what it needs under
  `env` in its entry (the line on hardening below lists what it still gets).
- Four settings are gone (listed below); a configuration that still names one starts anyway.

In detail:

- Picture models need one more step after the `imagegen` extra: `yunshu install imagegen`. It adds mflux 0.25.0 without its requirements (the released mflux asks for an older MLX than Yunshu runs, so the extra cannot name it). An upgrade may remove mflux again; `yunshu doctor` says so.
- Hardening: a request a proxy passed on (a `Via`, `X-Forwarded-Proto` / `-Host`, CDN or `Forwarded` header) no longer counts as the person at this Mac. With a reverse proxy or tunnel in front, set the new `YUNSHU_BEHIND_PROXY=1`: keys, settings, model files and the console's coding agent then ask for the admin token or an admin key from everywhere. Do not put ports 8000 or 8100 behind a proxy or tunnel without the setting. `yunshu serve`, the console and `yunshu doctor` say who counts as the owner.
- Hardening: a stdio MCP server no longer inherits the whole environment of `yunshu serve`. It gets `PATH`, `HOME`, the user and shell, the locale, `TMPDIR`, certificate and cache locations and its `env`; name anything else it needs (a proxy, its own token) in the new `env_vars` list of its entry.
- macOS 15 or newer is required (MLX 0.33.0 has no macOS 14 build). M5 Macs still need macOS 26.2 for the NAX kernels.
- Dependencies move to the official MLX 0.33.0 and mlx-vlm 0.8.6 (a picture in a prompt of hundreds of thousands of tokens no longer overflows a 32-bit size; the community `mlx-community/Qwen4-35B-A3B-4bit` build loads, checked from its tensor headers). The published package asks for exactly these versions; in the repository MLX is pinned to that one build (the Metal kernels and the ports are qualified against it) and the rest are floors at the versions this release was tested with, which `yunshu doctor` fails below and the release build turns exact. Other direct dependencies stop below the minor version after the tested one, so a new install gets no library release the tests never ran. A kernel that was reviewed against one version of a package names those versions and stays off on any other. MLX's new int8 path for quantized matrix products is off by default (`YUNSHU_MLX_INT8_QMM`): with it on, Qwen4 prefill lost accuracy (KL divergence against the fp32 reference 0.0183 to 0.0235) and was slower; with it off, output matches the earlier MLX bit for bit.
- Configured MCP servers can now be selected by name in Responses, Messages and Chat Completions, streaming or not, alongside web search and client tools. Admin rights and the outward gate apply. The operator's `auto_approve` is a ceiling; Messages and Chat withhold tools needing approval. Original results reach clients (Chat: `x_yunshu.mcp`), while model context is limited to 16000 characters by default, including URL servers (previously 100000). Per-server concurrency defaults to 4; early repeated polls return without waiting, and unknown action results are never resent by the loop.
- Pre-registered MCP OAuth clients now require their matching `auth.issuer`. The sign-in callback, waiting files, credential refresh and logout are hardened against stale or repeated attempts. MCP configuration changes apply without restarting; admin HTTP routes share the CLI editor and support sign-in by pasted callback across restarts. Stdio management remains behind `YUNSHU_ADMIN_WRITE_EXEC_SETTINGS`.
- Z-Image runs on mflux's model code: it needs the `imagegen` extra, and the old `Z-Image-Turbo-MLX-4bit` folder is no longer read (pull `filipstrand/Z-Image-Turbo-mflux-4bit` or `Tongyi-MAI/Z-Image-Turbo`). `YUNSHU_DIFFUSION_SCHEDULER` is removed. The same seed gives a different picture than before, and `denoise_strength` follows ComfyUI's `denoise`.
- Each API key sees, lists and changes only its own batches, stored chat completions and videos, as it already did for files and conversations. The server token, admin keys and installs without keys see everything, and records written before this stay open.
- A tool call cut off by the token limit, a timeout, the memory limit, a cancel or a stop string is dropped instead of being completed by guesswork, and the reply says `length` / `max_tokens` / `incomplete`. Complete calls are still delivered.
- `YUNSHU_TRUST_REMOTE_CODE` off now holds on every load path (tokenizers, processors, speech and vision loaders), so a checkpoint that needs its own code is refused everywhere.
- PDFs are processed in a separate process with limits: a document past the text limit is a `413` instead of being cut without notice, and a busy server answers `503` with `Retry-After`.
- Usage of a Responses request that ran server tools is the context held at the end, not the sum of its rounds; the sums are in `x_yunshu.server_tools`. The API key is charged for every round's prompt.
- `yunshu keys create` prints only the secret on stdout (the note goes to stderr); `--copy` puts it on the clipboard.
- A separately running console accepts exactly the admin keys of the engine it follows. Before, it judged them by its own key file, and with none of its own it showed metrics history to the network without a key.
- The console's admin key dialog shows the command for the server in use, says why a key was refused, and every panel that needs admin rights has a button for it.
- Search sources in the console say what happened (human check, rate limit with its retry time, our own pause, timeout, changed page) with the HTTP status. A test by hand asks the source really and ends its pause; a source that asks for a human check (DuckDuckGo, often) is left alone for an hour and costs searches no waiting. The health line of a source was never filled; it is now.
- The console is drawn with YunUI 0.3.0 throughout; a change of theme is immediate and diagrams in the guides open large. In the Playground, thinking and the tools sit in the message box, one button adds pictures and documents, and an earlier reply can start a branch. Requests keep one row height in every view, and a waiting or can-wait request shows it in its status lamp.
- The console's default model is chosen again: **Settings → Default models** has one row for each job (chat, agent, titles, translation, pictures, reading aloud, transcription, reading text in pictures, search). The old choice is not read.
- The console keeps the pinned engine across its own restarts, and on SIGTERM logs its parent and the programs that had just started.
- The model lists (`/v1/models`, Ollama, Gemini and LM Studio routes, `yunshu model list`, the console) offer only what answers, each set of weights once: unfinished downloads, loose LoRA / ControlNet weights, pipeline parts, drafters and encoders are left out (the console and the CLI say which and why) and go on working where a model uses them. A request with the `anthropic-version` header (Claude Code's `/model`) gets chat models only. CSM, Parakeet and Orpheus are listed as speech models instead of chat.
- **Breaking:** `GET /v1/models` carries only fields other servers define, with their values: `model_type` is `chat` or OpenRouter's output word (`image`, `speech`, `transcription`, `embeddings`, `rerank`, ...), `task`, `arch`, `quantization`, `state`, `max_context_length` and `compatibility_type` are gone (LM Studio's routes keep theirs), `loaded` / `size_gb` / `size_bytes` / `stats` are under `yunshu`, `capabilities` is Anthropic's object beside Mistral's booleans, OpenRouter's modality and parameter words are used, `publisher` is the model's maker, `lifecycle` and `permission` are sent, and a model without a context sends no context field.
- `/v1/models` says under `yunshu.request_parameters` what each picture, speech, recognition and embedding model takes; speech models with voice packs list their voices.
- New: `GET /model/info` and `/v1/model/info` in LiteLLM's shape, so Open WebUI and gateways that ask it tell picture, speech and embedding models apart. Picture cards name `/v1/images/edits`.
- OpenAI's media fields do what they say: picture `output_format` jpeg / webp with `output_compression`, `quality`, `stream` with `partial_images`, `size: auto` on edits, speech `instructions` and `stream_format: sse`. Fields that were accepted and had no effect are a `400` that names them.
- New: `DELETE /v1/audio/voices/{id}` and `DELETE /v1/audio/voice_consents/{id}` remove a saved voice or consent and its recording.
- Speech: `top_k`, `top_p`, `repetition_penalty` and `max_tokens` are no longer filled in by the server (the model's own values apply); one a model does not have, or a transcription `prompt` a model cannot take, is a `400` that says so.
- `/v1/audio/speech` answers MP3 when no `response_format` is given (it was WAV), as the OpenAI API does. A format that cannot be produced is a `503` with the reason instead of WAV.
- A maintenance pause can hold requests instead of refusing them: with `wait_s` they are answered as soon as serving is back.
- Japanese speech with Kokoro is its own extra, `yunshu[audio-ja]` (about 250 MB installed).
- Loading a second model that would push most of an idle one out of memory now unloads the idle one; before, macOS compressed it, and its next first token took up to 16 s. For a smaller part both stay loaded. When a model has to go, it is the smallest that makes enough room, not the one used longest ago. A request that lacks memory has idle models unloaded before it is refused. When a part of an idle model is left for macOS to move out, the log and `memory_taken` in `/v1/yunshu/status` say so.
- A request can be told to wait while it runs, and to go on again: **Can wait** in the menu of a request on the console and beside the button in the Studio, or `PATCH /v1/requests/{id}` with `{"class": "background"}`. A reply stops at its last token and goes on from there; a picture, a speech reply or a clip stops between two steps. Background pictures, speech and clips now also pause for interactive requests after they have started, and the class of a key or header holds for `/v1/videos`.
- A Realtime session (WebSocket or WebRTC) keeps all models it uses loaded while it is used: chat, transcription and voice. Ten minutes after the last reply or transcript they may be unloaded for others, and they are loaded again when the session goes on (`session.updated` with `x_yunshu_models`: `released`, `loading`, `ready`). A WebRTC call no longer ends after an hour; one whose peer is gone ends after about 30 s. `session.update` moves this to the new model. If they leave no memory for a reply, the session says so at once (`session_models_do_not_fit`).
- A background response keeps its model loaded between two tool rounds.
- While an agent runs its tools, its model is the last idle one to be unloaded, for up to 10 minutes after the reply, and a background load does not take its place.
- The prefix caches of all loaded models share one RAM budget: `YUNSHU_APC_MEMORY_GB` is the total now, not an amount per model. Unset, each model keeps its 1 GiB in front of the SSD cache. A cache that no conversation of yours uses gives way first, and background work takes nothing from one that is in use.
- A request that lacks memory is refused only if it would not fit without the other models either. Before, it could get a `507` although an idle model held the memory: now that model is unloaded for it, one in use is waited for, 2 minutes at most, and the answer after that is a `503` with the reason and `Retry-After`. Background work does not push models out.
- When memory runs out while answers are being written, they go on instead of all ending with an error: the engine takes the step back, frees what it can and, if that is not enough, pauses one request (background work first, then the newest) until another has ended.
- Loading a model no longer waits for itself: with room for the weights once but not twice (a smaller Mac, or a tight `--max-memory`), its own test request was held for 10 minutes and the load failed.
- Loading a model that needs the place of one in use waits up to 2 minutes for it instead of failing at once, and what is free on the Mac now counts, not only the size of the models. If other programs hold the memory, the load starts up to 5 s later than before; while another model is working it waits, and after 2 minutes answers 503 with `Retry-After`. Batch lines on a model that has to go are stopped and sent again later.
- Batches and evals are background work now: they progress only while no interactive request is served. The unused request field `priority` and the setting `YUNSHU_AUXILIARY_SCHEDULING` are gone.
- `yunshu serve` without a model now serves the models directory (every model listed, each loaded on its first request) instead of asking you to pick one. `yunshu serve MODEL` is unchanged. `yunshu service install` no longer requires `--model`.
- With only a server token (`YUNSHU_AUTH_TOKEN`), the console no longer adds it to changes of keys, settings, CORS, model registration or downloads: it asks you for it once per browser tab, so another program on the Mac cannot make those changes through the console. An admin key made on the Keys page is used right away.
- With `YUNSHU_HOME` set, the code-execution containers, the sandbox CLI install and the search-health, speech, OCR, icon and Neural Engine caches move with it, and the sandbox cannot read the state directory wherever it is.
- Once an admin API key exists, creating or changing keys, settings, CORS and model registration ask for it on this Mac too (the console asks you to type it). Before, any program on the Mac could write them without a key. A lost key: `yunshu keys create me --scope admin` in a terminal.
- A web page served from another address or port (a local web app on `http://localhost:3000`, say) can no longer change anything on the strength of running on this Mac: such a write is a 403 unless it carries an admin key. Programs without an `Origin` header and the console's own pages are unaffected. A local web app on another port that chats without a key uses the engine's port, not the console's. The Mac's Bonjour name (`<name>.local`) counts as this Mac.
- Turning authentication off or changing the auth token through the settings API needs an admin key or the token, also on the Mac. In a terminal there, `yunshu config set` still works.
- New: `yunshu keys list|create|revoke`.
- **Yunshu now tells this Mac and your network apart.** Without an API key, phones and other computers can still chat with your models, but they no longer use your paid web search, run code (`python_tests` eval graders included) or call MCP servers, they no longer see this Mac's memory, disk and history, and they do not see what you stored. To allow the tools again, create an API key for that device, or set `YUNSHU_OPEN_LAN_TOOLS=1`. An `infer` key no longer reads the machine's state; use an `admin` key to manage Yunshu from another computer. If your old `console` key was admin-scope, the console makes an `infer` key (`console-browser`) for this Mac's browser and the agent; the old one stays valid until you revoke it on the Keys page.
- Copying, deleting and pulling models from the console now ask for an admin key, also on the Mac.
- `YUNSHU_HOME` (environment only) moves the state directory (keys, console tokens, stored objects, logs, config). Unset: `~/.yunshu`, as before.
- A Mac that starts with a clock far in the future no longer deletes the console's history at once: age-based retention waits an hour for the clock to be set right. (A wrong clock no longer locks an API key either.)
- **The console records without a key of its own.** On the Mac, it reads its pages' routes from the engine with no credential. With a static token it uses that token; an engine elsewhere with an `infer` key shows it only that key's requests, and the Requests page says so.
- **Open mode (no token, no key): other machines are not you.** A caller from the network can still use the models, but its stored files, conversations and responses are its own (not the Mac user's), and it may not use paid web search, code execution or MCP tools. `YUNSHU_OPEN_LAN_TOOLS=1` allows those tools. Nothing changes when a token or a key is configured.
- **Keys without the admin scope no longer read the machine.** An `infer` key still lists models, sends requests, reads its own requests and `/v1/yunshu/status` (without process id, bind address, engine internals or error texts). Memory, host, history, downloads, the local model inventory, cache tiers and tuning state answer 403, and the event stream offers only `status` and `requests`. Use an admin key for those (the console on the Mac itself needs none).
- **Coding agent: this Mac only.** A caller on another machine can no longer drive the console's coding agent, not even with the admin token or an admin key (it edits files and runs commands on the Mac). A browser on the Mac, by `localhost` or by the Mac's own address, works as before. To allow other machines set `YUNSHU_AGENT_FROM_LAN=1` on the Mac.
- A list setting saved as JSON text by the old console (for example `["a","b"]`) is now read as that list. This includes `["*"]` in `YUNSHU_ALLOWED_HOSTS`: it had no effect before and now allows every Host, as it was typed. Check with `yunshu config`.
- Non-streaming Chat Completions no longer executes a tool call whose name a server-configured MCP server also has
  (the call ran on the server and was also returned, so the client ran it again). `mcp_tool_results` is gone. To have
  the server run an MCP tool, send it as a hosted MCP tool: `{"type": "mcp", ...}` on Responses or `mcp_servers` on
  Messages. There is no setting that restores the old behaviour.
- `YUNSHU_FILES_TTL_DAYS`, when set, now also deletes finished batches and their results (Message Batches included)
  that many days after they ended. Unset (the default) deletes nothing.
- `/v1/images/edits` with a `mask` is a 400 on a model that cannot use one: it was dropped and the whole image changed.
- A hosted MCP tool is not run when the model's arguments are not a JSON object, and never takes the name of a
  function the client declared.
- `yunshu eval` has no accuracy any more: `--json` drops `accuracy`, `average_accuracy` and `category_scores` (it says `smoke_check`, `correct`, `total`), and `--quick` is gone.
- `yunshu status --json` replaces `system` and `engine` with `status`, `serving_paused` and `details_error`.
- Web search: the engine no longer steers or forces a search. The model decides; `tool_choice`, `max_uses` and `max_tool_calls` from the client are honoured.
- Host telemetry names say what is measured: `watts.package` is now `watts.reported_domains_sum`, `gpu.active_ratio` is now `gpu.active_residency_ratio`, and the Prometheus gauges are `yunshu_reported_domains_watts` and `yunshu_gpu_active_residency_ratio`. The sampler also reopens a sensor that fails instead of staying unknown until a restart.
- Four settings are gone: `YUNSHU_ALLOW_AUTO_LOAD` (an audio request now loads the model it names, as chat does), `YUNSHU_AUXILIARY_SCHEDULING` (background requests always give way to interactive ones), `YUNSHU_DIFFUSION_SCHEDULER` (a picture model uses the schedule it was made with) and `YUNSHU_SHARED_PREFIX`. A configuration that still names one starts anyway; the log says so.

### Highlights

- A new console: chat, coding agents in your project folders, a studio for pictures, speech and video, and pages that keep your works, notes and projects. It also opens on your phone, with microphone and camera, over HTTPS on your own network.
- MiniCPM-o 5.5 chats with text, pictures and recordings and answers aloud in Chinese and English.
- Live talk with MiniCPM-o 5.5: speak with it while it listens, interrupt it, and show it your camera or screen; it can look things up and hand longer work to an agent while you go on talking.
- New picture models: FLUX.2-klein-4B (generation and edits) and SeedVR2 (upscaling); Qwen-Image-2.1 gains inpainting, ControlNet and LoRA.
- Long conversations start the next turn from the cache and come back from the SSD in about 1 s instead of 12 s.
- A long prompt no longer silences the replies beside it, and a loading model interrupts a running reply far less.

### Performance

- Questions a client asks behind a growing conversation (Claude Code judges after each step whether the goal is met) read only what is new: 0.4 to 1.2 s instead of some 20 s at 44,000 tokens on an M5 Max.
- A model is ready sooner, and replies that are running keep going while it loads: its files are read beside them now. On an M5 Max, with a small model answering, a first load of Qwen3.5-9B went from 6.3 to 2.5 s and of Qwen3.8-27B from 10.1 to 3.4 s; the longest silence of the running reply went from 5.9 to 1.8 s and from 9.2 to 1.95 s (medians of three loads each, old and new in turns).
- A photo reaches its first token much sooner on Qwen4-35B and Qwen3.8-27B: on an M5 Max a 3200x2400 picture went from 13.4 to 7.6 s on Qwen4-35B and from 18.0 to 13.0 s on Qwen3.8-27B, a 1632x1248 one from 1.41 to 0.99 s and 2.83 to 2.42 s.

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | Qwen4-35B-A3B-oQ4e-mtp, DFlash | decode, served: prose / code / 8K | +10.3% / +12.2% / +9.1% (math -1.6%, noise) | commit 1419bf9d2 |
| M5 Max | Qwen4-35B-A3B-oQ4e | slowest gap of a streaming reply while a cold 32K / 128K prompt prefills beside it | 462 / 551 ms → 175 / 192 ms | commit 3bd33774a |
| M5 Max | Qwen4-35B-A3B-oQ4e | first token of a new request beside a streaming one (and the stream's longest silence) | 3.5 s (3.3 s) → 1.1 s (0.9 s) | commit 82a665117 |
| M5 Max | Qwen4-shaped 800K-token SSD restore | restore time / peak memory, page cache | 12.2 s / 42.0 GiB → 0.99 s / 22.6 GiB | commit 7937c27d8 |
| M5 Max | 820K-token SSD restore beside a decoding request | longest stall of the other request | 828 ms → 32 ms | commit b8ca5646d |
| M5 Max | Qwen4-35B-A3B-oQ4e | first long prefix-cache lookup after a restart (44 stored SSD checkpoints of 250K tokens) | 1.375 s → 0.149 s | commit 597a6fc4e |
| M5 Max | Qwen4-35B-A3B-oQ4e | request admission p99, staggered turns at 241K tokens | 250.9 ms → 3.8 ms | commit 89fe7d00a |

The newcomer trades some time for the streams beside it: while others stream, its own first token is later (32K prompt 9.5 s to 12.4 s); a request running alone is unchanged.

### Added

- Voices can be chosen by ear: the Studio, default voice, live talk and chat open one sheet of voice cards with each voice's language, gender, character, pitch, the quality its maker states, and a button to hear it. `GET /v1/audio/voices` takes `?model=` and carries those facts; `POST /v1/audio/voices/preview` says a sentence in a voice. A model with no voices of its own (Fish S2 Pro, VoxCPM, Qwen3-TTS Base) no longer lists four that are not its own, and Orpheus lists its own.
- MCP servers have icons: their service's own, or one you choose (Settings → MCP servers → Change icon). Menus that list models and agents show icons too. The log page takes the height of the window. The engine's pages ask for the admin key once, for all of them. With opencode, the Agent page shows a change before it asks to allow it.
- The console answers in HTTPS too when it listens on the network, with a certificate it makes itself, so a phone or a laptop can use the microphone and the camera. Changing over takes chats, notes and settings along.
- **Live talk in full duplex** with MiniCPM-o 5.5: it listens while it speaks, you can cut in, it sees your camera or screen second by second, uses tools and hands long work to an agent while the talk goes on. In the console and over `/v1/realtime` with an ordinary OpenAI client.
- MiniCPM-o 5.5: chat with text, pictures and recordings, and spoken answers in Chinese and English. `/v1/chat/completions` with `modalities: ["text", "audio"]`, `/v1/omni/speech/stream` and the Realtime API speak while the answer is being written: the first sound comes 0.75 s after the request (median of 40 short answers on an M5 Max). Traditional Chinese is shown as written and spoken correctly. `scripts/convert_minicpm_o.py` and `scripts/convert_minicpm_voice.py` prepare a checkpoint.
- `POST /v1/chat/completions` returns spoken answers of Qwen3-Omni and MiniCPM-o 5.5: WAV or PCM for a complete reply, PCM in the stream.
- A model says where its build comes from: the engine looks a local folder up on the Hugging Face Hub (proved by the sizes of its weight files, not by its name) and the model page shows the repository, who quantized it and with what, and the original model with its introduction, licence and languages. New: `GET /v1/yunshu/models/{id}/hub`. `YUNSHU_HUB_LOOKUP` turns it off; only public repository names are sent.
- Messages streams mark cut blocks as incomplete when resumption is enabled.
- Messages validates `server_timeout_minutes` and `resumption`, enforces the requested deadline, and reports unavailable resumption at a max-token stop.

- `YUNSHU_BF16_ACTIVATIONS` (off by default, lossy): a checkpoint that stores its norms in fp32 (the converted Fish
  Thinker) runs its activations in bf16. These numbers hold for that model (realtime1-mini-thinker, 4-bit and 8-bit) and were not measured on any other. Gain on an M5 Max: decoding 78 -> 123 tokens/s (4-bit) and 68 -> 104 (8-bit).
  Loss, against an fp32 pass over the original weights: bf16 activations alone cost KL 0.0096 per token (top-1 0.954),
  about what 8-bit weights cost (0.0084, 0.957); 4-bit weights cost 0.096 (0.847).
- Qwen-Image-2.1 and -2.1-Turbo: inpainting with `mask`, image to image with `denoise_strength`, negative prompt and
  guidance (not Turbo), ControlNet-Union, and LoRA / LoKr adapters.
- Chinese answers without stray English words or, in Traditional Chinese, Simplified characters (off by default): `YUNSHU_CHINESE_ENGLISH_PENALTY`, or `chinese_english_penalty` on a request, makes lower-case English word tokens the prompt does not use less likely while the answer is in Chinese prose. Code, math, names, units, tool calls, thinking and schema-constrained replies are untouched, and drafting stays on.

- LM Studio's REST API (`/api/v0/*`, `/api/v1/models`, `/api/v1/chat`) for clients written against it.
- Fill-in-the-middle: `suffix` on `/v1/completions` for models whose tokenizer declares it.
- Codex's remote compaction (a `compaction_trigger` item) is answered with one compaction item.
- Console: live conversation, started from the chat's or the agent's message box, hands-free or while a key is held, with captions, camera and screen, and work handed to the background; its choices are in **Settings → Live conversation**.
- Console: Qwen Code and Gemini CLI beside opencode, Codex, Claude Code and pi. Each writes and runs only after you allow it; a project's own settings cannot allow anything. The engine's tools can be lent to an agent for a session.
- Console: `@` names a tool, a skill, a note or a file in the message box; sound and video can be attached; an answer can be translated, read aloud, kept as a note or taken to another page; your own message can be copied or gone back to; search finds words inside chats.
- Console: pages for projects, groups of models that talk together, notes, and all works.
- Downloads can be paused, resumed and moved to the front, in the console and through the API.
- The Playground takes sampling parameters, and the console works on a phone-sized screen.
- Cancel a request from the console's overview.
- A guided first run: with no model on disk, `yunshu setup` offers the tested starter models that fit this Mac by number, the recommended one as the default; `yunshu model starters` marks it and judges by the engine's memory plan, and `GET /v1/yunshu/starters` serves the console.

- Whether a model fits is said before it is downloaded: `yunshu pull` prints the size, the free disk and the verdict of the engine's own memory plan, and stops for a model that cannot run (`--force` downloads it anyway). `yunshu doctor -m <repo>` does the same for a model that is not on disk, and `GET /v1/yunshu/downloads/fit?repo=` serves it to the console.

- Request classes: mark an API key as background on the Keys page, or send `X-Yunshu-Class: background`, and its requests run only while nobody interactive is being served, on any model. If a conversation needs their memory, they give it up and start again. When requests wait at the same time, Claude Code's main conversation starts before its subagents.
- An alarm for a drafter that stops being accepted: when the share of accepted draft tokens falls to half of what it usually is for that model (the baseline is kept across restarts), `/v1/yunshu/status` lists it under `drafter_alarms`, the console records an alert and `yunshu status` says it.

- A guide for HTTPS on the home network (`/docs/guides/https`): Tailscale serve or Caddy in front of the console, the forwarded headers that are trusted, and what a remote browser needs.

- The SSD prefix cache writes less: a conversation is rewritten only after it grew by 8192 tokens, or when it leaves RAM or the server stops (estimated from a replay of logged writes: about half the bytes; a kill re-prefills at most 8191 tokens, under 3 s at 3000 tokens/s). `yunshu cache status` and `/metrics` report the bytes written per day.
- A conversation RAM had to give up, or cannot hold, comes back without a long wait: what may stay unwritten is bounded by 0.25 s of the model's own prefill (or by the time the write itself takes), not by 8192 tokens, about 9 s on Qwen3.8-27B.

- Playground: edit a sent prompt and resend it, switch between regenerated replies and edited prompts with a "2 / 3" control, paste or drop an image or document onto the composer, and press Up Arrow in an empty composer to edit the last prompt. Built in YunUI (`AgentChat` `edit` / `versions`, `ChatComposer` `onFiles` / `onEditLast`). The history library searches, renames and exports a conversation to Markdown or JSON, and a saved conversation keeps its versions. One prompt carries up to eight images and documents (paste, drop or pick several), and the shortcuts sheet (`?`) lists the Playground's editing keys.
- Console Agent page: coding agents run against this engine, limited to the folders in `YUNSHU_AGENT_ROOTS`.
- Realtime voice: semantic turn detection with barge-in, backchannels that do not interrupt a reply, and a reply held ready while the turn ends. Fish weights are never bundled; the licence notice is shown when a Fish model is loaded.
- Model and provider icons are fetched by the engine when the console has no artwork (`YUNSHU_ICON_LOOKUP`, on by default).
- Console: evaluations (create and run from JSON files, see failed items) on the verification page, and chats stored with `store: true` in the Playground history, to resume or delete.
- Console: a load or unload dialog lists the requests it would cut short and offers to wait for them or stop them; the Playground keeps generation settings per model; the request list marks background requests and says why one is queued.
- Console: Diagnostics shows long waits, slower paths and memory lent to outside jobs, and a row with a problem links to where it is put right; a new admin key is used with one click; a console run from source says when its build is stale; download history survives a restart.
- The request timeline shows media preparation and the decode up to the last token.
- `YUNSHU_REPEAT_STOP_TOKENS` (off by default) ends a reply that keeps repeating one block, with `x_yunshu.stopped_by: repeat`.
- `/v1/images/edits` takes `mask` for Z-Image: the transparent areas are painted anew, the rest is kept.
- Picture LoRAs in PEFT / diffusers key names and LyCORIS LoKr files are read.
- Tool call names and arguments stream while the model is writing them, in Chat Completions, Responses and Messages. A call that is cut off is never run.
- FLUX.2-klein-4B (generation and instruction edits) and SeedVR2-3B (upscaling) on the image routes, with the `imagegen` extra.
- A picture model can be made smaller while it loads (`YUNSHU_IMAGE_QUANTIZE`), and a picture can carry the settings it was made with (`embed_metadata`, `YUNSHU_IMAGE_METADATA`). Both only when asked for.
- MiniCPM5-2B (text) and MiniCPM-V 4.6 / 4.7 (pictures, several pictures, documents, video), with tool calls and thinking.
- BGE-M3 sparse scores and ColBERT vectors at `/pooling`, in vLLM's task format.
- Realtime voice: Fish Audio's Realtime1-Mini-Thinker and Drama-3 (you supply the checkpoints), saved voices over the Realtime socket and `/v1/audio/speech`, and, opt-in (`YUNSHU_REALTIME_AUDIO_INPUT=direct`), a chat model that hears the audio itself instead of a transcript.
- Yunshu's own MCP server speaks the current protocol versions, and a client can wait for work that takes minutes instead of polling.
- MiniCPM-o 5.5 live talk on `/v1/realtime`: it listens while it speaks, can be interrupted by voice, takes camera or screen pictures and uses tools meanwhile. Chinese and English; no WebRTC, no voice of your own, no echo cancellation yet.
- While a request is being generated, the Mac does not idle-sleep (`YUNSHU_PREVENT_SLEEP`, on by default).

### Changed

- A request with `X-Yunshu-Class: background` waits out a maintenance pause and no longer counts as somebody waiting.
- The first answer after a pause comes as fast as in the middle of a conversation: 0.07 s to the first token of Qwen4-35B after 45 s of rest on an M5 Max, 0.43 to 0.55 s before. The model stays ready in memory while the Mac has room for it, and lets go as soon as memory is needed.
- A compaction, a tool run or a queue wait no longer leaves a server-tool stream silent: `response.in_progress` (Responses) or `ping` events (Messages) are sent while it waits.
- Requests with `temperature` above 0 also draft from text that repeats in the prompt: +17.5 % decode speed on edits of existing text, with the same output distribution.
- Qwen4: the expert router is computed in 32-bit floating point, which brings the output closer to the reference (mean KL divergence 23 to 41 % lower, first token about 0.5 % slower).
- `count_tokens` counts pictures at what they cost the model.
- A maintenance pause holds a batch instead of failing its remaining lines, and a paused server never asks a client to wait more than 60 s.
- Loading a Qwen3.5 model no longer waits for the MTP-against-plain speed measurement. The load uses the last verdict (or the checkpoint head), and the measurement runs while the server is idle, giving way to any request. `/v1/yunshu/status` shows each model's drafting mode and whether it is measured.
- Streamed Chatterbox Turbo now sends whole segments: its first audio comes later, and chunks from different renderings are no longer joined.
- A maintenance pause now ends by itself after `max_s` (default 4 h, at most 24 h; post it again to renew) and survives a server restart. A script that pauses for longer must pass `max_s` or renew.
- `yunshu launch codex` / `opencode` configure the tool for that launch only (`-c` overrides, `OPENCODE_CONFIG_CONTENT`); `launch pi` adds only its provider entry and leaves Pi's default provider and model alone.
- Requests that arrive together with the same long prefix (parallel agents) now wait for the first one's prefix-cache checkpoint on every model with a prefix cache, instead of each prefilling it again. Before, this needed split-invariant prefill and never happened on Qwen4.

- Docs: the README, Console guide, Agent guide and Web search guide cover the Playground (sources, versions, edit and resend, several files, history search and export, shortcuts), the Agent page, and free-first web search with the daily limit on paid providers, with new screenshots.
- `rope_scaling` now applies to stablelm, phi, starcoder2, gemma and cohere checkpoints.
- A compaction asks for its summary as the conversation's own next turn when it can, so the conversation is read from the prefix cache instead of being prefilled again.
- The first-token figure on Overview and Requests is one median over the text requests the console holds, with the count and the start time; background requests and internal probes are not counted.
- A picture, a video or an audio clip is keyed at its own place in the prefix cache, on models where the engine can show that this is safe: a new one later in a conversation no longer makes the whole conversation be read again, and an earlier one is not encoded twice.
- Video is sampled over its whole length, and the model is told when each frame was.
- Speech recognition with Cohere Transcribe is 1.4 to 2 times as fast, word for word the same.
- Requests with `temperature` above 0 on models without a drafter also draft from text that repeats in the prompt, as greedy ones do.

### Fixed

- Settings say how a skill is used: type `@` in a chat and pick it. They had said that the model takes it by itself, and named `/`.
- Hardening: the socket file of `yunshu serve --uds` can be opened by the account that runs the server only.
- Opencode's saved permission for project edits recognizes the path in its approval request; an edit outside the project or in its settings still asks, even when the call also lists an ordinary project file.
- Agent approvals keep each changed file under its own name, and keep changed lines beginning with `++ ` or `-- `; those lines were mistaken for diff headers and disappeared from the preview.
- A reply with more than 200 source sites no longer keeps fetching their icons in a loop as the icon cache fills.
- In Safari no letter is lost any more while the page follows the engine: about one in a hundred was, when a letter and news of the engine came in the same instant.
- A message waiting for one agent session is sent to that session only, not to another one opened meanwhile, and Stop works while a session is being started.
- Stop in a group, and cancelling a film right after it was ordered, stop the work in the engine too. A film that was stopped or deleted does not come back.
- A text model asked to answer in speech is refused and leaves the voice of the other models alone; a spoken answer with web search is refused instead of coming back silent; a loaded upscaler no longer hides a loaded picture model.
- The console sees an engine that comes back after an outage. When the feed was there before the next question, the page went on saying offline until it was reloaded.
- A page the search tool opened is shown with its address, not as a search for nothing.
- `yunshu service restart` brings a login service that an older version installed up to date and keeps its options: after `brew upgrade` it named a Python that was gone, and it cut a stop short.
- `yunshu service install` takes the host from the settings file when `--host` is not given.
- A live talk waits up to five seconds for memory that another program holds for a moment, where it ended at once.
- A picture model whose download was interrupted is no longer taken for complete.
- The decode speed and the time to the first token of a reply made in several rounds (a search between them) count every round; they were those of the last one.
- `reasoning_effort` switches thinking on for a model that has a switch and no efforts.
- After the first API key of a server started without a token, the console on the same Mac goes on working; its chats were refused.
- An API key works from the moment it is made; for up to a second a running server refused it.
- After the first API key exists, a refused `yunshu` command says how to give the key instead of the bare HTTP error.
- Fish Omni speech-to-text works on a fresh install again (mlx-audio 0.6.13 or later is required), and Qwen-Image-2.1 takes `enhance_prompt` for text-to-image (mflux 0.25.0, which `yunshu install imagegen` now adds).
- A model that is both in the models directory and in the Hugging Face cache is listed once. It could disappear from `yunshu model list`, hidden as a copy of itself.
- A fetched web page starts with what it is about: menus, navigation and side columns are left out when the page marks them, so a model no longer reads thousands of tokens of links first (on a Wikipedia article the text began at character 20,000, now at 4,000).
- `/v1/omni/speech/stream` takes `repetition_penalty`, `frequency_penalty`, `presence_penalty` and `logit_bias`, and refuses a field it does not have (`stop`, `response_format`, ...) instead of dropping it.
- A speech request with a `seed` gives the same audio also when other work runs between two of its steps (before, a second synthesis moved the random state it drew from).
- `tool_choice` naming a server tool was answered as `auto`: an MCP tool (`{"type": "mcp", ...}`) in Responses, and in `allowed_tools` the hosted and MCP entries. The named tool, or one of the named server's tools, is now called; a choice of a tool the request does not offer is a 400.
- Speech and picture models in the Hugging Face cache: Kokoro loads from it (it answered 500: the family was guessed from the snapshot folder's commit hash), picture folders saved by mflux (Z-Image) are listed, both can be registered from the console, and a Whisper checkpoint without a processor takes the base model's or fails to load with the reason instead of answering every transcription with 400.
- The built-in `image_generation` tool could not change a picture: asked to, it drew an unrelated one and the model said it was done. It now changes the conversation's latest picture (`action`, `input_image_mask`; a model that only redraws says so to the chat model), loads a picture model when none is loaded, stops drawing when the request is cancelled, and a failed call carries the reason in `x_yunshu.error`.
- Our MCP server (`/v1/mcp`) draws and speaks without a model loaded beforehand, and has three new tools: `edit_image`, `transcribe_audio` and `read_image_text`.
- Realtime sessions take a speech model (`x_yunshu_speech_model`) and that model's own voices (`af_heart` was refused), and say in `session.updated` whether the answering model hears the call itself and can talk full duplex.
- A model that cannot load for want of a package says which and how to install it on every route that loads it: `/v1/models/load` answered 500 "Model loading failed", and chat only pointed at the log.
- The docs sidebar brings the open page into view; on a phone and a short window it could sit below the fold.
- A transcription model without its tokenizer or processor files no longer loads and then answers nothing: the load fails and says what is missing. A file that can be fetched is fetched while loading, not on the GPU thread.
- Picture models with no halfway decoder (FLUX.2 klein and others) no longer refuse streaming: `stream: true` on generations and edits, and the progress stream, answer with the finished picture; `partial_images` above 0 is accepted and none are sent.
- A video sent to Responses (`input_video`) was left out and the model answered without it. It now reaches the model, as `input_video`, `video_url` or `video`, in Responses and Chat Completions. A content part of a type nothing reads is now a 400 that names it, in both, instead of being dropped. Histories with earlier thinking (`thinking`, `reasoning`, `reasoning_text`, `reasoning_content`) or Anthropic-style `tool_use` / `tool_result` parts are read as the reasoning, tool calls and tool results they mean.
- A Gemini or Ollama stream whose client has gone away stops and releases what it held at once, not when Python later collects it.
- A tool call the model stops writing half way, without any limit being reached, is no longer sent with made-up arguments: cut after the name it arrived as `{}`, and a number cut short (`600` as `6`) arrived as written so far. Calls whose arguments are complete are delivered as before, also when the reply then stops inside a further call: what is left of that one is never run. An answer that is JSON naming no declared tool stays an answer.
- An agent turn that ended in a text answer lost its thinking when the client sent the conversation back without it (most OpenAI-compatible clients do): the model saw an empty think block where it had thought, and the prompt no longer matched what was generated. In conversations with tools the closing answer now gets its thinking back like the tool calls already did, on Chat, Messages and Responses.
- Unloading a Qwen3.5 or Qwen3.8 model gives all of its memory back. In 0.1.9 about 14 GB of Qwen3.8-27B and 4 GB of Qwen3.5-9B stayed in memory with MTP drafting until the server was restarted.
- Fish Audio's Realtime1 turn detector (published or converted) is a part of the realtime session that hears the call, not a chat model.
- A message with a picture, video or sound reaches the chat template with its text parts as they were sent, as the model maker's own processor does: the engine no longer joins neighbouring parts or adds a space after the medium.
- A console updated while it runs no longer tells the new page that a newer version exists.
- A turn that follows its own reply no longer reads a checkpoint of the conversation from the SSD first and then throws it away: the held reply reaches farther (about 250 ms of a turn a few seconds after the last at 150K tokens).
- A chat that arrives while a background request (a worker agent, a batch) is at work no longer waits for that turn: on the packed Qwen3.5 layer the background turn reads its prompt in short steps and looks for it between them (9B at 200K tokens: median first token 196 ms before, about 100 ms now), and does not start a new one within 1.5 seconds of the last chat (`YUNSHU_BACKGROUND_LINGER_S`). `queue_wait_ms` now includes the wait for the GPU thread before the request could be submitted. A job outside the server is stopped when a request is counted, not up to two seconds later.
- A prefix cache on the SSD is no longer shared between two values of `YUNSHU_QUANT_CONFIG` (weights quantized in memory), nor between two shares of the ANE feed-forward split.
- Voice cloning: a relative `ref_audio` path names a file under `YUNSHU_MEDIA_DIR` only; it was opened below the directory the server runs in. A recording that cannot be decoded leaves no temporary file, and a long one no longer stops the server while it is read.
- A long conversation with a picture no longer holds the server before each reply: its prompt was read once for every stored turn (2.4 s seen).
- Whisper: a 30-second window whose decode fails the repetition or confidence check at every temperature now comes back with the best of those tries instead of the last one, the least likely and usually the longest sample of the ladder (as faster-whisper and whisper.cpp do). A window that passes at any temperature is answered exactly as before.
- The picture routes refuse a field they do not read with a `400` that names it; before, a picture was drawn without it (`strength` looked applied). `strength` is read as `denoise_strength`.
- Qwen4: a load no longer fails with "There is no Stream(cpu, 0) in current thread" when memory became free between reading the files and building the model.
- gpt-oss: the answer no longer carries the channel markers, the analysis channel arrives as reasoning, and a second turn that sends the reply back works instead of answering 500.
- A forced tool call (`tool_choice` `required` or a named tool, also with server web search) failed now and then with speculative decoding on,
  after the call was already complete: about one request in six on a small Qwen3.5.
- A batch cancelled right after it was created could run every line and end `completed`; the cancel is now kept.
- The engine holds less memory at rest: 0.8 to 0.9 GiB less on an M5 Max after answers and pictures, 0.15 to 0.4 GiB less right after a load. macOS keeps large blocks a program has freed and counts them for it; the engine now gives them back when it is idle and after a model loads or unloads. Speed is unchanged.
- `yunshu console --engine auto` no longer follows an engine that a test job started with a cleaned environment; it asked for an admin key there and refused the right one.
- Picture to picture and inpaint: `denoise_strength` is no longer rounded to the step grid, and every requested step
  runs (ComfyUI's mapping). The same request gives a different picture than before.
- `yunshu-verify`: a run that measured nothing (every cell, stage or pair not applicable, waived or absent) is no longer a PASS. `run`, `gpu`, `gate`, `release`, `m3sweep` and `quality`'s teacher check end as NOTHING MEASURED (or N/A / INCONCLUSIVE) with a failing exit code, and their summaries say how many parts ran, were N/A and were skipped.
- Granite vision: a plain text message was rendered behind the chat template's own indentation; it now renders as the processors render it, the same as beside a picture.
- SmolVLM and other models whose chat template writes only list content (Idefics3) were given an empty question: every
  request rendered to the same few tokens. They get the message's text now.
- Other replies keep coming while a request with a large picture is read: for a picture of 20 MB the longest stop was 75 to 160 ms (chat completions, Messages, Responses), and is now about 10 ms.
- `X-Yunshu-Cache-Store: off` with Responses: the `instructions` and tool definitions are gone from memory with the reply; they could stay for up to a minute.
- A request with a large picture no longer stops all other replies while it arrives: the server wrote out and hashed the whole conversation twice for a cache nobody read, about half a second for a picture of 20 MB (0.1.1 to 0.1.9).
- That cache also kept the text of up to 128 to 256 past requests, and the pictures sent as base64 to chat completions and Responses, until the model was unloaded: 26 MB for each request with a picture of 20 MB (0.1.1 to 0.1.9).
- Qwen4: a short conversation answered at the same time as a long one (drafts on, the default) recorded part of its attention index twice, and if that same answer then grew past about 2,000 tokens it could read the wrong parts of its own text (the next turn starts from a clean state; we saw no damaged answer in our runs). In versions since 2026-12-07. Stored conversations with such an index are recognised and read once more by themselves; nothing has to be cleared by hand.
- The body of the last request, pictures included, no longer stays in memory after its reply until the next request comes (up to 32 MB; 26 MB for a picture of 20 MB).
- Qwen3.5 and Qwen3.8-27B (0.1.1 to 0.1.9): when the GPU failed, or the engine hit an error, just as a request that had read its prompt began to decode, the next request could be answered from the failed one's state, wrongly and without an error. The engine now clears that state. Rare: it needs a failure in the few milliseconds of that move.
- `X-Yunshu-Cache-Store: off` keeps nothing of the request. Only the prefix cache honoured it: the tokenized and rendered prompt, the end of the prompt, encoded images and audio, tool calls and results, searched and fetched pages, and a reply whose client had left stayed in memory. Earlier requests' entries are not touched either.
- Qwen4 and Flash-Next: a prompt sent twice no longer repeats the numbers of its first run. If that run came from a partly cached prompt, its odds for the first answer token stuck for as long as the prompt was repeated. A repeat takes about 55 ms longer and up to 768 MB stay free.
- A prefix-cache checkpoint whose copy failed on the GPU (a timeout, memory ran out) no longer leaves older checkpoints of the same conversation pointing at data that was never written; a later request that restored one was answered wrongly, without an error. If you used 0.1.4 to 0.1.9 and the log has `APC deferred checkpoint flush failed`, `deferred decode-cache store failed` or `APC checkpoint store failed`, or if the log does not reach back to the first use of those versions, clear the cache once, the SSD part too: Clear on the console's cache page, or `curl -X POST http://127.0.0.1:8000/v1/yunshu/cache/tiers/clear -H "Authorization: Bearer <admin key>"`. Each conversation is then read once from the start.
- A picture no longer leaves tens of GB of MLX buffer cache in the process: the cache is bounded and emptied between
  steps, and each picture's peak memory is logged.
- An unload whose request is cancelled while the engine stops (its client left) goes on to its end. Before, the model counted as not loaded while its weights stayed in memory, until it was loaded again or the server restarted.
- Small Qwen3.5 checkpoints whose draft head stores fp32 norms (0.8B, 2B, 9B 4-bit) no longer copy the whole output layer for every drafted token: one short request on the 2B took 15.4 GiB extra and could run a 36 GB Mac out of memory, now 0.1 GiB. Stored conversations of these models are read once more after the update.
- A long conversation no longer keeps a copy of its cache for every turn (20 turns to 171K tokens: 82 GB before, 43 GB after).
- Two long conversations taking turns no longer lose each other's only SSD checkpoint.
- Under memory pressure the same memory is no longer freed again and again while it is still being written to disk.
- A structured-output reply that runs into a dead end of its grammar sends the text accepted so far and ends that request only; one request's failure no longer ends the others.
- The MLX int8 setting (`YUNSHU_MLX_INT8_QMM`) is honoured when a speech or embedding model is loaded first.
- A voice sample sent as base64 is read as audio (cloning from an uploaded sample failed), and an interrupted voice reply stops at once.
- Configured MCP servers connect in the background and are tried again when they were not there; the status shows every server with its state and reason, and one wrong entry no longer hides the others. New keys: `env`, `allowed_tools`, `timeout`; an entry with only a `url` is an HTTP server.
- Remote MCP servers that need a sign-in (OAuth): `yunshu mcp add`, `login`, `status`, `logout` and `remove`. Any server that follows the MCP authorization specification works; the token is kept in a private file and renewed. Servers in `~/.yunshu/mcp.json` are read without a setting. Signing in works from another machine too: the link opens on any device, and its last address is pasted into the terminal, or handed over by `--link` and `--finish`.
- MCP over HTTP follows the server's protocol version (`2024-11-05` to `2025-11-25`, and `2026-07-28` without a session), opens a forgotten session again and looks a dead address up again. A tool call whose result is lost is reported as unknown, never sent twice.
- A crashed stdio MCP server is started again by the next call, and agent processes no longer keep running after the console stops.
- A chat template that never finishes rendering is stopped after 30 s.
- A voice turn is checked against the API key before it is transcribed.
- `yunshu` commands fail when a streamed answer ends without its end marker.
- Granite vision keeps its image features across prefill chunks.
- `yunshu service install --force`, `stop` and `uninstall` wait until launchd has let the old job go. An upgrade over a busy service could end with no service, because the new job was loaded while the old one was still draining.
- `speed` now works on Qwen3-TTS (the audio is resampled).
- Drafters, encoders, bare VAEs and depth estimators are listed with the kind `drafter` or `encoder` instead of `chat`, `vlm` or `image`, so pickers no longer offer them for a job they cannot do.
- Messages with server tools: a citation is sent as soon as its mark closes, not at the end of the block. Responses: a stored thought that preceded a function call is replayed with that call.
- A chat request with only system messages is answered; `size: "auto"`, transcription stream events and replies on the old MCP SSE transport behave like the reference API, and stream or format fields a route cannot honour are refused with an error.
- A MiniMax-M3 tool call whose value contains the format's own element mark is dropped instead of running shortened or reshaped.
- Long conversations with pictures are compacted again (the compaction was skipped): the summary request carries the picture, the newest one stays in the prompt after a compaction, and pictures and PDFs count towards the trigger at what they cost the model.
- `yunshu tune spec` no longer waits half an hour when an auth token is configured, and refuses to load a second copy of the model into memory that cannot hold it (`--force` to try anyway).
- `yunshu bench latency` / `throughput` send a new prompt each time (they repeated one, so they measured the prefix cache) after an unmeasured warm-up, and pick a model the server has. `bench memory` shows the server's memory, not the command's own; `diagnose gpu` no longer prints it.
- `yunshu service restart` restarts the console as well as the engine (`--engine-only` for the old behaviour), so an upgrade reaches both; a Homebrew install's agents name the interpreter by its `opt` link, which survives `brew upgrade`.
- `yunshu status` no longer says "Healthy" when the server would not tell it its state.
- `complete`, `embed`, `rerank`, `transcribe`, `speak`, `ocr`, `image*`, `classify`, `score` and the tokenizer commands use a model the server has for the task when `--model` is not given (they sent `local` or one image checkpoint), and `speak` no longer sends a voice of its own.
- `yunshu serve --workers N` (N other than 1) is refused: each worker loaded its own model. Error hints name commands that exist and install commands that work for the installed package.
- Two hosted MCP servers whose label and tool names spell the same function name (`a` + `b__c`, `a__b` + `c`) now get two different names, so a call runs the tool the model asked for.
- Prompt cache with Claude Code: a tool call it sends back with its keys reordered, `replace_all: false` added to `Edit`, or trailing blanks stripped from the text of a file tool is rendered as the model wrote it, so the reply is no longer prefilled again from that call on. The model then reads trailing blanks that are not in the file, so a later edit that quotes them may not match.
- `yunshu eval` no longer reports the 5 to 20 bundled questions per set as MMLU / GSM8K / HumanEval accuracy: it is a smoke check that prints correct / total. `--quick` (which changed nothing) is gone and `eval all` honors `--sample 0`.
- `yunshu config set` no longer prints a secret value.
- `yunshu chat` keeps the conversation when the connection drops mid-answer or `/save` cannot write, and `chat` / `complete` say when the answer stopped at the token limit. Thinking off is now sent to the server, so a model whose template thinks by default stops thinking.
- `yunshu status` reads `/v1/yunshu/status` (the debug routes it used are off by default), says when serving is paused instead of "Healthy", and says when the server refuses the key; `top` and the status line show the pause too.
- `yunshu launch` and the other clients send the key from `YUNSHU_API_KEY` (or, to a server on this Mac, `YUNSHU_AUTH_TOKEN`), pick the loaded chat model when none is named, and pass the server's address on as given (`https`, proxy path, IPv6). A project's Claude Code status line is kept, and `launch pi --dry-run` prints the entry.
- A config file that is not valid TOML: every `yunshu` command now says so in one line and exits 2 instead of printing a traceback, and a running server keeps the settings it has instead of failing a request while the file is being edited.
- Stopping the server: the whole stop has one bound and the service definition allows for it (run `yunshu service install` again on an existing installation; `service status` and `doctor` say so); replies still running get a retryable 503; downloads and tuning jobs no longer keep the process alive or outlive it.
- A request whose prompt was already almost entirely cached no longer waits in the queue as if it needed memory for all of it.
- The next turn of a long conversation hits its previous turn instead of an old checkpoint.
- Stalls of 2 to 3 s when a request was admitted or released are gone.
- A request could hang for good and keep a CPU core busy: when two prompts prefilled in the same step and the second had fewer than 64 tokens of the step's budget left, its prefill was cut past the end of its own prompt (Flash-Next, Qwen4 and the generic layer).
- `YUNSHU_SHARED_PREFIX` is removed: sharing a restored prefix between concurrent rows lowered each row's decode speed by 35 to 50% without lowering the peak memory.
- Requests with different `cache_salt` values share no prefix-cache entry (the field of vLLM; Chat Completions, Completions, Responses, Messages).
- A setting that changes the cached numbers (in-memory quantization, int8 prefill, a lossy warm tier) gets its own cache namespace.
- A cancelled prefill keeps what it already forwarded, so a retry of the prompt resumes from the last finished boundary.
- Damaged files of the SSD prefix cache are found when they are read ahead of a restore: shared chunks by their name, and the checkpoint file of a long conversation by a hash written with it. Not checked: files written before this version, checkpoints under 32768 tokens, restores of less than 64 MiB, a read-ahead that runs out of time, and `YUNSHU_APC_DISK_PREFETCH` off. The first restore after a restart waits for the hashing (about 1.3 s for 10 GiB).
- The first long cache lookup after a restart no longer stops the engine for about 2.4 s.
- A paused or cleanly shut down server keeps its SSD prefix cache.
- Qwen4 MTP drafting uses the fast expert kernels again; decode gaps of 400 to 700 ms with no event are gone.
- A client that stops reading is disconnected after `YUNSHU_STREAM_STALL_S` (60 s) and frees its slot; a failed step ends every affected request with an error.
- A stream that fails after the response has started ends with the protocol's error object instead of a cut connection.
- Yunmo-Next replies no longer leak channel markers into the answer, and `reasoning_effort` reaches the prompt.
- `yunshu launch claude` no longer switches Claude Code's automatic compaction off: a long session compacts below the served model's window instead of growing until the server refuses it. `launch pi` tells Pi the model's context window, output limit, reasoning and vision support.
- `yunshu service install` no longer reports success for a service that cannot run: it saves the shell's `YUNSHU_*` settings (never secrets or ones that lower protection) to the config file, refuses an open network bind or a busy port, and waits for the engine to answer.
- `yunshu transcribe` and `ocr` print the text (they printed an empty line); `complete`, `detokenize` and `rerank` print model text as it is, square brackets included.
- `yunshu launch --dry-run` no longer prints the API key.
- `yunshu launch` no longer rewrites other tools' config files: a file that failed to parse could be replaced with only Yunshu's keys, and a Codex section following `[model_providers.yunshu]` could be dropped. Pi's `models.json` is edited in place (comments kept, atomic, one backup, 0600 when it holds a key).
- `yunshu service --instance dev-*` has its own console label and plist; installing, stopping or removing it no longer touches the main console service.
- Prompt cache: a system or developer message that arrives after a user or assistant turn (Claude Code's reminders, for example) stays where the client put it instead of moving into the system prompt, so the conversation is no longer prefilled again. After a user turn the model reads it as a `<system-reminder>` block at the end of that turn, after an assistant turn as a `[System note]` user turn. After tool results it is placed as before (its own turn when the model answers next, else the system prompt). Chat, Responses, Messages and `count_tokens` share the rule, and `previous_response_id` chains keep developer items of earlier inputs.
- A structured-output or `logprobs` request for a model that does not advertise it, and a generation route pointed at an OCR, speech or image engine, answer 400 with the reason.
- Cached prompt tokens now reach the totals and `/metrics`, so the console's cached total no longer stays at 0.
- A drafting request whose processor fails ends that request only.
- A picture generation stops when its client leaves, a failed image stream says so, and a picture sent over Realtime reaches a vision model.
- Native speech-to-speech works with a model loaded on demand, not only a pinned one; video encoding no longer blocks chat.
- An audio codec (SNAC) is no longer listed as a chat model; agent tools are found with the login shell's `PATH`; a token set after the console started is used without a restart.
- LoRA and ControlNet files are looked for in the models directory and beside the model, not in a `models` folder under the working directory.
- A chat that starts while a 1024 px Z-Image picture is drawn gets its first token in 1.0 s at the worst (2.1 s before) and stops for 0.7 s at most (1.4 s before); such a picture takes 6.1 s instead of 5.6 s.
- A chat beside a 2048 px picture keeps answering. Longest stop on an idle M5 Max: 0.7 s beside Qwen-Image-2.1-Turbo (10 s before; the picture takes 93 s), 1.6 s beside Z-Image-Turbo (42 s). A Qwen picture takes about 29 GB at its peak instead of 98 GB: steps pause between transformer blocks and the VAE decodes in parts, without changing the picture.
- Z-Image ControlNet keeps the scene of the prompt at the strengths the model card names: the hints of the branch's refiner blocks now reach the main transformer too, as in the original; before, the background went flat grey. `control_scale` defaults to 0.9.
- A LoRA that is not found or does not fit the model is a `400` with the reason (the picture was made without it); `negative_prompt` and `guidance_scale` are refused by a model without guidance (they were ignored); a LoRA also applies to ControlNet pictures.
- A tool call the engine cannot read is returned as text, and the readable calls beside it are kept.
- Reasoning is told apart from the answer by what the prompt and the model's markers say, not by the model family's name.
- A forced tool call on Gemma 4 works with untyped, multi-typed and `$ref` parameters, and its system message keeps its own turn.
- A sentence embedding model is pooled as its checkpoint declares, or refused with the reason; a model that takes one picture sees the newest one.
- With several models loaded, a model's own kernel choices no longer change how another model answers.
- Speech models read text in the right language, and a missing text package is named instead of a bare 500.
- Realtime voice sessions: a full context window keeps answering, speech during a reply that is not interrupted is answered next, an interrupted reply is remembered only as far as it was played, and a tool call is not lost to a barge-in.
- Stored conversations and batches: a half-written line no longer hides what was written after it, and finished batch answers are kept when the file store refuses the result.
- The SSD cache gives its own files back when free space runs low, touches only folders it has marked, and the RAM cache gives entries back when the Mac is short of memory.

### Security

- Text and base64 pictures of finished requests no longer stay in the server's memory. In 0.1.1 to 0.1.9 up to 256 entries stayed until the model was unloaded, also with `X-Yunshu-Cache-Store: off`. They were never written to disk and no answer used them.
- The new icon fetcher only reaches public https addresses and accepts image types only (never SVG).

[Full changelog: v0.1.9...v0.2.0](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.9...v0.2.0)

## [0.1.9] - 2026-12-17

Changes on main after 0.1.8, in the `yunshu` package on PyPI. Every API can now search the web, read documents and run
server tools with no setup; video (MiniMax H3), Qwen-Image-2.1 and three speech-to-text families are served; speech,
OCR, embeddings and image generation run beside the chat model without freezing it; long conversations keep their
SSD prefix cache and restore it faster; and Qwen4 prefill is 11-12% faster with identical output.

**Not in this release:** the dependency upgrade to MLX main 9898e9925 and mlx-vlm 0.8.4. Measured on its own venv it
raised Qwen4 prefill KL divergence against the fp32 reference from 0.0183 to 0.0235 (top-1 agreement -0.7 points;
decode unchanged), so 0.1.9 keeps MLX 14dc9c673 and mlx-vlm 0.8.1 until the cause is found.

**Known gaps (release gate, maintainer's decision 2026-12-17):** Gemma 4 E2B decodes 3.4% below stock mlx-vlm on the
gate's speed rows (geomean 0.966, the floor is 0.97; 0.1.8 measured 0.964). The Flash-Next row against stock mlx-vlm
did not run: the stock reference returned empty replies and the harness recorded zeros instead of failing; Yunshu's
own Flash-Next server matched its in-process engine (geomean 0.989); the stock run failed because the harness's
default port (18999) was taken by another local process. On Qwen3.8-27B with DFlash2, two of ten long-context items
differ between speculation on and off (logprob deltas 0.064 and 0.006); the same items match 0.1.8 exactly, and since
2026-12-05 the quality gate, not bit identity, is the release criterion. All three are fixed after this release.

### Highlights
- **MiniMax H3 text-to-video with audio on `POST /v1/videos`.** The output is an MP4. On an M5 Max, a 512x288, 56-frame,
  20-step clip takes 51 s end to end, against 95 s for the reference implementation. SSD block streaming keeps the
  transformer's peak near 27 GiB and gives the same output as keeping it resident. The 6-step Turbo option does not match
  the reference yet.
- **Qwen-Image-2.1 for images.** Text-to-image, edits with up to 10 reference images, and transparent PNG output
  (`background: transparent`) on the existing image routes. The weights are under the non-commercial Qwen Research License.
- **One speech-to-text path.** Whisper, Qwen3-ASR and Cohere Transcribe (2B and the 450M Nano) all run through
  `/v1/audio/transcriptions`, one engine step at a time, so a long transcription no longer freezes the chat model; stepped
  and one-shot transcripts match on 1000 test sentences.
- **Speech, OCR, embeddings, reranking and image generation run beside the chat model.** Their work is split into small
  slices between decode rounds. With Qwen4 decoding, an embedding batch used to hold decode for up to 283 ms, and the chat
  stream kept only 8% of its speed. Now the longest pause is 44 ms and the stream keeps 50%.
- **Long conversations keep their SSD prefix cache.** Checkpoints of 32K tokens or more are stored as shared chunks, so a new
  turn writes only its new part. Before, a 536K-token Qwen4 checkpoint (13.9 GB) was rewritten in full on every turn, and a
  48 GiB tier held only three turns of one conversation.
- **Faster Qwen4 speculation and prefill.** DFlash2 picks its draft depth for each batch shape from measured tokens per
  millisecond. Flash-Next's 2-bit and 3-bit experts use the fast decode kernels. The long-context indexer prefill is faster.
  The numbers are in Performance.

### Upgrade notes / breaking changes

- **Removed settings: `YUNSHU_ANE_EMBEDDINGS` and `YUNSHU_ANE_EMBEDDING_MODEL`.** The Core ML embedding path is gone. The
  replacement is `YUNSHU_AUX_PLACEMENT` (for example `embedding=ane`), which runs on the native Neural Engine programs in
  fp16. It is a lossy option and off by default.
- **New defaults.** `YUNSHU_APC_DISK_CHUNKS` is on (set `0` for one file per checkpoint). `YUNSHU_QSA_ZEN_SELECT` is on (set
  it off for the previous fp32 path). `YUNSHU_AUX_SLICE_MS` is 40 ms. `YUNSHU_CONSOLE_DRAIN_TIMEOUT` is 5 s, so the console
  no longer waits indefinitely for open streams on restart. `YUNSHU_QSA_SCORE_BUDGET_MB` (new, 256) bounds the indexer's
  prefill workspace.
- **Unsupported JSON Schema keywords are refused.** `uniqueItems`, `if`/`then`, `dependentRequired` and `not` now return an
  error instead of being ignored. Supported keywords are enforced by constrained decoding on both engines.
- **Seeded Whisper output.** Whisper's sampled temperature fallback now uses the new `seed` form field (default 0). The same
  request returns the same text, which can differ from 0.1.8 when the fallback runs.
- **Console engine credential.** A service installed before this release does not get an engine credential for the console.
  After you upgrade, or after you add API keys to an engine that already has keys, run `yunshu service install --force`. The
  token is written to `~/.yunshu/console-engine-token` (0600), not into the launchd plist.
- **Dependencies.** Cohere Transcribe needs mlx-audio 0.6.10 or newer. Qwen-Image-2.1 needs the optional `imagegen` extra,
  which installs mflux on Yunshu's single MLX build.

### Performance

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | MiniMax H3 text-to-video, 512x288, 56 frames, 20 steps | End-to-end time | 95 s (reference) → 51 s | same-seed run against the reference implementation |
| M5 Max | Qwen-Image-2.1, 1024 px, 40 steps | Time and peak memory, bf16 → q8 (quantized at load) | 68.2 s / 45.8 GB → 51.6 s / 39.1 GB | same machine, same prompt |
| M5 Max | Qwen-Image-2.1 beside a chat stream, 1024 px, 12 steps | Longest stall of the chat stream | 19.0 s → 1.9 s | co-scheduled decode run |
| M5 Max | Qwen4-35B-A3B decoding, 32 embedding chunks alongside | Share of decode speed kept; longest decode gap | 8% → 50%; 283 ms → 44 ms | served run, outputs identical |
| M5 Max | Qwen3-TTS beside Qwen4 decoding | Share of decode speed kept; longest decode gap | 3% → 24%; 1,997 ms → 137 ms | served run, sample-exact audio |
| M5 Max | Qwen4-35B-A3B, 128K cold prefill | TTFT | 35.5 s → 32.9 s | ported QSA block indexer, identical output |
| M5 Max | Qwen4-35B-A3B, 128K cold prefill | TTFT | 33.7 s → 31.4 s | prompt KV reserved up front, no growth copies |
| M5 Max | Qwen4-35B-A3B, 450K-token cold prefill | TTFT | 135 s → 124 s | indexer score buffer as u16 bins, 256 MiB budget |
| M5 Max | Qwen4-35B-A3B, DFlash2 with depth table, 8 concurrent code rows | Aggregate decode | 382 → 391 tok/s (+2.3%) | interleaved A/B against main; quality gate PASS |
| M5 Max | Qwen3.8-Flash-Next oQ2.5e, 2-bit and 3-bit experts | Decode | +6.7% to +8.5% | A/B against the stock gather path; quality gate PASS |
| n/a (synthetic) | Qwen4-class SSD checkpoint, three growing turns at 100-132K | Checkpoint write time per turn | 2564 / 1212 / 670 ms → 1676 / 399 / 297 ms | synthetic 32 KB/token cache, restore bit-exact |
| CPU | Qwen4 agent turn of 171K tokens, prompt re-tokenization | Encode time per turn | 155 ms → 15 ms | real Qwen4 tokenizer, 0 id mismatches in about 1100 prompts |
| M5 Max | gemma-4-e2b, 49K prompt edited at 90% | TTFT | 4.65 s → 1.59 s | restored from a nearest interior prefix point |
| M5 Max | Qwen4-35B-A3B, cold prefill 8K / 32K | TTFT | 1.79 / 7.23 s → 1.59 / 6.36 s (-11% / -12%) | fused counting-sort + grouped-GEMM MoE prefill; identical output, quality gate PASS |
| M5 Max | Qwen4-35B-A3B, long prefix restored from the SSD tier | Cold TTFT gap / warm TTFT | -37 to -52% / -16% | SSD read staged off the MLX thread, no pad copy; restored tokens bit-identical |
| M5 Max | Qwen4-35B-A3B, request arriving 1 s after the previous reply ended | TTFT | 0.516 s → 0.065 s | idle heartbeat no longer raises the wired limit on the MLX thread |

### Added

- **Yunmo-Next 1B Instruct.** Loads through the same serving path, with its chat protocol (`推理強度`, analysis and
  final channels) rendered by the server and stops at `<|return|>`; the release ships no chat template of its own.
- **Claude Code's WebSearch tool is answered by the configured search provider directly,** without a model round.
- **Built-in web search, document input and server tools on every API.** `web_search` works with zero setup, by
  searching Wikipedia in the query's language, wttr.in for weather (the place is geocoded first) and Google News for
  news, alongside any keyed provider (Tavily, Brave, Exa, Serper, Perplexity, Mojeek, Marginalia, SearXNG). It runs on
  Chat Completions (`web_search_options`, with `url_citation` annotations), Responses, Anthropic Messages, Gemini
  (`googleSearch`, `urlContext`, `codeExecution`) and Ollama (`/api/web_search`, `/api/web_fetch`). Replies always
  carry their sources. Chat Completions takes PDF and text `file` parts, and Responses adds `file_search` over
  uploaded files and the `image_generation` tool. The console's Settings > Network lists every search source with
  its live health, key field and a Test button.
- **Console Playground on YunUI's chat interface.** The model picker sits in the composer. Tool calls, reasoning,
  sources and document attachments use YunUI's chat and AI components, and the reply numbers update live while
  streaming. Ask AI in the docs uses the same layout.
- **Maintenance pause: `POST /v1/yunshu/maintenance`.** It unloads every model and refuses inference with 503 and
  `Retry-After` (code `serving_paused`) while the gateway stays up, so `/v1/models`, `/health`, `/metrics` and the console
  keep answering. In-flight requests finish first, and the forced drain timeout still applies. `/health` reports
  `"serving": "paused"`. Resuming reloads the models that were loaded when the pause began.
- **Tools and `response_format` together** on chat completions, Responses, Anthropic Messages and Gemini. With automatic tool
  choice, the reply is either a tool call or JSON that matches the schema. A forced tool choice returns the call. The 400
  error remains only for combinations the grammar cannot express, and its message gives the reason.
- **Cohere Transcribe 2 (2B, 14 languages) and Cohere Transcribe Nano (450M)** on `/v1/audio/transcriptions`, with language
  detection and word timestamps. Whisper large-v3 remains the choice for other languages and for translation.
- **Native Neural Engine placements** through `YUNSHU_AUX_PLACEMENT`: rerankers (bge-reranker-base, bge-reranker-v2-m3,
  Qwen3-Reranker-0.6B), Qwen3-Embedding, and Apple Vision OCR through `ocr=ane` or `ocr=cpu`. All of them are off by default.
- **MiniMax H3 video options:** a Turbo LoRA option and optional SSD block streaming of the transformer weights.

### Changed

- **A client cache TTL is a hint, not an expiry.** A 5-minute `cache_control` TTL no longer deletes a checkpoint. The
  checkpoint stays restorable until the RAM and SSD budgets evict it. Before, an agent that paused past five minutes
  re-prefilled 138-300K tokens from scratch.
- **Quiet speech is no longer skipped.** The silence check skips a clip only when its peak is below -60 dBFS. The old
  per-frame gate dropped quiet real speech. A digitally silent upload still returns empty without loading the model.
- **Image routes take their default step count from the engine:** 4 for Z-Image and 40 for Qwen-Image-2.1. A request that gives
  no step count gets the engine's default.
- **`YUNSHU_DFLASH_POSITIONS` is a stable ceiling** (default 7, the drafter block minus one). The depth actually used is
  chosen automatically for each batch shape.
- **Over-budget SSD handoffs.** Two deep evictions can be queued for the SSD writer at once. A third beyond that bound is
  dropped instead of being written on the request thread. A newer, longer checkpoint of the same conversation covers its reuse.
- **Qwen3.5 fused GDN prefill paths are on for mlx-vlm 0.8.4,** the version production runs. That version is now reviewed,
  so these paths are no longer kept off with a warning at every start.
- **Memory admission counts the QSA indexer arrays** of Qwen4 caches. Long requests were estimated about 12% too small.
- **Stall logging.** The MLX thread's stall detector now compares stacks within one decode step, so routine GPU waits no
  longer count as stalls. When the thread stays on one stack for 2 s outside its idle wait, every thread's stack is logged once.
- **`yunshu launch claude`** sets `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1`, so Claude Code shows Qwen4's 1M
  window for the model id.

### Fixed

- Two requests at the same time both failed with a 500 on Falcon-H1, HunYuan and InternLM3 (one alone worked; also in 0.1.8 and 0.1.9).
- **Image requests to GLM-OCR loaded as a chat model ran without the image.** The processor resolved to a tokenizer
  only. The family's processor is now registered before loading, and a request whose images the processor drops fails
  instead of being answered blind.
- **Quantized checkpoints with odd-row embeddings** loaded those tables as bf16. The quantization check now looks for
  the scales instead of the weight shape.
- **Qwen4 MTP packs in the `language_model.model.mtp.*` layout** loaded without their MTP head.
- **Tool calls.** A tool name emitted with `.` or `/` separators maps to the declared tool it matches; array arguments
  sent as JSON-string fragments are merged back into a list; a reasoning tag after the first think block stays answer text.
- **Streams no longer die on an out-of-vocabulary sampled id,** and a crashed Metal compiler service answers an
  actionable 503 instead of a generic 500.
- **One bad safetensors shard no longer breaks the model scan;** headers are bounded by the file size.
- **A speculative accept walk stops at the row's stop token,** so no tokens past the stop are counted or emitted.
- **Console model menu** scrolls, lists only chat models and tells same-name checkpoints apart. A download that has only
  its config (no weights) is no longer shown as a 0 GB model.
- **Some SSD checkpoints never reached disk.** Owned snapshots of Qwen4 caches failed with "There is no Stream(gpu, N) in
  current thread" (167 failures in the 0.1.8 logs). Their arrays are now evaluated on the calling thread.
- **Checkpoint stores no longer stall the chat.** Before, a store could hold the first token for 2-13 s on 100K-170K-token
  turns, and a 680K-token turn end held the MLX thread for 4-5 s. Writes now go to the SSD writer thread.
- **SSD restores are admitted at their real cost.** Restores were refused for memory they did not need, so 660-690K-token
  agent turns re-prefilled from zero (about 400 s each). The restore now counts only its own bytes.
- **Released SSD headroom.** Handoffs that were already on disk kept their bytes counted as outstanding. The cache then saw
  6 GiB of headroom with 80 GiB free and skipped 246K- and 480K-token restores.
- **Disk budget counts only new chunks** of a checkpoint. It had asked for the whole checkpoint on every store, which refused
  every 360-800K-token checkpoint on a tier with room for the new bytes.
- **Lookups wait for pending SSD writes.** A turn that arrived 0.6 s after its checkpoint was handed to the writer found only an
  older one. The lookup now waits for the write, which takes seconds.
- **Interior prefix points are stored.** Every store under a served request's policy failed with an internal error (38 times
  in one night's production log). Fork points now store, so an edited prompt restores the nearest point instead of prefilling
  from scratch.
- **Cache breakpoints inside images no longer fail the lookup.** A breakpoint off the prefill grid or inside an image span is
  skipped. Before, a Claude Code conversation with an image in its history prefilled cold on every turn (about 140 s).
- **Requests are no longer held for swap that has already settled.** Only swap growth in the last 60 s counts. Before, one
  old burst held requests for up to 357 s.
- **Unloaded models free their memory.** After a model stopped, about 46 GB of Flash-Next weights stayed resident.
- **MTP drafting recovers from a bad cost estimate.** A two-token window had been priced too high while two requests
  overlapped, so MTP drafted nothing for 22 minutes (80 tok/s instead of 130-140). Re-probing now corrects the estimate.
- **Truncated tool calls are not invented.** A JSON tool call cut off after its name was recovered with empty arguments even
  when the tool had required parameters. It is now dropped unless the tool has no required parameters.
- **Image edits.** `/v1/images/edits` returned 500 on engines without a default step count, and step counts could be
  miscounted after a finished generation.
- **Console and service.** `yunshu service install` gives the console an engine credential when the engine has API keys, so the
  model list is no longer empty. The console also exits promptly on SIGTERM with streams open. Before, it ignored the signal
  until launchd killed it.
- **`yunshu launch claude`** reads the model card with the API key when the server has keys. Before, Claude Code assumed a
  131K window and compacted at about 100K.
- **Cache room check uses the configured reserve.** The load-time SSD check now reads `YUNSHU_CACHE_RESERVE_PCT` and
  `YUNSHU_CACHE_RESERVE_GB`, so it agrees with the disk budget that gates writes.
- **Leftover temporary files are swept.** MLX's `*.safetensors.tmp<digits>` files from killed writers (24 GB in one cache) are
  now removed.
- **Long-context prefill.** Cold prefill reserves the QSA cache up front, which removes 630 growth copies on a 128K prompt.
- **Qwen4 agent turns are tokenized once.** A 170K-token turn encodes only the text after the previous turn's last
  end-of-turn marker, instead of re-encoding the whole prompt twice.

### Security

- **gpuq job records no longer store the submitting agent's credentials** (`CLAUDE_CODE_*` and `*GIT_ASKPASS*`
  variables are dropped from the recorded environment).

[Full changelog: v0.1.8...v0.1.9](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.8...v0.1.9)

## [0.1.8] - 2026-12-07

Collects the `0.1.8.devN` pre-releases made on main after 0.1.7: 1717 commits (1526 non-merge) touching 4908 files, among
them 943 files under `python/` (about +166k / -99k lines) and a unit-test tree that grew from 1322 to 2137 files.

**Scope of this release.** On the surface this is a model-support release (Qwen4 on day one). Underneath it carries
changes of the size a minor version normally carries: every served request now runs on one serving path, the
per-family code moved into declared architecture packages built from shared blocks, and the ship gate changed from bit
identity to a measured quality gate. Not all of it is finished, and the Qwen4 numbers below say where it is still behind
oMLX. The version stays 0.1.8; a formal 0.2.0 follows when the remaining work in "Known gaps and next version" lands.
The sections below group the release by area; the later `Added` / `Changed` / `Fixed` sections keep the full item list.

### Highlights

- **One serving path.** Every model (mlx-vlm and text-only mlx-lm) is a set of rows on the round driver. The
  single-request text engine, `BatchedEngine`, the stock BatchGenerator runner, the single-request speculative lane and the
  EngineCore loop are deleted. Concurrent rows share a decode batch with per-row sampling, APC prefix cache, speculation
  and media input; the generic layer runs each row on the model's own upstream forward, so a request's output does not
  depend on its neighbours (`docs/guides/ROUND_DRIVER.md`).
- **Declared architecture packages and shared blocks.** `python/yunshu_engine/arch/` holds one package per family
  (Qwen3.5, Qwen4 / Flash-Next, dense, Gemma, GLM, DeepSeek, Cohere, Inkling-2, InternVL, generic). Each declares its
  feature manifest, checkpoint aliases, cache slots, tool formats, drafters and traits as data; shared kernels and
  attention / MLP / GDN / KV pieces live in `python/yunshu_engine/blocks/`. `docs/ARCHITECTURES.md` is generated from the
  manifests, and CI checks that manifest and load hooks agree, that a shared block serves two or more families, and that
  kernel and block code carries no family-name branches.
- **A quality gate instead of bit identity (decided 2026-12-05).** A change ships when
  `yunshu-verify quality` is PASS: per-token KLD, regret and top-1 against an fp32 reference, paired against the base with a
  block bootstrap on every serving path, judged against the envelope of arithmetic-only variants of the base.
  Row-invariant kernels stay where they cost nothing; bit identity is no longer a ship gate
  (`docs/guides/VERIFICATION.md`).
- **Qwen4-35B-A3B on day one, first-class.** The official `qwen4_moe` checkpoint (Flash-Next architecture) is served
  with APC, MTP and DFlash2 speculation, 1M-token conversations and the oMLX / Splash comparison below.
- **More families on the same path.** GLM-5.3 and GLM-5.3-Flash, DeepSeek-V4-Flash (prefix cache, measured memory
  admission, optional DSpark head), Gemma 4 (row lockstep, assistant drafter, tool grammar), Qwen3.5-35B MoE native MTP,
  and MoE expert streaming from SSD.
- **A verification system.** `yunshu-verify` replaces the old `yv` tool: one manifest, one result store, A/B runs in
  separate commit trees, tiny-checkpoint tiers that run on a second Mac, release gate and nightly runs.

Measured changes and fixes since 0.1.7:

- Qwen4-35B-A3B (the official `qwen4_moe` checkpoint, oQ4e) is served first-class, including 1M-token conversations
  with a cached turn in about 2.5 s. Since 0.1.7 the Qwen4 path gained: a two-segment QSA KV cache (frozen prefix + a
  1024-row tail) so a decode step no longer copies every QSA layer's K and V; capacity-backed indexer keys; QSA block
  selection split over 32 threadgroups per row for long-context decode; oMLX's fused hyper-connection prefill and its
  HC v2 / routed-MoE decode kernels (vendored from oMLX, one kernel set for 1 to 16 packed rows, run as compiled
  per-layer segments); PLE and GDN run once for all one-token rows; stock quantized matmul for prefill projections and a
  last 64-aligned checkpoint captured inside the final prefill span; MTP with the reduced draft vocabulary for 5/6-bit
  heads, a lone row drafting up to 3 tokens on its own step-cost curve, and one causal SDPA for a dense-phase verify
  window; DFlash2 lane fixes and `yunshu tune spec`.
- Qwen4-35B-A3B oQ4e against oMLX and Splash on the same M5 Max (below). Ours is within single-digit percent of oMLX on
  most cells, ahead on warm TTFT and decode after a 128K prompt, and behind on decode after 8K and cold TTFT at 128K;
  Splash is ahead of both on decode and memory.
- Multi-turn follow-ups resume the previous reply's cache in place instead of copying it back
  (Qwen3.8-27B, 32K: follow-up TTFT 0.192 → 0.14 s), and an exact retry of a turn hits that turn's
  starting point (2.95 → 0.05 s). Output is bit-identical to a cold run; peak memory +0.35 GiB.
- Dependencies move to the mlx dev pin (0.32.5.dev0 floor), mlx-vlm 0.8.1, mlx-audio 0.6.8 and transformers 5.24.1, with in-house
  fixes for two upstream changes (below). Speculation on versus off was token-identical on the release verification cells; the ship gate is the quality gate (above).
- Gemma and other non-Qwen models on the round driver decode each concurrent row on its own, so a
  concurrent request returns exactly what it would return alone.
- GLM-5.3 oQ2e (97.7 GiB loaded, 128 GB machine) keeps its prefix cache: a checkpoint is stored whenever the
  conversation's next turn still fits (measured prefill workspace), instead of a fixed ~10.75 GiB reserve that
  skipped every store. 32K follow-up TTFT 80.3 -> 2.9 s, 8K 19.3 -> 2.4 s; output identical to cold, peak 106.7 GiB
  of 107.5. `YUNSHU_APC_RESERVE_GB` overrides. GLM-5.3-Flash (oQ2e) loads and serves 32K on a 128 GB Mac:
  checkpoint layout differences are declared as data on the architecture package; the expanded MLA keys / values
  used only during prefill are released when the prompt ends (8K peak 109.1 -> 104.0 GiB); admission measures the
  real cache and prefill workspace per token and refuses a request that would not fit (64K) instead of swapping.
- DeepSeek-V4-Flash gets a prefix cache: windowed, compressed and pooled caches are admitted by their own
  snapshot / restore contract instead of a model-name check. 8K follow-up TTFT 25.5 -> 2.1 s, 32K 104.7 -> 2.1 s,
  token ids identical to cold.
- Opt-in draft-model speculation for those models: any small draft LM (`YUNSHU_DRAFT_MODEL`) or the
  Gemma 4 assistant checkpoint (`YUNSHU_GEMMA4_ASSISTANT`).

### Qwen4-35B-A3B oQ4e: Yunshu, oMLX and Splash (M5 Max)

Checkpoint `Qwen4-35B-A3B-oQ4e-mtp` for Yunshu and oMLX. Yunshu is `e42118d65` (`0.1.8` adds typing fixes only); oMLX is main `3cd3ec7c` (v0.8.6rc1 plus
one commit); Splash is 1.7.7, run with its defaults, which include its DFlash2 drafter (it has no switch to turn
speculation off), on the same weights with the official `tokenizer.json` and chat template (token ids identical to the
checkpoint's own tokenizer on 42 test texts). Plain rows: Yunshu `YUNSHU_DRAFT=off`, oMLX speculation off. MTP rows:
each engine's MTP. Median of 3 reps, mean of 2 rounds (Yunshu plain and MTP: 1 round, the other round ran beside a CPU-heavy process and was discarded), one server per job, one job at a time. The gap
columns are positive where Yunshu is better (higher tok/s, lower TTFT or memory).

| cell | ours | oMLX | Splash | ours vs oMLX | ours vs Splash |
|---|---|---|---|---|---|
| prose1k tok/s, plain (Splash: spec on) | 124.4 | 129.2 | 170.7 | -3.8% | -27.1% |
| code1k tok/s, plain (Splash: spec on) | 124.5 | 130.4 | 304.5 | -4.5% | -59.1% |
| code_c4 tok/s, plain (Splash: spec on) | 316.0 | 326.4 | 716.7 | -3.2% | -55.9% |
| code_c8 tok/s, plain (Splash: spec on) | 411.8 | 447.6 | 983.9 | -8.0% | -58.1% |
| prose1k tok/s, MTP (Splash: spec on) | 145.1 | 150.8 | 170.7 | -3.8% | -15.0% |
| code1k tok/s, MTP (Splash: spec on) | 186.3 | 190.0 | 304.5 | -2.0% | -38.8% |
| code_c4 tok/s, MTP (Splash: spec on) | 314.0 | 320.9 | 716.7 | -2.1% | -56.2% |
| cold TTFT 1k s | 0.26 | 0.25 | 0.24 | -3.3% | -7.7% |
| cold TTFT 8k s | 1.77 | 1.67 | 1.65 | -6.2% | -7.4% |
| cold TTFT 32k s | 7.07 | 6.59 | 7.03 | -7.3% | -0.6% |
| cold TTFT 128k s | 36.31 | 29.93 | 31.17 | -21.3% | -16.5% |
| warm TTFT 8k s | 0.079 | 0.249 | 0.037 | +68.1% | -114.3% |
| warm TTFT 32k s | 0.174 | 0.602 | 0.034 | +71.1% | -412.0% |
| decode tok/s after 8k (ours/oMLX plain; Splash spec) | 104.3 | 118.5 | 173.0 | -12.0% | -39.7% |
| decode tok/s after 32k (ours/oMLX plain; Splash spec) | 101.5 | 111.1 | 157.7 | -8.7% | -35.7% |
| decode tok/s after 128k (ours/oMLX plain; Splash spec) | 95.3 | 93.8 | 150.4 | +1.5% | -36.7% |
| peak memory at 1K (GiB) | 38.2 | 34.9 | 24.1 | -9.6% | -58.6% |
| peak memory at 32K (GiB) | 40.4 | 36.8 | 24.8 | -9.9% | -63.2% |

Outside single-digit percent of oMLX (not yet there): decode after an 8K prompt (-12.0 %) and cold TTFT at 128K
(-21.3 %). Behind oMLX by 2 to 10 %: plain and MTP decode, concurrent rows, decode after 32K, cold TTFT up to 32K, and
peak memory (9.6 % higher at 1K, 9.9 % higher at 32K). Ahead of oMLX: warm TTFT (about 3x) and decode after 128K. Against
Splash, which decodes with DFlash2 speculation on in every row, Yunshu is behind on decode in all cells, and Splash's warm
TTFT and peak memory are lower too. These gaps go to the next version.

### Architecture and modularization

- **Round driver as the only path.** Text-only checkpoints moved onto it (dense or generic layer); the old text fast
  path and the modules only it used were deleted (see Removed). Plain decode rows pipeline across steps on every layer and
  for any number of rows. One accept rule and one window commit (`blocks/speculative.accept`, `commit_rows`) serve the
  dense, generic, decode and Flash-Next batches; one per-row log-softmax (`blocks.head.row_logprobs`) serves the driver and
  constrained speculation.
- **Architecture packages (`python/yunshu_engine/arch/`).** A package declares a feature manifest (each unsupported entry
  carries its reason), the shared blocks it uses, the model types it serves, regex checkpoint-alias rules applied by one
  generic applier, prefill-only cache slots, traits, tool-format shapes and drafter loaders. Qwen3.5 code (DFlash, MTP, tree
  verify, packed forward) moved to `arch/qwen35`; GLM-OCR, DeepSeek-OCR, InternVL and Cohere preprocessors to their own
  packages; the DSpark head to `arch/deepseek/dspark.py` and the Gemma 4 assistant to `arch/gemma/assistant.py`.
  `docs/ARCHITECTURES.md` is generated from these declarations (`scripts/gen_arch_docs.py`).
- **Shared blocks (`python/yunshu_engine/blocks/`).** Attention (plain, QK-norm, windowed, MLA, chained draft), MLP
  (dense, routed, fused experts), GDN window and split, KV (plain, compressed, indexed), head, linear (`LaneLinear`),
  rewind and window store. A family binds a block through a declared plan instead of branching on its own name; a shared
  block must be used by two or more families.
- **Per-model patches.** Process-global class patches became per-model where an instance owns the module (for example
  `hc_rows` on the loaded model's hyper-connection modules); a `PatchSet` records and restores load-time patches. Engines
  and model management are owned by an `EngineRegistry` built in `create_app` (`app.state.registry`).
- **Row lockstep on the generic layer.** Gemma 4 decodes concurrent rows in lockstep (decode-only, 4 concurrent
  66.0 → 126.5 tok/s, 8 concurrent 53.0 → 172.8 tok/s); mRoPE models (Qwen3-Omni, Qwen3-VL family, GLM-OCR) decode
  concurrent rows in lockstep with per-row mRoPE state.
- **Fused routed-expert kernels** are the default on the generic serving plan (bit-equal to SwitchGLU on 2 to 8 bit);
  GLM-5.3 / DeepSeek-V4 2-bit streamed experts and Inkling-2-Mini's soft-capped activation are declared exclusions.
- **Structure checks in CI.** A shared-kernel inventory with a shrink-only budget, a family-branch guard, a per-path
  optimization matrix (`python/yunshu_engine/path_matrix.json`: every optimization is engaged or excluded with a reason on
  each layer) and a refactor-equivalence run (`yunshu-verify refequiv`) keep duplicates and half-wired paths visible.

### Models and families

| Family | What changed in 0.1.8 |
|---|---|
| Qwen4-35B-A3B (Flash-Next) | official `qwen4_moe` checkpoint, first-class (see Highlights and the oMLX / Splash table); two-segment QSA cache, strided QSA reads, one-kernel indexer selection (128K decode 33.0 → 47.95 tok/s, +46 %); fused attention prologue / output gate; PLE prefetch default, 64 read threads, `ssd-rows` storage (`yunshu prepare`); FP8 n-gram tables read exactly; MTP, DFlash2 and prompt-copy chains; `YUNSHU_MTP_BLOCK_SIZE` default 2 |
| Qwen3.8-27B / Qwen3.5 family | multi-turn follow-ups resume the reply's cache in place; `YUNSHU_YARN_FACTOR` YaRN load option (factor 4: needle found at 96K and 262K); Qwen3.5-35B MoE native MTP head (8K code decode 84.3 → 133.3 tok/s, 32K 68.2 → 124.5); small-checkpoint MTP head files `mtp-weights*.safetensors` are read; `YUNSHU_SPEC_CALIBRATE` runs plain where the head is slower |
| GLM-5.3 / GLM-5.3-Flash | loads on a 128 GB Mac (declared checkpoint aliases); prefix cache kept by measured admission (32K follow-up 80.3 → 2.9 s); MLA keys released after prefill; checkpoint MTP head declared; expert streaming with a Metal IO reader; tool-call end-marker rule |
| DeepSeek-V4-Flash | prefix cache for windowed, compressed and pooled caches (32K follow-up 104.7 → 2.1 s); template-less prompts rendered by the family encoder; generic-layer windows equal one-token decode (96/96 bitwise at k=2 and k=4); DSpark head opt-in (`YUNSHU_GENERIC_HEAD`); DFlash speculator row drafter (unit-tested on a synthetic speculator) |
| Gemma 4 | row lockstep, assistant drafter for concurrent rows (`YUNSHU_GEMMA4_ASSISTANT`), forced `tool_choice` with a native call grammar (anyOf / oneOf compile), sliding-window cache writes row by row, global layers with head_dim 512 on pre-NAX GPUs |
| Qwen3-Omni and audio | video input to `/v1/omni/speech/stream`; image plus spoken clip in one turn; background transcription of the user turn in Realtime; golden text ids and wav hashes equal on the recorded run; whisper translate trait |
| Other | Z-Image transformer stays 4-bit (resident 15.3 → 6.5 GB, 4.3 → 3.25 s per image); Phi-4-mini tool calls; Cohere action blocks; Gemini API surface; `YUNSHU_DRAFT_MODEL` small-LM speculation for generic models |

### Serving, APC and memory

- **Memory admission** measures cache bytes per token and prefill workspace per layer kind at load (packed layers are
  probed through their own prefill path, at 2048 and 32768 tokens) and counts the end-of-prefill checkpoint flush
  (`APC_FLUSH_KV_FACTOR` 1.7 for Qwen3.8-27B; the 27B memory ladder passes with zero swap). A request that cannot fit is
  refused, not swapped. Prompts over the budget answer OpenAI `400 context_length_exceeded` / Anthropic `400 prompt is too long`.
- **APC.** Checkpoint below the final one is kept so a follow-up that keeps the document restores (9B: cached tokens 0 →
  4928); an SSD checkpoint larger than the write queue is written alone, so a crash keeps it (27B, 32K, after SIGKILL: cached
  0 / 35 s → 32768 / 0.71 s); SSD-tier warm TTFT no longer grows with each stored checkpoint; QSA caches restore only whole
  prefixes; media prefix cache keys.
- **Scheduling.** Short-first prefill (`SHORT_JUMP_RATIO` 8 → 3, `SHORT_JUMP_MAX` 8K → 16K): 27B `soak_mixed` late 8K p99
  TTFT 56.5 → 9.0 s, 32K 63.6 → 67.2 s (one run each).
- **Expert streaming** is zero-config (`YUNSHU_ESTREAM_RESIDENT` automatic, `YUNSHU_ESTREAM_CONTEXT_TOKENS` 32768) and
  no longer experimental; the Metal IO reader is the only reader (GLM-5.3: 4.0 to 6.7 tok/s against 2.5 to 4.3 for the host-buffer reader on a Thunderbolt 5 SSD, identical replies).
- **Web search** results are cached for 5 minutes (`YUNSHU_WEB_SEARCH_CACHE_TTL`, `0` disables).
- **Orphaned generations** (client timed out) keep a compact replay buffer (token logprobs 5.5 → 0.94 KB per token).

### API compatibility

- **Gemini API** (`/v1beta` `generateContent`, `streamGenerateContent`, `countTokens`, models; `x-goog-api-key` or `?key=`) and the
  Ollama `/api/chat`, `/api/generate`, `/api/embed`, `/api/blobs` routes, checked on a real server with google-genai and Gemini CLI.
- **Sampling.** Per-request typical-p, DRY and mirostat v2 on chat, completions, Responses, Messages, Ollama options,
  Gemini `generationConfig` and Realtime `session.update` (defaults off). Requesting logprobs no longer changes sampled tokens;
  logprobs return one entry per completion token. Accepted-but-unused fields are reported in `x_yunshu.ignored_fields`
  and `X-Yunshu-Ignored-Fields`.
- **Tools.** Forced `tool_choice` works on Gemma; `tool_choice: none` strips call markup; a call cut by the length limit is not parsed
  as a call; structured output together with tools answers 400 on Responses and Messages; `/v1/responses` call-only replies
  start with `function_call`.
- **Stops and lengths.** `matched_stop` reaches Anthropic and Responses; `/v1/completions` string prompts reach VLM engines as raw
  text; `chat_template_kwargs` is forwarded; `/v1/tokenize`, `/v1/apply-template` and `count_tokens` render like the chat route.
- **Disconnects.** Client disconnects stop the engine on streaming and non-streaming Ollama / Gemini routes, embeddings and MCP `tools/call`.
- **Auth.** With no `YUNSHU_AUTH_TOKEN` the local operator can write settings, CORS, keys and clear caches; `/metrics` shares the
  per-client failure backoff; `web_fetch` only opens URLs that appeared in the conversation.

### Console

- New `#/qa` page (A/B runs, receipts, trend and coverage views; en, zh-TW, zh-CN) over read-only `/v1/yunshu/qa/*` routes.
- Multi-model overview: one card per loaded model, a "Models over time" chart, per-model history at 1 s / 10 s / 1 min kept across restarts, an Activity column.
- Model page: a Prepare card (badge, storage, progress, cancel, remove) over `/v1/yunshu/models/{id}/prepare`.
- Settings are writable again from the console (restart-required ones prompt); model status rows carry `kind` instead of an engine class name.
- Front-end dependency advisories patched (dompurify, katex, vite, mermaid).

### CLI

- `yunshu prepare <model> [--remove] [--json]` repacks Flash-Next's n-gram table (resumable, free-disk check).
- `yunshu tune spec <model>` measures spec off, the MTP head and DFlash2 drafters on prose, code, math and your prompts, 1 and several rows; `--write` saves the winner as `YUNSHU_DRAFT`.
- `yunshu chat` is a REPL (line editor, Markdown streamed in place, collapsible reasoning, tool calls shown, TTFT / tok/s footer).
- Loopback engine requests never use the environment proxy; one "cannot connect" message with exit 1 and JSON `kind=unreachable`.
- `yunshu eval` is a client of `/v1/evals`; `yunshu config` and `yunshu doctor` name old `YUNSHU_VLM_*` keys; `doctor` mlx / mlx-audio floors follow `pyproject.toml`.

### Verification tooling

- `yunshu-verify` (one manifest, one result store): `ab` (probe, smoke, identity, apc, kld with fp32 reference, speed with follow-up
  turns, round profile, long-context speed; each arm in its own commit tree), `quality`, `compare`, `optmatrix`, `refequiv`,
  `blocks`, `tiers`, `nightly`, `train`, release-gate and M3-sweep tiers. Cell kinds include `quality_eval`, `long_ladder` (64K-1M), `soak`, `agent_session`.
- Tiny checkpoints for each family (Qwen3.5-like, Flash-Next with 8-head indexer / PLE variants, generic, Gemma 4, GLM-5.3, DeepSeek-V4, Qwen3 dense) let non-timing cells run on a second Mac (`ab --device auto`).
- `gpuq` stall detection, priority preemption, `m3run --cancel`, `cpu-heavy` (pauses CPU-heavy work while a timing job measures).
- ci-local on 0.1.8: 25709 passed, 0 failed (plain and paravirtual each); KLD capture for the Flash-Next reference cell 2600 → 316 s.

### Upgrade notes / breaking changes

- **Memory-first cache defaults.** MLX's freed-buffer cache keeps at most 1 GiB across prefill steps (was up to 6 GiB) and the
  APC RAM tier holds at most 1 GiB as a hot tier over the SSD tier (was up to half of the free memory, 32 GiB). Qwen4-35B-A3B
  peak 43.7 -> 39.0 GB at 1K and 47.1 -> 41.2 GB at 32K; Qwen3.8-27B peak 50.7 -> 26.4 GB. A follow-up larger than 1 GiB is
  read back from the SSD tier (27B warm 32K 0.234 -> 0.549 s). When the SSD tier is off or its volume has under 8 GiB above the
  free-space reserve, the RAM tier returns to the 32 GiB ceiling, so a long agent session's checkpoint is kept rather than
  dropped. `YUNSHU_PREFILL_BUFFER_CACHE_GB` and `YUNSHU_APC_MEMORY_GB` restore the old sizes.
- Seeded sampled outputs change from the previous release: every sampled draw (plain step, verify window, DFlash tree,
  constrained lane) now normalizes its log-probabilities in float32 (`blocks.head.draw_logits`), where the DFlash and
  spec-off paths used bf16 and the MTP paths float32. One rule for every layer and draft mode keeps spec on == spec off
  for sampled rows (seeded, with or without a presence penalty). Greedy outputs are unchanged.
- Qwen3.5-family rows with no drafter decode on the shared decode step (pipelined) instead of a draft-less DFlash tree
  verify: Qwen3.5-9B spec off 72.5 -> 80.7 tok/s, 27B +5%, 35B-A3B +2%, token-identical (greedy).
- A Qwen3.5-family checkpoint whose MTP head is slower than plain decode on the device (0.8B, 2B, 9B measured) runs plain
  by default: `YUNSHU_SPEC_CALIBRATE` measures the head against plain once per device and checkpoint at the first warm-up;
  `YUNSHU_DRAFT=mtp` still forces the head.
- `YUNSHU_QWEN4_PREFILL_STEP` is removed: Flash-Next prefills in 2048-token forwards (the APC checkpoint grid) as before. Measured on Qwen3.8-Flash-Next oQ2.5e, 8192 against 2048: cold TTFT at 32K -7.3 %, at 8K +5.7 %, idle memory after a 128K request +4.1 GiB (1.97 GiB of it unattributed) and peak at 128K +4.9 GiB (limit 2.4), so no step size beat the default within the memory budget; `Traits.prefill_step` declares the value.
- `YUNSHU_SPEC_PROPOSER` is removed: the model-free n-gram rows of the dense and generic layers use the one longest-match lookup the prompt-copy rounds use (`CopyDrafter`, two tokens to match). The n-gram and suffix proposer modules are deleted. The paired serve-level A/B (identity and speed) is pending; the lookup now rebuilds its index when the row context stops extending what it indexed.
- One KV setting: `YUNSHU_KV_PRECISION` takes `bf16` (default), `int8`, and on text checkpoints `auto`, `q2`, `q3`, `q4`. `YUNSHU_KV_QUANT_BITS` is removed (`8` is `int8`, `2`/`3`/`4` are `q2`/`q3`/`q4`, `off` is `bf16`), and model_settings.json `kv_cache_quant_bits` is `kv_precision` with the same values. model_settings.json now carries only `kv_precision`, `enable_thinking` and `moe_top_k`; the other fields were never read, and an unknown key is logged.
- `yunshu model benchmark` measures the running server (TTFT and decode tok/s of the served path, `--url`), not a stock mlx-lm loop.
- A model whose checkpoint takes audio in but does not answer in speech (Gemma 4 E2B / E4B) is kind `vlm` (or `llm`), no longer `omni`; `omni` means speech out (a Talker or speech-to-speech). Its audio input is in `input_modalities`.
- `GET /v1/yunshu/status` `throughput.mean_prefill_tps` / `mean_decode_tps` are now `cold_prefill_tps` / `window_decode_tps`, and the console's per-model Prefill / Decode rates use the same rule: token-weighted (sum of tokens over sum of seconds) instead of a mean of per-request rates, and the prefill rate counts only requests with a real prefill (at least 512 uncached tokens, at least as many as restored from the cache). Warm turns (a few hundred uncached tokens, time dominated by the cache restore) had pulled Qwen3.8-27B to ~280 tok/s on screen while a cold prefill ran ~900. `x_yunshu` gains `prefill_tokens` and `decode_tokens`; the console overview's page totals read "Cold prefill (token-weighted)".
- `yunshu serve` on a non-loopback `--host` with no token and no API keys is refused unless `--allow-unauthenticated`; it was a warning.
- Public `/health/ready` returns a coarse `reason_code`; the full load error (`reason`) is for loopback callers and authenticated ones.
- A key sees only its own `/v1/yunshu/requests/recent` rows and status rows; the MCP client's tool list is admin-only; console reads need the token, an admin-scope key or loopback (an infer-only key gets 403).
- Sandboxed code reads through an allowlist (container, request files, interpreter, system roots): files in `/private/tmp`, `/private/var/folders` and `/opt` are no longer readable.
- `yunshu service install --set` refuses secret settings (use `yunshu config set`).
- `YUNSHU_ESTREAM_PRUNE` is renamed `YUNSHU_ESTREAM_PRUNE_COVERAGE`: the value is a traffic coverage on the shipped calibration profile (a few thousand decode tokens), not an error rate; on real prompts the kept set misses several times more picks than 1 - value. Still lossy and off by default.
- `YUNSHU_ESTREAM_LAYER_MAJOR` is removed: SSD-streamed MoE models always prefill layer by layer (identical
  replies; cold 8K TTFT on DeepSeek-V4-Flash 217 -> 64 s, GLM-5.3-Flash 279 -> 75 s).
- Speech output formats (`mp3`, `opus`, `aac`, `flac`) and the audio-track extraction of uploaded video are encoded and decoded in process with PyAV, which the `audio` extra now declares (`pip install "yunshu[audio]"`); the `ffmpeg` subprocess code is gone, so no system `ffmpeg` is needed or used. A speech response in a compressed format is now always that format (it used to be a labelled WAV on a machine without `ffmpeg`); the labelled-WAV fallback remains only for a failed encode. Video frames for vision models come from OpenCV only. Encoded audio is not byte-equal to what `ffmpeg` produced (a different encoder build): `flac` decodes back to the source samples exactly, `mp3` / `aac` / `opus` within codec tolerance (tests/unit/test_audio_codec.py). Opus is written at 8, 12, 16, 24 or 48 kHz, the nearest to the engine's rate.
- **Breaking (no alias):** Python package moves for embedders: `yunshu_kv.{disk_budget,fingerprint,cache_gc}` -> `yunshu_engine.apc.*`; `yunshu_control.token_counter` -> `yunshu_engine.tokens`; `yunshu_control.audit_log` -> `yunshu_gateway.audit`; the `yunshu_kv` and `yunshu_control` packages are gone, as are the test-only paged/radix KV stack, `kv_optimizations`, `kv_quantization`, `model_optimizations`, `benchmark`, `context_window` (now `context_budget`) and the unused media `PreprocessorRegistry`. HTTP behaviour is unchanged.
- **Breaking (no alias):** settings renamed: `YUNSHU_VLM_APC_*` -> `YUNSHU_APC_*` (DISK, DISK_DIR, DISK_ENCODING, DISK_GB, DISK_TIERS, DRAFT_WINDOW_GB, MEMORY_GB, PERSIST, RESERVE_GB, WARM, WARM_SHARE), `YUNSHU_VLM_DRAFT` -> `YUNSHU_DRAFT`, `YUNSHU_VLM_MAX_IMAGE_BYTES` / `YUNSHU_VLM_MAX_VIDEO_BYTES` / `YUNSHU_VLM_INSECURE_SSL` -> `YUNSHU_MEDIA_MAX_IMAGE_BYTES` / `YUNSHU_MEDIA_MAX_VIDEO_BYTES` / `YUNSHU_MEDIA_INSECURE_SSL`. The old names are ordinary unknown settings now (ignored, with a did-you-mean hint); rename them in your env and config files.
- **Breaking (no alias):** shared-path labels no longer say "vlm": the engine log lines `VLM batch runner: ...` -> `Batch runner: ...`, `VLM runner: ...` -> `batch runner: ...`, `VLM engine loaded` -> `Engine loaded` (anything that greps the server log must follow); the settings category `vlm-runner` -> `engine` (shown in `yunshu config` and the console); the consumer thread name prefix `vlm-runner-consumer` -> `engine-consumer`. No Prometheus metric name contained "vlm", so no metric changed.
- **Breaking (no alias):** engine modules and classes lose the "vlm" name: `vlm_engine` -> `engine`, `vlm_batch_runner` -> `batch_runner`, `vlm_load` -> `engine_load`, `VLMEngine` / `VLMBatchRunner` -> `Engine` / `BatchRunner`; the Qwen3.5 and Flash-Next modules move under `yunshu_engine.arch.qwen35` / `arch.qwen4`; `RoundDriver` requires `layer=` (a bare driver raises `TypeError`); the layer classes `PackedLayer`, `FlashNextLayer`, `GenericLayer`, `DenseLayer` are replaced by registry adapters (`build_layer` / `select_adapter`). Embedders that import these must follow.
- **Breaking (no alias):** the gateway's `api_keys` module is split into `yunshu_gateway.security.{principal,quota,key_store}` and the `yunshu_gateway/engine` package is replaced by an `EngineRegistry` on `app.state.registry`. The key files `keys.json` / `keys-usage.json` and every HTTP route are unchanged.
- **Breaking:** the `yv` verification tool is replaced by the `yunshu-verify` command (one manifest, one results store).
- **Breaking (HTTP):** the models API reports `kind` (`llm`, `vlm`, `omni`, ...) instead of an engine class name.
- New dependency floor: mlx 0.32.5.dev0 (a pinned MLX-main build; the release wheels pin the tested mlx-lm / mlx-vlm / mlx-audio), mlx-lm 0.32.2, mlx-vlm 0.8.1, mlx-audio 0.6.8, transformers 5.24.1; fastapi, anthropic and openai move to their latest. Outputs can
  differ numerically from 0.1.7 (teacher-forced KL divergence 0.00020 on Qwen3.8-27B); greedy reference
  outputs on 24 recorded cells are unchanged.
- Generic-layer models (Gemma, Llama-style and other non-Qwen VLMs) lose some concurrent throughput in
  exchange for identical solo/concurrent output: Gemma 4 E2B with 2 rows, 206 → 173 tok/s.

- Text-only models (Qwen2.5, Llama, and every other mlx-lm LLM without a vision tower) now run on the round driver: concurrent requests
  interleave instead of serializing, follow-up TTFT drops (Qwen2.5-3B/7B: -35..-61 %), and single-row decode is 1..3 % slower. KV-cache
  quantization is int8 (`YUNSHU_KV_PRECISION=int8`, `YUNSHU_KV_QUANT_BITS=8` or `kv_cache_quant_bits: 8`; other widths fail the load; dense
  layer reads int8 directly, other families store int8 and save memory only); LoRA adapters in the model directory are applied per request on
  the row that asks for them (linear projections only; dense and generic layers); custom `logits_processors` (Python API) apply per row. `YUNSHU_TEXT_ON_DRIVER` and `YUNSHU_DENSE_LAYER` are removed; unset them.
- The single-request text engine is removed: the `_generate_fast` / `_stream_generate_fast` path, its speculative, n-gram
  and streaming modules, and the prefix-cache modules that only it used (`engine_fast`, `engine_stream`, `engine_ngram`,
  `engine_speculative`, `fast_path_stats`, `grammar_bitmask`, `streaming_optimizer`, `inflight_prefix_sharing`,
  `prefill_progress`, `kv_prefix_cache`, `ssd_kv_cache`, `prompt_cache`). A text-only checkpoint that cannot load as a
  text model is refused with the reason instead of falling back to that engine. `BatchedEngine` is dissolved with it:
  every served model is an `Engine`, `generate` returns one dict and `generate_stream` yields `RequestOutput` (the
  `GenerationOutput` type is gone), and the gateway routes no longer branch on `is_batched`; text-only chat requests
  take the same handler as vision requests (so server-side MCP tool execution now runs there too). Also removed with it,
  as their only users: `engine_cache`, `engine_diagnostics`, `engine_sampling`, `engine_templates`, `engine_text`,
  `speculative_decoder`, `spec_draft_verifier`, `adaptive_spec`, `memory_guard`, `stream_bridge`, `text_prep`,
  `hybrid_ssd_snapshot`. `/debug/spec-decode` and `/debug/memory-guard` now report the round driver's counters and
  memory-admission gate.
- Removed settings (no reader left): `YUNSHU_GRAMMAR_BITMASK`, `YUNSHU_SPEC_UNVERIFIED`, `YUNSHU_PREFIX_HOT_LIMIT`,
  `YUNSHU_PREFIX_MAX_ENTRIES`, `YUNSHU_MEM_PRESSURE_THRESHOLD`, `YUNSHU_PREFILL_STEP_SIZE`, `YUNSHU_SSD_CACHE_PRECISION`,
  `YUNSHU_SSD_CACHE_PREFILL_CEIL_TPS`. Unset them; the round driver's own settings (`YUNSHU_DRAFT_MODEL`,
  `YUNSHU_NGRAM_DEFAULT`, `YUNSHU_KV_QUANT_BITS`, `YUNSHU_MAX_LORAS`, ...) are unchanged.

### Performance

- A resent prompt on a generic-layer model (Gemma, Qwen2.5 and the other non-split-invariant families) restores everything but its last token: the cold prefill also ends a forward one token short of the prompt when the part after the last 2048-token grid point is at least 256 tokens, and that point is a prefix-cache checkpoint. Qwen2.5-7B cached TTFT 0.25 → 0.02 s at 1K, 0.55 → 0.03 s at 8K, 0.61 → 0.06 s at 30K; gemma-4 e2b 0.13 → 0.06 s at 30K. Cold TTFT, follow-up turns and cache growth over 100 requests are unchanged (+72 MiB per 30K request, bounded by the cache budget). The cold prefill splits one token earlier than before, so cold output on these families can differ from the previous release in the last digits; a resend equals the cold run token for token.

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | Gemma 4 E2B, generic layer | 2 concurrent rows, decode | 206 → 173 tok/s | `genericinv` line, 6ed237233 |
| M5 Max | Qwen3.8-27B MTP, zh-CN 1K | follow-up decode | −4.2 % (one prompt's MTP acceptance changed under the new deps) | deps verification, 06c8cb67b |
| M5 Max | Flash-Next oQ2.5e, cold prefill | TTFT 8K / 32K / 64K | 8.1 → 5.4 s (8K code), 26.6 → 19.7 s (32K code), 50.5 → 40.3 s (64K code); identity 0 diffs | PLE prefetch on by default, pleprefetch3 |
| M5 Max | Flash-Next oQ2.5e, decode row cache (`YUNSHU_PLE_ROW_CACHE=200000`, about 100 MB, default) | 8K decode, follow-up TTFT | code +6.4 %, prose +2.9 %, follow-up TTFT -5 % (32K/64K neutral; identity 18 cells, 0 mismatches) | verify run `pledec-cache` |
| M5 Max | Flash-Next oQ2.5e, 4 concurrent rows | 4K burst4 aggregate decode | greedy 88.3 → 94.4 tok/s (+6.8 %), seeded 69.7 → 77.4 (+11.1 %); solo == concurrent | verify runs `fnops-2c`, `fnops-2i` |
| M5 Max | Flash-Next oQ2.5e, PLE reads (64 threads, first span read at admission) | cold TTFT | code 1K 1.373 → 1.11 s (−20.6 %), 32K within noise; identity 18 cells | verify run `pleadm-thr` |
| M5 Max | Qwen3.8-Flash-Next oQ2.5e, MTP | decode, fused MTP head over all rows | code 8K 73.5 → 75.1 tok/s, follow-up decode +1..+6 %; identity and KLD unchanged | verify run `fncomp-postmerge2` |
| M5 Max | Qwen3.8-Flash-Next oQ2.5e, MTP, sparse attention (strided KV read, one-kernel QSA block selection) | 128K / 32K / 8K decode, 128K cold TTFT | decode 33.0 → 48.0 tok/s (+46 %) at 128K, 56.0 → 61.6 (+10 %, noisy) at 32K, 8K flat (-1.2 %, inside noise); 128K cold TTFT 87.5 → 78.9 s (-9.6 %); identity 18 cells (8K/32K/128K, code + prose), 0 mismatches | verify runs `fnfuse-5-ident`, `fnfuse-5-speed` |
| M5 Max | Qwen3.5-35B MoE, native MTP head (`YUNSHU_DRAFT=mtp`) | decode, spec off → on | 8K code 84.3 → 133.3 tok/s, 32K code 68.2 → 124.5; cold TTFT unchanged (32K 6.769 → 6.777 s) | verify runs `moe35-graft-sm-ok`, `mtpdefer-35b2` |
| M5 Max | Qwen3.8-27B oQ4e MTP; Qwen3.5-9B | decode, fused dispatch chains (tree plan, MLP act + row-sum, attention prologue / epilogue as shared blocks) | 27B: code 1K 136.9 → 138.1, 8K 100.0 → 100.7, prose 8K 68.7 → 69.5 tok/s; TTFT unchanged; 9B 1K +1.5 %; identity and APC 0 mismatches (27B, Flash-Next, 9B) | verify runs `chain-final-27b`, `chain-final-flashnext`, `chain-q35-9b` |
| M3 (identity runs) | Generic-layer decode windows (see Changed) | decode speed | no speed claim; identity only | commits `ff78c6b11`, `9042355eb`, `bafd83dbc` |
| M5 Max | Qwen3.8-27B oQ4e MTP, KV join (one attention layer written and its prompt cache dropped at a time) | decode peak memory above idle at 41K context | bf16 4.55 → 3.32 GiB, `YUNSHU_KV_PRECISION=int8` 5.35 → 3.45 GiB (int8 was above bf16 and grew with context); text and all 96 logprobs bit-identical to the previous head at 20K and 41K (bf16 and int8) | `kvq` line, mem_27b_{bf16,int8}.json |

### Added

- `yunshu-verify quality <model> --base REF --cand REF` is the quality gate that replaces bit identity: teacher-forced KLD, top-1 agreement and
  perplexity of base and candidate against an fp32 reference on a fixed 56-window corpus (English prose, code, math, Chinese, long context),
  paired per window, per category and in the tails; PASS / FAIL / INCONCLUSIVE, fail-closed. About 2 minutes per candidate once the base
  and reference are cached (11 minutes cold on Qwen4-35B-A3B).
- The official Qwen4-35B-A3B (`qwen4_moe`, mlx-community oQ4e-mtp) is served as a first-tier model on the Flash-Next layer: its
  kernels, MTP speculation, exact prefix cache and image input. The tokenizer (built from `tiktoken.model`) and the official Python
  chat protocol (effort rungs, tools, reasoning) run without remote code; the QSA sparse-prefill kernel now takes 16 heads as well as
  24. The DFlash2 drafter and the dense `qwen4` variant are not supported yet. The console's model page names the family from the
  architecture (Qwen4 / Qwen3.5) instead of the file name, with localized layer and drafter chips.
- Models have a name, not just an id: `display_name` ("Gemma 4 E2B IT" for `gemma-4-e2b-it-4bit`), `developer` and `family_name` come from the id and `config.json` (override per id in `~/.yunshu/model_catalog.json`); `/v1/models`, `/v1/yunshu/models/local` and `/v1/yunshu/status` `models[]` carry them, and status also carries `parameters`, `quantization`, `input_modalities`, `output_modalities` and `context_length`, so the console shows name + id + icon without re-deriving anything.
- The console shows what memory admission and idle return did: verdicts per request (admitted / held / refused), 503
  `memory_busy` refusals with the last reason, the KV the LLM runner admitted but has not allocated, the restore pool
  against its limit and the idle trims on the model page, and the retained-anchor bytes against their budget on the
  cache page. `/v1/yunshu/memory` gains `memory_busy`, `unmaterialized_kv` and `limits.restore_pool_*`;
  `/debug/kv-cache` `apc` gains `anchor_bytes` / `anchor_budget_bytes`.
- `x_yunshu` (and the `/v1/yunshu/requests/recent` ring) now carries `turn_stages_ms` (every host stage before the first token: lookup, plan, add, wait_first, ...), `itl_ms` (this request's max and p95 inter-token gap, constant space per request), `speculative.block_size`, per-request `speculative.copy` rounds on the packed DFlash lanes, and `reasons.spec` (`drafting`, `request_ineligible`, `no_drafter`).
- `yunshu chat` is a real chat REPL (prompt_toolkit line editor + rich rendering): streaming Markdown, reasoning kept apart from the answer (dim live window, one-line summary, `/reasoning` to expand), tool calls shown, multi-line input (Esc+Enter, paste), persistent history, `/model` `/system` `/clear` `/retry` `/undo` `/image` `/tools` `/result` `/save` `/load` `/stats` `/help`, a per-answer TTFT / tok/s / cached-token footer from `x_yunshu`, Ctrl-C that cancels the generation on the server and stays in the REPL, and a plain one-shot mode for piped input. New dependency: `prompt_toolkit`. [Guide](docs/guides/CLI.md).
- Native video input for models whose processor takes whole videos (the Qwen3-VL family): a `video_url` / video file part is decoded on a worker thread and reaches the model as `pixel_values_videos` with per-group timestamps; other models still get sampled frames as images. `YUNSHU_VIDEO_FPS` (0 = the processor's rate), `YUNSHU_VIDEO_MAX_FRAMES` (0 = the processor's limit) and `YUNSHU_VIDEO_DECODE_MB` (default 512 MiB of decoded RGB frames per clip) bound it. [Guide](docs/guides/MULTIMODAL.md).
- Cold-expert pruning options for streamed MoE (lossy, off by default): `YUNSHU_ESTREAM_PRUNE_MODE` (`mask` default, `alias`, `skip`) says what a pick of a dropped expert does, and `YUNSHU_ESTREAM_PRUNE_CRITERION` (`frequency` default, `reap`, `contribution`) picks which experts survive; `reap` / `contribution` need a profile with calibrated saliency (`scripts/research/bigmoe_calibrate.py` + `bigmoe_make_profile.py --calib`). The APC disk namespace includes the prune coverage and mode, so a pruned cache is never restored into an unpruned run. [Guide](docs/guides/EXPERT_STREAMING.md).
- Responses background streams are bounded: `YUNSHU_BG_STREAM_MAX_FRAMES` (65536 frames kept per stream; a reconnect older than the oldest kept frame is a 410, not a replay with a gap) and `YUNSHU_BG_STREAMS_MAX_LIVE` (64 unfinished streams; a new one past the cap is a 429 `rate_limit_exceeded`).
- `YUNSHU_MLX_MAX_OPS_PER_BUFFER` sets the Metal command-buffer op cap (4-400). Unset, a family may declare its own value (Flash-Next: 200); MLX reads it once before the first GPU op, so it holds for the first model a process loads.
- The 27B restart receipt is a verify cell pair (`apc_restart_restore_32k`, `apc_restart_after_crash_32k`): a 53.7K-token prompt took 59.4 s cold and 0.36 s after a SIGTERM restart or a SIGKILL (write-behind done), with text and logprobs equal to the cold run. [KV cache matrix](docs/guides/KV_CACHE_MATRIX.md).
- Guides for YaRN, MCP and Gemini / Ollama clients are linked from the README feature tables, with matching `docs/feature_index.json` entries (expert streaming, YaRN, memory admission).
- Phi-4-mini tool calls (`<|tool_call|>[{...}]<|/tool_call|>`) are parsed, streamed and detected from the chat template. Cohere `<|START_ACTION|>`, DSML (v3.2 / v4), harmony and pythonic formats were already covered.
- Per-request samplers `typical_p`, mirostat v2 (`mirostat: 2`, `mirostat_tau`, `mirostat_eta`) and DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_sequence_breakers`) on chat, completions, Responses and Messages (Ollama `options` carry the first four), named as llama.cpp's server names them. All are off by default and a request without them is token-identical to before; each row keeps its own state, so concurrent rows with different samplers reply as they would alone. DRY and mirostat rows decode without speculation. See API_EXTENSIONS.md "Extra samplers".
- The model contract has an `embeddings` key: vector size, pooling, normalisation, the `dimensions` option (truncate, then renormalise) and the accepted encoding formats.
- The hourly daily-verification tick runs the reference-clone sync (`refsync.sh`) and `vendor-check` once a week and writes `<results>/daily/upstream-<day>.md` (CPU and network only, no new LaunchAgent).
- `yunshu model starters` lists the checkpoints that passed the real-server receipt (load, chat, stream, tools) with their memory need and whether they fit this Mac; a test ties every entry to a passing row in MODEL_SUPPORT.md.
- The model contract (`yunshu.contract` on `/v1/models`) also states the context policy (overflow is a 400, `max_tokens` is clamped, no silent truncation), the seed contract and the admission semantics (queue limit, 429 / 503 with `Retry-After`, deadline header), each pinned to the code that applies it.
- `yunshu doctor` reports where the models and the SSD cache sit (startup disk or external volume) and warns when the cache volume has less free space than the write reserve, which silently stops the cache from saving new prefixes.
- Gemini API: `POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent` (SSE or JSON array) / `:countTokens` and `GET /v1beta/models`. Tools, system instruction, JSON schema output, thinking config, image / audio / video parts, `usageMetadata` with thoughts counted apart; the key can be sent as `x-goog-api-key` or `?key=`. Runs on the same chat route as every other API, so auth, quotas, the prefix cache and constrained decoding are shared.
- MoE expert streaming (`YUNSHU_ESTREAM_RESIDENT`, experimental, off by default): a fraction of each MoE layer's routed
  experts stays resident in a slot arena (LRU) and the rest are read with `pread` from the checkpoint's safetensors when
  the router picks them (Metal IO straight into free slots; no pack step, no fallback reader). Memory admission counts only the resident share. Qwen3.8-Flash-Next oQ2.5e (M5, 1K prompt, page cache off, P5Plus):
  resident 48 tok/s at 77.6 GiB; 75% resident 21.5 tok/s at 67.7 GiB; 50% resident 13.2 tok/s at 57.3 GiB; prefill TTFT
  3-4 s resident versus 16-28 s streamed. Streamed layers run the same fused router + expert kernels (or the resident
  `SwitchGLU` call) on the arena's slots, so output equals the resident run: round-driver A/B at 75% resident on
  Flash-Next, 10 items, 0 mismatches, spec on == off. [Guide](docs/guides/EXPERT_STREAMING.md).
- Architecture packages (`yunshu_engine/arch`): each family declares its blocks, checkpoint aliases, prefill-only
  caches, traits and speculative heads as data; speculative decode selection reads the manifests and an engine-wide
  guard rejects new per-family branches.
- Console: a Verification tab under Diagnostics (`#/qa`) shows recent verification runs, the cells that are not green and coverage per kind of item. It reads `GET /v1/yunshu/qa/{runs,runs/{run_id},runs/{run_id}/cells,runs/{run_id}/sessions,coverage}`, read-only views of the result store in the new `YUNSHU_VERIFY_RESULTS` setting (unset: 404 naming the setting).
- `YUNSHU_KV_QUANT_BITS` (`auto`, 2, 3, 4) works for text models on the round driver: KV is stored affine-quantized
  (memory only; each step dequantizes, so long contexts decode slower than bf16 until the shared KV codec block lands).
  Quantized replies are not stored in the lossless prefix cache. Default stays bf16.
- Driver metrics: inter-token latency, prefix-cache hit/miss counters, admit/APC latency marks; `YUNSHU_MAX_LORAS`
  caps the per-row LoRA bank.
- Speculation windows on the generic layer roll back through cache transactions, so models whose cache
  `trim` cannot cut (DeepSeek-V4 sliding window plus compressed KV, GLM-5.3 recurrent and pooled state)
  can draft; the DeepSeek-V4-Flash checkpoint's own DSpark head loads with `YUNSHU_GENERIC_HEAD`
  (experimental, off by default) and concurrent rows draft side by side.
- Qwen3.5 MoE checkpoints with an MTP head (`qwen3_5_moe`) load it and draft with it on the round driver; draft off is unchanged (identity and KLD equal to the previous release).
- `yunshu prepare <model>`: one-time repack of Flash-Next's PLE table for faster cold starts (cold TTFT -22..-26% at 1K, -5..-9% at 8K, lossless). It checks free disk first, shows progress and an ETA, skips a finished pack, rebuilds a partial one and `--remove` undoes it. `YUNSHU_PLE_STORAGE` now defaults to `auto`: the prepared copy is used when it matches the checkpoint, `ssd` otherwise (`ssd` forces the repack off); the load log names the storage and why and hints at `yunshu prepare` once. The console's model page has a "Prepare (faster cold start)" action with a prepared badge, progress, cancel and remove (`GET|POST|DELETE /v1/yunshu/models/{id}/prepare`).
- `/v1/yunshu/status` and `/v1/yunshu/requests/recent` report `dropped`: finished-request rows pushed out of the full 512-row console ring (the oldest row goes first).
- Opt-in draft-LM (`YUNSHU_DRAFT_MODEL`) and Gemma-4 assistant (`YUNSHU_GEMMA4_ASSISTANT`) drafters on the round driver's generic layer.
- Dev releases: every push between patch releases is published as `X.Y.Z.devN` (PyPI pre-release, `pip install --pre`) and a GitHub pre-release. Each dev release's notes list only what changed since the previous dev release; the patch release collects them all.
- Benchmark harnesses label a context length by the served turn-1 prompt tokens (template included) and fail a cell whose served length is off.
- `docs/guides/MODEL_BRINGUP.md`: how a new model family is brought up on the round driver and arch packages, with the acceptance checklist and the GLM-5.3 and DeepSeek-V4 worked example.
- `YUNSHU_GENERIC_HEAD` loads GLM-5.3's one-layer checkpoint MTP head on the generic layer as a row drafter (`round_driver/mtp_head.py`), experimental and off by default.
- Generic-layer decode windows take row-invariant kernels (`kernels/hc_rows.py`, `kernels/window_rows.py`, `kernels/window_ssm.py`), installed whenever the generic layer runs, with no setting.
- Qwen3-Omni accepts video input (`video_path` on the Omni stream and `/v1/omni/speech/stream`; a file path, data URI
  or URL; frames are sampled with mlx-vlm's `load_video`). A real run read 16 frames as 196 video tokens and answered
  correctly with speech.
- Realtime with a native Omni model: when the session asks for input transcription (GA `audio.input.transcription` or
  beta `input_audio_transcription`), the audio turn is transcribed in the background and reported as
  `conversation.item.input_audio_transcription.completed` / `.failed`; the next turn's history carries the transcript.
  The user item is emitted too.
- `yunshu-verify gpu --device auto|m5|m3` runs a check on the M3 helper when every model is on its allowlist and no selected cell makes a timing, memory, golden, identity or quality claim (it falls back to the M5 and prints why); `yunshu-verify costs` reports GPU minutes per gate kind, model and phase with failure causes and queue wait; `yunshu-verify recalibrate-est --model ID` lists the cells whose stored time estimate the recorded runs would change.
- Realtime sessions: `session.update` is validated against an allow-list, malformed or binary frames and failing handlers no longer end a session, `response.cancel` by id works, GA `turn_detection` `create_response` / `interrupt_response` are honoured, WebRTC calls get the same key, model and quota checks as the WebSocket, the WebSocket key subprotocol works on `/v1/responses` and `/v1/stream`, and the live-secret limit is per key.
- Per-request LoRA keeps working on block-bound layers (the adapter written at request time is seen by the dense decode and the blocks); a served check on Qwen2.5-3B with a rank-8 adapter equals the pre-block build and differs from the base model.
- `YUNSHU_YARN_FACTOR` (default 1, lossy quality option, read at model load): YaRN context extension for Qwen3.5 / Qwen3.5-MoE (factor 4 takes Qwen3.8-27B from 262144 to 1048576 tokens); every rotary module including the MTP head is scaled, checkpoints that already declare rope scaling and other families are refused.
- Expert streaming learns which experts to keep: seed + LRU residency merges the misses online, engine stats show hits / misses / bytes read. Replies are identical. (`YUNSHU_ESTREAM_WARM_LAYERS`, an experimental fill-the-most-spread-layers option, was measured and deleted; there is no such setting.)
- `YUNSHU_PREFILL_GDN` now also selects the Flash-Next split-prefill GDN recurrence (default `step` unchanged).
- `scripts/research/prefill_phase_profile.py` decomposes cold prefill per phase (GEMM, attention, tail).
- Diffusion / PEFT LoRA accept quantized layers, so a 4-bit Z-Image transformer takes adapters.
- `YUNSHU_RESPONSES_STORE_MAX_BYTES` (default 256 MiB, 0 = no byte cap) bounds the in-memory Responses store behind `store: true` / `previous_response_id` next to the 1024-entry cap: least recently used responses go first, the newest is always kept, evictions are counted (`evicted_by_bytes` under `stored_responses` in `GET /v1/yunshu/memory`), and an evicted `previous_response_id` answers 404 `previous_response_not_found` naming the setting. Retention is described in [API surface](docs/guides/API_SURFACE.md).
- Idle memory covers every engine: each engine (LLM runner, image, speech, ASR, embedding, rerank) registers what it keeps only for its next request (replay blocks, restore buffers, the ANE program, the lazily loaded Z-Image ControlNet) with the one idle timer, which runs those releasers before the allocator pool is cleared. `GET /v1/yunshu/memory` reports `idle` with the trim counters and, per owner, `count` / `bytes` / `failures`. Verify cells `idle_return_{embeddings,tts,image}` check that a trimmed engine returns to its baseline (passed on Qwen3-Embedding-0.6B, Kokoro and Z-Image-Turbo).
- `GET /v1/yunshu/cache` takes `limit` (default 500, max 5000) and `offset`; `count` stays the total and the page is echoed. The console reads `/v1/yunshu/cache/tiers`.
- `yunshu-verify ab` exits 4 with `NO VERDICT: <reason>` when it ends without a PASS / FAIL verdict (underpowered cells dropped the suite, impact analysis found nothing affected, `--skip-stages` emptied the suite, refequiv replaced every stage, all cells N/A); `ab-wait` follows. Exit 0 now means PASS only.
- `gpuq ledger --days N [--causes]` (also `yunshu-verify costs --ledger N`, `--causes N`) classifies each GPU minute from the run records: useful, control (the base arm a comparison needs), re-measure, discarded timing, verdict FAIL, failed (by cause), cancelled, with the ten largest causes by label stem. A timing job whose quiet wait times out now yields to the next runnable job and reopens its quiet window, at most `GPUQ_QUIET_DEFERRALS` times (default 3), and never leaves the GPU idle; `gpuq status` names the interfering process. A requeued verify session resumes with `--skip-done`.
- The PERF_TREND appender (nightly housekeeping, once per merged A/B run, 14 days) writes only runs that have a measured speed or concurrency verdict: base and candidate numbers per cell, the cells that moved beyond noise (the three largest moves for a flat run) and a count of the rest. Harness errors, not-run / inconclusive / underpowered stages, drift and identity-only failures are skipped. See [Verification](docs/guides/VERIFICATION.md).
- Unit tests carry a tier marker (`cpu`, `mlx`, `e2e`, `gpu`; `tests/support/tiers.py`): `just test-tier cpu` runs one tier and `python3 scripts/dev/test_tiers.py` counts them; the full suite still runs every tier. Mutation testing of the core invariants (about 190 one-line mutants, 77 survived) added tests that kill 72 of them: memory-admission boundaries, samplers, JSON-schema rollback, SSE framing, reasoning gate, APC match arithmetic, stop holdback, tool-call parsing.
- Comparison harness (`scripts/research`, local only): `fullcmp_run.py --direction-only --raw-root DIR` runs a one-rep ranking run on a host that fails the quiet gate (the gate records each CPU holder with its command, parent chain and agent session instead of refusing; every cell carries `direction_only=true`, and the audit and the results store reject it); `tfbench.py --part conc_decode` measures decode-only concurrency after a warm prefill and rejects runs whose cache hit is under 90 %, whose first token takes over 25 % of the run or whose streams do not overlap; Flash-Next recipes for a competitor and Splash are marked as different weights; `fullcmp_installed_versions.py` lists the installed competitor versions. See [Full comparison](docs/guides/FULLCOMPARE.md).
- `yunshu top` is a live terminal dashboard (it was a one-shot status table on a timer): models, every request in
  flight (stage, tokens, tokens/s, TTFT), engine tokens/s sparkline, memory owners and admission verdicts, APC hit
  rate, speculative acceptance and recent errors; sort, filter, pause, select a request for its detail; fits 80
  columns and works without colour. `--once` and `--json` print one frame / snapshot for scripts.

### Changed

- Internal rename, clean break: `RequestOutput.token_text` (a `new_text` alias) is removed; read `new_text` (no alias kept, pre-1.0).
- Text-only checkpoints load through mlx-vlm's text model classes like every other checkpoint (one loading path): `Engine(text_mode=True)`, `round_driver/textlm.py` and the text library's cache-class branches are gone. mlx-vlm is now a core dependency (a base install used to serve text only with the `vision` extra); mlx-lm stays for the tokenizer wrapper, sampler helpers and LoRA tuner. A model type only mlx-lm implements (bailing_moe_v3, gear, gptj, nanbeige, olmo_hybrid, plamo3, talkie) is refused at load with a message saying so. gpt2, gpt_bigcode, granite, granitemoe, internlm3 and minicpm load through mlx-vlm and are not verified (their mlx-vlm text class differs from mlx-lm's in the 11-28 sweep). The draft-model drafter (`YUNSHU_DRAFT_MODEL`) loads its model through mlx-vlm too.
- Generic-layer decode rows (Gemma-4, GLM, DeepSeek-V4, ...) all run in lockstep: windows of speculative / jump-forward rows, rows with a hidden-state drafter or drafter taps, per-request LoRA rows and timed drafter rows share the projection calls of the round instead of one upstream call per row (identity receipts: solo == concurrent, spec on == off per family, pending); the serial loop and its `generic_rows_serial_*` counters are gone.
- `POST /v1/omni/speech/stream` takes `history` (earlier text turns) and the Thinker's own sampler (`temperature`, `top_p`, `top_k`, `min_p`, `seed`); the Thinker row was always greedy and single-turn. Speculative drafting stays off on the speech route (the Talker reads a hidden state per committed position).
- A failed lane self-test (packed Qwen3.5 layer off) and the fp16 / fp32 ragged-attention fallback are counted in `/debug/kernel-fallbacks` (`lane_selftest_failed`, `ragged_attention_dtype`).
- `/debug/ssd-cache` reports the prefix cache's SSD tier (it always answered inactive).
- Console: a page-by-page audit (every page and dialog at 1440 / 1024 / 390, light and dark, on eight-model data) and its fixes: table names wrap instead of truncating (breaking after a slash, underscore or hyphen first), the Keys table fits its card, the Diagnostics page no longer shifts on first load or when an offline engine returns (the resource tiles, the CPU row and the offline health rows hold their place), the API reference has one name everywhere, same-row buttons share a height and radius, the Models toolbar no longer overlaps its search box at 1024, Model detail's tiles no longer collapse at 1024, and the status island opens from and closes into the tapped capsule's real rectangle (the top-bar pill on a phone) on its real box with no scaling, oval or blank frame.
- Console: every shell alert is a one-line capsule in the status band's own shape (connecting, offline with how long and when the next try is, no engine, a refused token with the token form in a popover, paused / restarting, busy, an action's result, a model load failure, the two watches), stacked at the right end of the status row (two shown, then a "+N" capsule) instead of paragraph banners over the page; the long explanations moved to the tooltip.
- Concurrent decode on models that carry mRoPE state (Qwen3-Omni, the Qwen-VL family, GLM-OCR) shares projections and
  the stacked sparse-MoE block across rows instead of one upstream call per row (Qwen3-Omni-30B-A3B model step, 512-token context: 8 rows
  85.7 -> 57.4 ms, 4 rows 42.0 -> 31.3 ms; 8K context 4 rows 48.7 -> 39.9 ms; a served 4-stream run at 8K showed no
  difference beyond its +-7-10% noise, the per-row host work of the driver dominates there); one speculative window or drafter row no longer makes the other rows of the
  round serial; the sparse-MoE sort threshold is read from source once per class (it cost ~100 ms of host time a step
  with two rows); bf16 dense checkpoints with an odd projection shape stay on the shared-forward dense layer. Rows are
  bit-identical to their solo runs.
- Prompt-copy drafting is one block for every layer kind (`blocks/copy_draft.py`), driven by what the layer declares (the widest chain its verify is certified bit-equal for) instead of per-family code: Qwen3.5 and Flash-Next MTP rows take a copied run in place of the head's chain for a round (Flash-Next code edit / verbatim +39..+73% tok/s, tokens per round 2.0 -> 7, token ids identical), the DFlash rows of both families ask the same block, and the opt-in n-gram rows of the generic and dense layers take copy windows too. A copied run no longer trains the head's per-depth acceptance rates. The per-family copy modules (`arch/qwen4/flashnext_copy.py`, `arch/qwen35/dflash_copy.py`) are gone, and every arch manifest now declares `copy_draft` (a new optimization must say engaged or excluded with a reason per layer kind: `path_matrix.json` `layers`, tests/unit/test_optimization_declared.py).
- Generic-layer speculative windows are documented as what they are: bitwise equal to plain decode (one-token arithmetic per window position), alone or beside other rows. New T1 checkpoint `tiny/glm5_mtp` (tiny GLM-5.3 with its MTP head) and `scripts/research/generic_spec_window_probe.py` (mixed-length windows with partial keeps against plain decode; spec on == off with the real head and an oracle drafter; accepted length reported).
- Fast-kernel eligibility (the verify qmm sg8 / mma / vk / group / swiglu routes, add + RMSNorm, the row-exact qmv tiles, the sparse-MoE verify gather, packed and int-code linears, the verify SDPA split) is one registry, `kernels.select`: every decline is counted with its reason (`select.declines()`, `select.decline.<op>.<impl>.<reason>` engagement counters), and the private `*_eligible` / `*_supported` functions are gone. Answers are unchanged (decision tables recorded on the previous commit for Qwen3.8-27B, Flash-Next and Qwen2.5-7B replay identically).
- Memory admission (`YUNSHU_MEMORY_ADMISSION`) runs through one ledger for every host: the image, speech, ASR, embedding and rerank engines hold a request in the queue under memory pressure the same way the LLM / VLM runner does (the first request of an idle server is always admitted; scheduling only, outputs unchanged).
- Prefill ordering: a prompt up to 3x shorter than the longest waiting one (at most 16K rows) goes first, and the jumping step holds only prompts within 3x of its shortest. Qwen3.8-27B mixed-length soak, one run each: late 8K p99 TTFT 56.5 -> 9.0 s, 32K 63.6 -> 67.2 s.
- Scheduling and memory admission each have one decision point: the auxiliary-yields-until-aged rule (gateway wait,
  runner slice filter, queue order) lives in `serving/work_scheduler.POLICY`, and every host's memory admission (LLM runner,
  image, speech, embedding) is judged by `MemoryLedger.judge`. The LLM runner now reports the KV its running requests
  have not yet materialized, so an image / speech / embedding request admitted next to them waits for that room
  (one direction: the LLM runner's own admission does not yet count another host's reserved-but-unallocated
  workspace). A non-LLM request held 120 s behind running work is refused with 503 + `Retry-After` (`memory_busy`)
  instead of waiting without end; `/yunshu/memory` `admission` counts verdicts per request.
- Concurrent decode rows of a sparse-MoE model on the generic layer (Qwen3 / Qwen3-Omni MoE, GLM-5.3, DeepSeek-V4 and any other block with routed experts and a router) run one stacked call of the MoE block per layer instead of one call per row; each row's output is bit-identical to its solo run (`moe_rows` counter in `/v1/yunshu/status`).
- A bf16 dense text checkpoint (Llama / Qwen2 / Qwen3 style, with or without projection biases) now runs the dense layer, one forward for all decode rows, instead of one upstream call per row; the float projections read the weight once for the rows (multi-row GEMV with the bits of the one-row call).
- `/v1/chat/completions` answers `400` for `modalities: ["audio"]` or an `audio` object on a model whose card has no audio output (the field used to be ignored and the reply was text only).
- The `x_yunshu` stats on a stream (usage chunk / `message_delta` / `response.completed`, and the `: yunshu-stats` comment before `[DONE]`) are stamped on the event by each protocol's serializer instead of a middleware that re-parsed and rewrote the finished SSE bytes. Wire content is the same except that events keep the serializer's own JSON escaping (the Messages usage event no longer switches to non-ASCII escaping).
- Responses and Messages answer `400` when `tools` come with a structured output (`text.format` json_schema / `output_config.format` / `response_format` / `grammar`) and the tool choice is not `none`, as chat and Gemini already did: the schema mask over the whole reply made a tool call impossible and the call was dropped silently. One rule (`wire/parsers/tool_schema.py`) serves all four protocols.

- Responses: `incomplete` carries only the spec reasons (`max_output_tokens`, `content_filter`). An engine-side stop the client did not ask for (finish `abort` / `cancel` / `error`) is now `status: "failed"` with a typed `error` (`server_error`), `response.failed` on a stream and a `failed` body without `incomplete_details` otherwise; a client cancel stays `cancelled`.

- One `MemoryLedger` (`yunshu_engine/memory_ledger.py`) replaces the model manager's weights tracker, `ProcessMemoryEnforcer`, the gateway's memory-pressure read, the post-load pressure check and the runner-owned idle timer: loaded models hold weights leases, one `plan_fit` serves the load, `fit_check` and the console preview, and one eviction policy and one idle-return timer cover every model kind (a server that only serves images or speech now trims its buffer pool when idle). LLM admission arithmetic is unchanged (`HostAdmission`, moved verbatim).
- A load plans memory and model slots together and raises `MemoryError` before evicting anything: a load that cannot get a slot no longer evicts an idle model for the bytes first.
- Image, TTS, ASR, embedding and rerank requests pass the ledger's admission (wait for headroom, hold a workspace lease, count as GPU-busy) with measured working sets (`workspace_estimates.py`; Z-Image-Turbo 512² 5.1 GiB, 1024² 13.3 GiB untiled, above 1 MP 5.1 GiB tiled; Kokoro 0.8-2.8 GiB; Qwen3-TTS 1.9-13.4 GiB; Qwen3-ASR 1.0-3.0 GiB). The inline image estimate (`width*height*2*16`, about 400x under the measured 1024x1024 peak) is deleted. A 1024x1024 image now reserves 13.3 GiB, so on a small Mac it waits or is refused (507) where it used to run into swap.
- Realtime text responses no longer stream tool-call markup as `response.text.delta` / transcript deltas (the function_call items are unchanged and
  `response.text.done` carries the visible text), reasoning-state tokens no longer enter the text deltas or the stored transcript, and completion tokens are
  counted per visible token when the engine reports none. The session now lives in `yunshu_gateway/realtime/session.py` and builds its engine call and output with the shared pipeline.
- Non-stream chat bodies (and Ollama `stream: false`) are the fold of the stream: one generation path per protocol. Visible differences:
  the message text is no longer `.strip()`ped (the stream never was, and Ollama's server returns the concatenated stream
  chunks untrimmed); `usage.completion_tokens` is the engine count (an empty reply reports 0, was a guessed 1); a
  non-stream chat memory refusal carries `code: "oom"` like the stream's error; tool-call ids are unique per request
  (`call_<20 hex><n>`, were `call_0`, `call_1` on streams); `timeout` bounds the gap between tokens (as on streams), not the whole call.
- Non-stream `/v1/responses`, `/v1/messages` and `/v1/completions` bodies are the fold of their streams too. Visible differences:
  text is no longer trimmed around tool calls and in Responses messages; a forced `tool_choice` is enforced by the grammar and the
  tool-call streamer on both modes (the assistant prefill is gone); an `incomplete` Responses body carries `incomplete_details`;
  Messages `tool_choice: "none"` strips call markup on the stream as well; engine failure text no longer appears on a non-stream 500
  body. `/v1/completions`: `echo` with `logprobs` returns the prompt tokens' logprobs on every request (the non-stream body only did
  when `prompt_logprobs` was also sent); with several prompts each choice keeps its own prompt; a client disconnect aborts the whole
  request instead of returning the partial choices; a memory refusal is a typed `memory_error` on the stream too.
  Anthropic `usage` objects (body and `message_delta`) list `output_tokens` last (`input_tokens`, `cache_creation_input_tokens`,
  `cache_read_input_tokens`, `output_tokens`); same keys and values, only the JSON key order moved.

- The load-time memory check reserves KV headroom (25% of the weights) only for models that decode with a KV cache (LLM, VLM, speech-to-speech, OCR), read from one `ModelType.needs_kv` instead of a hard-coded TTS / ASR exemption in three places. Image, embedding, rerank, classifier and decision models were admitted with a reserve they never use; their fit check and the console impact preview now need 20% less. LLM numbers do not change.
- Chat streaming with reasoning, tool calls and logprobs together sends a reasoning delta in the same chunk as its own token's logprobs (12 chunks instead of 13); content, logprobs, tool call and usage are unchanged. This is what the other streaming paths already did.
- `yunshu eval` runs through the server's `/v1/evals` runner (one eval implementation): the CLI keeps the datasets and
  prompts and creates an eval with the new x-yunshu grader `yunshu.answer_match` (choice letter, last number, any-of
  strings, or Python tests run in the code sandbox). HumanEval is now graded by running the item's tests (it compared
  the reply with the reference solution text before) and its sample items carry tests; a question the server could not
  answer is reported as errored and fails the command instead of counting as wrong. `yunshu bench inference` (a direct
  mlx_lm run, a second serving path) is removed; `bench latency` / `throughput` measure the served engine.
- `YUNSHU_DIFFUSION_SCHEDULER` accepts only `''` and `euler` (the two schedules that run); `ddim`, `dpm_plus_plus`,
  `euler_ancestral` and `lms` were accepted and ignored, they are now refused at startup.
- Embedding, reranker and scoring engines release the Metal buffer cache and collect garbage on unload (they only dropped their model references before); every non-LLM engine shares one start / stop.
- Qwen3-Omni speech now runs its Thinker as a row on the round driver: concurrent voice turns run as concurrent rows (the old single-flight lock and the separate generate_stream path are deleted), and the omni engine reuses the served engine's weights instead of loading its own copy. Text and audio match the old path except one exact bf16 logit tie.

- Concurrent requests on generic-layer models (Gemma 4 first) share each projection's weight read: 8 concurrent
  gemma-4-e4b streams decode 53 -> 173 tok/s in total, with every stream bit-identical to running alone.
- Row lockstep also shares quantized projections (affine 2-8 bit, mxfp8/mxfp4) across concurrent rows on generic-layer models, bit-identical to one row alone; GLM-5.3 and DeepSeek-V4-Flash rows now share their dense projections (no speedup yet: their expert gather and MLA still run per row). Layouts the row-exact kernel cannot take are counted under `/monitoring/kernel-fallbacks`.
- Concurrent rows on MoE generic-layer models also share one routed-expert gather per layer (bit-identical to one row alone): DeepSeek-V4-Flash 8 concurrent 7.53 -> 8.10 tok/s, GLM-5.3 8.9 -> 9.3 tok/s, single-stream unchanged.
- internal: the serving engine modules are renamed `engine.py` / `batch_runner.py` / `engine_load.py` (classes `Engine` / `BatchRunner`); import paths change for embedders. No alias is kept.
- Generic-layer verify windows match one-token decode bit for bit where measured (teacher-forced, k=2 and k=4): DeepSeek-V4-Flash code 0/96 to 96/96; Gemma-4 E2B 0/48 to 48/48 and Qwen2.5-7B 0/48 to 48/48 (M3); a tiny random-weight Nemotron-H-style model 0/48 to 48/48 (M3, real checkpoint pending).
- `yv ab` identity counts generic-layer row drafters: the engaged line names `ngram`, `head`, `draftlm` or `assistant`, and the spec-off arm turns off `YUNSHU_VLM_DRAFT`, `YUNSHU_GENERIC_HEAD` and `YUNSHU_NGRAM_DEFAULT` and drops the draft-model and assistant paths.
- The dense round-driver layer is chosen by structure and says why it declines: the engagement log and the `dense_layer_unsupported` fallback counter carry the first mismatch (QK-norm, sliding window, float projections, ...). The accept rule and drafter contract of speculative decode live in one block (`blocks/speculative.py`).
- The Qwen3.5 family (DFlash, MTP lane, tree verify, packed forward, omlx verify kernels) lives under `yunshu_engine/arch/qwen35`; old import paths stay as aliases.
- The Flash-Next (Qwen4) family lives under `yunshu_engine/arch/qwen4` (layers, MTP and DFlash heads, PLE store, family kernels); the old import paths stay as aliases of the same modules.
- Plain decode rows (no drafter, grammar, processors, penalties, logprobs or sampling) queue the next step
  before reading the current one on every model layer and for any number of rows; this replaces the
  generic-only single-row pipelined path with one step function. Output is unchanged. Qwen2.5-3B, 8K plain decode:
  159 → 182 tok/s.
- Text-only models use the round driver's dense or generic layer for every request, including single-row decode and the
  prefix cache (APC); the `path_matrix` text column is removed.
- A prompt too long for the memory budget answers the spec's context overflow: OpenAI routes 400 `context_length_exceeded`, Anthropic 400 `prompt is too long: N tokens > M maximum`, with `error.yunshu` carrying `reason: memory_limit` and `fits_tokens`. Agent clients auto-compact on it. Other memory refusals keep 507.
- `reasoning_effort` outside the OpenAI / Anthropic vocabulary (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) is a 400 that lists the accepted values, on chat, responses, completions and messages. `output_config.effort` is checked the same way.
- Seeded sampling uses the keyed sampler (`keyed_sampling.py`, noise hashed from seed, position and token id), so a seeded run does not reproduce `mlx_lm` `make_sampler` streams.
- Prompt-length checks on `/v1/chat/completions`, `/v1/messages` and `/v1/responses` count tokens on a worker thread with a per-text memo, so a long prompt (or a multi-turn history) no longer stalls other streams on the event loop. Status codes and counts are unchanged.
- Generic-layer models decode each concurrent row with its own call, so concurrent output equals solo output; the lockstep batched path is removed.
- Release process: the release gate runs its stages fail-fast, its long stage checks 32K–128K identity and prefix-cache reuse, and GPU checks that passed are reused when only docs or tests change.
- Release verification: a `memory_ladder` cell runs a 1K–64K context ladder in one model session (each rung must answer or return the engine's memory refusal; the admission estimate may fall short of the measured peak by at most 5% and 0.5 GiB; after idle, retained memory must have a census owner). The old `verify_*`, bench and regression checks now run as cells.
- Developer scripts: 221 one-off research probes, concluded experiments, superseded bench and regression scripts and `scripts/dev_setup.sh` are removed; none had a live reference (`just setup` replaces `dev_setup.sh`).
- Removed `YUNSHU_GENERIC_LANE` (experimental, default off): its A/B lost on Gemma 4 E2B (decode -27..-33%, follow-up decode -35..-42%, cold TTFT +2..+16% at 1K/8K), so the generic-layer lane conversion and its NAX enable are deleted. Generic-layer models keep their stock projections.
- Memory: a reply is not kept as a decode-tail cache when the client sent the history back without its reasoning (that next prompt can never reach it). W10 128K thinking trace, content-only client: APC steady footprint 23.5 → 12.4 GiB, peak 23.5 → 14.3 GiB; turn-2 hit unchanged (131072), turn-2 time 4.6 → 4.2 s. Clients that send reasoning back keep the store and hit it.
- Memory admission measures the cache cost per token and the prefill workspace for every layer kind at load: the packed Qwen3.5 and Flash-Next layers through their own prefill path (contexts 2048 and 32768), the generic layer through its upstream forward. With APC on, the estimate counts the end-of-prefill checkpoint flush (1.15 x the prompt's KV bytes). Qwen3.8-27B: the estimate was 23-40 % short of the measured peak at 8K, 32K and 64K; `memory_ladder` now passes with zero swap, and the Flash-Next ladder no longer swaps the host. 8 concurrent 32K prompts with `YUNSHU_MAX_MEMORY_GB=48`: all 200, Metal peak 47.69 GiB, zero swap.
- Flash-Next with `YUNSHU_KV_PRECISION=int8` now fails the load naming the setting instead of logging a warning and
  continuing.
- Sliding-window and generic-layer families (Gemma 4, GLM-5.3) run the model's own prefill: the generic split-prefill
  stack and `YUNSHU_SPLIT_WINDOWED` / `YUNSHU_SPLIT_ROUTED` are removed. Gemma-4 E4B warm TTFT was +35.6 % at 8K and
  +26.8 % at 32K slower with the split for about 1 % cold gain; GLM-5.3 warm TTFT was 6-40x slower.
- Unloading the last resident model restores every upstream class patched for serving; Qwen3.5-2B unloaded and reloaded
  three times gave identical greedy output each cycle.
- `YUNSHU_GENERIC_HEAD` is a stable opt-in option (no longer experimental): DeepSeek-V4-Flash's DSpark head with
  streamed experts fits (peak 50.7 GB, no swap) and is token-identical with speculation on and off (7/7).
- `YUNSHU_SDPA_CHUNK` is a stable opt-in option (about 1 bf16 ulp off on causal masks; peak 252 -> 75 MB).
- The gateway streams chat, Anthropic, Responses and legacy completions through one shared event pipeline; wire bytes
  are unchanged (19/19 real-server requests identical to the old build).
- Model discovery (`scan_models_dir`, `scan_hf_cache`, ...) lives in `yunshu_engine.model_discovery`; the gateway no
  longer imports the CLI package.
- Z-Image keeps its transformer 4-bit at run time (resident 15.3 -> 6.5 GB, 4.3 -> 3.25 s per image; PSNR 40-55 dB against the dequantized build).
- Unloading the last resident model restores every upstream class that was patched for serving (a Qwen3.5-2B unload / reload cycle three times gives identical greedy output each time).
- The Omni Thinker turn and `transcribe()` wait for their driver row on the event loop instead of holding a gateway thread per turn, and the Talker yields between frames, so concurrent speech requests and cancels interleave with driver decode; Omni golden text ids, wav hashes and chunk sizes are unchanged on Qwen3-Omni-30B-A3B. The ASR voice-activity gate decodes with mlx-audio's own reader: MP3 and FLAC now pass it, and streamed or truncated WAV headers are repaired first.
- Qwen3.5's `qwen35_yarn_rope` and `qwen35_dual_chunk` patches no longer claim to be applied: they only set flags nothing read. Long-context YaRN is a separate line; do not rely on either name.
- `/metrics` stores each cumulative series once (all 71 metric families and their names are unchanged); the three per-route request recorders are one.
### Removed

- The single-request text engine (`engine_fast`, `engine_stream`, `engine_ngram`, speculative and prefix-cache modules only it used), `BatchedEngine`, the stock BatchGenerator runner, the single-request DFlash / MTP lanes and the EngineCore loop.
- The generic-layer split-prefill stack and `YUNSHU_SPLIT_WINDOWED` (measured slower warm TTFT: Gemma 4 E4B +35.6 % at 8K), ragged-KV and chain-KV caches, `LayerRegistry` adapters, `YUNSHU_ESTREAM_READER` and the host-buffer / pread expert readers, `YUNSHU_PLE_PREFETCH` (prefetch is the default), `YUNSHU_GENERIC_LANE`, `YUNSHU_QWEN4_PREFILL_STEP`.
- Unused modules: `yunshu_control` (token counter and audit log moved into `yunshu_engine` / `yunshu_gateway`), 15 test-only `yunshu_kv` modules, `lora_manager.py` (per-request LoRA lives in `round_driver/lora.py`), `auto_tuner`, `memory_monitor`, `mamba_cache`, `encoder_cache`, `roofline`, `turbo_quant`, 32 `sys.modules` alias shims.
- About 230 superseded one-off scripts under `scripts/` (research probes, old per-framework benchmarks, duplicate smokes), and the `yv` tool and its stage modules.
- Settings renames are clean breaks with no alias (decided 2026-11-20); see the breaking-changes list.

### Fixed

- A resent image prompt on a generic-layer model (gemma-4) restores all but its last token: the tail cut skipped every prompt holding a media token, and the grid floor of a short prompt is 0, so such a prompt had no checkpoint (0 of 362, 647 and 1692 tokens restored; 2048 of 4067). The cut sits one token before the end when the suffix after it is text only.

- A fork-point checkpoint no longer thins the checkpoints of earlier prompts: resending a shorter prompt after a longer one with interior fork points restored 57344 instead of its tip 58624, because the fork point judged the shorter prompt's tip redundant and dropped it. Only the request's tip store supersedes earlier checkpoints.

- A prompt edited below its tip restores the nearest stored point at or below the edit: a prefill stores up to 8 interior fork checkpoints (multiples of at least 8192 tokens, on the prefill alignment; a view of the tip's K/V rows plus one recurrent state, RAM only) besides its tips. A 60K Flash-Next prompt edited at 25 / 50 / 90 % restored 0 tokens (33.8 s, the cold time) because only the tips (57344, 58624) were stored; agentic edits and compaction rewrite the middle of the context.

- The anchor byte budget no longer drops a retained checkpoint that has no written SSD copy: with the disk below the cache reserve (the SSD tier skips every write) a Flash-Next 8K repeat prompt restored 0 tokens ("APC anchors: dropped 2 over the 1024 MiB budget"), because the budget evicts an anchor on the premise that its SSD copy restores it. Without a copy an anchor stays in RAM up to a quarter of the cache byte budget, then memory wins.

- The prefix cache no longer evicts the checkpoint a request has just stored when the same tokens were registered as an anchor by an earlier request: on Flash-Next a resent 30K prompt restored its grid point 28672 instead of its prompt-end checkpoint 29952 (the paired-speed A/A reported `cached_tokens=0` for the warm 32K cells), because the 1 GiB anchor budget dropped the largest anchor, the new entry, on every store.

- The prefix cache keeps a warm prompt's checkpoint across a burst of small requests: the entry-count cap was 16, so a dozen decode samples and cold prompts evicted a 8K warm checkpoint (and the 32K ones) while the 32 GiB byte budget was nearly empty; the paired-speed A/A of Qwen3.8-27B and Flash-Next then reported `cached_tokens=0` for the warm cells. The cap is 256 (bookkeeping only, the byte budget decides).

- Five mlx-vlm text classes that every text-only checkpoint now loads through behave like the text library again (`upstream_fixes.py`, tracked in vendor.json, each with a test that failed without it; found by the text-family sweep): Gemma 3 keeps a shipped untied `lm_head` (upstream overwrote it with the embedding); Qwen3-Next and Kimi-Linear normalize q / k with the reference eps (`1e-6 / head_dim`; mlx-vlm's Qwen3.5 already did); LFM2-MoE routes with sigmoid gates, the expert bias selects only and `routed_scaling_factor` applies (upstream used a softmax and added the bias to the weights); MiniCPM3 scales token-id embeddings by `scale_emb` like passed embeddings (every decode step was unscaled).
- A text-only checkpoint of a vision-language class (OpenJev, a text-only Qwen3.5 stored as `language_model.*`) loads through the one loader again: the vision / audio towers the class builds from default configs are dropped when the checkpoint holds no tensor for them (the loader switch had failed with "Missing 393 parameters").
- A stand-alone checkpoint of a model type whose mlx-vlm package ships only a language module (mistral4) is refused at load with a message instead of an `AttributeError`.
- `tree_verify.reserve_decode` (one attention-cache growth per reply instead of one per 256 rows) compared against the text library's `KVCache` while the served cache is mlx-vlm's, so it reserved nothing on Qwen3.5 rows; it matches the served class again.
- The decode credit after a prefill step has no absolute 75 ms floor any more (it is `YUNSHU_DECODE_TAIL_SHARE` x the step's time): the floor was sized for 27B-class decode steps and, once the credit applied to every driver, owed a small model's rows dozens of ~1 ms decode steps after each short prefill step. A new 4K request beside two decoding streams on Qwen3.5-2B: first token 1.07 s -> 0.62 s (the value before the credit reached every driver); Qwen2.5-7B (1.21 s, decoders 3.8 -> 19 tok/s) and the 32K cases on Qwen3.8-27B / Flash-Next are unchanged.
- A model mlx-vlm supports no longer needs a Yunshu family entry to be served correctly. The chat format is read from the checkpoint itself
  (tokenizer_config `response_template`, then the tokenizer's special tokens and probe renders of the chat template): reasoning markers, the
  framed-message output of Inkling-2 (header, recipient, kinds), the tool-call format and its forced-choice grammar, thinking off and the
  effort rungs, the token that ends an assistant turn. One context-length resolver replaces four. The SSD prefix-cache validator learns each
  layer's geometry from the live caches instead of one config width (families with a second attention geometry no longer lose their read-back
  checkpoints). Mixtral, Ministral-3, DeepSeek-V1/V3 and others that crashed on spellings or call conventions the shared blocks assumed now serve.
  A model that cannot serve is refused at load with the reason (architectures only mlx-lm implements, text models without a token embedding), and
  one real generation step runs at load (no trace in the cache, metrics or counters) so a failing family fails the load, not its first request.
  Model types only mlx-vlm renames resolve through the installed libraries' own tables.
- Decoding streams no longer starve under a long cold prefill on drivers without a DFlash drafter (Flash-Next, a Qwen3.8-27B served with the MTP head): the decode credit (`YUNSHU_DECODE_TAIL_SHARE`) was applied only with DFlash, so past 16K positions a stream got one decode step per ~2 s prefill step. Two streams beside a 32K cold prefill: 1.1 -> 13.4 tok/s (Flash-Next), 2.4 -> 12.6 tok/s (27B, `YUNSHU_DRAFT=mtp`); the prefilling request's TTFT rises to 1.47x / 1.49x its solo value (it was 1.04x / 1.12x because the streams were starved). Output is unchanged (`solo_equals_concurrent*` PASS on both). 27B with the DFlash2 drafter was already scheduled this way and is unchanged.
- A conversation's held reply cache is no longer dropped when other requests finish: the restore pool's aging (3 finished requests nobody took it) also released every standing reply cache in the process, so a follow-up could fall back to the grid checkpoint and lose the in-place resume. Only the idle trim (30 s after the last request) drops standing caches now, counted in `STANDING_DROPS`.
- Prefix cache, generic text layer: a prefix-cache hit now gives the bits of a cold prefill. Checkpoints of a layer whose prefill is not split-invariant sit only on its prefill atom grid (2048 tokens), so a hit restarts where a cold prefill starts an atom; prompt-end, head, turn-start and interval points are floored to the grid (a hit reuses up to 2047 tokens less than before). The cache key changes (`apc-grid` v3), so older entries are not reused.

- Code execution: an output file the Files store refuses (disk free-space reserve, store full) is listed in the tool result's stderr (name, size, reason, space needed) and counted (`code_exec_output_refused`) instead of vanishing; a Files API upload refused for the reserve answers `507 insufficient_storage` with the space still needed (was 413 `storage_quota_exceeded`); a batch whose result file is refused ends `failed` with that error instead of retrying forever in `finalizing`.
- `x_yunshu.reasons.spec` says what the request did: `drafting` only when a round drafted tokens, `depth_zero` when the request was eligible and rounds ran but the depth allocator chose no drafts, `no_rounds` when no verify round ran (it used to say `drafting` for every eligible request, including solo rows that never drafted). The batch runner's `draft_kind` is `none` when no drafter is attached (it said `mtp` by default).

- The prefix cache enforces its anchor budget at the end of every checkpoint store. After a cold ~230K-token
  27B request the decode-cache store kept a prefill checkpoint as an anchor whose views pinned the 14.3 GiB shared
  K/V buffer (no restore, so no sharing call ran the budget): the RAM tier idled at 28.5 GiB.
- Responses: a request with the hosted `web_search` tool and freeform custom or namespace tools (every Codex
  request that enables web search) answered `response.failed` ("generation failed") instead of running. The server-tool
  loop discarded the client-tools round's stream as if it were an error; it now reads it like any other round.
- Checkpoints no engine can serve are refused at load with a clear error instead of misbehaving later: diffusion language models (`diffusion_gemma`, `llada2_moe`, `nemotron_labs_diffusion`, `sdar`; mlx-vlm installs them, but the autoregressive round driver would decode garbage) name their model type and say diffusion LMs are not supported yet, and a flat-layout image checkpoint (Lance / Wan, no `transformer/` directory) is rejected at load instead of registering an engine whose `generate()` raised `NotImplementedError`. The error shows in the model card `error` field and the server start-up reason.

- Outer-layer complexity: an APC checkpoint write and its eviction cost O(log files) instead of walking every cached file;
  MCP connector SSE replies are framed once instead of re-scanned per chunk; the token-count cache holds a long agent
  history (a transcript longer than 128 messages used to be re-tokenized on every request); the code executor drops a
  deleted container's lock; the verify store reads the stored run files once per process and indexes its metrics, and
  `/v1/yunshu/qa/trends` cuts each series in SQL. The memory ledger lists the gateway's bounded structures as
  `host_structures`.
- Two models in one process no longer share two upstream patches: the DeepSeek-V4 / GLM-5.3 row-invariant hyper-connection window (`kernels/hc_rows`) and the Neural Engine FFN split (`ane_ffn_runtime`, whose runtime was one process-wide object and whose class assignment was never restored) now live on the loaded model's own modules (`blocks.owned`); the upstream classes are untouched, so a second model, or the same model served without the round driver, keeps upstream's behavior. Every remaining process-global patch is classified in `tests/support/isolation_registry.py` (per-instance, stateless, or global with the reason it cannot be per-model yet).
- Gateway scaling: the SSE decoder is linear for one huge feed and for a large frame split across chunks, tool-call reasoning folds each chunk as it arrives (a 16k-event stream stalled the event loop for 17 s), the chat store keeps an in-memory index, and stored conversations keep their items in JSONL with a small header. Tests count operations at n / 4n / 16n.
- DRY sampling indexes its n-grams, so the per-step cost no longer grows with the context (equal to the reference penalties on random inputs).
- Concurrent MoE decode rows are stacked only up to the routed-experts module's own sort threshold (read from its source: 64 in mlx-lm, 32 in mistral_large4, 6 in minimax_m3_vl) instead of a fixed 64, so the stacked and the one-row call always take the same gather kernel; a module whose threshold cannot be read is not stacked. mlx-lm models are unchanged.
- `typical_p` now follows llama.cpp's sampler chain: top-k runs before it (its entropy is taken over the top-k set) and top-p / min-p after it; before, typical ran first, so a request with both `typical_p` and `top_k` drew from a different set. Requests without `typical_p` are unchanged. DRY keeps an incremental index of the row's context instead of scanning the whole context every token (same penalties, no per-token cost that grows with the prompt).
- The multi-row bf16 GEMV that shares dense projections between concurrent rows (Gemma 4 and other generic-layer models) no longer takes shapes whose stock one-row kernel splits K across simdgroups (K >= 16 x N, e.g. a 512 x 8192 projection): their rows could differ from the solo call by one bf16 rounding.
- EmbeddingGemma 2 media given by an http(s) URL is fetched through the shared network policy (DNS resolved once per hop and pinned, private and reserved addresses refused, redirects re-checked, size capped by `YUNSHU_MEDIA_MAX_IMAGE_BYTES`) instead of a bare `urllib` request that followed redirects anywhere.
- Ollama `/api/embed` and `/api/embeddings` (and `/v1/embeddings`, `/v1/pooling`, `/v1/score`, `/v1/rerank` and `/v1/classify`) end with a 499 when the client hangs up, and a call still queued behind other GPU work is cancelled instead of run for nobody (audio and image routes already stopped their engine work; now pinned by tests).
- The omni route's http(s) image / audio / video URLs are fetched through the network policy (every hop resolved, checked against private ranges and pinned, redirects re-checked, byte cap) instead of a bare `urllib` call that followed redirects anywhere; a refused or failed fetch answers 400 (413 over the size cap). A max_tokens-cut structured-output reply and a grammar that cannot be built are pinned by tests (length / incomplete / max_tokens; ValueError, never an unconstrained run).

- Two concurrent requests that carry the same `X-Request-Id` (a retry while the first still runs) each keep their own live record: the second no longer replaces the first in the request list, so the active count, queue depth and admission see both.
- A server-side tool call (web search / fetch, MCP connector, code, shell) is bounded by `YUNSHU_SERVER_TOOL_DEADLINE` (300 s): a call that never answers ends with a typed `unavailable` / `execution_time_exceeded` error the model reads instead of hanging the request.
- An oversized or bad-Content-Length request to a Gemini (`/v1beta`) or Ollama (`/api`) route is refused 413 / 400 in that protocol's own error shape (it was the OpenAI shape).
- A non-stream Ollama `/api/chat` / `/api/generate` or Gemini `generateContent` request whose client hangs up now stops the generation (it ran to `max_tokens`, holding the serial executor); the response cache also no longer serves a hit for a body whose file reference key is written with a JSON escape.
- GLM-OCR and other mRoPE vision models on the generic layer no longer fail on an image prompt longer than the prefill chunk (a 2048 px page, 5334 prompt tokens: "shape mismatch (3,5334) into (3,2048)"): the position index of the whole prompt is built once and sliced per chunk.
- `/v1/messages` stop sequences come from the engine (which already trims the string and counts exactly): with several `stop_sequences` the response `stop_sequence` names the one that fired (it was `null`), and streamed `output_tokens` is the engine's exact count, as on the OpenAI routes; the gateway-side stop scan is deleted.
- A `response_format` JSON schema (and regex / choice / grammar) on Gemma 3 no longer answers HTTP 500 "Invalid buffer size": its tokenizer has one id more than the model head (262145 against 262144 logits) and the constraint mask is now built at the tokenizer width and cut to the head.
- `/v1/responses` non-streaming `logprobs` were never returned (the engine result was read as an object); `tool_choice: "none"` no longer shows raw `<tool_call>` markup in the reply on chat streams or on Responses (stream and not); `n > 1` with `stream` on Responses is documented as a 400. A Gemini `?key=` is masked in the server's access log.
- Gemma 3 (text) prefix cache works: its sliding-window layers used mlx-lm's own `RotatingKVCache`, which has no `meta_state`, so every checkpoint store failed (`cached_tokens` stayed 0); the text model now builds mlx-vlm's `RotatingKVCache` (repeat and partial hits verified, hit == cold). A cache class that cannot be snapshotted is refused at load (engagement counter `apc_not_admitted`, model card `prefix_cache.supported: false` with the reason) instead of failing every store.
- Gemini `generateContent` / `streamGenerateContent` answer a memory refusal as 507 `RESOURCE_EXHAUSTED` and a too-long prompt as 400 `INVALID_ARGUMENT` (both were a generic 500 `INTERNAL`, because the folded chat stream's error code was dropped).
- Docs (all three languages) no longer describe removed settings (`YUNSHU_GRAMMAR_BITMASK`, `YUNSHU_SPEC_UNVERIFIED`, `YUNSHU_PREFIX_*`, `YUNSHU_SSD_CACHE_PRECISION`, `YUNSHU_PREFILL_STEP_SIZE`, `YUNSHU_MEM_PRESSURE_THRESHOLD`) or the deleted text fast path; the chat `user` field is listed as logged-only; `YUNSHU_KV_PRECISION=int8` is documented as refused (not ignored) on Flash-Next and generic layers.
- Long prompts on Qwen3.5 / Flash-Next with an MTP head no longer hold a quadratic amount of memory while the head's prompt prefill is queued behind the first token: the queue bound now counts the head KV versions its graph retains, not only the hidden states (Qwen3.5-2B, 104K-token prompt: peak memory growth 15.2 → 5.8 GiB; 52K: 5.2 → 4.0 GiB; request time unchanged). Output is bit-identical.
- `/v1/responses/compact` and Messages compaction reuse the conversation's prefix cache on Qwen3.8 (27B: 0 of 23.5K tokens cached before; the Qwen3.8 template writes its reasoning-effort system message only when thinking is on, so the thinking-off summary request shared no prefix). The summary request now renders as the default mode and swaps only the generation prompt (`chat_template_kwargs.yunshu_answer_now`, internal), and an empty summary's error names the finish reason.
- `/v1/tokenize`, `/v1/apply-template` and `/v1/responses/input_tokens` render the prompt the way a chat request does: the engine's thinking default (Gemma-4's template enables thinking, the engine defaults it off: a 12-token chat prompt counted 19) and the family message adapter (system text moved by the adapter). Counts now equal `usage.prompt_tokens` / `usage.input_tokens`.
- `/v1/messages/count_tokens` renders the prompt through the model's family adapter and thinking default, so its count matches the messages request (Gemma 4: 38 vs 34 before).
- The idle memory trim returns the raised Metal wired limit even when no heartbeat ran (a generation could leave ~115 GB wired until the next request); the console request feed reports how many events a slow reader missed (`missed`).
- Chat requests without a thinking switch follow the chat template's own default: Qwen3.5 0.8B / 2B no longer open a `<think>` block (and answer in `reasoning_content`) unless thinking is asked for.
- Responses background mode: a cancel that lands before the request registers now stops the generation (it used to run to its end and hold the model busy, so `POST /v1/yunshu/cache/clear` answered 409); the 409 now names the requests still holding the model.
- A request that only fits once the previous reply's held cache is dropped is now admitted (the cache is released for it) instead of refused right after a long reply; `POST /v1/yunshu/cache/clear` stops generations parked for a disconnected client instead of answering 409.
- Gemma 4: tools whose parameters use `anyOf` / `oneOf` (e.g. the Responses computer tool's actions array) compile into the tool grammar instead of answering 400.
- Gemma 4: a forced `tool_choice` (required / a named function) no longer answers 400 "Cannot guarantee forced tool_choice"; the native `call:NAME{...}` envelope is constrained by a grammar (nested objects, arrays, enums, optional keys; union types still fail closed).
- A Qwen4 checkpoint with a bf16 n-gram (PLE) table failed to load ("unsupported PLE quantization"): only quantized tables can be read row by row, so a bf16 table now loads to memory, and an explicit `YUNSHU_PLE_STORAGE=ssd` / `ssd-rows` is refused by name.
- The `grammar_mask_fast` engagement counter sat on a path the round driver never takes (it masks through `ConstraintGuide.mask()`), so the real-model cell always read 0; it now counts there, once per request.
- Flash-Next / Qwen4 concurrent prefills could deadlock in the PLE prefetch: the MLX thread awaiting one span's prefetch
  counted as a disk read, while the prefetch sat behind another span's read that waited for that count to drop. Eight
  concurrent rows hung until the client timeout (tiny Flash-Next: 300 s timeout → 1.82 s; real Flash-Next oQ2.5e, 8 rows:
  4.68 s).
- `logprobs` returns one entry per generated token: the reasoning tag tokens (`<think>`, `</think>`) were dropped from the list
  (Qwen3.8-27B: 47 entries for `usage.completion_tokens` 48, 510 for 512, 4094 for 4096).
- Qwen4 / Flash-Next FP8 PLE n-gram tables (`shard_N` uint8 + scalar `weight_scale`, `ple_quant_scheme`
  `fp8_pertensor`) load correctly: the table scale was applied twice (tiny FP8 pack: max logit error 57 → 1.3,
  argmax restored). Under `auto` an FP8 table loads to memory; an explicit `ssd`/`ssd-rows` refuses it by name, and
  an unknown `ple_quant_scheme` raises naming the value.
- `/v1/audio/transcriptions` refuses a truncated WAV (data chunk longer than the file) with 400 instead of
  transcribing it; a chat request on an embedding-only checkpoint is a 400 (the guard never matched).
- `/v1/responses`: a reply that only calls a tool no longer starts with an empty `message` item, so `output[0]` is
  the call (`local_shell_call`, `computer_call`, `tool_search_call` clients read it there).
- `yunshu` CLI on a Mac with a system HTTP proxy: requests to localhost no longer go through the proxy, so an
  unreachable local gateway is a connection error (exit 2) instead of "unhealthy" (exit 0).
- Gemma 4: a forced `tool_choice` works (it was always a 400); MCP connector requests pass.
- Mixed-length load on Qwen3.8-27B: an 8K prompt no longer waits out a 32K prefill (soak p99 TTFT 56.5 -> 9.0 s),
  and a short prompt does not share a prefill step with a much longer one.
- Flash-Next prefill is split-invariant at any cut, not only 64-aligned ones: a cached restore equals a cold
  prefill bit for bit (the MoE router runs in 2048-row blocks, short tails use a fixed-tile expert gather; cold
  TTFT +0.3%). Decode agreement with an fp32 reference moves by 5 near-tie top-1 flips of 1920.
- Flash-Next / Qwen4: a prompt now prefills on the same span plan whether the prefix cache is on, off or missing,
  and checkpoints sit on 64-aligned cuts. A cache-off cold prompt used other prefill spans than a cached one and
  gave different greedy output (`apc_restore_p6` on Flash-Next oQ2.5e now passes; Qwen3.8-27B traces unchanged).
- A follow-up turn that re-renders the history reuses the previous prompt. Qwen3.5's chat template drops the `<think>` block of earlier assistant turns, so turn 2 diverged from turn 1's cached sequence right after the assistant header, and a short prompt had no checkpoint before that point (9B follow-up `cached_tokens` 0). The start of every assistant turn is now a checkpoint boundary (every assistant turn, so the boundary depends only on the prompt before it), so the turn that stored it and the turn that restores it cut their prefill at the same place. Only families with split-invariant prefill (Qwen3.8-27B / Qwen3.5 packed path) take this cut: on Flash-Next and the text-mode 9B it changed greedy outputs of a cold prompt (a different prefill split), so they get no new cut until they gain split invariance.
- A text-only hybrid model (Qwen3.5 on `mlx-lm`) now persists its prefix checkpoints to the SSD tier: the recurrent layer's `ArraysCache` is written and read back, so a restarted server hits from disk instead of re-prefilling.
- Qwen3.5-family prefill (Qwen3.8-27B) ran the GatedDeltaNet recurrence through `mx.fast.gated_delta_update`, which in MLX 0.32.4 reads the decay as bf16: against the fp32 sequential recurrence its state is 2-23% off and Qwen3.8-27B's KL to an fp32 reference was 0.61 (top-1 agreement 0.88) where the per-token step kernel gives 0.0001. `YUNSHU_PREFILL_GDN` now defaults to `step` (the split-invariant path on the per-token kernel; cold TTFT +0.7-0.9% at 32K / 128K); `chunked` keeps MLX's kernel and `off` is the old "no split-invariant prefill" mode. The setting is part of the APC arithmetic namespace, so existing prefix-cache entries are not reused.
- Memory admission counts the prefill-only expanded K/V a family keeps across prefill spans (GLM-5.3: 11 DSA layers, 704 KiB per token) and charges the process footprint outside MLX against the limit. A streamed GLM-5.3 42.6K prompt was estimated at 14.8 GiB and measured +36.4 GiB. `/v1/yunshu/memory` reports `process.compressed_bytes` (the server's own compressed pages, the per-process swap).
- A rejected draft tail on a pooled-KV cache (DeepSeek-V4, GLM-5.3) could not be cut once its window had completed; such windows now always run in a cache transaction (`round_driver/generic.py`, found by `tests/unit/test_window_rollback_fuzz.py`).
- Mamba2-style mixers in a decode window (Nemotron-H) took the chunked SSM path and wrote state straight into the cache, so a window transaction refused to commit; they now run per position and record their states (`kernels/window_ssm.py`).
- A checkpoint that ships its MTP head as `mtp-weights.safetensors` beside an index that does not list it (Qwen3.5-9B-MLX-4bit, the 0.8B checkpoint) now drafts with that head; the engine used to ignore it and serve plain rows (`draft=off`).
- Prefix cache: a follow-up that keeps the document and asks a new question hits the checkpoint below the final one again (a near-final skip dropped it, so cached_tokens was 0; qwen3.5-9b A/B follow-up now 4928 cached tokens).
- Prefix cache SSD tier: a postponed checkpoint is written when the writer goes idle (a SIGKILL after a long prompt restored only the 42-token head), and an MLA latent (keys-only) cache is no longer dropped as foreign on read (GLM-5.3 restart: cached_tokens 0 -> 32767).
- Console cache clear: the finished reply held for its follow-up no longer refills the RAM cache about 1 s after the clear.
- Forced tool calls end after the call: the reply stays masked to every stop token the model has (GLM-5.3 ends on
  `<|observation|>`, which was masked, so it repeated one call 50 times), and a named `tool_choice` function is one call.
- A Metal out-of-memory step answers as a memory refusal instead of a 500; admission adds the measured 8% under-count
  of its estimate (GLM-5.3, 41K prompt) as a margin.
- DeepSeek-V4-Flash partial prefix hits: short conversations keep their 2048-token grid checkpoint for a sibling
  prompt (0 -> 2048 cached tokens, identical to cold).
- Flash-Next MTP checkpoints read back from the SSD tier were dropped as foreign ("an MTP head layer is QSAKVCache"); a head
  layer may be any KVCache subclass, and a dropped file now says which structural check failed.
- A Kokoro checkpoint (no `model_type` in its config) is served as TTS instead of a text model, OpenAI voice names such as
  `alloy` map to Kokoro voice packs, and an unknown voice is a 400 instead of a 500.
- The model card of a DeepSeek-V4 checkpoint (no chat template; the official encoder renders it) claims tools, parallel calls
  and reasoning with its toggle, a GLM-style template that opens `<think>` itself reads as always-on thinking, and a
  text-only checkpoint served by the VLM engine no longer claims image input.
- Text models on the round driver no longer leak `<|im_end|>` / `<|endoftext|>` / `<|end|>` markers into the reply
  text (streamed segments and the drain tail go through the same cleaner the old text path used).
- The round driver holds the raised wired limit during generation for models above half the recommended working
  set (it was held only between requests since the batch generator was removed).
- Console: nothing could be changed on a default install. With no `YUNSHU_AUTH_TOKEN`, every admin write (settings, CORS,
  keys, model load) answered 401, and creating the first API key locked the console out of its own routes. Callers on
  this machine (loopback peer, loopback `Host` / `Origin` / forwarded-for) now reach the console routes; remote callers
  still need a token or an admin key, a static token still gates everything, and inference stays key-gated.
- Console: the settings list marked 31 settings (models dir, MCP servers, every path) read-only for the owner even
  though the owner may write them; read-only now reflects the caller. `YUNSHU_ADMIN_WRITE_EXEC_SETTINGS` is writable by the owner.
- Flash-Next prefill (round driver): the MoE `shared_expert_gate` (N=1, 8-bit) gave a row different bits for a 3-16 token segment than for a long one, so a prefill tail after an APC hit differed from a cold prefill. The gate is now a row-invariant f32 dot over the bf16 dequantized weight. The numbers change (cross-version drift); identity is checked by `yv ab`.
- Ragged tile attention (bf16 and int8 KV): a non-finite value stored past a row's length no longer reaches the output through a zero probability (0 * NaN); the row's last 64-key step reads V with zeros past its last key. Outputs on finite caches are unchanged bit for bit.
- Metal live-buffer limit (`Resource limit (499000) exceeded`): answered as 507 `gpu_resource_limit` with restart guidance instead of an opaque 500.
- HTTP `logits_processors` (chat, completions, responses, Anthropic messages): processors are Python callables, so any non-empty JSON value failed inside the engine and returned HTTP 200 with empty content. It is now a 400 `invalid_request_error` naming the field; omit it or send `[]`.
- Text models with `YUNSHU_NGRAM_DEFAULT=1`: a greedy request with a constraint (`json_schema`, `regex`, `choice`, grammar) went through the n-gram loop, which does not drive the constraint state machine; with a real tokenizer it dead-ended (HTTP 200, empty content). Constrained requests now take the plain path.
- Text models with speculation: a greedy request carrying `logits_processors` (or the chat `logits_processors` field) went through the n-gram speculative loop, which never applies them; it now takes the plain path that does.
- Flash-Next / Qwen4: a hidden size the fused MoE kernel cannot tile now falls back to the upstream MoE (it failed the request before); fused-kernel installs that do not apply, MoE verify batches past the kernel's 16-row cap, and a Qwen3.5-family checkpoint with neither an MTP head nor a DFlash drafter are logged (the kernel cases also counted at `/monitoring/kernel-fallbacks`) instead of passing silently.
- Flash-Next / Qwen4: with speculative decoding, positions before the sparse-attention start (the first ~2K tokens) verified on tile kernels whose rounding differs from one-token decode, so spec on and off could differ there; Flash-Next now verifies them on the row-exact plan (found from oMLX d403e4605).
- Concurrent requests: a short prompt that arrived behind a long one waited for the long prompt's whole prefill (1K prompts behind a 128K one: 207-243 s). Prompts much shorter than the longest waiting one now prefill first, and the long one still advances. Outputs are unchanged.
- M5: NAX prefill and the prefill attention tiles were enabled only on a device named exactly "Apple M5 Max" with MLX 0.32.3/0.32.4; every M5-generation GPU (M5, M5 Pro, M5 Max) and newer MLX builds whose kernel ABI check passes now use them. Qwen3.5-family models of every size get NAX prefill (it was limited to the 27B shape).
- Idle memory: a heartbeat that fired just before the idle trim could re-wire GPU memory after the trim had released it. The trim now ends the heartbeat window.
- mlx 0.32.4 quantized matvec summed in a promoted float type and mlx-vlm 0.7.12 changed the q/k-norm epsilon; both are corrected in-house so speculation on and off stay identical.
- `/v1/completions` on VLM models: a string prompt was wrapped in the chat template as a user turn (28 extra tokens on Qwen2.5). It is now raw text on every engine, as the text models already were; chat and Messages keep the template.
- A `generation_config.json` with `do_sample: false` now means greedy decoding (temperature 0), as in HF transformers, instead of the API sampling default 1.0; an explicit request `temperature` still wins.
- The `YUNSHU_MTP_BLOCK_SIZE` description (and `docs/CONFIGURATION.md`) now says the unset default is 2 for Flash-Next MTP, which is what the engine uses; it said 6.
- Responses streaming during a long prefill sends a real `response.in_progress` event every 4 s (with the next `sequence_number`) instead of only a `: keep-alive` comment, so clients whose idle timer ignores comments keep waiting (OpenAI Responses streaming reference: `response.in_progress`).
- Omni speech stream: a client disconnect now stops the Thinker/Talker generation before its next step; it used to run the whole turn on the GPU.
- Silent-fallback gates (tree verify, DFlash 27B lane, MTP verify window, APC capacity) now count their misses in `/monitoring/kernel-fallbacks`, as the fused kernels already did.

- Requests with logprobs hold far less memory while their stream is buffered for reconnect or replay: top-20 token logprobs took about 5.5 KB per token and now take about 0.94 KB, and `prompt_logprobs` about 5.1 KB and now about 0.6 KB per prompt position. Replayed output is unchanged.
- Per-request LoRA works again on layers that run through block-bound modules (a LoRA loaded at request time was not
  seen by the blocks or by dense decode); checked on Qwen2.5-3B with a rank-8 adapter, output equals the earlier
  build and differs from the base model.
- Prefix cache: reuse of a previous reply's cache compares the tokens, not only a length. A stale reply length cut an
  unrelated prompt short (hit 3040 instead of 4096 / 4966, and the off-grid tail flipped near-tie tokens); a
  follow-up on the tiny test model now hits 10240 tokens instead of 3040 (warm TTFT 121 -> 35 ms). Clearing the RAM
  cache no longer lets the held reply cache come back.
- GLM-OCR: a prefix-cache restore lost the mRoPE state, so the continuation restarted at position 0 and differed from a
  cold run from the 4th character; the position index is rebuilt on restore.
- Flash-Next: restored-prefix output stays identical to a cold run.
- `/v1/messages/count_tokens` no longer over-counts natively reasoning models.
- Admin checks use one rule on every route: a legacy owner role stamp could grant admin on the Responses routes while
  API keys were configured.
- The sandbox no longer deadlocks code execution inside a gateway that holds MLX / Metal threads (the REPL pool starts
  lazily and its launcher no longer uses `preexec_fn`).
- A held reply cache is freed when its release timer is pending, so a 262K request on Qwen3.8-27B is admitted instead
  of refused; cache clear stops generations parked for adoption.
- Omni speech streams: a consumer cancel or disconnect stops the Thinker row and the Talker; text streams per token.
- Streamed or truncated WAV data chunks (size 0, 0xFFFFFFFF or longer than the file) no longer give a 0 s or hours-long duration: Yunshu's own streaming WAV header made ASR return an empty transcript without running the model. A TTS stream that produces no audio returns an error chunk like `synthesize()`; image generation without a seed draws a new one (MCP `generate_image` returned the same picture every call); the text embedder refuses an unknown hidden size instead of guessing 768.
- Tools: an Anthropic stream error carries its marker, the MCP stdio client no longer deadlocks, leaks a child or lets a long line through, `tools/call` cancels on disconnect, MCP tool-name collisions are resolved, a per-container disk quota applies, stateless code execution runs in parallel, `web_fetch` opens only URLs that appeared in the conversation, Tavily calls run under the caller's key, and process-tree kills are safe against recycled PIDs.
- JSON-schema validation of a long VLM stream sees the whole text; live background responses are not evicted, and a cancelled or 4xx background run is stored as failed with its real error; a failed `n > 1` choice fails the request instead of returning fewer choices; realtime validates `response.input` before admitting the key, and a failed `response.created` settles the slot without billing the previous response again.
- Prefix cache: a fresh store of a TTL-expired prefix clears its tombstone and a file waiting for deferred unlink is revived on re-store; head status is the exact head tokens, not any checkpoint of that length; a restored checkpoint belongs to the generation that restored it; a failing deferred store no longer loses the rest; a refused warm cache retracts its lookup hit. Reply-cache reuse compares tokens, not only a length (an unrelated prompt could be cut at a stale reply length and prefilled off the cold chunk grid), and clearing the RAM tier no longer lets a held decode cache resurrect the entry.
- A restored GLM-OCR row kept no mRoPE state (the suffix restarted at position 0, so a hit differed from cold after the 4th character); a media prompt longer than one prefill chunk no longer fails on mRoPE VLMs on the generic layer (GLM-OCR at 2048 px, Qwen-VL families). Flash-Next with `YUNSHU_KV_PRECISION=int8` fails the load naming the setting instead of warning.
- A plain-KV VLM never took the prefix cache (a 1205-token repeat cached 0, now 1212), and expert streaming no longer breaks Qwen3-Omni loading (the Talker's routed experts share layer numbers with the Thinker).
- Gemma-3 ran SiLU on its GeGLU MLP and windowed its global layers: the block plan now reads the checkpoint's config, and a dense MLP binding that is not bit-equal to the model's own module is refused at load (counted as `plan_bind_refused`). GLM-5.3 routed-split prefix hits equal a cold prefill (MLA projections padded to the 256-row tile inside a split prefill).
- Model-output parsing is linear in its input: the JSON tool-call fence (cubic in a whitespace run: 2000 spaces never returned in 120 s) and the DeepSeek fence (quadratic), the think-tag patterns of the reasoning parsers and the gateway stream (16K spaces 0.39 s) and `extract_thinking` (32000 unclosed tags took 14.5 s). Same matches, checked against the old patterns on random strings.
- `YUNSHU_MCP_CONFIG` is documented as JSON only (a `mcpServers` or `servers` key); a YAML file logs "must be JSON; YAML is not supported" (the parser only ever read JSON).
- Outer layer, part 2: sandbox containers keep a byte counter instead of walking every tree on create / list (a background rescan at most every 30 s catches direct writes, and a rescan precedes any quota decision that deletes); quota daily records older than 2 days move once to an append-only `keys-usage-days.jsonl`; the files store keeps its quota total incrementally; the docs-ask prefix search uses a sorted vocabulary and an inverted index (same scores); the verify result store keeps one default coverage set per run plus the rows that differ (a real store shrank from 488 to 106 MB with identical per-item status for all 1097 runs).
- Failures that change behaviour are counted through the fallback counters instead of swallowed: seven in the round driver (restore-point republish, drafter window store, PLE prefetch, replay store, snapshot-form probe, layer-major checkpoint store, `driver.remove`) and a failed slice schedule or slice crash in the batch runner (`runner_schedule_failed`, `runner_slice_crashed`); `auto_truncate` keeps the whole last tool round, so a tool result never loses its call.

### Security

- `tokens_per_day` is held at admission (the request's `max_tokens`, settled on completion) so concurrent requests cannot overshoot, and embeddings, audio and Tavily calls count against it.
- The Files store refuses a write that would take the disk under the cache free-space reserve (413 `storage_quota_exceeded`).
- Container `network_allow` entries are checked as `hostname[:port]`; a malformed one matches nothing and is a 400 in a container's `network_policy`.
- The LaunchAgent plists are written 0600; an admin-scope key may read `/debug/*`.
- A Tavily research task and its logs belong to the calling key.
- A credential sent in a URL query (`?key=` on Gemini paths) is masked in the uvicorn access log, and so is `?token=` (the browser WebSocket credential).
- Console process: a client-supplied `X-Forwarded-For` can no longer make the engine see a remote browser as loopback (the proxy now sends one chain with the peer last), so a console bound beyond loopback does not hand the admin routes to the LAN; a page on another site can no longer open the engine's WebSockets through the console port (its Origin is checked there, because the proxy hides it from the engine); failed-credential throttling counts the forwarded client behind a local proxy instead of exempting it as loopback.
- An unauthenticated POST to `/tavily/*` is read only up to 1 MiB while the auth layer looks for a body-borne `api_key` (the whole body was buffered before the size limit applied).
- `GET /v1/requests`, `GET /v1/requests/{id}` and `DELETE /v1/requests/{id}` follow the per-key ownership rule of `/v1/cancel`: an infer key no longer lists or cancels another key's live requests.
- The debug generation capture file (`YUNSHU_DEBUG_STREAM_CAPTURE`) is created 0600 in a 0700 directory.
- `web_fetch` no longer hands the model text the page hides from a reader (`hidden` attribute, `aria-hidden="true"`, inline `display:none` / `visibility:hidden` / `opacity:0` / `font-size:0`), the usual carrier of planted instructions; the research extractor already dropped it.
- Frontend dependencies patched against open Dependabot advisories: dompurify 3.4.17 (GHSA-c6gr-qvv4-5v3f, GHSA-cg2g-xh64-v4q7, GHSA-mrv2-3pqr-j5jr), katex 0.19.1 (GHSA-238p-pmpm-9mq7), vite 8.3.8 (GHSA-587h-7wmj-h5pm, GHSA-698v-4r3x-3vcv, GHSA-9jrq-w75r-8gcw, GHSA-r825-w8mm-5pxw, GHSA-rq7h-c2jc-7f22); mermaid 11.17.2.

[Full changelog: v0.1.7...main](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.7...main)

### Known gaps and next version

These are in progress; what exists today is stated for each. None of them is a regression against 0.1.7.

- **Qwen4 parity with oMLX.** Outside single-digit percent of oMLX in the table above: decode after an 8K prompt (-12.0 %) and
  cold TTFT at 128K (-21.3 %); 2 to 10 % behind on plain and MTP decode, concurrent rows, decode after 32K, cold TTFT up to 32K and
  peak memory. Splash, which decodes with DFlash2 speculation on in every row, is ahead of both on decode and memory. Work exists
  for each (fused HC / MoE decode kernels, split-invariant prefill, QSA kernels); the numbers stay as measured until the next gate.
- **Flash-Next / Qwen4 prefill is no longer bit-split-invariant.** It keeps the 64-aligned split prefill with stock quantized
  matmul and captures a prompt's last checkpoint inside its final span; APC hit and cold runs agree within the quality gate, not
  token for token. The Qwen3.5 packed layer stays split-invariant; the generic layer has none (measured and removed).
- **Gemma 4 E2B on the generic layer is about 3 % slower than stock mlx-vlm 0.7.11** (single-stream decode 210 vs 218 tok/s at an
  empty context, 155 vs 159 at 8K; release-gate floor 0.97x, measured 0.9675x on a quiet machine, twice). Shipped as a known gap by
  the maintainer's decision; the root cause is the first item for the next version.
- **HTTP video on Qwen3.5-0.8B can return an empty reply.** The M3 sweep fetched and encoded the MDN sample video (2608 prompt
  tokens) and the 0.8B model ended on its first token. Whether this is the small model or the video path is not yet known; it is
  shipped as a known gap by the maintainer's decision and is checked against larger vision models in the next version.
- **DFlash on DeepSeek-V4 / GLM-5.3** has unit tests only; real-checkpoint acceptance and speed are not measured, and the DSpark
  head stays opt-in.
- **Combined image + audio cache reuse** on Qwen3-Omni is unverified; the audio cache cell fails (`cached_tokens` 0).
- **Serve-and-develop loop** (a local model proposes work in idle time, evaluated under the quality gate) is designed
  (`docs/guides/SERVE_AND_DEVELOP.md`) and starts after this release.
- **Multi-device** serving is not current work; nothing in 0.1.8 rules it out.
- **Next version.** 0.2.0 is planned for when the Qwen4 gaps close, the remaining per-family forks are folded into shared
  blocks (the structure checks list what is left) and the real-checkpoint cells above are measured.

## [0.1.7] - 2026-11-10

0.1.7 puts every MLX VLM model on one serving path, the round driver, so follow-up turns, concurrent
requests, media input and speculative decoding behave the same across families. Follow-up turns reuse the
previous reply's cache, and speculation stays on for more request kinds. It ships in the `yunshu` package.
Outputs of speculation on and off stay token-identical, except that a follow-up turn may now differ
numerically from a cold re-prefill (see Upgrade notes).

### Highlights

- Follow-up turns resume from the previous reply's cache instead of prefilling the reply again. On
  Qwen3.8-27B (M5 Max, 8K code, follow-up first token): 0.386 → 0.145 s, from the `nextturn-cost-1102c`
  run (3 reps, against the pre-change main 3aa49cdaf). Warm TTFT and decode are unchanged within noise.
- Every MLX VLM model runs on the round driver. Qwen3.8-27B keeps decode within 1%, with follow-up TTFT
  10-16% lower and an 8K cold TTFT +0.8%; Flash-Next follow-up TTFT is 59% lower, with an open cold 8K decode
  regression of -4%. [Numbers below.](#performance)
- Speculative decoding stays on for more requests: frequency and presence penalties, `logit_bias`, static
  token bans (`ignore_eos`, a checkpoint's `suppress_tokens`), repetition penalty, `min_tokens`, top-n-sigma,
  `logprobs`, and response-format guides. Each row decodes exactly as it would without speculation.
- Concurrent image, audio and video requests no longer fail with HTTP 500, and OCR runs on the same engine
  as the VLM path.
- Chat templates that declare a reasoning-effort variable receive `reasoning_effort`, and parallel tool results are paired with their calls in
  the order the assistant made them.

### Upgrade notes / breaking changes

- `YUNSHU_NEXT_TURN_PREFILL` defaults to `decode` for VLM chats. A finished reply's decode cache is reused by
  its follow-up, so the follow-up's tokens may differ numerically from a re-prefill of the same conversation.
  Set `YUNSHU_NEXT_TURN_PREFILL=exact` for the bit-identical re-prefill (slower follow-up TTFT).
- New setting `YUNSHU_VLM_APC_PERSIST` (default `store`): a prefix checkpoint is written to the SSD tier as it
  is stored, so a restarted or crashed server keeps its cache. This adds SSD writes. `evict` writes only at
  RAM eviction and clean shutdown.
- `reasoning_effort` is now passed to the chat template, which maps it onto the template's own levels
  (`high` and `max` map to `xhigh`). The built-in thinking-token caps for `low`, `medium`, `high` and `xhigh`
  are removed; a cap now comes only from an explicit `thinking_budget`. `none` and `minimal` still disable
  thinking.
- A VLM checkpoint without an audio encoder rejects audio input with an error. Before, the audio was dropped
  silently.
- `YUNSHU_KV_PRECISION=int8` applies to every decode row. Until the int8 follow-up root cause is fixed, an int8
  reply is not reused by its follow-up; the follow-up re-prefills the reply from the bf16 prefix cache, which
  costs TTFT (see Performance).
- Removed settings: `YUNSHU_ENGINE_LOOP`, `YUNSHU_UNCACHED_SCHEDULING`, `YUNSHU_OVERLAP`, `YUNSHU_MAX_CONCURRENT`
  and `YUNSHU_COMPLETION_BATCH_SIZE`. They are no longer read; remove them from service files and scripts.
- Removed execution paths: the stock BatchGenerator runner, the single-request speculative lane, lane promotion,
  the EngineCore continuous-batching loop and its schedulers, and the stock Flash-Next path. Every VLM request is
  now a round-driver row. Text-only `mlx-lm` models keep their single-request fast path.

### Performance

Machine M5 Max 128 GB unless noted. Each row is its own experiment; do not add rows. Interleaved reps as
stated; the commit or run ID is the source.

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max 128 GB | Qwen3.8-27B oQ4e-mtp, DFlash2 | follow-up TTFT, 8K code (3 reps) | 0.386 → 0.145 s | verify run `nextturn-cost-1102c` (base 3aa49cdaf, cand 1e1c982e4) |
| M5 Max 128 GB | Qwen3.8-27B oQ4e-mtp, DFlash2 | follow-up TTFT, 8K prose (3 reps) | 0.388 → 0.144 s | `nextturn-cost-1102c` |
| M5 Max 128 GB | Qwen3.8-27B oQ4e-mtp, DFlash2 | warm TTFT, 8K code / prose | 0.021 → 0.022 / 0.024 → 0.021 s (noise +-9%) | `nextturn-cost-1102c` |
| M5 Max 128 GB | Qwen3.8-27B oQ4e-mtp, DFlash2 | decode, 8K code / prose (no change beyond noise) | 95.9 → 95.3 / 70.3 → 69.4 tok/s (noise +-14% / +-23%) | `nextturn-cost-1102c` |
| M5 Max 128 GB | Qwen3.8-27B | decode / follow-up TTFT / 8K cold TTFT | within 1% / -10..-16% / +0.8% | commit `75052d1ce` (gates `pb2g-27b-merge4`) |
| M5 Max 128 GB | Qwen3.8-Flash-Next | follow-up TTFT / follow-up decode / warm TTFT | -59% / +12..+41% / -40..-57% | commit `75052d1ce` (gates `pb2g-fn-merge1`) |
| M5 Max 128 GB | Qwen3.8-Flash-Next | cold 8K decode / 1K cold TTFT (regressions, open) | -4% / +2.7% | commit `75052d1ce`, `lead/fn_cold_ttft.md` |
| M5 Max 128 GB | Qwen3.8-27B + DFlash2 | decode, code 1K / 8K / 32K (prose flat) | +4.9% / +6.4% / +3.4% | commit `47ef0e668` (run `draftmask-1102`, identity 18/18) |
| M5 Max 128 GB | Qwen3-Omni-30B (repetitive text, opt-in n-gram) | decode, 1.5K repetitive | 83 → 125 tok/s (identical text); 32K -1.8% | commit `4f7e6354a` |
| M5 Max 128 GB | Gemma-4 E2B 4bit, lone row | decode, 2128-token prompt, 512 tokens (2 interleaved reps) | 162 → 200 tok/s, identical text | commit `3e8597c8d` (gendecode-runs g2kb-*), merged in `c1f8a5977` |
| M5 Max 128 GB | GLM-OCR bf16 | 16 concurrent requests / one 257-token document | 2.7 → 5.1 req/s (227 → 430 tok/s), identical text / 1.02-1.03 → 1.03-1.04 s | `lead/ocr_bench.py` runs old-1..3 vs new-3,4 and gendecode-runs ocr-newr-*, merged in `c1f8a5977` |
| M5 Max 128 GB | Qwen3.8-27B, int8 KV | turn-2 decode, 1K / 8K code (correctness stopgap) | 21.6 → 74.5 / 20.5 → 101.4 tok/s; follow-up TTFT 0.07-0.19 → 0.34-0.39 s | commit `26b466961` (run `int8spec-stop-8c5daec0`) |
| M5 Max 128 GB | Qwen3.8-Flash-Next, concurrent rows (regression) | decode step, 8K / 32K, 2-4 rows | 28.5 → 35.9 ms (2 rows, +26%); 65.4 → 79.1 ms (32K, 4 rows, +21%) | `docs/reports/PERF_TREND.md`, 2026-10-30 entry (concurrent sparse QSA) |

Regressions and limits: the 8K cold TTFT of the 27B (+0.8%) and Flash-Next cold 8K decode (-4%) and 1K cold TTFT
(+2.7%) are open. Concurrent Flash-Next decode steps cost 21-27% more than the dense batch that a concurrent
row used before, because concurrent rows now use the same sparse attention as a solo request (identical output).
int8 KV follow-up turns re-prefill, so their TTFT is higher than with bf16.
Generic-layer families (Gemma-4, GLM-OCR and other non-Qwen3.5 VLMs) still batch concurrent decode rows with
stock kernels, so a request's output can differ when it runs beside others; solo output is unaffected. The fix
(one call per row, identical to solo) is planned for 0.1.8.

### Added

- `prompt_logprobs` on every round-driver layer, including media and Flash-Next rows. A request asking for it
  prefills without the prefix cache, so every prompt position is scored.
- Opt-in grammar jump-forward (`YUNSHU_JUMP_FORWARD=1`): grammar-forced token runs decode in one forward on every
  driver layer. Generic models may round differently.
- Opt-in n-gram / suffix speculation on the generic layer for greedy requests (`spec_decode` per request, or
  `YUNSHU_NGRAM_DEFAULT`). Each row falls back to plain decode when a window is slower.
- Crash-durable SSD prefix cache: `YUNSHU_VLM_APC_PERSIST` (see Upgrade notes).
- Media input (images, audio, video) runs on the round driver, including Flash-Next prompt embeddings and
  mRoPE positions.

### Changed

- Every mlx-vlm model is served by the round driver. OCR generates through the VLM engine and shares a loaded VLM
  of the same checkpoint.
- Speculative decoding (MTP or DFlash) stays on for requests with repetition penalty, `min_tokens`, top-n-sigma,
  frequency or presence penalty, `logit_bias`, static bans, `logprobs`, and response-format guides. XTC does not
  draft. Spec on and spec off share one arithmetic path.
- Qwen3.8-Flash-Next uses its DFlash2 drafter by default when one is on disk.
- The DFlash fast tree verifies up to 64 rows in copy rounds (chain verify stays at 32). `YUNSHU_NEXT_TURN_PREFILL`
  now defaults to `decode` (see Upgrade notes).
- Chinese requests search the base vocabulary plus the Han and CJK ids for MTP drafting instead of the full head,
  so a mostly-Chinese prompt reads about half the head per draft. The output is verified and unchanged; no speed
  number is recorded yet.
- Qwen3.5-MoE uses the packed Qwen3.5 layer with MTP and DFlash drafting.
- Template input orders parallel tool results in the order of the assistant's `tool_calls`.

### Fixed

- Concurrent image, audio and video requests failed with HTTP 500 when two media rows were live. Rows now compare
  by identity.
- MTP drafting failed with HTTP 500 when a prompt needed the full-vocabulary draft fallback (mostly non-Latin text
  or image placeholder tokens).
- With MTP, a follow-up turn re-prefilled a reply that spec-off restored, so spec on and spec off gave different
  turn-2 output. Turn-2 cached tokens with MTP rose from 1024 / 8192 to 1289 / 8458 in the probe, and outputs now match.
- With `YUNSHU_KV_PRECISION=int8`, a follow-up turn decoded degenerate text. Stopgap: see Upgrade notes.
- With concurrent requests, a held reply cache could be dropped when a newer reply finished first, so concurrent
  output differed from solo output. The newer reply now stores the held one.
- A reply whose client closed the stream right after its last token still stores its cache for the next turn.
- Qwen3.5 results could change depending on whether a Flash-Next DFlash setup ran earlier in the process
  (GPU capability probes now ask the GPU, not the caller's default device).
- With MTP, no prefix cache survived a restart: the SSD tier dropped every MTP checkpoint (they carry the MTP
  head's layers) as foreign when it read them back. A 41K-token agent session restored 0 tokens after a
  restart; it now restores its checkpoint.
- Retrying the same prompt twice lost its prompt cache: the first retry's reply-cache store thinned the
  checkpoint that had served it, so the second retry re-prefilled from an older anchor.

### Security

- None in this release.

### Removed

- The stock BatchGenerator runner, the single-request speculative lane, lane promotion, the EngineCore loop
  (`YUNSHU_ENGINE_LOOP`) with its schedulers, the stock Flash-Next path, and the mlx-vlm stock speculative-loop
  patches. Their behavior is served by the round driver.
- Settings `YUNSHU_ENGINE_LOOP`, `YUNSHU_UNCACHED_SCHEDULING`, `YUNSHU_OVERLAP`, `YUNSHU_MAX_CONCURRENT` and
  `YUNSHU_COMPLETION_BATCH_SIZE`.
- The built-in thinking-token caps per `reasoning_effort` level.

[Full changelog: v0.1.6...main](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.6...v0.1.7)

## [0.1.6] - 2026-11-01

0.1.6 makes follow-up turns, SSD cache hits and short contexts of Qwen3.8-27B faster in the
`yunshu` package, with a new split-invariant prefill default, Anthropic `thinking.display` support and
tested memory guidance for 128 GB and tight hosts. Outputs of speculation on and off stay token-identical.

### Highlights

- Turn-2 TTFT after an idle gap drops (32K, 27B + DFlash2): 0.857/1.180 -> 0.380/0.417 s for code replies
  of 256/512 tokens, because prefill is split-invariant and rehearsal stops at the assistant end. Re-sending the
  same prompt is nearly instant: warm TTFT 1K 0.093 -> 0.011 s, 32K 0.166 -> 0.044 s, 128K 0.570 -> 0.275 s.
- Follow-ups after 4-16 s idle no longer re-pin the weights: 32K follow-up 0.42-0.59 -> 0.23-0.26 s.
- APC SSD hits restore faster through MLX's native safetensors reader: 32K SSD-hit TTFT 440 -> 272 ms.
- Short contexts decode faster: the DFlash fast tree now admits 256-token contexts (+29-34%).
- Claude Code / Codex CLI / opencode keep working on the local engine, and Anthropic `thinking.display`
  (`summarized`, `omitted`, `updates`) is honored. [Coverage](docs/guides/API_SURFACE.md).
- Deployment guidance from a 60-minute 27B soak (766 requests, 0 errors): defaults on 128 GB, a smaller
  APC and prefill buffer on tight hosts. [Guide](docs/guides/INFERENCE.md#split-invariant-prefill-and-idle-keep-warm).

### Upgrade notes / breaking changes

- Defaults now cite their source (API spec, model card or dated measurement). A request that omits the output
  cap (`max_tokens` / `max_completion_tokens` on Chat, `max_output_tokens` on Responses, which Codex does not
  send) is allowed up to the model's output limit, 262144 tokens (Qwen3.8 card, thinking mode), clamped to the
  context window; it used to stop at 32768. `YUNSHU_DEFAULT_MAX_TOKENS` is now an operator cap whose default
  `0` means the model limit. `x_yunshu.budget.max_tokens_source` reports where the cap came from.
- `/v1/completions` `max_tokens` defaults to 16, the OpenAI value (was 128).
- Anthropic `/v1/messages`: `max_tokens` is required (missing gives `400`, as on the real API; the 1024
  fallback is gone), and a request without `thinking` runs with thinking off (the Anthropic default). `adaptive`
  and `enabled` are unchanged.
- `reasoning_effort` `none` and `minimal` turn thinking off instead of mapping to `low`. `thinking_budget` accepts
  up to 262144 (was 32768) and `xhigh` / `max` map to the largest budgets (131072 / 262144) instead of 8192 on
  models whose template has no effort levels (the xhigh 131072 rung is a Yunshu choice, no external source).
- `YUNSHU_MAX_REQUEST_SIZE` defaults to 32 MiB (was 10 MiB), the Anthropic Messages request limit.
- Memory admission no longer caps output at 32768: a request gets the output length whose projected KV fits the
  free memory (finishing with `length`), and is refused only when the prompt itself does not fit. `/v1/models`
  `max_output_tokens` is 262144 (was 131072).
- Split-invariant prefill is the default on the qualified 27B / M5 Max / MLX 0.32.3 path. Cold outputs may
  differ from 0.1.5 within the accuracy gate (n=240: 132 vs 131 correct); APC uses a new arithmetic
  namespace, so 0.1.5 checkpoints on disk are not reused.
- `YUNSHU_SPEC_COPY_ROWS` now defaults to 32 (was 16). `0` turns copy rounds off.
- `YUNSHU_NEXT_TURN_DELAY_S` now defaults to 0.3 s (was 1.0); stride rehearsal stops at the last 64-aligned
  position at or before the assistant end.
- The idle heartbeat holds the wired-memory limit for up to 30 s after a request, until the idle trim.
- Batch API defaults changed: `YUNSHU_BATCH_MAX_ITEMS` 500 -> 100000 (also capped by the protocol limits),
  `YUNSHU_BATCH_TIMEOUT` 300 -> 0 (no per-request timeout).
- New setting `YUNSHU_PREFILL_ATTENTION` (`tile` default, `stock`); `YUNSHU_PREFILL_MATMUL` and
  `YUNSHU_PREFILL_GDN` descriptions follow the split-invariant path.
- Tight hosts: `YUNSHU_VLM_APC_MEMORY_GB=4` and `YUNSHU_PREFILL_BUFFER_CACHE_GB=1`; 128 GB hosts keep the defaults.
- New setting `YUNSHU_CONSOLE_PAUSE_FILE`: the console sends no request to any engine while the file says so; gpuq
  writes it for timing jobs, so an A/B is not perturbed by a one-sided monitor.
- Dependencies were synced (28 upgrades, nothing pinned).
- Loopback-bound servers refuse a non-loopback `Host` and cross-site POST/PUT/PATCH/DELETE (DNS rebinding);
  `YUNSHU_ALLOWED_HOSTS` adds names, `*` disables. Managed API keys are their own actors: an infer-scope key no longer
  reads or cancels other keys' stored responses, containers or requests. 20 failed authentications a minute from one
  address give `429`. Request-supplied MCP connector servers may not reach private or loopback addresses unless
  `YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE` is on.
- Text-only requests have no default 300 s generation deadline; a zero-token prompt is a `400 empty_prompt` on every
  path; a missing `previous_response_id` ancestor is a `404`; a malformed Anthropic `tool_choice` is a `400`.
- Removed: `YUNSHU_ROUND_DRIVER`, `YUNSHU_ROUND_PREFILL_CHUNK` and `YUNSHU_MTP_ROW_EXACT` (measured slower than the
  default), and unused dependencies; mlx-lm is now >= 0.32.2. New: `YUNSHU_GRAMMAR_PREWARM` (on; about 0.45 GiB per
  mask width). Review notes and the per-path merge checklist: [handoff](docs/archive/reviews/HANDOFF_REVIEW_2026-10-26.md).

### Performance

- Exact-repeat prompt-end replay: a request whose prompt equals a stored prompt end returns the stored last logits
  and recurrent state instead of re-running the final position (Qwen3.8-27B oQ4e-mtp + DFlash2, M5 Max, warm TTFT
  3 reps): 1K 0.093 -> 0.011 s, 8K 0.116 -> 0.023 s, 32K 0.166 -> 0.044 s, 128K 0.570 -> 0.275 s; decode unchanged.
- Qwen3.8-Flash-Next: the fused GDN verify (oMLX Qwen4 kernels) is the default and `YUNSHU_QWEN4_GDN_FUSED` is gone.
  oQ2.5e MTP decode +2-6% (1K code 73.3 -> 77.7 tok/s), follow-up decode +2-8%; identity, spec on == off and
  APC hit == miss hold, KLD 0.
- Qwen3.8-Flash-Next prefill attention runs on the tensor units (`YUNSHU_QSA_SPARSE_PREFILL`, on by default; set `0` for upstream's kernel): cold TTFT on oQ2.5e 8K/32K/128K 8.80/26.28/133.8 -> 6.57/19.99/107.0 s. Output stays identical with speculation on and off and with a cache hit or miss; against an fp32-attention reference it is closer than the stock kernel (KLD 0.0685 vs 0.0731).

Machine M5 Max, Qwen3.8-27B oQ4e-mtp + DFlash2, interleaved reps as stated, APC disk off unless noted.
Each row is its own experiment; do not add them.

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | 27B + DFlash2 | decode, 256-token context, prose / code | 60 -> 77 / 57 -> 76.5 tok/s | 02f1f0ab (jobs 1021e, 1021f4) |
| M5 Max | 27B + DFlash2 | decode, 1K code / 32K code (8-bit lane matmul) | 91.4/91.7 -> 92.2/92.2; 188.8/188.9 -> 189.9/190.0 tok/s | 176c7086 |
| M5 Max | 27B + DFlash2 | turn-2 TTFT after 8 s idle, code 256/512 | 0.857/1.180 -> 0.380/0.417 s | 70d24961 |
| M5 Max | 27B + DFlash2 | immediate follow-up, code 256/512/2048 | 0.595/1.003/2.787 -> 0.492/0.870/2.622 s | 70d24961 |
| M5 Max | 27B + DFlash2 | cold prefill TTFT, 1K | -5% (32K and 128K unchanged) | 70d24961 |
| M5 Max | 27B + DFlash2 | follow-up after 4-16 s idle, 32K | 0.42-0.59 -> 0.23-0.26 s | 41ed2fa4 |
| M5 Max | 27B + DFlash2 | APC SSD-hit TTFT 4K / 16K / 32K | 198/208 -> 169/167; 266/271 -> 191/187; 432/448 -> 274/269 ms | 4844944a |
| M5 Max | 27B + DFlash2 | 32K turn-2 TTFT, 513-639 row tail | 1.10 -> 1.05 s | 92bd61fa (job 1022-030233) |
| M5 Max | 27B + DFlash2 | 32K turn-2 TTFT, 513-2048 row tail | 1.27 -> 1.21 s | c9245329 (job 1021-224236) |
| M5 Max | 27B (Kapitsa cached x3) | 4K third-turn TTFT | 3990 -> 216 ms | 9607b060 (job 1021-225435) |
| M5 Max | 27B + DFlash2 | 32K re-send TTFT, code / prose (tail of at most 48 rows on the decode/verify kernels) | 0.279/0.267, 0.260/0.267 -> 0.198/0.201, 0.199/0.216 s | b30ca98f (jobs 1023-132555..59) |
| M5 Max | 27B + DFlash2 | 32K immediate turn-2 APC restore; TTFT, code / prose | 43.1/43.4 -> 14.0/13.7 ms; 0.841/0.852 -> 0.813/0.811 s | f8233fd7 (jobs 1023-151722, 1023-152645) |
| M5 Max | 27B DFlash | code decode 32K screen (copy 32 rows) | 154.0 -> 173.5 tok/s (+12.7%) | 34634a71 (1021a) |

Regressions and limits: the 32K code warm TTFT +10.5% in the 1020o ladder (34634a71) was removed in the
1021a screen; prose decode is neutral. Quality (yv, n=240): 132 vs 131, within one question (70d24961).
Open gaps versus the latest local competitors (1 rep, direction only, 2026-10-22/23, main 176c7086) are
in [PERF_TREND](docs/reports/PERF_TREND.md): warm and turn-2 TTFT at 32K, a competitor's decode at 1K-32K
and cold 32K TTFT versus Splash 1.3.2.

### Added

- `yv` has a `kld` stage (`--suite kld`): teacher-forced KL divergence of base and candidate against an fp32 reference over
  a fixed corpus of long documents, for changes that alter arithmetic. [Guide](docs/guides/VERIFY.md#kld-teacher-forced-kl-divergence).

- Qwen3.8-Flash-Next reads its n-gram embedding (PLE) table from the checkpoint files on demand by default
  (`YUNSHU_PLE_STORAGE=ssd`, stable; `memory` loads the table like any weight). Measured on the raw Jundot
  oQ2.5e-mtp pack: peak 82.9 -> 54.5 GB, macOS-compressed memory 30 GB -> 0, text identical to the in-memory pack for
  DFlash2 and MTP. In 3 interleaved reps, DFlash2 81.6 vs 82.4 and MTP 84.3 vs 85.4 tok/s (noise). The memory plan no
  longer counts the table. [Guide](docs/guides/MODEL_SUPPORT.md).
- Qwen3.8-Flash-Next sampled requests keep MTP speculative decode (position-keyed sampled verify; the logits wrapper
  installs on the first sampled request, so greedy-only servers never wrap). Flash-Next oQ2.5e PLE-SSD, solo seeded
  sampled: spec on == spec off in 18 of 18 cells at 4K/32K, +12-20% tok/s (4K 62-70 vs 55-59; 32K 53-55 vs 47-48).
  Concurrent rows keep the solo sparse QSA (see Fixed).
- Qwen3.8-Flash-Next greedy requests that ask for `logprobs` keep MTP speculative decode. Targets are the argmax of the
  verify window's float32 normalized rows, and `logprobs` and `top_logprobs` are read from committed rows; spec on and
  off give bit-equal logprobs. Greedy requests without logprobs are unchanged, and 27B is unchanged.
- `YUNSHU_ANE_FFN_SPLIT=splash` (off by default, lossy): a port of Splash's Neural Engine FFN split. Each dense FFN layer of a
  Qwen3.5-family prefill step runs about three quarters of its channels on the GPU and the rest as a W8A8 program on the Apple
  Neural Engine at the same time, through the private AppleNeuralEngine API on IOSurface memory shared with Metal and a
  shared-event handoff; any ANE failure reruns the step on the GPU. Qwen3.8-27B cold TTFT on an M5 Max: 1K -9.7%, 8K -8.6%, 32K
  -5.9% with a fixed 0.24 share. About 3 GiB extra memory. [Guide](docs/guides/ANE_FFN_SPLIT.md).
- Observe mode (`--observe` flag of the serve command, or `YUNSHU_OBSERVE=1`) turns on every observability setting you did not set yourself (`/debug/*` routes, host telemetry, serve log, audit log file, token ids, generation capture), resolved in the settings registry so `yunshu config` shows source `observe`. Without a token, `/debug/*` answers loopback clients only. The console shows every panel and a Debug data section on Requests that puts each in-flight request's `/debug/requests` state next to what the page displays. [Guide](frontend/docs/guides/debugging.mdx).
- Anthropic Messages `context_management` is executed, not just accepted: `clear_tool_uses_20250919` (trigger by
  input tokens or tool uses, `keep`, `clear_at_least`, `exclude_tools`, `clear_tool_inputs`) and
  `clear_thinking_20251015` rewrite the context before generation; the response reports
  `context_management.applied_edits` (in `message_delta` when streaming) and `count_tokens` returns
  `original_input_tokens`. `compact_20260112` compacts with the served model when the trigger is crossed
  (leading `compaction` block, `pause_after_compaction`, round trip, `usage.iterations`). An unknown edit type is a 400.
- Responses `background: true` works with `stream: true` (events are kept; `GET /v1/responses/{id}?stream=true&starting_after=N`
  resumes them; cancel works) and with `web_search` / `mcp` tools; `custom`, `local_shell`, `tool_search` and
  `computer` tools can be combined with server tools in one request.
- Chat completions and completions accept `n > 1` with `stream: true` (chunks carry `choices[].index`, per-choice
  seeds as without streaming, one usage chunk); VLM chat streams the choices concurrently.
- `yunshu console --engine auto` finds engines on every listening port of this Mac by default (`YUNSHU_CONSOLE_DISCOVER_PORTS=all`), skips console processes, and lists one engine behind a proxy once. `YUNSHU_HOST` sets the engine's bind host like `YUNSHU_CONSOLE_HOST` does the console's.
- `yunshu console --engine auto`: the console finds Yunshu engines on local ports (`YUNSHU_CONSOLE_DISCOVER_PORTS`, `YUNSHU_CONSOLE_DISCOVER_S`), keeps the one it follows while healthy, switches to the newest live engine when it goes away, and lets you pin one from the status island or `POST /console/api/engines`; the history records each engine start as its own session. [Guide](docs/CONSOLE.md#following-engines-automatically).
- Code execution grows to three APIs on one container manager: OpenAI Responses `code_interpreter` (container `auto` or an id, `code_interpreter_call` items with logs and image outputs, streaming `response.code_interpreter_call.*`, `container_file_citation` annotations) and the hosted `shell` tool (`shell_call` / `shell_call_output`, streaming `response.shell_call_*`), the OpenAI `/v1/containers` API (create, list, retrieve, delete; container files: upload, list, retrieve, content, delete; `expires_after`, `memory_limit` and `network_policy` map onto `YUNSHU_CODE_EXECUTION_TTL_MIN` / `_MEMORY_MB` / `_NETWORK_ALLOW` and can only narrow them), and, for Anthropic, a persistent Python process per container (REPL state across calls in `code_execution_20260120` / `_20260521`; `20250522` is Python-only, `20250825` bash and editor), plus programmatic tool calling (client tools with `allowed_callers` called from code, `tool_use` blocks with `caller`, pause and resume across requests). Gateway-side file operations never follow links the sandbox planted. [Guide](docs/guides/CODE_EXECUTION.md).
- Anthropic `code_execution_20250825` / `_20260120` / `_20260521` run locally inside Anthropic's sandbox-runtime (srt, optional, Node >= 22.12): bash and text-editor sub-tools, `container` reuse and expiry, `container_upload`, `$OUTPUT_DIR` files through the Files API, streaming. Off by default (`YUNSHU_CODE_EXECUTION`, plus `_ROOT`, `_TIMEOUT`, `_MEMORY_MB`, `_NETWORK_ALLOW`, `_TTL_MIN`); no network, no access to your home, wall/CPU/memory/output limits; `yunshu doctor` checks srt. [Guide](docs/guides/CODE_EXECUTION.md).
- Anthropic API version 2026-10-21: requests that send `anthropic-version: 2026-10-21` (or later; the 2.x SDKs do)
  get the official 400 `invalid_request_error` for a `document` block in an `assistant` message and for a non-empty
  `citations` array on `text` blocks in `user` messages (also inside `search_result`), on `/v1/messages`,
  `/v1/messages/count_tokens` and each request of a Message Batch. `2023-06-01` and requests without the header
  keep the lenient behavior. `temperature` / `top_p` / `top_k` are still accepted. The 2.x SDK's Bearer key
  authenticates, `role: "system"` messages are accepted, and the beta `clear_at: "next_user_message"` on a system
  message is honored (`output_config` on a system message is accepted, not applied).
- Anthropic `thinking.display` (`summarized`, `omitted`, `updates`), `signature_delta` per thinking block and
  hidden-thinking continuity through the `reasoning_token` envelope (it restores only Yunshu's own reasoning).
- `YUNSHU_PREFILL_ATTENTION` setting; the `yv` SSD-TTFT profile stage and next-turn-after-restart probes.
- Idle keep-warm heartbeat that holds the wired-memory limit up to 30 s after a request.
- Opt-in serve-and-develop handshake with the local GPU queue: `YUNSHU_RESEARCH_ACTIVITY_FILE` (off when unset)
  makes a request wait for a fresh pause acknowledgement before inference, and `YUNSHU_RESEARCH_PAUSE_TIMEOUT_S`
  (2 s) bounds the wait (a timeout returns 503 `research_pause_timeout`). No request content is written.

### Changed

- Sampling defaults now come from the served model. A request that omits `temperature`, `top_p`, `top_k`,
  `min_p` or a penalty takes the value in the model's `generation_config.json` (read per model, also in
  multi-model mode); a key the file lacks takes the API default (`temperature` 1.0, `top_p` 1.0, `top_k`
  and `min_p` off, penalties off). Explicit request values always win, including ones equal to the old
  defaults. **Outputs of requests without sampling parameters change:** chat, completions and Anthropic
  Messages used 0.7 / 1.0 / 0 before; for Qwen3.8-27B the new default is 1.0 / 0.95 / 20. Same rule on
  chat, completions, Responses, Anthropic Messages, Ollama (its `options` still override), Realtime and MCP
  `generate`. The values used and their source appear in `x_yunshu.sampling` and the model card
  (`yunshu.sampling_defaults`). Temperature 0 still means greedy.
- Sampling defaults are per mode. Between the request and `generation_config.json` sits the model's published
  recommendation for the mode the request runs in (thinking or non-thinking; Qwen3.8 / 3.6 / 3.5 and Gemma 4 31B,
  copied from their model cards into `sampling_profiles.json`). Qwen3.8-27B without a sampling parameter and
  with thinking: 1.0 / 0.95 / 20; with thinking off: 0.7 / 0.80 / 20 and presence_penalty 1.5. `x_yunshu.sampling`
  adds `mode`; `YUNSHU_SAMPLING_DEFAULTS=api` restores API-only defaults.

- Console motion: one set of motion tokens (expo ease-out enters, 120/200/280 ms), no `transition: all`, no decorative loops; page changes fade out then in, theme switch is one cross-fade, the sidebar and tab selection is one sliding pill, stat values roll digit by digit, the overview skeleton cross-fades into the cards without a layout shift, and streamed Playground text fades in by chunk. Reduced motion keeps only short opacity changes.
- Split-invariant prefill (NAX GEMM padded to 64 rows, BQ32 attention, chunked GDN) and 64-token-aligned APC
  checkpoints are the default on the qualified 27B path; rehearsal starts after 0.3 s.
- The DFlash fast tree admits short contexts, reads 8-bit lane weights directly,
  and short prefill tails (513-2048 rows) use native or exact M64 tiles.
- The prompt tail of at most 48 rows after the last 64-aligned boundary runs its projections on the decode/verify
  kernels (attention, recurrence and conv keep the prefill kernels), so a 32K re-send reaches its first token in
  0.20-0.22 s instead of 0.26-0.28 s with identical hit and miss outputs.
- APC SSD restore uses MLX's native safetensors reader; header and cache-class validation are unchanged.
- Idle memory: evicted APC anchors, terminal-job vocabulary pin and malloc pressure relief at the idle trim.
- A warm single request delivers its first token as soon as it is sampled instead of after the next step's forward
  (32K re-send first_decode 43 -> ~1 ms; warm TTFT -20 to -40 ms).
- An APC restore writes into the finished request's KV storage instead of a fresh allocation (the held storage is
  released at the 30 s idle trim).
- Development infrastructure: the unit suite runs on 2 x 12 pytest-xdist workers with serial tests
  afterwards (`ci-local` 595 -> 157 s).
- gpuq jobs pending at priority >= 0 rise one step after 30 min; swap contention is attributed to the job's own memory.
- Host memory reads no longer start a subprocess on the request path: memory admission reads the page counts with
  `host_statistics64` (was `vm_stat`, a fork and exec of the serving process on the MLX executor at every admission),
  and the request logging middleware reads `hw.memsize` once (was `sysctl` per request). The found cost on back-to-back
  27B requests was 8-17 ms from submit to admit for warm 1K code (prose 0.3 ms). `vm_stat` stays as the fallback.
- Prompt tails of at most 16 rows use BQ16 attention with one query simdgroup (BK32 and the D-split order are unchanged).
  27B + DFlash2 at 32K-128K: identity, APC, speed, memory and longqa (30/30) pass; the measured gain is small (32K code
  warm TTFT 0.197 -> 0.195 s, -1.0%; decode and cold unchanged).
- Sampled requests keep speculative decode under concurrency on 27B: the lane runs a full round per slice when a peer
  is present instead of one token, and a promoted single ragged row becomes a lane cache view so the keyed fast tree
  engages. 3-rep medians: candidate >= base in every stagger and uneven cell at 4K/32K; seeded digests equal spec off.
- Test and CI speed: `just test-unit` runs pytest-xdist with a serial pass after it, as `ci-local` does (full unit
  suite 15 min -> about 2.75 min); a nightly random-order pass (`scripts/dev/ci-random-order`) finds order dependence.
  Order-dependence fixes cover leaked `YUNSHU_UDS`, gateway engine globals and fake-engine cancel accounting.
  `test_custom_tasks_reference_passes` 78 s -> 2 s. `memory_census` now skips a dead `weakref.proxy` instead of
  failing `/memory-census`.
- `yv` speed: the base arm's longqa needle cells are shared across runs on the same base commit, environment,
  checkpoint, prompt bytes, runtime and harness (the candidate always re-runs; speed stays interleaved).

### Fixed

- `/v1/messages`: a `cache_control` breakpoint on a tool result that holds only an image (Claude Code screenshots)
  is accepted, as on the Anthropic API; it answered 400.

- Realtime voice cascade (ASR -> LLM -> TTS) speaks again: the LLM stream's end cancelled the TTS through the
  response's shared cancel event (0 bytes of speech). Each engine call of a response now gets its own child event.

- Stored chat completions created in the same second list in the order they were stored (`GET /v1/chat/completions`
  with `order=asc`/`desc`); they came back in random id order.
- `/v1/messages/count_tokens` counts with the thinking switch the request runs with. Without `thinking` (off since
  0.1.6) a Qwen template adds an empty think block, which the count left out (28 vs 30 tokens). A count request
  with `thinking: enabled` is no longer rejected for a `budget_tokens` above the `max_tokens` it does not take.
- `stream_options.continuous_usage_stats` puts the running usage on every chunk of a single-choice VLM chat stream
  too (Qwen3.5 family); only the multi-choice streams carried it.

- The idle trim drops the prompt-end replay blocks before it clears MLX's freed-buffer pool. It cleared the pool
  first, so up to ~0.5 GiB of replay blocks stayed pooled on an idle server (0.1.6 release-gate soak: 505 MiB idle
  allocator cache after the trim).

- Qwen3.8-Flash-Next: concurrent decode rows keep the solo sparse QSA (each row picks its own key blocks; one padded
  sparse attention launch), so a request's output no longer depends on what else is running (concurrent == solo,
  token + logprob, greedy and seeded, spec off and MTP, 8K-32K). Cost vs the old dense batch: +21-27% per decode step.
- Qwen3.8-Flash-Next APC checkpoints sit on the 2048-token prefill grid, so a cache hit gives the same logprobs as a
  cold prefill (they drifted by up to 0.051 at 32K); follow-up TTFT +40 ms from the extra boundary forward.
- Console event streams end when the server shuts down: an open console no longer holds a restart for 30 s.
- Console docs pages: the Tailwind utilities stylesheet is imported into the utilities layer, so it no longer overrides
  console and YunUI styles once the docs chunk prewarms (the iPhone burst replay moved 3 px; the WebKit log tail lost
  its scroll). Full browser suite 631 passed.
- Flash-Next: QSA caches are rejected before the dense speculative-lane field probe, which raised on them.
- Memory admission: the free-page sum counted speculative pages twice (about 1.9 GB optimistic on an M5); it now agrees
  with `vm_stat` to within a few MB.
- `GET /v1/yunshu/host` is a console read like `/v1/yunshu/status`: with no token configured it answers 200
  (it answered 401 on every console poll); with a token it still needs the token.
- Console round 2: Requests no longer reserves 42 rem of empty table (Active shows recent finished requests, the details column defaults to the newest request); Diagnostics, Models and the health line read a pause / restart as "waiting", never as a fault; history shows on a page opened during an outage; the usual-restart estimate ignores outages over 10 min; pipeline chips no longer reserve a count slot; new Playwright spec for paused / restarting states.
- Console, `--engine auto`: an engine restart is now a calm "Engine restarting… (was up Xm, usually back in Ys)" or
  "Switching to :port" state (error only after 60 s with no live engine, with the engine list); the Requests list,
  prefix hit rate and Overview chart stay filled from the console store across restarts and mark the restart
  boundary; prefix hit rate has one definition and window on Overview and Requests; the Requests usage cell shows
  cached tokens without truncation; an idle engine reads "Idle · last decode N tok/s · Xm ago"; the top bar no longer squeezes the breadcrumb below 1280 px (the live pill's detail slot was never hidden), and the Requests table fits 768-1280 px without clipping. The console state
  route gains `outages` (median down time of recent restarts).

- Agent follow-ups reuse the whole conversation prefix. Claude Code's per-turn `<total_tokens>` messages no longer
  grow the system prompt; the tool-list end and the prompt end are always checkpoints; a new session reuses the
  head it shares with recent ones. Prefix-cache hit rate on a 3-task agent run: Claude Code 2.1.285 62.5 -> 92.3%,
  2.1.309 83.0 -> 90.4%, Codex 0.164.0 84.0 -> 88.6%.
- Claude Code image turn 2 no longer fails (split-invariant checkpoints next to an image stay 64-aligned).
- A follow-up no longer waits behind a stale rehearsal; a superseded rehearsal keeps its cancellation handle
  (2x32K concurrent decode no longer drops to 11-13 tok/s).
- CI: console layout under load, focus races and a hybrid SSD budget test that read the real volume.
- Verified code-review fixes in the gateway, infrastructure and remaining modules.
- Realtime `server_vad` no longer ends a turn when short pauses add up to the silence window, idle silence no longer
  overflows the input buffer, and a cancelled reply stays in the conversation. Token budgets count natively rendered
  tool schemas. Grammar dead ends, full stream queues and failed admissions fail only their own request. The SSD
  prefix cache no longer keeps every written prompt in RAM. The serving paths carry the same fixes, with the
  exceptions listed in the [handoff](docs/archive/reviews/HANDOFF_REVIEW_2026-10-26.md#what-a-unified-path-must-keep).

### Security

- Special-token strings the chat template itself writes (turn/role markers) stay text when they appear in user or
  tool-result text, so a user cannot close their turn and open a system one (system and assistant text, including
  replayed tool calls, is left as written); `YUNSHU_MCP_SERVERS` is masked like other secrets; the code-execution editor opens
  paths with `O_NOFOLLOW` and refuses FIFOs; decoded request media live in a private directory sandboxed code cannot
  read. The console blocks remote images in model output.

[Full changelog: v0.1.5…v0.1.6](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.5...v0.1.6)

## [0.1.5] - 2026-10-15

The 0.1.5 cycle adds local decision models, repeatable evaluations and broader coding-agent
and web-retrieval compatibility to the `yunshu` package. Qwen3.8-27B decodes up to 7% faster at
32K-64K with outputs bit-identical to 0.1.4.

### Highlights

- The web console is its own light process (`yunshu console`, default port 8100, never loads MLX).
  `yunshu serve` starts it next to the engine (`--no-console` to skip), `yunshu service install` runs it as its own
  launchd job, and `yunshu console --engine URL` watches a remote engine. It serves the console and docs, proxies
  the engine API (streams and WebSockets included) on one origin, and records a 1 s / 10 s / 1 min history for 30
  days plus a metadata-only request log in SQLite, with engine outages kept as gaps and events, so the console
  stays usable and keeps recording while the engine restarts or crashes. The engine keeps no history store and
  gains only a cursor on its finished-request read and its pid in `/v1/yunshu/status`.
  **Deprecation:** `/console/` on the engine now only redirects to the console process (or explains how to start
  it); the engine no longer serves the console files, and this pointer goes away in a later release.
  Settings: `YUNSHU_CONSOLE`, `YUNSHU_CONSOLE_PORT`, `YUNSHU_CONSOLE_HOST`, `YUNSHU_CONSOLE_ENGINE`,
  `YUNSHU_CONSOLE_ENGINE_TOKEN`, `YUNSHU_CONSOLE_POLL_S`, `YUNSHU_CONSOLE_HISTORY`,
  `YUNSHU_CONSOLE_RETENTION_DAYS`, `YUNSHU_CONSOLE_DB_MAX_MB`. [Console guide](docs/CONSOLE.md).

- Ask typed predicate, choice and score questions with the Decisions API on Clef MLX checkpoints,
  without generating a text answer. [Guide](docs/guides/DECISIONS.md).
- Store chat completions locally and use them in repeatable Evals runs, with cancellable sampling,
  lexical graders and local model graders. [Guide](docs/guides/EVALS.md).
- Coding clients can use custom grammar-bearing tools, local shell/tool-search calls, Anthropic
  documents/citations and continuous streamed usage. [Coverage and limits](docs/guides/API_SURFACE.md).
- Search, extract, crawl and research through a local Tavily-compatible API with provider health
  backoff and lexical ranking; generation runs only where requested. [Guide](docs/guides/TAVILY.md).

### Upgrade notes / breaking changes

- New APIs are available in 0.1.5; upgrading the published
  0.1.4 package does not add them. No package version bump is part of this draft.
- Decisions require a supported Clef joint-schema checkpoint; ordinary chat checkpoints and unknown
  decision heads are rejected. OpenJev, Laya and D1 support is not included in this merged loader.
- `store: true` retains chat content locally. Configure `YUNSHU_CHAT_COMPLETIONS_DIR` and
  `YUNSHU_CHAT_COMPLETIONS_MAX` to choose its directory and retention cap; omitted/false does not store.
- Search sends queries to external providers and fetch sends URLs to destination sites. Use
  `YUNSHU_WEB_SEARCH_PROVIDER=none` and `YUNSHU_WEB_FETCH=0` to disable these server tools.

- Credentialed browser clients must use explicit `YUNSHU_CORS_ORIGINS`; any wildcard now disables
  CORS credentials. Configuration writes replace files atomically with owner-only permissions (0600).
- Every `*_gb` field the engine returns (`/v1/yunshu/status` memory and models, `/v1/models` `size_gb`, model-pool status, `memory_usage`, hardware info, trace host stats) is now binary: GB = 1024^3 bytes, the unit macOS, `yunshu doctor` and the `YUNSHU_*_GB` settings use. It was decimal (1e9) for engine memory and model sizes, so values drop by about 7% (a 128 GB Mac reads 128.0, not 137.4). Scripts that read `*_gb` see the new numbers; each field now has an exact integer `*_bytes` sibling (`active_bytes`, `cache_bytes`, `peak_bytes`, `total_bytes`, `size_bytes`, `current_bytes`, `max_bytes`, `max_memory_bytes`, `current_memory_bytes`, `total_memory_bytes`, `working_set_bytes`, `memory_available_bytes`). Prometheus metrics stay in bytes.

### Performance

Same checkpoint, greedy, outputs identical to 0.1.4 on every cell (yv `long` suite, base v0.1.4 vs 0.1.5).

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max 128 GB | Qwen3.8-27B oQ4e, DFlash | decode, 32K code / prose | 97.95 → 105.1 / 64.8 → 69.05 tok/s (+7.3% / +6.6%) | yv long, 2 reps |
| M5 Max 128 GB | Qwen3.8-27B oQ4e, DFlash | decode, 64K prose / code | 51.15 → 54.7 (+6.9%) / 121.35 → 118.25 (-2.5%) tok/s | yv long, 2 reps |
| M5 Max 128 GB | Qwen3.8-27B oQ4e, DFlash | warm TTFT (APC hit), 32K / 64K code | 0.191 → 0.173 s / 0.396 → 0.303 s | yv long, 2 reps |
| M5 Max 128 GB | Qwen3.8-27B oQ4e, DFlash | cold TTFT, 32K / 128K | 34.3 / 199.4 s, unchanged | yv long, 2 reps |

The DFlash gains come from host-side cuts in the round (an immutable private drafter view instead of two
module rebinds per round, one packed readback, compiled fixed-shape drafter halves) and the fused GDN
replay / conv-tail commit kernel. Cross-engine long-context tables are in [Benchmarks](docs/BENCHMARKS.md).

### Added

- A request that starts while others are running no longer stays off speculative decoding for its whole life: once it is the only request left, a greedy plain DFlash row moves from the shared batch onto the speculative lane at the next step boundary (output identical to a solo run).
- Console backend: VLM speculative acceptance by draft depth, resident APC entries and bounded lifecycle events, metadata-only serve-log history with cursor pages, CLI diagnostics bundle download/manifest, actual structured-decoding enforcement reports, and advisory model unload/load impact.
- OpenAI Evals API: 12 CRUD/run/output-item endpoints, atomic local persistence, cancellable background runs through normal chat inference, JSONL/file/stored-completion sources, lexical similarity and local score/label graders.
- Add optional unprivileged Apple IOReport/HID host telemetry, request GPU+DRAM energy estimates, Prometheus gauges/counter, `yunshu top`, and tfbench/yv efficiency fields. Handle qualified macOS 27 CLPC counters and Max ANE/MTR sensor names. Off by default (opt in with `YUNSHU_TELEMETRY=on`): the 27B A/B found a small follow-up TTFT cost when on.
- Add authenticated console model load/download cancellation and validated local/HF snapshot registration without loading or copying weights.
- Expose cached CPU-only thermal, power, OS memory pressure and swap telemetry with explicit unknown reasons.
- Record per-request latency milestones in `x_yunshu` and expose them through recent request metadata.

- Client-executed Responses computer actions and screenshot round trips.
- Incremental Anthropic document citation streaming with checked source ranges.
- Optional WebRTC Realtime transport (`yunshu[webrtc]`) and local audio-sample voice enrollment for reference-audio TTS models.

- First-run model selection (`setup` / unconfigured `serve`), `models list/pull/show/rm`,
  live `top`, zsh/bash/fish completion and consistent global `--json` output with next steps.
  [CLI guide](docs/guides/CLI.md).

- `POST /v1/decisions` and `POST /v1/systemone`: text and inline-image typed decisions on Clef MLX
  models, with probabilities, refusals for non-finite head results and no text decoding.
- Stored chat completions: creation with `store: true` / `metadata`, list/retrieve/update/delete,
  input-message listing, pagination and filters; streams are stored after completion.
- Realtime ephemeral keys: `POST /v1/realtime/client_secrets` and beta session/transcription-session
  creation. Secrets authenticate the Realtime WebSocket and apply session configuration; transcription-only
  configuration is echoed but is not executed as a transcription-only engine session.
- Twelve Evals routes for definitions, runs, cancellation and output items, with atomic local persistence,
  inline/file/stored-completion sources and `string_check`, `text_similarity`, `score_model`, `label_model`.
- Tavily-compatible search/extract/crawl/map/research, feedback/logs/usage/provider health and native MCP;
  additional metasearch adapters and optional bounded Chromium rendering. [Limits](docs/guides/TAVILY.md).
- Agent-client adaptations for custom text/regex/Lark tools, legacy local shell, client tool search,
  Anthropic documents/citations, continuous usage stats, template rendering and model properties.
- Source-built YunUI console with engine status/resource charts, model operations, request inspection,
  cancellation and a streaming diagnostic playground. [Build and scope](docs/CONSOLE.md).
- `scripts/dev/release_check`: SHA-pinned release checklist, CI first and concurrent gate/M3/client checks;
  informational agentbench is submitted separately at priority -3 and collected later. CPU-only planning uses `--dry-run`.
- SDK endpoint coverage walker, prior-art discovery tool, local clean-checkout CI, and live private
  research-index generation. Public-doc checks enforce translated README structure and registered APIs/settings.

### Changed

- The next-turn rehearsal (`YUNSHU_NEXT_TURN_PREFILL`) is on by default in `stride` mode: after a reply, while
  idle, the engine prefills the reply up to the prefill-atom grid, so the follow-up re-prefills less, and every
  output stays bit-identical to a run without rehearsal. `exact` (rehearse to the end of the reply) remains an
  option; it adds a prefill boundary at each earlier assistant turn and so changes multi-turn rounding.

- Refresh the dependency lock for the next cycle (including Anthropic 1.12 and FastAPI 0.143.0) and review upstream changes. MLX stays below 0.32.4 pending version-matched kernel validation.
- Documentation coverage: a capability overview table in all three READMEs (generated from `docs/feature_index.json`, checked by a unit test), the console guide rewritten page by page with screenshots, and new guides for [inference features](docs/guides/INFERENCE.md), [multimodal endpoints](docs/guides/MULTIMODAL.md) and [authentication, keys, settings and CORS](docs/guides/AUTH_AND_KEYS.md).
- gpuq admits declared short verification jobs between long cells without preemption, with a bounded
  time budget; `--gate` takes precedence over same-priority backlog. Foreign CPU contention is measured,
  parsed job records are cached, and non-quiet filler work can run while quiet work waits for CPU admission.
- CI and local CI include frontend type checks, tests and build plus Python lint/format/mypy and package checks.
- Local CI matches the release runner's Python 3.13 environment, short paths and inaccessible local data;
  tests avoid shared server-port collisions. [Contributor workflow](CONTRIBUTING.md).
- Modality qualification through yv includes published embedding/classifier loaders,
  prepared-input parity and bounded fixed-seed diffusion comparisons. Diffusion
  timing requires three same-device interleaved quiet pairs after a successful pilot.

### Fixed

- `POST /v1/models/load` on a fixed text/VLM checkpoint returns a clear 400 pointing to the model manager
  instead of a 500.
- Console model downloads check every landed file's size against the manifest; recent Hub versions report
  aggregate progress, which left the download accounting wrong.
- Voice enrollment works again: the `audio` extra installs `soundfile`, which mlx-audio no longer pulls in.
- The console's model view finds the loaded single-engine model by its name when no path attribute exists.
- An INFO log line no longer formats `None` with `%d` (it raised inside a DFlash restore path).

- The web console no longer jumps while a busy engine streams updates: the overview's live card keeps one size with five fixed request slots, placeholders match the charts that replace them, numbers and wrapping labels reserve their width, request rows slide into place instead of pushing, and panels that appear with data sit under the list. Measured on a replay of a real 27B load: layout shift 0.05-0.54 down to 0.001-0.005, moving boxes 32-130 down to 0.
- Repetition, presence and frequency penalties no longer depend on the prefix cache: after an APC hit the penalty context was only the uncached suffix, so the same request answered differently on a hit than on a miss. The context is now the whole prompt either way. Outputs of requests that use these penalties change relative to earlier builds (a bug fix).
- Requests with penalties, `logit_bias`, `min_tokens` or suppress tokens keep speculative decoding on the DFlash chain and the MTP lane instead of silently turning it off; tokens are identical with speculation on and off.
- Untyped XML tool arguments containing JSON objects or arrays reach clients as containers; scalar text and declared string unions keep their existing types. Numeric or nested container text containing non-finite values stays literal instead of emitting invalid JSON.
- GPU guard blocks broad `pkill` commands that could terminate another worker or user process.

- EmbeddingGemma 2 loading retains every weight shard instead of keeping only the last shard.
- MCP notifications return an empty 204 body, preventing a dropped connection from a JSON `null` body.
- Server probes wait/retry on occupied test ports; interrupted short jobs no longer immediately pause
  behind the long job they were admitted between. Queue tests no longer leave isolated daemons behind.
- Public documentation now includes the new APIs and correct native Ollama model operations, supported
  decision heads and current release status.
- EmbeddingGemma 2 loader constructs published quantized layers through the pinned
  MIT mlx-vlm port, preferring the installed native loader when available.
- Quantized BERT-family sequence classifiers retain their trained head under strict
  loading. Jina v3 custom ranking heads are rejected rather than scored as Qwen yes/no.
- Qwen3-VL embedding handles empty inputs and keeps caller dictionaries unchanged.
  Format support and release shard impact are documented in `docs/PRIOR_ART_FORMATS.md`.

### Security

- Drop authorization/API-key/cookie headers when a download redirects to another origin; redact Realtime
  ephemeral secrets from logs. Transcription secrets cannot create model responses. Model downloads
  reject traversal-style repository IDs before disk access. Authenticated clients still share Files,
  stored completions and Evals data under one static token; this is not per-key isolation.
- HTTP video and optional rendered-page resources use checked fetch boundaries; unsupported redirects,
  private destinations and cross-origin rendered resources are rejected according to the fetch policy.
  See [API surface](docs/guides/API_SURFACE.md) and [Tavily limitations](docs/guides/TAVILY.md).

[Full changelog: v0.1.4…v0.1.5](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.4...v0.1.5)

## [0.1.4] - 2026-10-08

Long conversations stay responsive and reusable, forced tool calls and Responses compaction behave the way agents
expect, EmbeddingGemma 2 adds image, audio and video embeddings, and two silent "random weights" loads are fixed.
Everything is in the `yunshu` package; the speed rows were measured on one M5 Max with Qwen3.8-27B.

### Highlights

- A short request no longer waits behind a long cold prefill: after each prefill step the scheduler decodes the other
  rows first, with a capped decode share for rows past their first tokens so a long reply cannot halve a prefill.
  Identity 0/36 mismatches, speed and memory neutral, long-context QA 30/30 in the long suite.
- Branch from the middle of a long session and hit the cache: the prefix cache keeps recurrent-state anchors, so a
  branch at 63.7K tokens of a 127K session answers in **0.62 s instead of 77.9 s** (a 161K session: 105 → 0.78 s).
  [Measurements](docs/reports/PERF_TREND.md).
- A forced `tool_choice` always yields a tool call on every API dialect (whitespace is bounded in the forced
  grammar, EOS is masked while reasoning, Hermes `$ref` is inlined); 40 runs per variant on two small models, 0 misses.
  Anthropic `any` / `tool` now turns thinking off unless the request enables it, as the Messages API does.
- Responses compaction reuses the prompt cache (about 99% hit on the history), folds histories larger than the
  window in up to 8 passes at safe tool-call boundaries (45K history under a 32K window works) and keeps streaming
  clients alive while it summarizes.
- New: EmbeddingGemma 2 embeds text, images, audio and video; served vectors match sentence-transformers fp32 at
  cosine ≥ 0.99985 over 33 cases.
- Fixed: Qwen3-Embedding checkpoints without the `model.` prefix loaded as random weights and served random
  vectors; they now load correctly or fail.

- Long replies at long context decode faster: the DFlash fast tree now stays on past 10K tokens and 256 generated
  tokens because a tree commit compacts the KV cache in place instead of copying it (64K: 16.0 → 2.4 ms per commit).
  Long suite: decode +7.7–21.9% at 32K–64K, +4.1% at 128K prose; identity 0/36 mismatches.

### Upgrade notes / breaking changes

- **`POST /v1/responses/compact`: `instructions` is now the conversation's system prompt** (as in `POST /responses`;
  Codex sends its base instructions here) and leads the summary request. It used to be handed to the summarizer as
  its own instruction. `tools` is now accepted and must be an array.
- Request text that contains an unpaired UTF-16 surrogate now answers HTTP 400 on every API (it used to fail inside
  the prompt hash or tokenizer, often after an agent cut tool output through an emoji).
- Weight loads no longer tolerate missing tensors. A checkpoint whose parameters would stay random now fails to
  load (Qwen3-Embedding, the MTP target and TTS loads). Re-download or fix a checkpoint that used to "load".
- `/v1/embeddings` answers 400 when image / audio / video inputs (`messages` or object items) go to a text-only
  embedder; `input` and `messages` together are rejected.
- Dependencies: mlx-vlm 0.7.6, mlx-audio 0.5.8, transformers 5.19, openai 3.26, diffusers 0.41, datasets 5.1.
  mlx is capped below 0.32.4 until the row-exact quantized-matvec copies follow mlx `f8aaf49d`. Run `yunshu doctor`
  after upgrading.
- Prometheus counters follow the `_total` convention: `yunshu_request_count` → `yunshu_http_requests_total`,
  `yunshu_inference_count` → `yunshu_inferences_total`, `yunshu_error_count` → `yunshu_errors_total`,
  `yunshu_mtp_total_cycles` → `yunshu_mtp_cycles_total`. Update dashboards and alerts.
- `--drain-timeout 0` now stops in-flight requests at once on shutdown (it used to wait forever).
- Requests that omit `max_tokens` now get up to `YUNSHU_DEFAULT_MAX_TOKENS` (default 32768, clamped by the
  context budget) instead of being cut at 512 tokens (2048 on Responses).
- Stricter validation (400 instead of a silent fallback): `tool_choice` naming an undeclared tool,
  `response_format: json_schema` without a schema, `stream_options` without `stream`, negative
  `prompt_logprobs`, conflicting or invalid `structured_outputs`.
- `YUNSHU_SPEC_TREE` is now a stable setting with default `auto` (see Performance); `off` keeps the chain verifier.
  Existing prefix-cache namespaces may be recomputed after the prefill and APC changes.

### Performance

M5 Max, Jundot/Qwen3.8-27B-oQ4e-mtp, separate experiments, not cumulative. Sources: [PERF_TREND](docs/reports/PERF_TREND.md).

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | 27B | TTFT, branch at 63.7K of a 127K session | 77.9 → 0.62 s | PERF_TREND "apc2: 96K footprint-peak timeline" |
| M5 Max | 27B | TTFT, branch at 31.9K of that session | 34.2 → 0.47 s | same |
| M5 Max | 27B | TTFT, branch at 80.5K of a 161K session | 105 → 0.78 s | same |
| M5 Max | 27B | Follow-up TTFT, 127K linear | 1.41 → 0.92 s | same |
| M5 Max | 27B, DFlash | Decode, 1K code cold / APC warm (greedy, 64–256 token replies) | 109.7 → 120.5 / 107.0 → 112.9 tok/s | PERF_TREND "2026-10-04 wide6" |
| M5 Max | 27B, DFlash | Decode, 1K prose cold / APC warm | 54.4 → 62.8 / 50.0 → 59.4 tok/s | same |
| M5 Max | 27B, MTP | Cold TTFT, 8K / 32K prose or code | 8.55/8.43 → 7.77/7.79 s; 36.8/36.7 → 34.1/34.1 s (−6.9 … −9.2%) | merge ce5f4197, M5 Max and 27B shapes only |
| M5 Max | 27B | APC warm hit TTFT, 32K prose / code | 148 → 116 / 241 → 210 ms | PERF_TREND "native APC restore handles" |
| M5 Max | 27B | Follow-up TTFT, 8K code / 32K code | 500 → 494 / 703 → 681 ms | merge 02af4fc5 |
| M5 Max | 27B | Process footprint, 125K turn-1 peak / idle 35 s | 59.5–63.3 → 45.1–48.1 GiB / 50.8 → 29.0 GiB | PERF_TREND "server memory: peak and idle hold" |
| M5 Max | 27B, DFlash | Decode, 2048-token replies, 32K code / prose | 88.7 → 97.6 / 59.3 → 64.0 tok/s | PERF_TREND "2026-10-07 longgap" (yv long, 2 reps) |
| M5 Max | 27B, DFlash | Decode, 2048-token replies, 64K code / prose | 97.4 → 118.7 / 48.2 → 51.9 tok/s | same |
| M5 Max | 27B, DFlash | Decode, 2048-token replies, 128K prose | 40.1 → 41.6 tok/s | same (128K code 68.3 → 64.0 within ±10.8% noise; tfbench A/B 69.6 → 70.0) |
| M5 Max | 27B, DFlash | Verify round at 1K / 8K | 54.5 → 50.7 ms / 62.3 → 56.0 ms | merge 583edbeb |

Release gate, v0.1.3 → v0.1.4 (long suite, 27B with default settings, 2048-token replies; two full passes, ranges
cover both): decode at 32K / 64K / 128K +8.3–9.3% / +5.8–16.2% / +4.3–6.5%; cold TTFT −4.8% to −7.3%; warm TTFT
−0.9% to −37.5%; server peak memory 75.3 → 56.7–56.9 GiB; identity 0/36 mismatches and long-context QA 30/30 on both.

Regressions and limits: 8K code follow-up TTFT +1.7% (0.528 → 0.537 s) from the memory work; 32K turn-2 warm
TTFT is unchanged on the restore-handle change; the fast tree only applies to bounded 1K-class greedy requests
(32K +0.7–1.0%); one anchor holds about 0.28 GiB of recurrent state (about 3 anchors at 128K); on the M5 the apc2
long suite measured memory peak −0.9 GiB and idle +0.24 GiB. The dependency bump changed warm decode by −0.40% to
+0.84% (no claim).

### Added

- EmbeddingGemma 2: `/v1/embeddings` accepts object items `{text, image, audio, video}`, interleaving markers,
  `messages` in vLLM chat form, `task` / `instruction` prompts and Matryoshka `dimensions`; usage counts real tokens
  and undecodable media is a 400.
- `YUNSHU_SPEC_TREE=auto`: lossless fast DFlash tree for bounded short requests on certified M5 27B (see Performance);
  `YUNSHU_DRAFT_BITS` (default 8) exposes drafter bits (4 is token-identical).
- Every route the gateway registers has a real-server check (`scripts/dev/m3sweep`, `tests/unit/test_route_coverage.py`);
  `scripts/dev/agentbench` runs Claude Code, Codex and opencode on the 27B as one repeatable command.
- `GET /v1/responses/{id}/input_items`; Responses usage reports `cache_write_tokens`.
- `/debug/memory-census` names the objects holding MLX memory; the idle server returns freed GPU buffers after 30 s.
- Real rerankers and classifiers: Qwen3-Reranker and BGE-style cross-encoders on `/v1/rerank`, trained
  sequence-classification heads on `/v1/classify`, and `/v1/score` with vLLM semantics (`queries`/`documents`,
  `data_1`/`data_2`, `use_activation`, `instruction`). Scores match the Transformers recipe within 0.00021 on four
  checkpoints, same ranking.
- Ollama `/api/copy`, `/api/delete`, `/api/create` and `/api/pull` on a `--models-dir` server (names confined to that
  directory), freeform `custom` tools on Responses (Codex
  `apply_patch` shape), and Realtime sessions that load their model lazily.

### Changed

- Embedding text inputs may be up to 65536 characters (was 8192); the 2048-input cap is unchanged.
- Embeddings pool and normalise in float32 (bf16 vectors were not unit length).
- Auxiliary and uncached requests (such as titles) are scheduled after interactive turns on qualified models
  (main TTFT p90 8.60 → 7.62 s, six-turn completion −17%, identical tokens; other models stay FIFO).
- Follow-up prompts reuse the tokenizer prefix: only the new suffix is encoded (32K tokenize 17–25 ms → 2–3 ms).
- Dependencies refreshed as above.

### Fixed

- MCP notifications (JSON-RPC messages without an `id`) answer HTTP 204 with an empty body. They used to send
  `null`, uvicorn dropped the connection, and the client's next request on that connection failed.
- Speculative decoding off now produces the same tokens as on for the Qwen3.5 family (the batch-invariant kernels
  were only installed with a drafter; 27B 12/12 cells differed).
- A tool call inside unclosed reasoning reaches the client; `/v1/completions` non-stream reasoning is untagged like
  stream; prefill is excluded from `prompt_tokens` in one place.
- Messages on the text engine no longer silently fell back to prompt injection for a forced `tool_choice`; a flat
  forced function choice on Responses reaches the tool prompt.
- Server memory: finished requests release their KV at once (it sat in a reference cycle), the APC no longer holds
  two full copies while storing, and an APC peak of +11.7 GiB above 150K tokens is gone.
- `POST /v1/responses/input_tokens` and `POST /v1/messages/count_tokens` equal the real call's `usage`; cancelling a
  background response answers `cancelled`; `/v1/images/edits` and `/variations` accept multipart; OCR on a
  single-model server works (vision model) or answers 503 naming the fix (text model); `/v1/classify` on a model
  that cannot embed is 400; a `--models-dir` server with models registered is ready before the first load.
- Gemma 4 audio, Whisper translations and video (OpenCV, 400 instead of a silent drop); Ollama `show` card leak;
  Qwen3-Coder unclosed parameters; vLLM-style streaming tool-call cases.
- Metal event leak in the DFlash tree path.
- A forced `tool_choice` whose tool grammar cannot compile for the model (unsupported format, multi-token markers,
  recursive schema) answers 400 before streaming starts instead of decoding unconstrained.

### Security

- No security-policy change in this range.

[Full changelog: v0.1.3…v0.1.4](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.3...v0.1.4)

## [0.1.3] - 2026-10-03

Faster structured responses, long prompts and follow-up turns on Apple Silicon, more
reliable coding-agent requests and prompt reuse, and correct batch-invariant decoding on
M1–M4 Macs.

### Highlights

- Get complete JSON responses faster: warm decode **23.4 → 111.4 tok/s** with
  identical output and logprobs in the recorded Qwen3.8-27B test. [Measurements](docs/reports/PERF_TREND.md#2026-10-03-constrained-speculation-與-accepted-target-logprobscodex-cspec).
- Start follow-up answers sooner: 32K code first-token latency **900 → 721 ms**;
  8K code **569 → 512 ms**. [Measurements](docs/reports/PERF_TREND.md#2026-10-03----native-singleton-kv-capacity-bounded-allocator-pool-wider-invariant-prefill-dispatch).
- Speed up repetitive follow-up code: raising the verified prompt-copy cap from
  8 to 16 improved the measured 8K code turn from **106.1 → 129.2 tok/s**.
  [Measurements](docs/reports/PERF_TREND.md#2026-10-03--prompt-copy-maximum-8--16-rows-codex-wide3).
- Generate repetitive code faster with verified prompt copies: DFlash 32K code
  **72.74 → 82.56 tok/s**; prose results vary by context.
  [Measurements](docs/reports/PERF_TREND.md#2026-10-03--prompt-copy-maximum-8--16-rows-codex-wide3).
- Correct speculative decoding on M1–M4 Macs: output now matches plain decoding there
  too, with M5 speed unchanged (27B, 20 cells digest-equal, −0.4% to +3.0%).

### Upgrade notes / breaking changes

- Upgrade dependencies together: minimums now include `mlx-lm>=0.32.0`,
  `llguidance>=1.9.1` and `transformers>=5.18.0`. Run `yunshu doctor` after upgrading.
- JSON-schema and `json_object` requests now use llguidance by default.
  `YUNSHU_JSON_SCHEMA_ENGINE` selects the alternative engine; unsupported
  constraints remain explicit errors.
- Overlong text prompts now return an error instead of silently losing their
  beginning. Invalid grammars return HTTP 400 before generation.
- Cold-prefill arithmetic changed; existing cached prompts may be recomputed in
  a new cache namespace. Decode verification remains exact for qualified paths.
- `YUNSHU_SPEC_COPY_ROWS` now defaults to 16 on certified models (8 on narrower
  backends); use 8 to retain the previous cap or 0 to disable prompt copying.
  The measured prose tradeoff for the cap change was −0.2% to −1.0%.
- M1–M4 Macs: the batch-invariant decode kernels used by speculative decoding now
  compute correct results there (some output columns were wrong before, so speculative
  output could differ from plain decoding). No action needed; M5 kernels are unchanged.

### Performance

All rows use M5 Max and Jundot/Qwen3.8-27B-oQ4e-mtp. These are separate
same-checkpoint experiments, not cumulative gains or promises for every model.
October 3 results use three interleaved clean repetitions. Sources and limitations:
[PERF_TREND](docs/reports/PERF_TREND.md).

| Machine | Model / mode | Metric / workload | Before → after | Recorded source |
|---|---|---|---|---|
| M5 Max | Qwen3.8-27B, MTP | Cold TTFT, 8K / 32K | 11.0 → 8.57 s / 47.5 → 38.3 s | `a4d71bc8`, Oct 2 prefill |
| M5 Max | Qwen3.8-27B, MTP | Follow-up TTFT, 8K / 32K code | 569 → 512 ms / 900 → 721 ms | `d624e52d`, Oct 3 singleton capacity |
| M5 Max | Qwen3.8-27B, DFlash | Complete JSON warm decode | 23.4 → 111.4 tok/s | `dad4641c`, Oct 3 complete-output run |
| M5 Max | Qwen3.8-27B, DFlash | Complete tool-call warm decode | 23.0 → 77.7 tok/s | Same complete-output run |
| M5 Max | Qwen3.8-27B, DFlash | Cold code decode, 8K / 32K | 74.50 → 82.19 / 72.74 → 82.56 tok/s | `78c03c94`, Oct 3 prompt-copy islands |

### Added

- Qualified JSON-schema, grammar and tool-call requests can use speculative
  decoding while preserving accepted output tokens and requested logprobs.
- Concurrent requests can share one initial prompt computation; Anthropic
  `cache_control` and OpenAI `cached_tokens` reflect the rendered prompt boundaries.
- Optional extra RAM and disk prompt-cache tiers, inspected by `yunshu doctor`:
  `YUNSHU_VLM_APC_WARM`, `YUNSHU_VLM_APC_WARM_SHARE`,
  `YUNSHU_VLM_APC_DISK_TIERS`, `YUNSHU_VLM_APC_DISK_ENCODING`.
  Compressed lossless RAM is off; int8/int4 remain lossy opt-ins.
- Optional local numbers-only serving logs (`YUNSHU_SERVE_LOG`) and per-request
  speculative `rounds` counters; logs contain no prompts, outputs or token IDs.

### Changed

- Long-prompt processing and cached follow-up turns do less allocation and copying;
  prompt checkpoint writes no longer delay the first token on eligible requests.
- MTP and greedy DFlash can verify copied prompt passages; experimental tree
  decoding remains off. No universal code or prose speedup is claimed.
- Dependency minimums match the refreshed lock; text-serving internals were
  reorganized without changing their supported import surface.

### Fixed

- Claude Code requests with mixed system/developer messages no longer fail with
  HTTP 500; streamed tool and reasoning responses retain all requested logprobs.
- Models stay loaded until responses and WebSockets finish, including cancellation;
  media context limits account for the processor's actual token costs.
- External draft generation follows the target sampling distribution and committed
  conversation prefix; experimental tree requests reach the selected mode.
- Growing conversations remove superseded disk checkpoints safely; transient I/O
  errors retain valid files and active readers are protected from deletion.
- Settings paths expand `~`, including defaults (`1fb15d20`); Realtime speech stops
  when the user interrupts, and malformed `web_fetch` input gives actionable errors.
- M1–M4 Macs: speculative decoding output equals plain decoding again; the invariant
  matmul and attention kernels are chosen once per GPU generation and checked with
  real data on GPUs they were not written for.
- Coding-agent tool loops keep earlier reasoning when the client does not send it back,
  accept empty tool arguments, keep tool-call argument types from the tool schema in
  history, and end GLM tool-result turns correctly.

- macOS virtual machines (Apple Paravirtual GPU, e.g. hosted CI runners): the server uses the stock
  runner there, without the prefix cache or speculative decoding, because that virtual GPU's
  arithmetic differs by prefill span; physical Apple GPUs are unaffected.

### Security

- No separate security-policy change in this range. Model leases and cache-reader
  protection strengthen request lifecycle safety; see [SECURITY.md](SECURITY.md).

[Full changelog: v0.1.2…v0.1.3](https://github.com/YuhuanStudio/Yunshu/compare/v0.1.2...v0.1.3)

## [0.1.2] - 2026-10-02

Agent compatibility, constrained decoding that says what it cannot do, a bounded SSD prefix cache,
and sampled requests that use speculative decoding.

### Added

- Native agent compatibility for Claude Code, Codex and opencode: server-side `web_search`,
  `web_fetch` and the MCP connector run inside the generation loop (Messages and Responses);
  Files, Batches and Conversations APIs (OpenAI and Anthropic shapes), Responses compaction and
  `generate=false` prewarm; reasoning items with `encrypted_content`; `YUNSHU_MODEL_ALIASES` so
  agent-style model names resolve to a served model; `yunshu launch` starts agents with the
  model's real window and effort levels. The agent x feature matrix with end-to-end evidence is in
  [AGENT_COMPAT.md](docs/guides/AGENT_COMPAT.md).
- `yunshu statusline`: live engine state (prefill progress, decode speed, last cache hit) for
  Claude Code's status line, read from `/v1/yunshu/status`.
- Capability contract per model: `/v1/models` states tools, structured-output engines, logprobs,
  media, speculative mode, cache tiers and context length.
- `yunshu doctor` checks dependency versions, extras, llguidance, API feature state,
  half-downloaded models, the cache disk budget and cache integrity, each with a fix.
  `yunshu cache status|gc` finds truncated, corrupt and old-format SSD cache entries and orphaned
  temp files and trims to the size cap. `yunshu diagnose` writes a local diagnostics bundle
  (version, redacted settings, doctor output, recent errors with trace ids; never prompts, never
  uploaded). `yunshu service rotate-logs` plus size / age log rotation with gzip archives and
  secrets redacted.
- Constrained decoding: CFG constraints and JSON Schemas outside the in-house subset (pattern,
  length, range, multipleOf, item counts, prefixItems, recursive refs, formats) are enforced with
  llguidance; Messages `output_config.format` maps to constrained decoding.
- Tool-call structural-tag grammar (llguidance) for Qwen3.x XML and Hermes JSON calls, as an
  experimental option (default off).
- Per-request cache provenance (`x_yunshu.cache`, `X-Yunshu-Cache-*`); `x_yunshu` inside usage on
  Messages and Responses; Ollama `keep_alive`, request id and eval / load / total durations; speculative
  drafted / accepted counters; prefill progress on the mlx-lm fast path.
- Realtime GA fields (`idle_timeout_ms`, `noise_reduction`, `output_audio_buffer.*`,
  `rate_limits.updated`), Responses request echo, `truncation=auto`, `max_tool_calls`.
- Paired downstream evaluation harness (GSM8K, MMLU-Pro, IFEval, needle, BFCL; McNemar and
  paired CI) and an agentic coding benchmark driving real agent CLIs against a local server.

### Changed

- Behavior you may notice:
  - Unsupported regex constructs and the JSON-Schema keywords `uniqueItems`, `not`, `if / then /
    else` and `contains` now answer 400 before generation instead of being approximated or ignored.
  - The context budget answers 400 `context_length_exceeded` when the system prompt and the latest
    user turn do not fit, instead of silently dropping them. Truncation is unit-based, keeps the
    system prompt and the latest user turn, and summaries are quoted user history, never a system
    message.
  - Capability-contract 400s: a chat request using tools, media parts or other features the
    model lacks gets an explicit error.
  - The APC SSD prefix cache is on by default (`~/.yunshu/cache/apc`, opt out with
    `YUNSHU_VLM_APC_DISK=0`) under one global disk budget per cache root (64 GiB cap, LRU across
    models), a free-space reserve (the larger of 10% and 20 GiB, rechecked per write), and stale
    namespace pruning. A write error pauses spilling with one warning instead of tracebacks.
  - The tool-call structural-tag grammar is experimental and off by default.
- Sampling contract: `top_p` always keeps the best token, `top_k` at or above the vocabulary is a
  no-op, the shared batch and the round driver use the position-keyed sampler, and per-choice
  seeds are derived the same way on every route (choice 0 keeps the caller's seed).
- Messages and Responses hand tools to templates that render them natively (Qwen3.x tool-call
  format); mid-conversation system messages stay in place for prefix reuse.
- Checkpoint fingerprints (weights, config, tokenizer, template, adapter, layout, format) are part
  of text SSD and APC cache keys; SSD loads are validated and fall back to a cold prefill on
  corruption.
- The speculative lane uses lane-linear projections by default (27B: MTP prose 1K +12%, DFlash2
  prose 1K +17%, parity unchanged); the packed path and `YUNSHU_LANE_LINEAR` are gone.
- The round driver remains experimental (single-request greedy decode 10-40% behind the default
  lane); its sampled drafting is behind `YUNSHU_ROUND_KEYED_DRAFT`.
- The mypy baseline gate is shared by `just lint` and CI; `llguidance` is an explicit dependency.

### Fixed

- Malformed Qwen3.x tool calls (missing `</function>`, broken JSON, tool-name tags) become
  `tool_use` blocks and call markup no longer leaks into text; unreadable calls are dropped.
- Family adapters keep media parts on the vision path (Gemma 4 and Mistral dropped images); a
  Claude Code turn with an image tool result no longer fails with "System message must be at the
  beginning"; an engine error after the stream starts is an error event on Messages, chat and
  Responses.
- Streaming and lifecycle: terminal events can no longer be dropped from a full queue, a failed
  runner submit drains every job, per-job output is bounded, a request cancelled before admit never
  prefills, reset no longer orphans an MLX worker, and a model lease prevents unload racing
  `get_engine`. TTS cancels between chunks.
- Constrained decoding: regex uses an exact Unicode DFA, a dead-end mask raises instead of
  releasing the constraint, EOS shape is normalized, reasoning tags inside tool JSON stay data,
  and a draft the tool mask forbids is never fed to the matcher.
- Stop / reasoning split keeps tag text inside JSON payloads; a streaming parser holds spaced tags.
- Responses no longer double-templates on VLMs; the Anthropic route keeps native tools with
  `tool_choice` / parallel; a 500 on Claude Code system reminders in image requests.
- Gateway: constant-time UTF-8 token compare, request alias survives duplicate ids, non-finite
  settings rejected, malformed `Content-Length` rejected, a counted body without `Content-Length`
  is forwarded (was empty), response cache keyed by engine generation, Conversations I/O off the
  event loop, file-store quota and crash-orphan cleanup.
- Round driver: greedy rows take the serial-equivalent argmax; an idle decode batch releases its
  slot buffers (b8 after a 32K request 34 to 21 GiB).

### Security

- One network policy (`netguard`) for MCP, `web_fetch` and media downloads: resolve once, classify
  mapped IPv6 / CGNAT / multicast, connect to the pinned IP, re-check every redirect hop, total
  deadline and byte budget; MCP JSON-RPC replies are validated and the legacy SSE endpoint must be
  same-origin.
- Diagnostics and rotated logs redact secrets; the docs list the real outbound connections.

### Performance

- Sampled requests use speculative decoding (position-keyed Gumbel sampling makes draft acceptance
  exact): sampled 27B agent traffic 20 to 69-93 tok/s, token distribution checked against the
  serial sampler.
- The APC SSD tier reloads bit-exact checkpoints 10-40x faster than re-prefill on 27B and survives
  restarts; a longer SSD prefix beats a short RAM hit on the text engine.
- Byte-bounded prefix cache with superseded checkpoints dropped and an end-of-system-turn checkpoint.
- Ported oMLX SiLU probe and `qmv_fast` layout rule (27B greedy output identical, decode unchanged).

## [0.1.1] - 2026-09-29

Yunshu is now positioned as a local LLM / VLM inference engine (decode speed, TTFT, prefix reuse,
API completeness), with Qwen3.8-27B as the first fully tuned model. Speech-to-speech and the other
modalities remain supported capabilities; the README, CLAUDE.md and AGENTS.md were restructured to
match.

### Added

- First-run commands: `yunshu doctor` checks the Mac (Apple Silicon / Rosetta, macOS, Python, MLX
  and Metal, memory, settings, models directory, the model and whether it fits, port) and prints a
  fix for each problem; `yunshu pull <org/name>` downloads into the models directory, refuses to
  download a model that is already on disk (models directory or Hugging Face cache) and resumes an
  interrupted download; `yunshu model list` also lists the Hugging Face cache; `yunshu --version`.
- Models from the Hugging Face cache are usable in place: `yunshu serve -m org/name` (or a name under
  the models directory) serves the local copy instead of downloading, and multi-model mode lists
  cached models next to the models directory (`YUNSHU_HF_CACHE_MODELS`, on by default).
- `yunshu config set KEY VALUE` / `unset` / `path`: settings saved in `~/.yunshu/config.toml`, read
  by every command and the service (e.g. `yunshu config set models_dir ~/models`).
- `yunshu service install|uninstall|start|stop|restart|status|logs`: a per-user launchd agent
  that starts Yunshu at login, restarts it after a crash, and logs to `~/Library/Logs/Yunshu`.
- Docs: [connecting clients](docs/guides/CLIENTS.md), [service](docs/guides/SERVICE.md),
  [troubleshooting](docs/guides/TROUBLESHOOTING.md), [benchmark sources](docs/BENCHMARKS.md),
  [RELEASING.md](RELEASING.md); a tag-triggered release workflow (PyPI trusted publishing behind
  an approval step) and a Homebrew formula for the `yuhuanstudio/tap` tap (`packaging/homebrew/`).
- One settings registry for every `YUNSHU_*` setting: a TOML config file (`--config`),
  `yunshu serve --set KEY=VALUE`, `yunshu config` (effective value and source of each), generated
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md); a bad value stops startup, a misspelled name
  warns.
- Qwen3.5-family VLM runner (Qwen3.5 / 3.6 / 3.8) on `mlx-vlm`'s generator: prefix cache with
  exact hybrid checkpoints (text + image-pixel keys, optional SSD tier), MTP or DFlash speculative
  decode, streaming reasoning split, tools, JSON schema, stop sequences, logprobs and cancel.
  On Qwen3.8-27B (M5 Max) warm chat TTFT went from 2.5 s to 0.2 s, a repeated 8K prompt from 9 s to
  0.1 s, and decode from 30 to 57 tok/s.
- Exact verify kernels (GatedDeltaNet prework/replay, split SDPA, 5-bit streamed matmul) and
  batch-invariant decode kernels, partly vendored from oMLX (Apache-2.0).
- Per-row-length (ragged) KV cache for models with Qwen3.5-family attention, now the default: rows
  in the shared batch no longer read or copy the longest row's padding, and the single-request
  speculative lane runs decode and verify attention on one per-row kernel. Qwen3.8-27B (M5 Max):
  MMLU-Pro 300 at 8 in flight 249/300 in 28.3 min at 139 tok/s, peak 33.7 GiB (padded cache:
  250/300, 46.5 min, 88 tok/s, 45 GiB); single-request decode at 131K context 24.5 → 46.6 tok/s,
  at 32K 39.6 → 59.1; short contexts unchanged within noise; spec on == off at 1K / 32K / 131K.
- `YUNSHU_KV_PRECISION=bf16|int8` (default bf16): int8 K/V with one fp16 scale per 32 dims for the
  shared batch — about half the KV memory and bandwidth, lossy (MMLU-Pro 251/300, peak 28.1 GiB).
- Experimental own round driver for the Qwen3.5 family (`YUNSHU_ROUND_DRIVER`, off by default):
  multi-row MTP drafting with a cost-aware draft depth (a vendored allocation rule, MIT; see THIRD_PARTY_NOTICES.md) and
  multi-prompt prefill; being measured.
- `YUNSHU_LOG_LEVEL`; `scripts/research/` benchmark matrix, realistic soak and MMLU-Pro soak.

- Automatic speculative path: a DFlash2 drafter that matches the served model (Qwen3.8-27B:
  `incoai/Qwen3.8-27B-DFlash2`, in the models directory or the Hugging Face cache) is used without
  a flag, with the cost-aware chain depth and 8-bit drafter weights. Qwen3.8-27B server, novel_en
  1K/8K/32K/131K 57.1 / 48.2 / 46.1 / 32.9 tok/s (MTP 47.5 at 1K), code corpus 82.0 / 89.1 / 70.5 /
  79.9, 34/34 checks, TTFT about 207 s at 131K; lossless (spec on == off). `YUNSHU_VLM_DRAFT=mtp`
  forces the MTP head, `=off` disables drafting, a path picks a drafter; `yunshu doctor` prints the
  path that will be used.
- `/health/ready` returns a `reason` when the model failed to load.
- `scripts/dev/robustness.py`: black-box probe (load failure, disconnect during prefill and
  streaming, limits, mixed concurrent features, 500-request memory, SIGTERM / SIGINT with requests
  in flight).

### Fixed

- A non-streaming request whose client disconnected kept the GPU busy to the end of its prefill or
  `max_tokens`: Starlette's `is_disconnected()` never fires behind `BaseHTTPMiddleware`. A
  pure-ASGI watcher now records the disconnect and the request's row is dropped at the next chunk
  (prefill of a 60K-token prompt: next request waited 4.0 s before, 0.8 s after, on a 0.8B model).
- JSON-schema, regex and grammar constraints no longer allow special tokens (`<|im_end|>`) inside
  a string: a model that chose one ended the response mid-string (Qwen3.5-0.8B stopped at
  `{"name": "Alice`).
- Ctrl-C / SIGTERM with streams in flight waited for them forever (a 27B stream takes minutes);
  connections are now cut after `YUNSHU_DRAIN_TIMEOUT` (default 30 s) and the server exits.

### Changed

- A model that fails to load (missing path, truncated weights, out of memory) no longer stops
  `yunshu serve`: the server stays up, `/health/ready` answers 503 with the reason and chat requests
  get a 503. `yunshu serve` still prints the problem and its fix first.
- Rate limiting is off by default (`YUNSHU_RATE_LIMIT_RPM=0`; the old 120 per minute rejected a
  local client's 500 sequential requests with 429). Set it above 0 to enable it.
- `yunshu serve` binds `127.0.0.1` by default (was `0.0.0.0`) and warns when it serves the network
  without `--auth-token`. It checks the model before loading and stops with a fix when the path
  does not exist, a download is incomplete, or the weights exceed memory.
- The default models directory is `~/.yunshu/models` (was the source tree's `models/`, which
  pointed inside the installed package for a wheel install). `YUNSHU_MODELS_DIR` still overrides.
- `/version`, the OpenAPI schema and the MCP `serverInfo` report the installed package version
  (they said `0.1.0-dev`).
- With `--auth-token`, the token is also accepted as `x-api-key` (what Anthropic SDKs send).
- The wheel and sdist include `THIRD_PARTY_NOTICES.md`; the sdist no longer carries benchmark data.
- Default decode for MTP models is lossless batch-invariant decode at MTP block 6: decode and verify
  matmuls of a drafting request share one row-invariant kernel (M5 tensor-unit packed where
  available), so greedy output with speculation on equals speculation off. Qwen3.8-27B (M5 Max,
  in-process) code / prose / JSON-like: 88.6 / 59.9 / 67.3 tok/s, vs 57–67 / 50–53 / 58–62 for the
  previous exact kernels at block 3; server matrix decode 57 → 80 tok/s, 33/33 checks. Requests that
  cannot draft (sampling, logits processors, logprobs) keep the stock kernels.
- Every `mlx-vlm` model is served by the VLM batch runner: concurrent requests share one
  continuous batch with per-row sampling settings, and a request that is alone uses speculative
  decoding (Qwen3.5 family). The older per-request VLM loop was deleted; how it worked is recorded
  in `docs/archive/legacy_vlm_loop/`.
- 5/6/8-bit projections run on a vendored integer-code tensor-unit matmul (MIT; see THIRD_PARTY_NOTICES.md) when packed (M5).
- Lossy optimizations are options with a lossless default. Text engine: KV cache quantization
  (`YUNSHU_KV_QUANT_BITS`, was `auto`) and the 4-bit warm prefix tier (`YUNSHU_PREFIX_HOT_LIMIT`)
  are off by default, and the SSD prefix cache stores KV and recurrent state bit-exact
  (`YUNSHU_SSD_CACHE_PRECISION=native`; `int8` stays available and old int8 files still load).
- `reasoning_effort` (top-level or in `chat_template_kwargs`) is passed to chat templates that
  support it (Qwen3.8: low / medium / xhigh) instead of being mapped to a thinking-token cap.
- Dependencies: MLX 0.32.2, transformers 5.17, upstream `mlx-vlm` 0.7.3 (the fork is gone).
- JSON-schema constraint: cached vocab split (in-string step 144 ms → 3 ms); structural whitespace
  limited to spaces and newlines.
- Research scripts and parity tests take model paths from arguments or the environment
  (`M`/`D`/`TF` for the validation scripts, optionally from a gitignored
  `scripts/research/local.env`; `YUNSHU_PARITY_MODEL` for the parity tests, which skip when unset).
- A model served from the Hugging Face cache is listed under its repo id (`org/name`) in
  `/v1/models`, not the snapshot path.

### Fixed

- Streaming thinking on Qwen3.8 was sent as content; it is now sent as reasoning.
- Gateway startup failure no longer crashes in shutdown on an unbound engine.
- VLM responses under concurrent load are returned as soon as each generation finishes; before, a
  post-request cache clear queued behind every other request held all responses until the last
  one finished. The non-streaming VLM path also no longer applies a 120 s default timeout that
  counted time spent waiting in the queue (a client-set `timeout` still applies).
- Tool calls from non-Qwen families (Gemma-4, GLM-4.7, Mistral, pythonic, DeepSeek, Kimi,
  MiniMax, …) were left in `content` with `tool_calls` empty. The tool-call format now comes from
  the model's chat template (upstream mlx-vlm/mlx-lm registry) instead of guessing from the
  request's model name, and every route (chat, Anthropic, Responses, Realtime; streaming and not)
  parses with that format's upstream parser. Arguments are typed with the request's tool schemas.
  Gemma-4 E4B capability checks: 7/34 → 33/34.
- DFlash2 speculative decode: the drafter's hidden-state capture covered the whole prompt instead
  of the drafter's 2047-position window (about 48 TFLOP extra at 131K), the draft block was capped
  at 4 (the drafter is trained for 8), and speculation on did not equal speculation off at longer
  contexts; it now uses the per-row prefill path and batch-invariant kernels like MTP.
- The SSD prefix cache's native-precision bf16 writer reinterpreted values instead of bits (it was
  never reached while every write went through int8).

### Removed

- The deprecated `Engine` class, multi-node / multi-tenant leftovers (distributed diffusion,
  connection pool, data-parallel endpoint, tenant auth naming), and unused modules
  (`vlm_async_engine`, `wan_vae`, `lid`, `optimizations`, `vision_encoding`).
- The older VLM MTP / APC side paths, superseded by the runner.
- The runner's upstream quantized-KV option (slower than bf16 at every measured length) and other
  measured-out flags (`YUNSHU_PACKED_5BIT`, `YUNSHU_VLM_KV_BITS`, `YUNSHU_VLM_INVARIANT`,
  `YUNSHU_MTP_FAST_VERIFY`, `YUNSHU_RAGGED_KV` — ragged is now always on for qwen3_5 attention).
- Yunshu's own tool-call parsers (`tool_call_parser.py`, `tool_call_parsers.py`, about 4,500 lines
  with their tests), superseded by the upstream parser registry; Yunshu keeps only the formats
  upstream lacks (its prompt-injected JSON format, DeepSeek, whole-message JSON).

## [0.1.0] - 2026-07-01

First public release — the full capability surface below, each endpoint smoke-verified
against a real model on Apple Silicon.

### Added

- **Native streaming speech-to-speech** (the flagship): Qwen3-Omni Thinker→Talker
  on Apple MLX via `mlx-vlm` — `POST /v1/omni/speech/stream` (SSE) and the
  OpenAI-Realtime `WS /v1/realtime` socket. Speech-in (raw audio, no ASR) and
  speech-out, ~1.2 s first-audio text-in / ~1.4 s speech-in (warm). Multi-turn
  conversation context preserved (bounded to protect TTFT). Tool-calling works on the
  voice path too — a tool turn emits `function_call` items and the spoken JSON is
  suppressed (the voice doesn't read the call aloud).
- **OpenAI-compatible API**: chat/completions (tool-calling, JSON-schema/grammar,
  streaming, logprobs), completions, responses, embeddings, audio
  (transcriptions/translations/speech), images (generation + edits/variations/
  inpaint/controlnet), tokenizer utilities, batch inference.
- **Tool-calling**: tools are rendered via the model's own chat template when it supports
  them natively (better adherence), and a forced `tool_choice` (required / named) is
  structurally enforced with an assistant prefill — consistently across
  `/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages`.
- **Trained image ControlNet**: the `/images/controlnet` + `/depth-guided` routes run the
  real Z-Image Fun-Controlnet-Union when weights are present (canny/depth preprocessing),
  and inline `<lora:name:weight>` applies on every image route.
- **Anthropic-compatible** `/v1/messages` (+ `count_tokens`).
- **Multimodal retrieval**: `Qwen3-VL-Embedding` (text / image / cross-modal in one
  shared space) on `/v1/embeddings`, and `Qwen3-VL-Reranker` true cross-encoder on
  `/v1/rerank` (bi-encoder cosine fallback otherwise).
- **Vision/VLM, OCR, ASR, TTS, image & video generation, MCP** server/client.
- **Single-node decoding/optimization**: single-request fast path (`mlx-lm
  generate_step`), KV prefix + prompt caching, lossless n-gram speculative decode
  on greedy (default-on), per-request top-nσ sampler, constrained decoding
  (JSON-schema/regex/grammar), jump-forward, GPU sampler, in-memory MXFP4/NVFP4
  weight quant, automatic KV quant. The situational ones are opt-in (see
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
- Single-model mode serves the loaded model under any requested name
  (Ollama/LM-Studio behavior); multi-model auto-discovery via `YUNSHU_MODELS_DIR`.
- Docs: [API reference](docs/API.md), [configuration reference](docs/CONFIGURATION.md),
  runnable [examples/](examples/).

### Changed

- **Refocused** from an over-scoped "distributed inference platform" to an honest
  single-node omni engine. Removed: multi-node mesh / distributed paths
  (sharded-load, disaggregated prefill/decode), the multi-tenant control plane,
  and tiered-KV offload. All single-node decoding/optimization tech is kept.

### Notes

- macOS + Apple Silicon only (wraps MLX; no custom Metal kernels). Python 3.13+, `uv`.
- Apache-2.0 licensed.
