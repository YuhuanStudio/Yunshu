"""Every ``YUNSHU_*`` setting, in one registry.

Code never reads ``YUNSHU_*`` environment variables directly: it asks this
module (``settings.get("YUNSHU_MTP")`` or a typed getter), so each setting has
one type, one default, one parsing rule and one line of documentation (plus ``default_source``, the origin of the default),
and ``frontend/docs/guides/configuration.mdx`` is generated from the same table
(``scripts/gen_config_docs.py``).

Sources, highest precedence first:

1. overrides set in-process (``yunshu serve --set KEY=VALUE`` and the typed
   ``serve`` flags),
2. the process environment,
3. a config file (``yunshu serve --config PATH`` or ``YUNSHU_CONFIG``, else the
   user file ``~/.yunshu/config.toml`` that ``yunshu config set`` writes; TOML
   with flat ``KEY = value`` entries, optionally grouped under tables),
4. the registry default.

Values are resolved on every access, so a setting changed in the environment
at runtime (tests, the sleep/wake router) takes effect immediately; there is no
cached copy to go stale.

Stability:

- ``stable`` — a supported deployment setting.
- ``experimental`` — temporary. Each names the measurement that will decide
  it (``decide``) and when it was added; once measured, the winner becomes the
  default and the flag and the losing code path are deleted. At most
  ``MAX_EXPERIMENTAL`` may exist at a time (enforced by a unit test).
- ``internal`` — debugging aids only; kept tiny.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import tempfile
import time
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_EXPERIMENTAL = 8

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


class SettingError(ValueError):
    """A setting has a value its type cannot parse."""


@dataclass(frozen=True)
class Setting:
    name: str
    type: str  # bool | int | float | gb | str | enum | path | list | json
    default: Any
    description: str
    category: str
    stability: str = "stable"
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    decide: str = ""  # experimental only: what measurement settles it
    added: str = ""  # experimental only: date added
    empty_is_value: bool = False  # "" is a real value, not "unset"
    secret: bool = False
    # Can run host code or touch arbitrary host paths (a path setting, an MCP stdio
    # command, trust_remote_code, the code sandbox). Not writable over HTTP unless
    # YUNSHU_ADMIN_WRITE_EXEC_SETTINGS is on: admin scope must not equal host RCE.
    host_access: bool = False
    # Writable over HTTP like any setting, but it widens what the console or a client can do (the embedded agent's workspace
    # roots): the console asks for a confirmation before it saves a change.
    sensitive: bool = False
    # When a changed value takes effect (see ``APPLIES``): "live" (re-read on
    # each use), "reload" (next model load), "restart" (read once at startup).
    applies: str = ""
    # Where the default comes from, as "<kind>: <evidence>" with kind one of
    # DEFAULT_SOURCE_KINDS ("off: unset = no limit", "card: Qwen3.5 generation_config",
    # "measured: PERF_TREND 2026-11-02", "ruling: the 12-18 audit decision").
    # Empty = no source recorded yet; the unit test keeps the list of such settings
    # from growing.
    default_source: str = ""


DEFAULT_SOURCE_KINDS = (
    "off",
    "spec",
    "card",
    "measured",
    "platform",
    "design",
    "ruling",
)

REGISTRY: dict[str, Setting] = {}

CATEGORIES = (
    "model",
    "server",
    "auth",
    "memory",
    "cache",
    "engine",
    "speculative",
    "text-engine",
    "kernels",
    "voice",
    "image-video",
    "embeddings",
    "mcp",
    "server-tools",
    "observability",
    "console",
    "cli",
)


def _add(
    name: str, type_: str, default: Any, description: str, category: str, **kw: Any
) -> None:
    if name in REGISTRY:
        raise RuntimeError(f"duplicate setting {name}")
    if category not in CATEGORIES:
        raise RuntimeError(f"{name}: unknown category {category}")
    if type_ == "path":
        kw.setdefault("host_access", True)
    REGISTRY[name] = Setting(name, type_, default, description, category, **kw)


# One line per setting, kept as a table.
# fmt: off
# ── model ──────────────────────────────────────────────────────────────
_add("YUNSHU_ICON_LOOKUP", "bool", True, "Fetch missing model and provider icons from public sites and cache them locally.", "console", default_source="design: enabled by default")
_add("YUNSHU_HUB_LOOKUP", "bool", True, "Look a local model up on the Hugging Face Hub: its repository (proved by the sizes of its weight files), who quantized it and how, and the original model's introduction, licence, languages and date. Only public repository names are sent; answers are kept locally for 30 days. Off, or with HF_HUB_OFFLINE set: only what the model's own files say.", "console", default_source="design: enabled by default, like the icons")
_add("YUNSHU_MODEL", "path", None, "Model path or Hugging Face id served in single-model mode; every requested model name maps to it.", "model", default_source="off: unset = no single-model serving")
_add("YUNSHU_YARN_FACTOR", "float", 1.0, "Qwen3.5-family context extension by YaRN (quality option, read at model load). 1 serves the checkpoint's native rope; 4 declares rope_parameters type yarn with factor 4 over the checkpoint's native window (262144 -> 1048576 on Qwen3.8-27B), the same declaration the model card recommends, so every rotary module (target attention, MTP head) scales and the context limit grows to native x factor. Every request, long or short, then runs the YaRN arithmetic (Qwen documents a small loss on short text) and the fused MRoPE attention kernel is off (upstream's cos/sin path runs). A checkpoint that already declares rope scaling is refused; other families refuse by name. Recall at long lengths is measured per model, not guaranteed.", "model", minimum=1.0, default_source="off: 1.0 = checkpoint native rope, no YaRN")
_add("YUNSHU_BF16_ACTIVATIONS", "bool", False, "For a checkpoint that stores its norms in fp32 (the converted Fish Thinker): run the activations in bf16 instead of carrying them on in fp32, so the bf16 kernels serve it (read at model load; the norm before the vocabulary head stays fp32). Faster decoding, slightly further from the original: not lossless. No effect on a checkpoint with bf16 norms.", "model", default_source="off: the exact form is the default; a lossy speed option")
_add("YUNSHU_MULTI_MODEL", "bool", False, "Multi-model mode: discover models under YUNSHU_MODELS_DIR and load them on demand. Ignored when YUNSHU_MODEL is set.", "model", default_source="off: off by default")
_add("YUNSHU_MODELS_DIR", "path", None, "Directory of model folders for multi-model mode (each folder name is a model id). Unset: ~/.yunshu/models (also where `yunshu pull` downloads to).", "model", default_source="platform: unset = ~/.yunshu/models (home-dir convention)")
_add("YUNSHU_HF_CACHE_MODELS", "bool", True, "Multi-model mode: also offer models already in the Hugging Face cache (the models directory wins on name clashes). `yunshu serve -m org/name` uses a cached copy either way.", "model", default_source="design: offer already-downloaded HF cache models; models dir wins on clash")
_add("YUNSHU_MODEL_TTL_SECONDS", "float", None, "Multi-model mode: unload a model idle for this many seconds. Unset: never.", "model", minimum=0.0, default_source="off: unset = never unload")
_add("YUNSHU_MAX_LORAS", "int", 4, "Maximum LoRA adapters kept loaded (text models).", "model", minimum=1, default_source="design: bounds the adapters held in memory; chosen, not measured")
_add("YUNSHU_TRUST_REMOTE_CODE", "bool", False, "Allow Hugging Face tokenizers/processors that need trust_remote_code.", "model", host_access=True, default_source="off: off by default (safety)")
_add("YUNSHU_WARM_PROMPTS", "str", None, "Prompts prefilled at startup to warm the prefix cache: '||'-separated text or file paths.", "model", default_source="off: unset = no warmup")

# ── server ─────────────────────────────────────────────────────────────
_add("YUNSHU_CONFIG", "path", None, "TOML config file with YUNSHU_* settings (lower precedence than the environment).", "server", default_source="off: unset = no config file")
_add("YUNSHU_DECODE_TAIL_SHARE", "float", 0.5, "Share of GPU time running decode rows are owed after each prefill atom of a newcomer, once every running row is past its first 48 tokens: a prefill atom of t seconds earns decode time share*t (up to 4 s, no floor). The same GPU time is divided either way. Measured on the 27B with one long reply running and a cold 4K / 32K prompt arriving (3 interleaved reps): 0.25 gave the running row 5.0 tok/s and the newcomer first token after 7.0 s / 58 s; 0.5 gave 7.6 tok/s at 7.8 s / 68 s; 1.0 gave 11.2 tok/s at 9.8 s (4K). Lower favors the newcomer's first token, higher the running reply.", "server", minimum=0.0, default_source="measured: 27B 3-rep interleaved 0.25/0.5/1.0 tradeoff in description")
_add("YUNSHU_QUEUE_LIMIT", "int", 64, "Generation requests (chat, completions, messages, responses) in flight at once, running and waiting together, for each request class (interactive, background) on its own. The next one is refused at once with 429, `Retry-After` and the queue depth in `error.x_yunshu` instead of waiting without bound. 0 = no limit.", "server", minimum=0, default_source="design: 64 in flight bounds queue; 429 + Retry-After instead of unbounded wait")
_add("YUNSHU_BACKGROUND_LINGER_S", "float", 1.5, "A background request does not start a new turn until this many seconds have passed since a person was last here, so the next call of an agent's tool loop finds the GPU free instead of waiting behind a cache restore. Rows already running go on whenever nothing interactive is served. On one Mac's serve log 90 % of the gaps between interactive requests were under 1 s and 93 % under 2 s; 5 s cost three quarters of the background turns at chat gaps of 1 to 8 s and gave nothing there. 0 = start at once.", "server", minimum=0.0, default_source="measured: serve-log gaps (90 % under 1 s, 93 % under 2 s) and a 9B 190K probe at 0 / 5 s")
_add("YUNSHU_MEMORY_PRESSURE_REJECT", "float", 0.95, "Share of the Metal working set (MLX active memory / recommended working set) above which, while other requests are running, a new generation request is refused with 503 and `Retry-After` (it would OOM the process). An idle server never refuses. 0 = off.", "server", minimum=0.0, default_source="design: 0.95 of Metal working set: refuse before OOM; idle never refuses")
_add("YUNSHU_ORPHAN_GRACE_SECONDS", "float", 120.0, "Orphan adoption: when a client disconnects mid-generation (an agent timing out a long streamed reply), keep that generation running for this many seconds instead of cancelling it. An identical request (same model, messages, tools, constraints and sampling parameters, streaming or not) arriving inside the window is attached to it: the tokens already generated replay at once and the rest follow live, so the work is never repeated. Two live identical requests are never merged. A cancel request or deadline still stops at once; unadopted generations are cancelled when the window ends. Observed: Claude Code re-sends 5 s to 14 min after cutting a stream. 0 = cancel at disconnect.", "server", minimum=0.0, default_source="design: covers observed Claude Code re-sends (5 s to 14 min); 120 s itself is a chosen bound")
_add("YUNSHU_ORPHAN_MAX", "int", 2, "Most orphaned generations kept at once (each still holds its decode row and KV until adopted or expired; the oldest is cancelled beyond this).", "server", minimum=1, default_source="design: 2: each orphan holds a decode row and KV until adopted or expired")
_add("YUNSHU_SAMPLING_DEFAULTS", "enum", "model", "Where a request that omits a sampling parameter gets it: 'model' (the model's published per-mode recommendation, then its generation_config.json, then the API default) or 'api' (the official API default only: temperature 1.0, top_p 1.0, others off). A value in the request always wins.", "server", choices=("model", "api"), default_source="card: 'model' = published per-mode recommendation then generation_config.json")
_add("YUNSHU_DEFAULT_MAX_TOKENS", "int", 0, "Operator cap on the output length of a chat / responses request that omits max_tokens / max_output_tokens. 0 (default) = the model's output limit (262144, Qwen3.8 card: thinking mode), which the API specs define as the default; the context window still clamps it (x_yunshu.budget reports the effective value and its source). A positive value lowers the default only; an explicit request value is never capped by it.", "server", minimum=0, default_source="spec: 0 = model output limit 262144 (Qwen3.8 card); API specs define as default")
_add("YUNSHU_MAX_PREFILL_TOKENS", "int", 0, "Reject prompts longer than this many tokens (0: no limit beyond the model context).", "server", minimum=0, default_source="off: 0 = no limit beyond model context")
_add("YUNSHU_STARTUP_TIMEOUT", "float", 300.0, "Seconds to wait for the model to load before startup fails.", "server", minimum=0.0, default_source="design: a large checkpoint from a cold disk has five minutes; chosen, not measured")
_add("YUNSHU_DRAIN_TIMEOUT", "float", 30.0, "Seconds to wait for in-flight requests on shutdown.", "server", minimum=0.0, default_source="design: shutdown does not wait for ever on a long reply; chosen, not measured")
_add("YUNSHU_KEEP_ALIVE_TIMEOUT", "int", 5, "Seconds an idle HTTP connection stays open.", "server", minimum=0, default_source="card: 5 s = uvicorn timeout_keep_alive default")
_add("YUNSHU_CHINESE_ENGLISH_PENALTY", "float", 0.0, "Keep stray English words and Simplified characters out of Chinese answers: subtract this from the logit of lower-case English word tokens the prompt does not use (while the answer is in Chinese prose) and, for a prompt in Traditional Chinese, of tokens with a Simplified-only character. Names, units, code, math, tool calls, thinking and requests with a schema or grammar are untouched; drafting stays on. 0 (default) is off; a request sets its own with chinese_english_penalty.", "engine", minimum=0.0, default_source="off: changes output, so only on request")
_add("YUNSHU_REPEAT_STOP_TOKENS", "int", 0, "End a reply that has repeated one block (a word up to a paragraph) at least three times over this many tokens: finish_reason stays length, x_yunshu.stopped_by says repeat. 0 (default) never does. 512 is a sensible value: 64 and 128 cut code and tables with many equal lines, 256 still cuts long runs of zeros or of equal rows.", "engine", minimum=0, default_source="off: changes output, so only on request")
_add("YUNSHU_PREVENT_SLEEP", "bool", True, "Keep the Mac from idle-sleeping while a request is being generated (an IOKit assertion, released when the engine is idle; the display may still sleep). 0 disables.", "server", default_source="design: a sleeping Mac cuts a remote client's reply")
_add("YUNSHU_UDS", "path", None, "Serve on this Unix domain socket instead of a TCP port (same app; curl --unix-socket, httpx uds=).", "server", default_source="off: unset = serve on TCP port")
_add("YUNSHU_WS_MAX_INFLIGHT", "int", 16, "Text WebSocket (/v1/stream, wss /v1/responses): maximum concurrent requests per connection.", "server", minimum=1, default_source="design: bounds the work one connection can queue; chosen, not measured")
_add("YUNSHU_WS_PING_INTERVAL", "float", 15.0, "Text WebSocket: seconds between server heartbeat pings (0 disables).", "server", minimum=0.0, default_source="design: finds a dead connection within seconds; chosen, not measured")
_add("YUNSHU_WS_SEND_QUEUE", "int", 256, "Text WebSocket: outbound events buffered per connection before generation is paused (backpressure).", "server", minimum=1, default_source="design: 256 events bounds outbound buffer, then backpressure pauses generation")
_add("YUNSHU_MAX_REQUEST_SIZE", "int", 32 * 1024 * 1024, "Maximum request body size in bytes. Default 32 MiB = the Anthropic Messages API request limit (32 MB, API errors reference), the largest agent client (Claude Code) request the engine is meant to take; longer sessions with base64 images or large tool results used to fail with 413 at the former 10 MiB.", "server", minimum=1, default_source="spec: 32 MiB = Anthropic Messages API request limit (API errors reference)")
_add("YUNSHU_PROGRESS_INTERVAL_S", "float", 2.0, "Streaming chat/completions: seconds between `: yunshu-progress` SSE comments (queue / prefill progress, ETA) before the first token; 0 turns them off. Strict SSE clients ignore comment lines.", "server", minimum=0.0, default_source="design: a waiting client hears something every few seconds; chosen, not measured")
_add("YUNSHU_SLOW_REQUEST_THRESHOLD", "float", 30.0, "Log a warning for requests slower than this many seconds.", "server", minimum=0.0, default_source="design: log threshold only, changes no behaviour; chosen, not measured")
_add("YUNSHU_CORS_ORIGINS", "str", "http://localhost:3000,http://localhost:8000", "Comma-separated allowed CORS origins ('*' for any). Also checked for the Realtime WebSocket Origin header.", "server", default_source="platform: the 3000 / 8000 dev-port convention; loopback only")
_add("YUNSHU_RESPONSE_CACHE", "bool", False, "Cache identical non-streaming responses in memory.", "server", default_source="off: off by default")
_add("YUNSHU_RESPONSES_STORE_MAX_BYTES", "int", 256 * 1024 * 1024, "Responses API: byte cap of the in-memory store behind `store: true` / `previous_response_id` (next to the 1024-entry cap). Least recently used responses are evicted past it, counted in GET /v1/yunshu/memory (`stored_responses`), and an evicted id answers 404 `previous_response_not_found`. The newest response is always kept, even alone above the cap. 0: no byte cap. A typical stored turn is 2-20 KiB, an agent turn with large tool outputs 100 KiB - 1 MiB.", "server", minimum=0, default_source="design: 256 MiB bounds memory; typical turn 2-20 KiB, agent turn up to 1 MiB (description)")
_add("YUNSHU_BATCH_MAX_ITEMS", "int", 100000, "Batch API: maximum requests per batch (also capped by the protocol limits: 50,000 OpenAI, 100,000 Anthropic).", "server", minimum=1, default_source="spec: 100,000 = Anthropic Batches limit (OpenAI 50,000 also enforced)")
_add("YUNSHU_BATCH_TIMEOUT", "float", 0.0, "Batch API: timeout in seconds for each request a batch runs (0: no timeout); a request that times out is recorded as failed.", "server", minimum=0.0, default_source="off: 0 = no timeout")
_add("YUNSHU_ALLOW_LOCAL_FILES", "bool", False, "Allow requests to reference any local file path (default: only under YUNSHU_MEDIA_DIR).", "server", host_access=True, default_source="off: off by default (safety)")
_add("YUNSHU_TTS_STREAM_INTERVAL", "float", 0.32, "Streamed speech from a model that decodes while it generates (Qwen3-TTS, Orpheus, CSM, Drama-3): seconds of audio per chunk, at least 0.08. A shorter chunk starts sooner and stops sooner when interrupted. 0 = one chunk per segment. A speed the model does not apply itself also gives one chunk per segment. Non-streamed synthesis is not affected.", "voice", minimum=0.0, default_source="card: mlx-audio's Drama-3 streaming interval")
_add("YUNSHU_TTS_CACHE_DIR", "path", "~/.yunshu/cache/tts", "Cache directory for speech language resources.", "server", default_source="platform: ~/.yunshu/cache/tts")
_add("YUNSHU_MEDIA_DIR", "path", None, "Directory local media paths must live under. Unset: $TMPDIR/yunshu_media.", "server", default_source="platform: unset = $TMPDIR/yunshu_media (macOS temp convention)")
_add("YUNSHU_FILES_DIR", "path", None, "Directory of the local Files / Batch API store. Unset: ~/.yunshu/files.", "server", default_source="platform: unset = ~/.yunshu/files (home-dir convention)")
_add("YUNSHU_FILES_MAX_BYTES", "int", 536870912, "Files API: maximum size of one uploaded file in bytes (default 512 MB).", "server", minimum=1, default_source="spec: 512 MB = OpenAI Files API per-file limit")
_add("YUNSHU_FILES_TTL_DAYS", "float", None, "Files API: delete uploaded files, and finished batches with their results (Message Batches included), after this many days. Unset: keep forever.", "server", minimum=0.0, default_source="off: unset = keep forever")
_add("YUNSHU_FILES_MAX_TOTAL_BYTES", "int", 0, "Files API: total bytes the store may hold; an upload that would exceed it fails with 413 storage_quota_exceeded (expired files are reaped first). 0: unlimited.", "server", minimum=0, default_source="off: 0 = unlimited")
_add("YUNSHU_EVALS_DIR", "path", None, "Directory of the local Evals API JSON store. Unset: ~/.yunshu/evals.", "server", default_source="platform: unset = ~/.yunshu/evals (home-dir convention)")
_add("YUNSHU_CONVERSATIONS_DIR", "path", None, "Directory of the Conversations API store (JSON, one file per conversation). Unset: ~/.yunshu/conversations.", "server", default_source="platform: unset = ~/.yunshu/conversations (home-dir convention)")
_add("YUNSHU_CHAT_COMPLETIONS_DIR", "path", None, "Directory of stored chat completions (store=true; JSON, one file per completion). Unset: ~/.yunshu/chat_completions.", "server", default_source="platform: unset = ~/.yunshu/chat_completions (home-dir convention)")
_add("YUNSHU_CHAT_COMPLETIONS_MAX", "int", 5000, "Stored chat completions kept; the oldest are evicted past this count.", "server", minimum=1, default_source="design: bounds the stored completion history; chosen, not measured")
_add("YUNSHU_CONVERSATION_MAX_ITEMS", "int", 10000, "Conversations API: maximum number of items one conversation may hold.", "server", minimum=1, default_source="design: bounds one stored conversation; chosen, not measured")
_add("YUNSHU_COMPACT_MAX_TOKENS", "int", 2048, "Responses compaction: maximum tokens of the model-written summary.", "server", minimum=64, default_source="design: a summary has to be much shorter than what it replaces; chosen, not measured")

# ── auth ───────────────────────────────────────────────────────────────
_add("YUNSHU_HOST", "str", "127.0.0.1", "Bind host of `yunshu serve` (`--host` wins). 127.0.0.1 serves this Mac only; 0.0.0.0 also serves the local network (set YUNSHU_AUTH_TOKEN then).", "auth", default_source="design: 127.0.0.1 = this Mac only; safe default, 0.0.0.0 needs auth token")
_add("YUNSHU_AUTH_TOKEN", "str", None, "Bearer token. When set, every request except health/version/docs needs it; unset: inference is open and operational endpoints are denied.", "auth", secret=True, default_source="off: unset = inference open, operational endpoints denied")
_add("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS", "bool", False, "Let `PATCH /v1/yunshu/config` (the console settings editor) change settings that run host code or touch arbitrary host paths: every path setting, YUNSHU_MCP_SERVERS (stdio commands), YUNSHU_TRUST_REMOTE_CODE, YUNSHU_CODE_EXECUTION, YUNSHU_ALLOW_LOCAL_FILES. Off (default): they are read-only over HTTP (403 `exec_setting_read_only`); edit the config file or `yunshu config set` on the host instead. Not writable over HTTP itself.", "auth", default_source="off: off by default (host-code settings read-only over HTTP)")
_add("YUNSHU_AUTH_DISABLED", "bool", False, "Disable auth entirely (operational endpoints open too). Local development only.", "auth", default_source="off: off by default (auth enforced)")
_add("YUNSHU_OBSERVE", "bool", False, "Observe mode (`yunshu serve --observe`): turn on every observability feature you did not set yourself: /debug/* routes, host telemetry, the serve log, the audit log file (~/.yunshu/logs/audit.log), and exact token ids in logprobs. It never records prompt or reply text (the reply capture, YUNSHU_DEBUG_STREAM_CAPTURE, is separate). A value you set explicitly (flag, env, config file) always wins and shows its own source; the others show source 'observe'. Costs: telemetry adds about +1.8% follow-up TTFT at 1K (27B A/B), the logs write small files; keep it off for speed benchmarks. Without a token, /debug/* answers loopback clients only.", "observability", default_source="off: off by default; +1.8% follow-up TTFT at 1K (27B A/B) in description")
_add("YUNSHU_DEBUG_ROUTES", "bool", False, "Mount the /debug/* diagnostic routes (engine, system, kv-cache, spec-decode, ...). They need the auth token or YUNSHU_AUTH_DISABLED. /metrics is always mounted.", "observability", default_source="off: off by default")
_add("YUNSHU_DEBUG_TREE_PROFILE", "bool", False, "Debugging aid: time every stage of the DFlash tree verify (GDN mixer, attention, MLP, residual norms, commit) by evaluating after each one, and log the per-round means when a request ends. The sync after each stage lengthens the round; the split is for finding the dominant stage, not for speed.", "observability", default_source="off: off by default (debug aid)")
_add("YUNSHU_DEBUG_STREAM_CAPTURE", "path", None, "Debugging aid: append one JSON line per VLM-runner generation to this file with the generated token ids, the text pieces the engine handed to the gateway and their joined text, so a delivered answer can be compared with what was generated (soak invariant check). The file holds every reply's full text (0600); at 64 MiB it is renamed to <name>.1, replacing the previous one. Observe mode does not set it. Off when unset.", "observability", stability="internal", default_source="off: unset = off")
_add("YUNSHU_ACTOR_IDENTITY", "str", "owner", "Identity recorded for authenticated requests in the audit log.", "auth", default_source="design: 'owner' = single-user audit label for authenticated requests")
_add("YUNSHU_RATE_LIMIT_RPM", "int", 0, "Per-client request rate limit in requests per minute; 0 (default) turns rate limiting off. A local single-user engine has no need for it; set it when the server is exposed to other machines.", "auth", minimum=0, default_source="off: off by default (0 = no rate limit)")
_add("YUNSHU_BEHIND_PROXY", "bool", False, "Set it when a reverse proxy or tunnel stands in front of the engine or the console. A caller's address then never makes it the owner: keys, settings, model files and the console's coding agent ask for the admin token or an admin key, also from this Mac.", "auth", host_access=True, default_source="off: off by default (no proxy in front; a direct caller on this Mac is the owner)")
_add("YUNSHU_TRUSTED_PROXIES", "list", (), "Comma-separated proxy IPs whose X-Forwarded-For header is trusted.", "auth", default_source="off: off by default (empty = trust no proxy)")

_add("YUNSHU_ALLOWED_HOSTS", "list", (), "Comma-separated Host names this server answers, besides loopback names. Empty (default): a server bound to a loopback address answers only loopback Host headers (localhost, 127.0.0.1, [::1]; this stops DNS rebinding) and one bound to 0.0.0.0 checks nothing. Set it to turn the check on for any bind address; '*' turns it off.", "auth", default_source="design: empty: loopback-only Host check on loopback bind to stop DNS rebinding")

# ── memory ─────────────────────────────────────────────────────────────
_add("YUNSHU_FOOTPRINT_SAMPLE_MS", "int", 0, "Sample this process's phys_footprint every N ms on a background thread and export the peak as yunshu_process_footprint_bytes on /metrics (the memory benchmarks set 20). 0 (default) = off.", "memory", minimum=0, default_source="off: off by default (0 = no sampler)")
_add("YUNSHU_MAX_MEMORY_GB", "gb", None, "Memory ceiling in GiB (multi-model mode, and the batch runner's load-time budget and request admission: a request waits in the queue instead of growing past the ceiling), e.g. '48' or '48GB'; 'disabled' turns the memory ledger's model eviction off. Unset: 80% of unified memory.", "memory", default_source="design: unset = 80% of unified memory, safety bound under the macOS working set")
_add("YUNSHU_MEMORY_ADMISSION", "bool", True, "Every host (the LLM / VLM batch runner and the image, speech, ASR, embedding and rerank engines, through the one memory ledger): hold a new request in the queue while the host has no memory headroom for its KV and prefill workspace (live macOS available memory + reclaimable MLX buffers, kernel pressure level, swap growth, and the YUNSHU_MAX_MEMORY_GB ceiling), shed APC RAM entries (to SSD where configured) when available memory falls below the reserve, and at load shrink the APC budget to fit weights + reserve + minimum KV (refusing with a clear error only when even that does not fit). The first request of an idle server is always admitted. Scheduling only: outputs are unchanged, and the held reason is reported in `x_yunshu.reasons.queue`, the console queue and `/metrics`. 0 = off.", "memory", default_source="design: on: queue instead of overcommit; scheduling only, output unchanged")
_add("YUNSHU_MEMORY_RESERVE_GB", "float", None, "Memory the admission gate keeps free for macOS (page cache, compressor, other apps) in GiB. Unset: 5% of physical RAM, at least 4 GiB (128 GiB machine: 6.4; 16 GiB: 4). Also the line below which APC RAM entries are shed.", "memory", minimum=0.0, default_source="design: 5% of RAM, min 4 GiB, headroom kept free for macOS (stated in description)")

# ── cache (text engine) ────────────────────────────────────────────────
_add("YUNSHU_CACHE_RESERVE_PCT", "float", 10.0, "SSD prefix caches (APC and text): free space, as a percentage of the volume, that no cache write may eat into. The reserve is max(this percentage, YUNSHU_CACHE_RESERVE_GB); the effective cap of a cache root is also limited to what the reserve leaves it.", "cache", minimum=0.0, default_source="design: free-space safety reserve (10%) so cache writes never fill the volume; KV_CACHE_MATRIX.md")
_add("YUNSHU_CACHE_RESERVE_GB", "float", 20.0, "SSD prefix caches (APC and text): minimum free space in GiB left on the volume (see YUNSHU_CACHE_RESERVE_PCT). A write that would leave less is dropped and spilling pauses until space is back.", "cache", minimum=0.0, default_source="design: free-space safety reserve (20 GiB) so cache writes never fill the volume; KV_CACHE_MATRIX.md")
_add("YUNSHU_CACHE_STALE_DAYS", "float", 7.0, "SSD prefix caches (APC and text): a checkpoint namespace not used for this many days, or whose checkpoint no longer exists or has changed, is removed before anything else is evicted (0 = never by age).", "cache", minimum=0.0, default_source="design: a checkpoint unused for a week gives up its SSD cache first; chosen, not measured")

# ── batch runner ─────────────────────────────────────────────────────────
_add("YUNSHU_APC_DRAFT_WINDOW_GB", "float", 0.25, "RAM budget in GiB for the DFlash drafter context windows kept beside APC checkpoints (about 0.1 GiB each at 2047 positions). On a prefix hit the drafter starts with the stored window instead of only the uncached suffix, which restores its acceptance (lossless: the target verifies every draft). 0 disables.", "engine", minimum=0.0, default_source="design: 0.25 GiB RAM budget sized as ~0.1 GiB per window at 2047 positions (description)")
_add("YUNSHU_APC_CONVERSATION_IDLE_S", "float", 1800.0, "Conversation activity bound for the APC eviction guard (SGLang's lock_ref model): a conversation's newest checkpoint (tip) stays protected from budget eviction while the conversation has been ACTIVE within this many seconds — its last store or last exact serve refreshes the record. Activity-based, not store-freshness: production turn gaps run 3-17 minutes (post-deploy serve_log 12-20 12:37-14:32), which aged tips out of the old 120 s store-freshness window — the tip left RAM, and the next turn restored from SSD and paid the whole-prompt admission hold (30-46 s queues at 99.8% hits). Under memory pressure protected tips are still released before admission refuses anyone: budget eviction takes unprotected entries first and falls back to the shortest checkpoint when everything is protected, and so does shedding (a tip's arrays go write-behind to SSD — recoverable, not lost).", "cache", minimum=0.0, default_source="measured: production turn gaps 3-17 min (post-deploy serve_log 12-20) vs the 120 s store-freshness window that aged tips out; ~30 min covers the gap class with margin")
_add("YUNSHU_APC_MEMORY_GB", "float", None, "batch runner prefix cache (APC) RAM budget in GiB, shared by all loaded models; 0 disables the prefix cache. Unset: half of the memory left after the model weights and an OS / activation reserve (a quarter of the machine, 4 to 16 GiB), at most a quarter of the machine and 1 GiB (a hot tier over the SSD tier; memory first; 32 GiB when the SSD tier is off or its volume has under 8 GiB above the free-space reserve, so long checkpoints are not dropped), and 0 (off) when under 1 GiB would be left (128 GB machine, 27B model: 1; 8 GB machine, 4B model: 0). A 27B checkpoint costs about 130 KiB per cached token.", "engine", minimum=0.0, default_source="measured: Qwen4 32K cold peak 54.4 -> 40.9 GB at 1 GiB, warm 32K +23 ms (SSD tier)")
_add("YUNSHU_APC_DISK", "bool", True, "APC SSD tier: prefix checkpoints that RAM evicts (and, at shutdown, those still resident) are written to disk and read back instead of re-prefilling (bit-exact states, lossless; a 27B checkpoint reloads about 20x faster than it prefills). Set 0 to keep the prefix cache in RAM only.", "engine", default_source="measured: on: 27B checkpoint reloads ~20x faster than prefill (description; lossless)")
_add("YUNSHU_APC_RESERVE_GB", "float", None, "Memory in GiB the prefix cache (APC) keeps free under the Metal working set when it decides whether to store a checkpoint in RAM (a checkpoint that would leave less is skipped, `memory_skips`). Unset: where the model's prefill workspace was measured at load (the generic layer), what the gate estimates the next request at the checkpoint's own context needs (its KV, expansion and measured prefill workspace), so a checkpoint is stored whenever the conversation's next turn still fits; elsewhere the upstream default of a tenth of the working set. Lossless; scheduling only.", "engine", minimum=0.0, default_source="card: unset = upstream mlx-vlm APC default (a tenth of the working set) or measured prefill workspace")
_add("YUNSHU_APC_PERSIST", "enum", "store", "When a prefix checkpoint reaches the APC SSD tier. 'store' (default): it is queued to the disk writer thread as soon as it is stored (off the request path, atomic temp file + rename, the disk cap and free-space reserve apply; a newer checkpoint of the same conversation replaces it), so a killed or crashed server restarts with its cache. A checkpoint that adds fewer than 8192 tokens to what is already on disk is written only when RAM evicts it or at a clean shutdown (a kill re-prefills at most that many tokens; estimated from a replay of logged writes to halve the bytes written to the drive). A checkpoint too large for the RAM tier follows the same rule, and the turns in between prefill those tokens again (under 3 s at 3000 tokens/s). 'evict': written only when RAM evicts it and at a clean shutdown (fewest SSD writes; a kill loses what was still in RAM).", "engine", choices=("store", "evict"), default_source="design: store: survive crash/kill restart; off request path, atomic rename (description)")
_add("YUNSHU_APC_DISK_DIR", "path", None, "Directory of the APC SSD tier. Unset: ~/.yunshu/cache/apc (internal disk). Put it on a fast volume to keep the internal disk clean.", "engine", default_source="platform: unset = ~/.yunshu/cache/apc (home-dir convention)")
_add("YUNSHU_DECODE_ATTN_QUANT", "enum", "off", "Decode-only quantized copies of the dense attention projections of an Inkling-class model (lossy; speed and bandwidth vs quality): 'off' (lossless, the default: the exact dense weights read at every step), '8' or '6' (affine group-64 codes of that many bits for the single-token decode step, about 0.5x / 0.4x the attention weight bytes read per token; measured on Inkling-2-Mini: decode +7 to +10% (8-bit) and +10 to +13% (6-bit), mean KL 1e-3 against the dense decode on two of three prompts, top-1 agreement 188/192 teacher-forced steps at 8-bit, and a few high-entropy steps on a repetitive code prompt where the quantized decode diverges sharply, KL up to 7.7 at one step where the model is numerically hypersensitive: the lossless owned decode and the stock module differ from each other by KL 5.0 there, and group-32 copies do not shrink it, so it is not specific to the side copies). Prefill, speculative verify blocks and the prefix cache keep the dense weights, so a reply never depends on whether other requests overlapped it; the side copies cost 8/16 or 6/16 of the attention weights again in memory. Applies to the Inkling-2 attention modules (the only family with dense bf16 attention under native NVFP4 experts so far); other families ignore it.", "engine", choices=("off", "8", "6"), default_source="off: off: lossless default; 8 / 6 are lossy user options (precision-is-user-choice)")
_add("YUNSHU_KV_PRECISION", "enum", "bf16", "KV cache precision of the decode rows (the one KV setting; every value but bf16 is lossy: memory vs quality): 'bf16' (lossless, the default; an explicit 'bf16' also beats model_settings.json ``kv_precision``), 'int8' (int8 codes + one fp16 scale per 32-dim group: ~0.53x the KV memory and read bandwidth for a small attention error; every decode row's target KV is int8, a lone request and concurrent rows alike, and speculative drafting and verification read the int8 KV, so a reply never depends on whether other requests overlapped it; prefill and the prefix cache stay bf16, a row is quantized once when it joins the decode batch), or, on text-only checkpoints, 'auto' (8-bit once the row's KV would exceed ~2 GiB) and 'q2' / 'q3' / 'q4' (that many bits, affine group-quantized; a quantized row's reply cache is never stored). int8 applies to the packed Qwen3.5 layer (dense and MoE attention), the dense text layer and generic-layer rows (there it only saves KV memory); Flash-Next keeps a bf16 KV and refuses every other value at load (the load fails naming the setting); a vision-language checkpoint carries bf16 or int8.", "engine", choices=("bf16", "int8", "auto", "q2", "q3", "q4"), default_source="off: bf16: lossless default; lossy KV is a user option (precision-is-user-choice)")
_add("YUNSHU_APC_DISK_GB", "float", None, "Size cap of the APC SSD tier in GiB, one budget for the whole directory (every checkpoint namespace together; least recently used files go first across namespaces; 0 = no configured cap, the free-space reserve still applies). Unset: a quarter of the volume, at most 64 GiB (a 128 GB disk: 32). A 27B checkpoint costs about 130 KiB per token, so 64 GiB holds about 500K tokens.", "engine", minimum=0.0, default_source="design: unset = 1/4 of the volume, at most 64 GiB (sizing bound)")
_add("YUNSHU_APC_DISK_PREFETCH", "bool", True, "APC SSD tier: when a request's prefix-cache hit lives on the SSD tier and other rows are decoding, a worker thread reads the checkpoint file (and its shared chunks) into the OS page cache first and the request is admitted once they are in memory, so the restore on the MLX thread no longer blocks every decoding row on the disk (production 12-14: 2.3-2.5 s stalls per long checkpoint). The wait is bounded (60 s) and only applies while other rows run. Lossless: only file bytes are read and dropped. Set 0 to load on the MLX thread as before.", "engine", default_source="measured: production stall reports 12-14: 102 of 105 restore stalls of 2.3-2.5 s sat under the synchronous SSD load")
_add("YUNSHU_APC_DISK_CHUNKS", "bool", True, "APC SSD tier: store a checkpoint of at least 32768 tokens as shared chunks. Every full 16384-token range of its per-token arrays (attention K/V, indexer keys) goes to a chunk file named by the hash of its bytes, and only the last range stays in the checkpoint's own file. The next turn of the same conversation then writes only its new ranges and its tail instead of the whole context again (a 536K-token Qwen4 checkpoint is 13.9 GB), and the tier keeps one copy of a conversation rather than one per stored turn. Two checkpoints share a chunk only when the bytes are identical, so a restore returns the stored checkpoint bit for bit. Off: one file per checkpoint, as before. Not used with YUNSHU_APC_DISK_TIERS (the lower tiers move whole files).", "engine", default_source="design: lossless layout (content-addressed, byte-identical restore); removes the per-turn full rewrite measured at 13.9 GB / 4-11 s per turn in production 12-11")
_add("YUNSHU_PREFILL_MATMUL", "enum", "stock", "Qwen3.5-family VLM prefill matmul. On the qualified Qwen3.8-27B / M5 Max / MLX 0.32.3-or-newer path, stock selects native NAX for every prompt piece (short pieces pad input rows to 64 and crop output); narrow gates and the vocabulary head keep their row-invariant lane arithmetic. Decode and speculative verify keep their existing kernels. Other configurations retain the legacy stock dispatch above 512 rows. lane keeps lane matmul throughout. Prefill arithmetic is isolated by APC kernel_id and SSD namespace.", "engine", choices=("stock", "lane"), default_source="measured: 927b9e5d6 27B cold 8K forward 10.6 to about 8.2 s")
_add("YUNSHU_PREFILL_BUFFER_CACHE_GB", "float", None, "batch runner: GiB of MLX's freed-buffer cache kept across prefill steps. Unset: 5% of physical RAM, at most 1 GiB (128 GiB: 1; 8 GiB: 0.4), but 0.5 GiB when the resident weights leave little headroom (above 80% of YUNSHU_MAX_MEMORY_GB when set, else above 45% of RAM): lossless, it cuts the long-prefill peak of a 74 GB model by 5-10 GB. Uses MLX's cache limit to reclaim excess freed memory on the next allocation without clearing every reusable bucket; freed buffers may transiently exceed the limit until that allocation. Keeps long-prefix restore buffers warm across requests. 0 = upstream clear after every chunk. Allocator only; output unchanged.", "engine", minimum=0.0, default_source="measured: 5% of RAM max 1 GiB (Qwen4 peak -5 GB, 32K cold +2.5%); cuts 74 GB model long-prefill peak 5-10 GB (description)")
_add("YUNSHU_PREFILL_GDN", "enum", "step", "Qwen3.5-family and Flash-Next VLM prefill recurrence of the split-invariant path. step (default) runs mlx-vlm's per-token kernel on every prompt piece: it is the fp32 sequential recurrence (state error 2e-7), cut independent by construction, and costs 0.7-0.9% of cold TTFT at 32K / 128K on Qwen3.8-27B against chunked. chunked runs MLX's mx.fast.gated_delta_update (identity-padded to 64 for short tails): faster per layer, but the MLX 0.32.4 release reads the decay as bf16, a 2-23% state error against the fp32 recurrence (27B kld_ref 0.61 vs 0.0001 for step; fixed upstream after 0.32.4, ml-explore/mlx #4760, so the pinned MLX main build computes g/beta in float32; step stays the default until chunked is re-measured on that pin). off keeps the plain prefill and disables split-invariant mode. Checkpoints and resumable cuts are absolute 64-token boundaries. Decode and speculative verify retain their existing kernels. Part of the APC arithmetic namespace.", "engine", choices=("step", "chunked", "off"), default_source="measured: step: fp32 recurrence, kld_ref 0.0001 vs chunked 0.61 on 27B; cost 0.7-0.9% TTFT (description)")
_add("YUNSHU_PREFILL_ATTENTION", "enum", "tile", "Qwen3.5-family VLM prefill attention on the qualified M5 Max / MLX 0.32.3-or-newer pair (bf16, D=256, causal, plain KV). tile uses BQ32 NAX attention; the qualified split-invariant 27B path uses it for every query length, including unaligned short tails. Other configurations retain the 1024-row threshold. stock disables split-invariant mode. Decode and speculative verify retain their kernels. Split-invariant attention is included in the APC arithmetic namespace.", "engine", choices=("tile", "stock"), stability="stable", default_source="measured: 395a18858 yv long prefillspeed-attn2-long, cold TTFT 32K/64K/128K -2.9/-4.0/-5.2 %, output bit-identical")
_add("YUNSHU_ANE_FFN_SPLIT", "enum", "off", "Qwen3.5-family VLM prefill (single-row prompt steps of at least the calibrated rows): `splash` splits each dense FFN layer by intermediate channel between the GPU and the Apple Neural Engine, as Splash does (Apache-2.0 port): the ANE runs a W8A8 share (int8 weights rotated by a block Hadamard transform, int8 activations) through the private AppleNeuralEngine API on IOSurface memory shared with Metal, ordered by a shared event inside the GPU command stream. LOSSY: the ANE's part differs from the GPU's by about 2.5% RMS of what it adds, so outputs and logprobs differ slightly from `off`; prefix-cache states are kept apart by the kernel id. The share and the least chunk come from a calibration on this Mac (about a minute at first start, remembered per model and device). Any ANE failure or a split that loses to the GPU alone stops it for the life of the process and the GPU reruns the step. Costs about 0.7 GiB of extra resident memory (ANE surfaces and GPU slice scales); measured on Qwen3.8-27B with DFlash, an 8K prompt, the peak is 1.3 to 2.1 GiB higher while cold TTFT is 9% lower (7.6 to 7.7 s down to 6.95 s). The hidden size must be whole 2560-channel segments (other models stay on the GPU). Off by default.", "engine", choices=("off", "splash"), default_source="off: off by default (lossy Splash port)")
_add("YUNSHU_ANE_FFN_SHARE", "float", None, "With YUNSHU_ANE_FFN_SPLIT=splash: fixed fraction (0-1) of intermediate channels the ANE takes, skipping calibration (rounded to 512-channel units). Unset: calibrated.", "engine", minimum=0.0, default_source="off: unset = calibrate on this Mac")
_add("YUNSHU_ANE_FFN_TRACE", "bool", False, "With YUNSHU_ANE_FFN_SPLIT=splash: log, for each split prompt step, the Neural Engine's milliseconds per layer and the GPU-side gap between layers (diagnostics).", "engine", default_source="off: off by default (diagnostics)")
_add("YUNSHU_ANE_FFN_CACHE", "path", None, "With YUNSHU_ANE_FFN_SPLIT=splash: directory of the compiled Neural Engine programs' sources and the remembered calibration. Unset: ~/.yunshu/ane_cache/ffn.", "engine", default_source="platform: unset = ~/.yunshu/ane_cache/ffn (home-dir convention)")
_add("YUNSHU_ANE_FFN_MIN_ROWS", "int", None, "With YUNSHU_ANE_FFN_SHARE: least prompt-step rows that take the split (512-2048, steps of 128). Unset: 512.", "engine", minimum=512, default_source="design: unset takes 512, the low end of the accepted range; chosen, not measured")
_add("YUNSHU_APC_DISK_TIERS", "str", None, "Further APC storage tiers below the SSD directory, comma-separated, each 'PATH[@GiB]' (an external SSD, an HDD, a NAS mount). Each volume is profiled at startup (sequential read / write bandwidth and latency, cached per mount for a day) and the tiers are ordered by measured read speed. Checkpoints the SSD tier evicts move down in the background instead of being deleted; a tier is used for a hit only when restoring from it beats re-prefilling (measured bandwidth against the observed prefill speed). A tier that is not mounted is skipped; when it returns its files are validated again. Each tier has its own cap (default: a quarter of its volume, at most 64 GiB) and free-space reserve. Lossless; unset: SSD only.", "engine", default_source="off: unset = SSD only")
_add("YUNSHU_APC_DISK_ENCODING", "enum", "auto", "How the lower APC storage tiers (YUNSHU_APC_DISK_TIERS) hold a checkpoint: 'raw' (a copy of the SSD file), 'zstd' (lossless: byte-plane shuffle of bf16 tensors + zstd; decoded on restore), 'auto' (zstd only when the measured gain in effective read bandwidth, ratio against decode cost, beats raw on that device: slow disks and network shares, not fast SSDs). Never lossy.", "engine", choices=("auto", "raw", "zstd"), default_source="measured: auto picks zstd only when measured read-bandwidth gain beats raw on that device")
_add("YUNSHU_APC_WARM", "enum", "off", "APC WARM tier: what happens to a prefix checkpoint that leaves the RAM tier (HOT, ready-to-use arrays) before it goes to SSD. 'off': straight to SSD. 'lossless': kept in RAM compressed (zstd after a byte-plane shuffle; bit-exact, a WARM hit equals a HOT hit token for token; costs CPU for compression and a decode on hit). 'int8' / 'int4': attention K/V kept in RAM as affine group-quantized codes (LOSSY: a hit restores dequantized K/V, so output can differ from a cold prefill; the SSD tier keeps exact states in these modes). The WARM tier takes YUNSHU_APC_WARM_SHARE of the APC RAM budget.", "engine", choices=("off", "lossless", "int8", "int4"), default_source="off: off by default (straight to SSD)")
_add("YUNSHU_APC_WARM_SHARE", "float", 0.4, "Share of the APC RAM budget (YUNSHU_APC_MEMORY_GB) that the WARM tier takes when YUNSHU_APC_WARM is on; the HOT tier keeps the rest. One budget, split: total APC RAM does not grow.", "engine", minimum=0.05, default_source="design: the warm tier is off by default and the hot tier keeps the larger part; chosen, not measured")
_add("YUNSHU_MEDIA_MAX_IMAGE_BYTES", "int", 25 * 1024 * 1024, "Largest image a request may reference by URL, in bytes.", "engine", minimum=1, default_source="design: 25 MiB cap on URL image fetch (DoS bound); no external spec found")
_add("YUNSHU_IMAGE_QUANTIZE", "int", 0, "Bits a picture checkpoint is quantized to as it loads (0 = the checkpoint's own, i.e. as it stands on disk). LOSSY, so it is never on by default: 8 keeps composition and colour (measured: 1.8 of 255 mean pixel difference against the same checkpoint with nothing asked, over one prompt at one seed), 4 composes differently (27.9). It spares a person running mflux-save first — a second tool and a second download — for what the engines can already do. A level the checkpoint's own files already carry wins over this request, per component (mflux's QuantizationResolution rule 'conflict' takes the stored one; its own line says \"pre-quantized at N-bit, ignoring\"), and a layer whose file holds no scales is left at the width it was saved at — nothing is refused and no file on disk is rewritten. The engine warns per part when the request did not reach a part, and stats report what runs: \"quantize\" is one number when every part is that width and each part by name otherwise, with \"quantize_asked\" beside it only when the two differ. The peak of a load is measured, not the file's size: an already-quantized checkpoint peaks at its own size, and one quantized at load peaks below it, because mflux converts and quantizes shard by shard (weight_applier.apply_and_quantize_single). Per checkpoint in model_settings.json as \"quantize\"; the setting is the default for every picture model.", "image-video", choices=(0, 4, 8), minimum=0, applies="reload", default_source="design: off = the checkpoint's own (precision-is-user-choice); 8 measured against the same checkpoint with nothing asked")
_add("YUNSHU_IMAGE_METADATA", "bool", False, "Write the recipe of a generated picture into the picture itself: prompt, negative prompt, seed, steps, guidance, size, model and LoRA names, as AUTOMATIC1111's ``parameters`` text chunk plus the exact recipe as JSON (a PNG chunk; EXIF UserComment for jpeg and webp). Off by default: the recipe travels inside a file that gets shared, and a prompt in it is told to everybody who opens it, so the request asks for it with ``embed_metadata``. A LoRA is named by its file name, never by the directory a model lives in. Reading one back is ``yunshu_engine.image_metadata.read`` (no route yet).", "image-video", default_source="design: off by default (a prompt inside a shared file is told to everybody)")
_add("YUNSHU_MEDIA_MAX_VIDEO_BYTES", "int", 100 * 1024 * 1024, "Largest video a request may reference by URL, in bytes.", "engine", minimum=1, default_source="design: 100 MiB cap on URL video fetch (DoS bound); no external spec found")
_add("YUNSHU_VIDEO_FPS", "float", 0.0, "Frames per second sampled from a video input of a model whose processor takes whole videos (Qwen3-VL family: video_url / video_file parts reach the model as pixel_values_videos with per-group timestamps; other models get frame images). 0 = the processor's own rate (Qwen3-VL: 2). A request carrying images and a video keeps the video as frame images.", "engine", minimum=0.0, stability="stable", default_source="card: 0 = the video processor's own rate (Qwen3-VL: 2)")
_add("YUNSHU_VIDEO_MAX_FRAMES", "int", 0, "Most frames sampled from one video (native video input). 0 = the processor's own limit (Qwen3-VL: 768), still capped by YUNSHU_VIDEO_DECODE_MB. More frames = more prompt tokens and a longer prefill.", "engine", minimum=0, stability="stable", default_source="card: 0 = the video processor's own limit (Qwen3-VL: 768)")
_add("YUNSHU_VIDEO_DECODE_MB", "int", 512, "Memory bound of one decoded video, in MiB of 8-bit RGB frames: the sampled frame count is cut so the clip fits (1080p: about 85 frames). The processor's default of up to 768 frames would hold several GiB before the processor resizes them.", "engine", minimum=16, stability="stable", default_source="design: 512 MiB bound because processor default 768 frames would hold several GiB (description)")
_add("YUNSHU_MLX_MAX_OPS_PER_BUFFER", "int", None, "Metal command-buffer op cap (MLX_MAX_OPS_PER_BUFFER, 4-400). Unset: the loading family's declared value (Flash-Next: 200, fewer command-buffer commits per decode step; other families: MLX's own), or the MLX_MAX_OPS_PER_BUFFER of the environment. MLX reads it once before the first GPU op, so it holds for the first model a process loads; a later load asking for another value is logged.", "engine", minimum=4, stability="stable", default_source="card: unset = family-declared value or MLX's own default (Flash-Next 200)")
_add("YUNSHU_MLX_MAX_MB_PER_BUFFER", "int", None, "Metal command-buffer size cap in MB (MLX_MAX_MB_PER_BUFFER): MLX commits a command buffer once the inputs bound to it pass this size, counting each array whole, and a decode step binds stacked expert weights of hundreds of MB, so each MoE layer ended a buffer. Unset: the MLX_MAX_MB_PER_BUFFER of the environment, else 65536 (no commits for size; the op cap still bounds a buffer). MLX reads it once before the first GPU op, so it holds for the first model a process loads; a later load asking for another value is logged. Scheduling only: the same arithmetic.", "engine", minimum=1, stability="stable", default_source="measured: 65536 on Qwen4-35B-A3B oQ4e (M5 Max, 2026-12-05 omlx-gap): plain decode +4.8 %, MTP +0..4 %, DFlash2 +4..9 %, 4-row batch +4..7 %; Qwen3.8-27B +1.5 % solo, +10 % 4-row batch")
_add("YUNSHU_MEDIA_INSECURE_SSL", "bool", False, "Retry image downloads without TLS verification when verification fails.", "engine", default_source="off: off by default (TLS verification kept)")

# ── speculative decoding ───────────────────────────────────────────────
_add("YUNSHU_MTP", "bool", True, "Qwen3.5-family VLMs: draft with the checkpoint's MTP head. With drafting on, greedy replies may differ between runs (the draft depth follows measured timing).", "speculative", default_source="design: on: checkpoint MTP head is lossless (spec on == spec off), Qwen3.5 family; PERF_TREND.md")
_add("YUNSHU_SPEC_CALIBRATE", "bool", True, "Qwen3.5-family VLMs: when the automatic choice would be the checkpoint MTP head, decode a short greedy request with and without drafts while the server is idle (in this process: no second model load; a pass gives way to any request and is taken again), keep the faster (spec on == spec off, so this is lossless) and remember it per device + checkpoint + engine version. A load never waits for it: it serves with the last verdict, of an earlier version too, else with the head. A checkpoint this version measured plain does not load its head. Off: the static per-shape table (arch MEASURED_MTP_LOSS) decides.", "speculative", default_source="design: lossless choice by measurement; 0.8B MTP 81.9 vs plain 243.5 tok/s, 2B 30.6 vs 107.2, 9B 62.4 vs 72.5 (invcost-svs3/4)")
_add("YUNSHU_DRAFT", "path", None, "Qwen3.5-family VLMs: speculative draft override. A DFlash drafter directory; 'mtp' forces the checkpoint MTP head; 'dmtp' (or 'mtp+dflash') runs the MTP head and a matching DFlash2 drafter together on Flash-Next, each round taking whichever measures faster on your text (a training-free combination of the two, not the trained-adapter DMTP of arXiv 2611.37561); 'off' disables drafting. Unset: the choice is per model type (arch MEASURED_DRAFT, each entry cites its A/B run): qwen3_5 uses a matching DFlash2 drafter when one is in the models dir or the Hugging Face cache; Flash-Next (qwen4) uses the checkpoint MTP head; a type with no entry takes the MTP head, then a drafter on disk if there is no head (batch-invariant verify, spec on == spec off). Which mode is fastest depends on the model, the machine and the kind of text: `yunshu tune spec MODEL` measures off, MTP and DFlash2 on your model and `--write` saves the winner here (the console's model page runs the same command).", "speculative", default_source="off: unset = auto DFlash2 drafter if present else MTP head")
_add("YUNSHU_MTP_BLOCK_SIZE", "int", None, "Draft block size (DFlash: the ceiling its acceptance-driven depth stays under). Unset: 2 for Flash-Next (qwen4) MTP, 6 for other MTP, the drafter's trained block for DFlash, 5 (4 drafts) for the generic-layer DSpark head, 3 (2 drafts) for the generic-layer MTP head.", "speculative", minimum=2, default_source="measured: default 6 (MTP) kept after the spec-k8-copyrows probe; Flash-Next / Qwen4 2 checked 2026-12-11 (Qwen4-35B-A3B, 1K prose/code/math + code c8, 3 reps, quiet: block 3 and 4 within -6..+1.5% of 2, math -12% at 3)")
_add("YUNSHU_SPEC_COPY_ROWS", "int", 32, "Every layer kind on the round driver (one shared block): Qwen3.5-family MTP and DFlash rows, Flash-Next MTP and DFlash rows, and the model-free n-gram rows (opt-in speculation) of the generic and dense layers. Verify rows a prompt-copy round may use (copy drafts = rows - 1; values below 3 turn copy rounds off). A copy round proposes the continuation of the longest earlier occurrence of the current tail in the request's prompt plus its generated text; the copied drafts are checked by the same verify, so output is unchanged (greedy: identical to plain decode; sampled: keyed-sampler exact). Agent, code-editing and multi-turn traffic that quotes its context commits several times more tokens per round. Rows under a plain guide or a forced token do not copy. The width is capped to the backend's certified verify width (32 for dense lane projections with compatible tile attention, 8 otherwise; Flash-Next 8, its chain verify's certified width) and to the driver's 32-row pack. Default 32 rows (2026-10-20 32K screen, DFlash code +14.5%, identical output). A Flash-Next or Qwen3.5-family MTP row takes the copied run in place of the head's chain for that round (a copy needs a 12-token match there).", "speculative", minimum=0, default_source="measured: 32 rows from 2026-10-20 32K screen, DFlash code +14.5%, identical output (description)")
_add("YUNSHU_BG_STREAM_MAX_FRAMES", "int", 65536, "Responses background streams (background=true, stream=true): SSE frames kept in memory per stream for a reconnect. The default covers a 64K-token reply (about one frame per token; ~13 MB per stream at ~200 bytes a frame) so a long agentic reply can always be resumed. Past the cap the oldest frames are dropped; a reconnect whose starting_after is older than the oldest kept frame is refused with a 410 error instead of replaying with a gap.", "server", minimum=1, default_source="design: 65536 frames covers a 64K-token reply, ~13 MB per stream (description)")
_add("YUNSHU_STREAM_STALL_S", "float", 60.0, "Seconds one response write may stay blocked before the client counts as disconnected. A client that keeps its socket open but stops reading (a hung agent, a frozen proxy) fills the socket buffer and blocks the stream's write; without a bound its row keeps decoding and holding KV until the undelivered-token cap. Past this bound the request takes the normal disconnect path (the row is cancelled, its KV released) and one INFO line names the stalled seconds. A slow client whose every write completes under the bound is never cut. 0 = no bound.", "server", minimum=0.0, default_source="design: 60 s = oMLX b7997456 _CLIENT_WRITE_STALL_S (same fix, 2026-12-18); no measurement of ours")
_add("YUNSHU_BG_STREAMS_MAX_LIVE", "int", 64, "Responses background streams that may run at once (unfinished streams keep their frames in memory). A new background stream at the cap is refused with a 429 rate_limit_exceeded error.", "server", minimum=1, default_source="design: 64 concurrent background streams memory bound; no measurement cited")
_add("YUNSHU_GIL_SWITCH_MS", "float", 0.5, "Serving process: how long (ms) a Python thread may hold the GIL before another thread that wants it gets it. CPython's 5 ms made the event loop wake up to 5 ms late while the generation thread was running Python (Qwen3.8-27B decode: loop wake-up lag p99 5.3 ms, 0.5 ms gives 2.0 ms; short-prompt TTFT -1.4 ms; tokens/s unchanged). Scheduling only, output unchanged. 0 = CPython default.", "server", minimum=0.0, stability="stable", default_source="measured: 0.5 ms: loop wake-up lag p99 5.3 -> 2.0 ms on 27B decode, TTFT -1.4 ms (description)")
_add("YUNSHU_PLE_STORAGE", "enum", "auto", "Qwen3.8-Flash-Next (qwen4_exp): where the n-gram embedding (PLE) table lives. 'auto' (default): 'memory' when the resident table (and its load peak, a quarter of it) fits the memory budget with every expert resident the host has the room free now and the resident set (weights plus the load-time workspace probe's 8 GiB) stays within 65 % of RAM, above which the host pages other apps out (Flash-Next oQ2.5e on a 128 GiB M5 Max: resident peak 88 GiB, 26-38 GiB paged out, SSD rows -1.3 % speed and about 51 GiB) (lossless: the lookup is one device gather and needs no host read, so a speculative round's graph build is not stalled; the load logs the reason), else 'ssd-rows' when `yunshu prepare <model>` has repacked this checkpoint (one time, ~32 GB; cold TTFT -22..-26% at 1K, -5..-9% at 8K, lossless), else 'ssd'. 'ssd': rows are read from the checkpoint's own files on demand (a small manifest is built once under ~/.yunshu/cache/ple), so the ~30 GB table never enters memory; the rows are byte-identical, so output is unchanged. Measured on Flash-Next oQ2.5e (2026-10-28): peak 82.9 -> 54.5 GB, macOS-compressed memory 30 GB -> 0, identical text, speed unchanged (3 interleaved reps against a hand-built view: DFlash2 81.6 vs 82.4, MTP 84.3 vs 85.4 tok/s). 'ssd-rows': as 'ssd', but from a one-time repacked copy of the table with each row's weight, scales and biases in one 100-byte record (~32 GB, built by `yunshu prepare` or on first load under YUNSHU_PLE_ROWS_DIR; a mismatching or torn repack is never used), so a cold row costs one disk read instead of three; byte-identical rows. 'memory': load the table like any weight. A pack that already declares external PLE storage is used as it is.", "engine", choices=("auto", "ssd", "ssd-rows", "memory"), stability="stable", default_source="measured: auto: ssd-rows after prepare, cold TTFT -22..-26% at 1K; ssd peak 82.9 -> 54.5 GB (description)")
_add("YUNSHU_PLE_ROWS_DIR", "path", None, "Qwen3.8-Flash-Next with YUNSHU_PLE_STORAGE=ssd-rows: directory of the repacked one-record-per-row PLE table (~32 GB per model; one subdirectory per model). Unset: ~/.yunshu/cache/ple.", "engine", stability="stable", default_source="platform: unset = ~/.yunshu/cache/ple (home-dir convention)")
_add("YUNSHU_PLE_READ_THREADS", "int", 64, "Qwen3.8-Flash-Next (qwen4_exp) with the n-gram embedding (PLE) read from SSD: threads that read a token's PLE rows in parallel. A token needs 48 random row reads (16 heads x weight/scales/biases); upstream reads them one after another (about 7 ms per token on fresh text, hidden only when a prompt repeats and hits the row cache). The rows returned are byte-identical to the serial read, so output is unchanged. Default 64 (2026-11-12, M5 Max, oQ2.5e: cold-read microbench of 24K rows 16 threads 1.43-1.64 s, 64: 0.64-0.67 s, 128: 0.56-0.59 s; yv pleon-thr64 vs 16: identity 0 mismatches, cold TTFT 8K code -4.7%, prose -11.8%, 32K within noise; 128 measured no better than 64 in pleon-thr128). 0 = upstream serial reads.", "engine", minimum=0, stability="stable", default_source="measured: 64: yv pleon-thr64 vs 16, cold TTFT 8K -4.7..-11.8%, identity 0 mismatches (2026-11-12)")
# default from yv pledec-cache 2026-11-13 (identity 0 mismatches, decode +6.4% at 8K code)
_add("YUNSHU_PLE_ROW_CACHE", "int", 200000, "Qwen3.8-Flash-Next (qwen4_exp) with the n-gram embedding (PLE) read from SSD: rows an LRU keeps for decode windows. Every decode step reads 16 head rows x 3 tensors per token from SSD on the MLX thread (1.1-1.7 ms of a 14-20 ms host step); common tokens repeat, and a row's bytes depend only on its id, so a cached row is byte-identical to a read (output unchanged). Each cached row is about 0.5 KB (100 B of data plus array headers): 200000 rows (the default) is about 100 MB; the LRU belongs to the prefetcher and is dropped with it on unload. Prompt spans are not cached (their rows are mostly unique and already prefetched). Default 200000 (2026-11-13, Flash-Next oQ2.5e, yv pledec-cache: identity 18 cells 0 mismatches; decode code@8K +6.4%, prose@8K +2.9%, follow-up TTFT -5%; 32K/64K neutral). 0 = off.", "engine", minimum=0, stability="stable", default_source="measured: 200000 rows: yv pledec-cache, decode code@8K +6.4%, identity 0 mismatches (2026-11-13)")
_add("YUNSHU_DFLASH_POSITIONS", "int", 0, "Flash-Next (qwen4) DFlash2 rows: the most drafter positions a round may use (the block minus the root). The depth that runs is chosen per pack shape from realized tokens per millisecond (depth_table.py); this is only its ceiling. 0 = the drafter's trained block minus one (7 for the Qwen4 DFlash2 drafter).", "speculative", minimum=0, applies="reload", stability="stable", default_source="measured: ceiling 7 with the depth table: an ABBA run against the previous default gave math1k +1.9%, code_c8 +2.3%, prose/code within noise; a ceiling of 3 measured lower on math (2026-12-14)")
_add("YUNSHU_DRAFT_BITS", "int", 8, "Qwen3.5-family DFlash drafter weight bits: 8 (default), 4, or 0 to keep the shipped bf16. Drafts are verified by the target, so output is token-identical for every value; fewer bits cut the drafter's bytes per round but can lower acceptance (27B on M5: 4-bit +4% to +8% decode at 1K-8K, -7% on 32K code).", "speculative", minimum=0, stability="stable", default_source="measured: 8: token digests equal for 4 and 8; 4-bit loses -7% on 32K code (PERF_TREND.md 1054-1074)")
_add("YUNSHU_GC_POLICY", "enum", "defer", "Python cyclic-collector policy of the batch runner (a ~110 ms generation-2 pass can land right after a long prefill and delay the first token). Default: defer (27B 32K, yv ttftfloor-gc-defer32: identity 0 mismatches, warm TTFT -2.3%, follow-up -0.6%, decode +0.4%). default: Python's own, the opt-out. freeze: after load, collect once and gc.freeze() the startup heap (vLLM and SGLang do the same). defer: freeze, a 100x higher generation-2 multiplier, and the collector is disabled from request arrival to its first token (bounded: first token, 60 s or 5M net allocations; idle servers still collect). Output is unchanged.", "engine", choices=("default", "freeze", "defer"), stability="stable", default_source="measured: defer: yv ttftfloor-gc-defer32, warm TTFT -2.3%, identity 0 mismatches (description)")
_add("YUNSHU_SPEC_TREE", "enum", "auto", "Qwen3.5-family DFlash speculative trees: the round driver builds the draft tree for every DFlash row itself, and this value does not choose whether it does. auto (default) also pre-compiles the fast-tree verify kernels at load when prompt-copy is engaged on a supported dense 27B lane, so the first long request skips those Metal compiles; off and tree skip that warm-up and change nothing else on the served path. With the same seed, speculative tokens and requested logprobs match plain decode.", "speculative", choices=("off", "tree", "auto"), stability="stable", default_source="measured: auto only pre-compiles kernels; kept after a probe")
_add("YUNSHU_NGRAM_DEFAULT", "bool", False, "Model-free n-gram (longest earlier match) speculation on greedy requests by default (a per-request spec_decode also enables it): text models, the dense layer and the generic round-driver layer; every greedy row drafts its own window (concurrent rows draft side by side, logprobs requests included) and the output equals speculation off, token for token and logprob for logprob. Wins on repetitive output that quotes its context; opt-in because a window that never lands costs a wider verify on free prose (measured 11-28, n-gram on vs off, greedy decode: Qwen2.5-7B-4bit prose -9.5 %, code -6.4 %, zh -9.6 % (60 pairs each); Gemma-4 e4b bf16 prose -7.1 %, code -3.6 %, zh -5.3 % (8 pairs each); min_n 2 and 3 did not close the gap).", "speculative", default_source="measured: n-gram on is slower than off on free prose and code on Qwen2.5-7B (-9.5 % / -6.4 %) and Gemma-4 (-7.1 % / -3.6 %); off by default, opt-in per request or setting")
_add("YUNSHU_GENERIC_HEAD", "enum", "off", "Round-driver generic layer: the draft head the served checkpoint ships (DeepSeek-V4-Flash DSpark: three MoE stages drafting a block from target layers 40-42; GLM-5.3: the one-layer MTP head, drafting by chained one-token steps from the target's final hidden, a family with the head declared in its arch Traits.mtp_head). off (default) does not load it; request loads it and drafts for requests with spec_decode; default also drafts for every greedy row. A window is one upstream T>1 forward whose positions take the one-token arithmetic (window_rows, hc_rows, window_ssm), so drafting on or off gives the same tokens, alone or beside other rows; replies are cached in the n-gram APC namespace.", "speculative", choices=("off", "request", "default"), stability="stable", default_source="off: off by default (head not loaded)")
_add("YUNSHU_GEMMA4_ASSISTANT", "path", None, "Gemma-4 models (text engine, and the round-driver generic layer for requests with spec_decode): assistant drafter directory (KV-shared speculative drafter).", "speculative", default_source="off: unset = no assistant drafter")

# ── text engine ────────────────────────────────────────────────────────
_add("YUNSHU_SDPA_CHUNK", "bool", False, "M1-M4 (pre-NAX GPUs), head_dim 256 or 512 (Gemma 4 global layers): run MLX's unfused long-prefill attention fallback on query-row chunks so its score tensor stays under 1 GiB instead of growing with context squared (adopted from omlx sdpa256_attention). Not bit-identical to the stock fallback: about one bf16 ulp on causal masks (NMSE 2e-8; array masks are bit-exact), so it is an opt-in lossy-class option, never the default; peak score memory 252 -> 75 MB in the M3 Max op test. No effect on M5 or CPU.", "kernels", default_source="off: off by default; opt-in lossy-class option")
_add("YUNSHU_JUMP_FORWARD", "bool", False, "Batch grammar-forced token runs into one forward; generic models may round differently.", "text-engine", default_source="off: off by default")
_add("YUNSHU_JSON_SCHEMA_ENGINE", "enum", "llguidance", "Engine that masks JSON-schema / json_object constrained decoding: 'llguidance' (per-token mask about 0.25 ms median on a 248K vocabulary; properties in schema order, forced literals in canonical tokenization) or 'inhouse' (the Python state machine, about 3 ms median; any property order). A schema llguidance cannot compile falls back to the in-house engine when that supports it.", "text-engine", choices=("llguidance", "inhouse"), default_source="measured: llguidance mask 0.25 ms vs in-house 3 ms median (description)")
_add("YUNSHU_GRAMMAR_PREWARM", "bool", True, "Build the llguidance token tables in the background when a model loads, so the first constrained request (response_format, regex, choice, cfg, forced tool_choice) does not spend about a second walking the vocabulary. Builds one table at the tokenizer width (about 0.45 GiB native heap at a 248K vocabulary, what the first constrained request would take anyway); the forced-tool grammar's padded-width table, when it differs, is built on its first use. 0 builds on first use instead. Needs llguidance and a Hugging Face tokenizer.", "text-engine", default_source="design: hides ~1 s first-constrained-request vocab walk; same memory it would take anyway")
_add("YUNSHU_QUANT_MODE", "enum", "", "Quantize weights in memory at load (lossy; memory vs quality): mxfp4, nvfp4, mxfp8 or affine ('' keeps the checkpoint).", "text-engine", choices=("", "mxfp4", "nvfp4", "mxfp8", "affine"), default_source="off: unset = checkpoint weights kept")
_add("YUNSHU_QUANT_CONFIG", "str", None, "Bits/group for affine in-memory quantization: JSON ({\"bits\":4,\"group_size\":64}) or 'bits' / 'bits,group'.", "text-engine", default_source="off: unset = quant mode defaults")

# ── kernels / experiments ──────────────────────────────────────────────
_add("YUNSHU_QSA_SPARSE_PREFILL", "bool", True, "Qwen3.8-Flash-Next (qwen4_exp), M5-class GPUs: run the prompt rows' indexed-sparse QSA attention on the tensor units, one threadgroup per (row, key head) with the 12 query heads that share a key head as one matmul operand and the selected keys read once, instead of upstream's scalar kernel that re-reads the selected keys for every query head. Each row's result depends on that row alone, so prefill stays independent of chunking; the arithmetic differs from upstream's (fp32 accumulate in a different order, not a quality change). Decode and speculative verify are untouched. On by default: cold TTFT 8K/32K/128K -25/-24/-20% on Flash-Next oQ2.5e; within-version identity holds (spec on == off, APC hit == miss) and the kld gate has the output closer to an fp32-attention reference than the stock kernel (KLD 0.0685 vs 0.0731). Off: upstream's scalar kernel.", "kernels", stability="stable", default_source="measured: cold TTFT 8K/32K/128K -25/-24/-20% on Flash-Next oQ2.5e; kld gate (description)")
_add("YUNSHU_QSA_ZEN_SELECT", "bool", True, "Qwen4 / Qwen3.8-Flash-Next (qwen4_exp) QSA indexer prefill (prompt rows of at least 64 tokens, more blocks than the top-k): score the pooled blocks and pick them on the ported ZenQSA-Metal block indexer instead of an fp32 matmul plus one 1024-thread threadgroup per row. The score runs on the M5 tensor units with 64 query rows per threadgroup sharing each staged tile of 32 pooled keys (bf16 operands, fp32 accumulate), so a key tile is read from DRAM once per 64 rows instead of once per row, and the selection is a 12-bit histogram pass plus a ballot pass that refines the cut bin inside threadgroup memory. Same picks as the fp32 path except for scores that differ in their last bits (a bf16 x bf16 product is exact in fp32; only the dot product's summation order changes), which can flip a near tie at the cut -- judged by yunshu-verify quality. Decode and speculative verify are untouched. On by default: the ported indexer measures 1.27-1.34x the fp32-matmul select at 32K/64K/128K (one 2048-row chunk) and cut the 128K cold TTFT 7.2% served with identical output, and the quality gate passed bit-identical on all nine paths. The 0-63 leftover rows and the shapes the port does not take (under 64 rows, no more blocks than the top-k, non-bf16 operands) always run the fp32 matmul path. Off: the fp32 matmul path for every row.", "kernels", stability="stable", default_source="measured: select 1.271x/1.311x/1.336x at 32K/64K/128K (2048-row chunk, median of 3 interleaved rounds, contended=false); 128K cold TTFT 35.48 -> 32.92 s (-7.2%, identical output sha, 2 interleaved rounds); yunshu-verify quality PASS bit-identical on all nine paths (c=2.68); opt-out kept for A/B and bisecting")
_add("YUNSHU_QSA_SCORE_BUDGET_MB", "int", 256, "QSA indexer prefill (the ZenQSA block indexer, qwen4_exp): the score-workspace budget per indexer call, in MiB -- one row batch's u16 12-bit bins (2 bytes/block), candidate lists (1920 ids/row) and bitmaps stay inside it, and the row batch is sized to the budget (cache_rows = max(64, MB//per_row//64*64), per_row = 2*blocks + 7696 + 2*mask_words*4; the fp32 score buffer this budget used to bound is gone). Bigger batches mean fewer per-chunk evals (host syncs that drain the lazy graph) and more select threadgroups per launch (select runs one 256-thread threadgroup per row). At ZenQSA's own 32 MiB SLC bound a 450K context (115200 blocks) becomes 64-row batches: 320 evals per 2048-row span and a 64-threadgroup select -- 2x the cost of a 1 GiB budget in the bare job, but a bigger budget is not monotonically better in the engine: the score buffer's allocation costs time proportional to its size under the engine's allocator state, so 256 MiB is the measured sweet spot (in-engine per call at 450K/2048 rows: ~35 ms at 32 MiB, 32.2 at 1 GiB, 23.1 at 256 MiB). The workspace is bounded by one batch's scores and the picks do not depend on the batch split (a row's scores are the same either way); lower the value to trade speed for a smaller transient, 0 falls back to the default.", "kernels", minimum=0, stability="stable", default_source="measured: decomposition job 1212-040023 (bare: 450K/2048 rows -- 32 MiB = 28.97 ms/call, 256 MiB = 15.73, 1 GiB = 14.41) + engine diag2 job 1212-080825 (same engine context, backlog flushed: the 944 MB buffer call costs 32.2 ms in-engine vs 15.0 bare; the 267 MB buffer call 23.1 vs 15.7 -- the buffer-size-proportional allocation cost cancels the 1 GiB default's gain) + served 128K arm with 268 MB buffers: indexer_kernel 43.32 -> 34.24 us/token; peak transient <= ~268 MB per indexer call at the default; picks identical at every budget")
_add("YUNSHU_MLX_INT8_QMM", "enum", "off", "MLX's int8 activation path for affine quantized matmul on prefill (MLX_ENABLE_INT8_QMM, mlx#4802, MLX 9898e992 and later, NAX devices): for 4/6/8-bit weights of group size 64 or more with at least 32 rows it quantizes the ACTIVATIONS to int8 per group and runs an int8 matmul, which is lossy (Qwen4-35B-A3B oQ4e prefill KLD 0.0183 -> 0.0235, top-1 0.950 -> 0.943; decode is unaffected because it has fewer rows). 'off' sets MLX_ENABLE_INT8_QMM=0 (arithmetic of the earlier MLX, bit-identical to it on that checkpoint); 'on' sets 1; 'off' (default) is also FASTER on Qwen4-35B-A3B oQ4e prefill (M5 Max, 8K/32K/128K: 1.38/5.79/27.5 s against 1.82/7.78/34.7 s with it on, 3 reps each, on this checkpoint); 'auto': the MLX_ENABLE_INT8_QMM of the environment, else MLX's own default (off since MLX 0.33.0). MLX reads it once before the first GPU op, so it holds for the first model a process loads. It does not apply to the Qwen3.5 / Qwen3.8 packed layer (27B, 9B, 2B, 35B): its prompt projections run on Yunshu's own NAX kernel, not on MLX's quantized matmul (with MLX's int8 path on, which MLX 0.33.0 leaves off by default, stock mlx-vlm reads a cold prompt of these models faster, by the approximation).", "engine", choices=("auto", "on", "off"), stability="stable", default_source="measured: bisect 2026-12-18/19: MLX c91080830 alone moves prefill KLD, MLX_ENABLE_INT8_QMM=0 restores bit identity; off is 20-25 % faster prefill and bit-identical to the earlier MLX (jobs 1219-011215/-011220)")
_add("YUNSHU_QWEN4_OMLX_DECODE", "bool", True, "Qwen3.8-Flash-Next / Qwen4 (qwen4_exp) plain decode of ONE packed row: the oMLX decode kernels (two-launch hyper-connection decode and the one-token routed MoE decode with router, gate+up and down launches, reading the model's split expert tensors in place) in place of the three-launch kernels. Several concurrent rows, verify windows and prefill keep the engine's own kernels (4 concurrent rows measured -1.8% with the oMLX kernels). Plain 1-row decode takes 79 HC and 40 MoE calls per step on these kernels (about 0.35 ms less GPU time a token than the engine's own); the arithmetic is oMLX's, not bit-identical to the engine's own kernels (judged by yunshu-verify quality). Opt-out for A/B and bisecting only: off runs the engine's own kernels.", "kernels", default_source="measured: GPU busy 7.95 -> 7.61 ms a token at 1 row (kern8 capture: the direct-model-step harness at <=600 ctx, NOT the served decode path -- the served gain is a different measurement, recorded in the commit that last touched this default); opt-out kept to A/B against the engine's own kernels")
_add("YUNSHU_APC_REFERENCE_MIN_GB", "float", 4.0, "Prefix cache: store the final planned checkpoint of a prompt whose K/V is at least this many GiB as a reference checkpoint instead of a copy. The checkpoint takes the finished row's own buffers (a row that decodes in its own caches: Flash-Next, Qwen4) or the prefill buffers the decode batch has just copied and dropped, plus the recurrent states and indexer arrays captured when the prefill passed the checkpoint, so it costs no second copy of the K/V (25 GiB at 1M tokens on Qwen4-35B-A3B, where the copy was refused or swapped the box 55 GB). A request meeting this large-prompt threshold is admitted on an estimate without the flush copy, and a row whose cache types are not declared ready (apc_reference.py; the 27B: its MTP head slots do not republish yet) copies as before. The newest conversation checkpoint can also move from 1.25 GiB when its 32768-token next-turn room fits the existing RAM tier; older checkpoints keep the existing rules. This setting retains the large-prompt copy-avoidance threshold even when padding cannot fit. 0: always copy (also disables the smaller conversation-tip rule). The entry holds the same bytes as a copied one: hit == cold (Qwen4 and Flash-Next at 32K, text and per-token logprobs, both modes equal), and a 4-turn 1M conversation on Qwen4 caches every turn after the first (TTFT 2.5 s, job_swap 0).", "cache", minimum=0.0, default_source="measured: Qwen4-35B-A3B 4-turn 1M run 1205-033144-00-q4-conv-4turn-1m-b (cached 1,032,448 / 1,032,512 / 1,032,512 tokens, TTFT 2.54 / 2.56 / 2.53 s, job_swap 0) against the copy path's 55.6 GB swap and re-prefill (1205-015212-00-q4-warm-turn-1m); 4 GiB is the K/V of about 200K tokens on Qwen4, below it a copy costs seconds and nothing swaps")
_add("YUNSHU_ESTREAM_RESIDENT", "float", -1.0, "MoE expert streaming: the share of each layer's routed experts kept resident in a slot arena; the rest stay in the checkpoint files and are read when the router picks them (any family whose experts are a stacked switch_mlp: Flash-Next, Qwen3.5 MoE, DeepSeek-V4, GLM). -1 (default) = automatic: stream only when the weights plus the KV for YUNSHU_ESTREAM_CONTEXT_TOKENS do not fit the memory budget, keeping the largest share that fits; 0 = never stream; 0.05..1 = that share, always (1.0 = a full arena, loaded up front). Lossless: a (token, expert) output depends only on that expert's bytes, so tokens equal the fully resident run bit for bit. The cost is speed and TTFT (one GPU-to-host sync per layer, SSD reads on a miss, prefill reads every routed expert). Reads go straight to the original checkpoint's shards. The checkpoint must store stacked experts (switch_mlp tensors).", "memory", minimum=-1.0, default_source="design: -1 = automatic: stream only when weights plus KV do not fit the memory budget")
_add("YUNSHU_ESTREAM_CONTEXT_TOKENS", "int", 32768, "Context length the automatic expert streaming plans memory for: when the weights plus the KV cache of this many tokens do not fit, experts are streamed. Raise it to serve longer prompts on a model that barely fits (more experts are then streamed); 0 = the minimum context.", "memory", minimum=0, default_source="design: planning context for auto streaming; no measurement cited for 32768")
_add("YUNSHU_ESTREAM_PRUNE_COVERAGE", "float", 0.0, "LOSSY, off by default. MoE expert streaming: drop each layer's least used routed experts. The value is a traffic coverage on the checkpoint's calibration profile, NOT an error rate: 0.97 keeps, per layer, the most used experts that together carry 97% of the router picks counted in the shipped profile (at least the router's top-k); 0 = off. The shipped profile is a few thousand decode tokens, so on real prompts (prefill especially) the kept set misses several times more picks than the nominal 1 - value (measured on DeepSeek-V4-Flash: 0.99 drops 26% of the experts and misses about 5% of prefill picks per layer). Mode and how the misses are served: YUNSHU_ESTREAM_PRUNE_MODE. The dropped experts are never loaded, so the weights shrink and fewer layers need to stream; with the automatic share it loads the kept experts as full arenas. The output is not the checkpoint's: measure the KL divergence against the lossless run before using it. Needs a routing profile for the checkpoint (shipped, or learned by serving it streamed once); hash-routed layers (DeepSeek-V4's first three) have no score bias and stay whole. A pruned session does not update the learned profile. YUNSHU_ESTREAM_RESIDENT then means a share of the kept experts; explicit 0 (never stream) disables the pruning.", "memory", minimum=0.0, default_source="off: 0 = off; lossy option")
_add("YUNSHU_ESTREAM_PRUNE_MODE", "enum", "mask", "LOSSY, only with YUNSHU_ESTREAM_PRUNE_COVERAGE > 0. What a pick of a dropped expert does. 'mask' (default): the router never picks it, so it picks the next best kept expert and renormalizes the weights over the kept picks. 'alias': the router is untouched (same picks, same weights) and a pick of a dropped expert runs the kept expert whose router row is most similar (cosine), at the dropped expert's weight; 'skip': the router is untouched and a pick of a dropped expert adds nothing (its weight is lost, not redistributed); alias and skip cost one device gather per layer and no extra memory. Measure the KL divergence against the lossless run before using either.", "memory", choices=("mask", "alias", "skip"), default_source="off: inert unless PRUNE_COVERAGE > 0")
_add("YUNSHU_ESTREAM_PRUNE_CRITERION", "enum", "frequency", "LOSSY, only with YUNSHU_ESTREAM_PRUNE_COVERAGE > 0. Which experts survive: the coverage fixes HOW MANY a layer keeps (always counted by picks). 'frequency' (default): the most picked ones. 'reap': the ones with the highest mean saliency, router weight x norm of the expert's output per pick (Cerebras REAP; an expert that is rarely picked but matters when it is stays); 'contribution': mean saliency x picks (total output mass). reap / contribution need a profile that carries calibrated saliency (scripts/research/bigmoe_calibrate.py + bigmoe_make_profile.py --calib), else the load fails. Measure the KL divergence against the lossless run before using it.", "memory", choices=("frequency", "reap", "contribution"), default_source="off: inert unless PRUNE_COVERAGE > 0")
_add("YUNSHU_DRAFT_MODEL", "path", None, "External mlx-lm draft checkpoint (ordinary LM draft, not a trained EAGLE head). Round-driver generic layer: drafts for requests with spec_decode (greedy lone rows, same vocab as the target).", "speculative", stability="stable", default_source="off: unset = no external draft model")
_add("YUNSHU_NEXT_TURN_PREFILL", "enum", "decode", "VLM chats: how the next turn reuses a reply. decode (default, decided 2026-11-02): the cache the reply was decoded into is stored when the reply ends, so a follow-up that repeats the conversation prefills only its new message (as TensorFold / mlx-serve do; the reused reply KV comes from decode kernels, so a hit may differ numerically from a cold recompute). stride / boundary / exact: while idle after a reply, prefill its rendered assistant text and store APC checkpoints instead (decode-time KV is never reused; hit == cold). Default stride on qualified split-invariant 27B stops at the last absolute 64-token boundary at or before assistant end; without split-invariant kernels it retains the full prefill-atom grid. A matching arriving request adopts in-flight work; other requests cancel at a preemptible boundary. off disables rehearsal. boundary/exact retain the legacy assistant-end split policy on unsupported configurations and may change their cold rounding. Costs idle GPU time and one cached prefix.", "engine", choices=("off", "decode", "stride", "boundary", "exact"), stability="stable", default_source="design: decided 2026-11-02: reuse the decode KV of the reply, as other local servers do")
_add("YUNSHU_NEXT_TURN_DELAY_S", "float", 0.3, "Seconds between a finished reply and next-turn rehearsal. Default 0.3 lets an immediate follow-up (agent loops) arrive before rehearsal starts and prefill once, while a later one adopts running work; 0 starts as soon as idle, which costs an immediate follow-up about 0.15-0.25 s (rehearsal plus a short tail request). No GPU work is started while foreground requests are waiting.", "engine", minimum=0.0, default_source="measured: 0 costs an immediate follow-up 0.15-0.25 s (description); 0.3 lets agent loops arrive")

# ── voice ──────────────────────────────────────────────────────────────
_add("YUNSHU_REALTIME_OMNI", "enum", "auto", "Native Qwen3-Omni speech on the Realtime socket: 'auto' when a speakable model is served, 'on', or 'off' (ASR -> LLM -> TTS cascade).", "voice", choices=("auto", "on", "off", "1", "0", "true", "false", "yes", "no"), default_source="design: auto = native speech only when a speakable model is served, else cascade")
_add("YUNSHU_OMNI_MODEL", "path", None, "Voice path model when it differs from the served model (an omni served model is reused automatically).", "voice", default_source="off: unset = served model reused")
_add("YUNSHU_OMNI_PRELOAD", "bool", True, "Warm the omni model at boot so the first voice request is not cold.", "voice", default_source="design: warm at boot so first voice request is not cold")
_add("YUNSHU_OMNI_THINKER_MAX", "int", 256, "Maximum tokens the omni Thinker writes per voice turn (the spoken reply's length cap).", "voice", minimum=1, default_source="design: a spoken reply is short; chosen, not measured")
_add("YUNSHU_OMNI_PERSONA", "str", None, "Realtime system persona when the request has none; empty string disables it. Unset: a built-in concise spoken style.", "voice", empty_is_value=True, default_source="off: unset = built-in concise spoken style")
_add("YUNSHU_REALTIME_SILENCE_MS", "int", 500, "Server VAD: pause before the model answers, in ms.", "voice", minimum=0, default_source="spec: OpenAI Realtime server_vad silence_duration_ms default 500")
_add("YUNSHU_REALTIME_BARGE_IN_MS", "int", 120, "Sustained speech needed to interrupt the model mid-reply, in ms.", "voice", minimum=0, default_source="design: a shorter noise does not interrupt the reply; chosen, not measured")
_add("YUNSHU_REALTIME_VAD_THRESHOLD", "float", 0.5, "Server VAD speech-detection threshold.", "voice", minimum=0.0, default_source="spec: OpenAI Realtime server_vad threshold default 0.5")
_add("YUNSHU_REALTIME_PREFIX_PADDING_MS", "int", 300, "Server VAD: audio kept before detected speech, in ms.", "voice", minimum=0, default_source="spec: OpenAI Realtime server_vad prefix_padding_ms default 300")
_add("YUNSHU_REALTIME_TURN_MODEL", "path", None, "Converted Fish ATD checkpoint (scripts/convert_fish_atd.py): turn_detection.type=semantic_vad uses it for turn start, end, backchannel and held drafts. Unset: semantic_vad runs on the energy VAD.", "voice", default_source="off: unset = no ATD checkpoint, the energy VAD answers")
_add("YUNSHU_REALTIME_AUDIO_INPUT", "enum", "auto", "Realtime cascade, for a chat model that declares audio input: 'direct' sends it the committed audio, 'transcript' sends the ASR model's words. 'auto' is 'transcript' until a measurement supports hearing. A session may override it with input_audio_mode.", "voice", choices=("auto", "direct", "transcript"), default_source="design: unchanged behaviour until scripts/research/realtime_audio_modes.py has measured both ways")
_add("YUNSHU_REALTIME_TURN_SESSIONS", "int", 0, "Realtime sessions that may use the turn model at once, 0 for no limit; a session beyond the limit uses the energy VAD, is told so, and takes the next free place. Each holds up to about 0.65 GB and runs every 320 ms on the shared GPU thread (about 80 to 90 ms beside a decoding model).", "voice", minimum=0, default_source="design: 0 = unlimited, as before the limit existed; a limit is the operator's choice")
_add("YUNSHU_REALTIME_VAD", "enum", "energy", "Server VAD implementation: 'energy' or 'silero'.", "voice", choices=("energy", "silero"), default_source="design: energy VAD needs no model download or dependency")
_add("YUNSHU_REALTIME_VAD_MODEL", "str", "mlx-community/silero-vad", "Silero VAD model id when YUNSHU_REALTIME_VAD=silero.", "voice", default_source="card: mlx-community silero-vad MLX conversion of Silero VAD")
_add("YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES", "int", 10 * 1024 * 1024, "Realtime: largest buffered input audio, in bytes.", "voice", minimum=1, default_source="design: bounds the audio one session can make the server hold; chosen, not measured")
_add("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", "int", 1000, "Realtime: conversation items kept per session.", "voice", minimum=1, default_source="design: bounds one voice session; chosen, not measured")

# ── embeddings ─────────────────────────────────────────────────────────
_add("YUNSHU_AUX_PLACEMENT", "str", "", "Where each non-LLM engine runs, as modality=device pairs (modalities: ocr, asr, tts, embedding, rerank, image; devices: gpu, ane, cpu), for example 'ocr=ane,rerank=ane'. gpu is the shared MLX thread. ane and cpu each get one dedicated worker thread that never queues on the MLX thread, and only an engine with a backend that is not MLX honours them: rerank=ane and embedding=ane run bge-reranker, Qwen3-Reranker, BERT / XLM-R encoders and Qwen3-Embedding on the native Neural Engine programs (fp16, lossy; no Core ML), ocr=ane / ocr=cpu run Apple Vision instead of the GLM-OCR checkpoint (plain text only). Any other request is logged as aux_placement ... unavailable=<reason> and the engine stays on gpu. Unset: everything on gpu.", "embeddings", default_source="off: unset = every engine on the shared MLX thread; the ane and cpu backends are lossy options, measured (never a default)")
_add("YUNSHU_VISION_CACHE_GB", "float", None, "RAM for encoded image features kept by content, so a turn of a conversation with images encodes only its new ones (Qwen3.5 / Qwen4 towers). Unset: room for 64 screenshots of the loaded model (4608 tokens x its vision output width x 2 bytes: 1.1 GiB for Qwen4-35B), at most 2% of physical RAM. Least recently used first out; listed in the memory ledger and given back first under pressure. 0 = encode every image of every request.", "engine", minimum=0.0, default_source="measured: production screenshot turns grew the prompt by about 4700 tokens each and one agent conversation held 35 images (serve_log 12-22); the bytes follow the model's out_hidden_size")
_add("YUNSHU_AUX_SLICE_MS", "float", 40.0, "Fairness between aux calls and the main LLM on the one MLX thread: an embedding batch or a rerank list is run as separate MLX tasks of about this many milliseconds, a speech synthesis as one task per audio chunk and a text-to-image call as one task per denoise step (and the text encoder and VAE decode), queued one at a time, so at most one slice runs between two decode rounds. 0 = one task per call (a 300 ms embedding batch then holds decode for 300 ms). Outputs do not change.", "embeddings", minimum=0.0, default_source="measured: an embedding batch beside Qwen4 decode kept its solo throughput 8% -> 50% of the round rate, worst decode gap 283 -> 44 ms, outputs identical")

# ── MCP ────────────────────────────────────────────────────────────────
_add("YUNSHU_MCP_CONFIG", "path", None, "MCP client config file (JSON, with a `mcpServers` or `servers` key) listing tool servers. Unset: `~/.yunshu/mcp.json` when it exists.", "mcp", default_source="design: the file `yunshu mcp add` writes; no file = no MCP servers")
_add("YUNSHU_MCP_SERVERS", "json", None, "MCP tool servers as a JSON array (alternative to YUNSHU_MCP_CONFIG).", "mcp", secret=True, host_access=True, default_source="off: unset = no MCP servers")

# ── server-side tools (web search / web fetch / MCP connector) ──────────
_add("YUNSHU_WEB_SEARCH_PROVIDER", "enum", "auto", "Search backend. Auto runs lightweight DDG, Wikipedia and configured keyed providers (Mwmbl is an explicit noncommercial opt-in) in parallel with health backoff and RRF. SearXNG is optional. Queries leave the machine; none disables search.", "server-tools", choices=("auto", "none", "searxng", "brave", "tavily", "exa", "serper", "perplexity", "ddg_html", "wikipedia", "mwmbl", "wttr_in", "google_news", "mojeek", "marginalia"), default_source="design: auto = parallel keyless plus configured providers with health backoff and RRF")
_add("YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT", "float", 4.0, "Per-provider metasearch deadline in seconds. A query returns shortly after the first provider with results, so this cap only matters when every provider is slow.", "server-tools", minimum=0.1, default_source="measured: 2026-12-14, at 1 s DuckDuckGo and Wikipedia both timed out on a cold connection in production (Wikipedia's API alone takes 0.64 s by curl), so web_search failed with no keyed provider; 4 s covers a cold TLS connection")
_add("YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT", "int", 30, "Calls per day each metered search provider (Tavily, Brave, Exa, Serper, Perplexity, Mojeek) may take in auto mode; 0 = no cap. Auto asks them only when the free sources return fewer than 3 results.", "server-tools", minimum=0, default_source="spec: Tavily's free plan is 1,000 credits a month, about 33 a day; 30 keeps a free key alive through the month (12-17: uncapped fan-out used a user's month in two days)")
_add("YUNSHU_WEB_SEARCH_HEALTH_FILE", "path", "~/.yunshu/cache/websearch-health.json", "Small query-free provider health snapshot read by yunshu config. No SERPs or credentials are stored.", "server-tools", default_source="platform: ~/.yunshu/cache path convention")
_add("YUNSHU_WEB_SEARCH_DISABLED", "str", None, "Comma-separated search providers left out of auto metasearch (for example `ddg_html,mwmbl`), whatever keys are set. The console's search providers page writes it.", "server-tools", default_source="off: unset = every configured provider takes part")
_add("YUNSHU_WEB_DDG", "bool", False, "Opt in to DuckDuckGo's HTML endpoint in auto metasearch. Measured 2026-12-14: every request from the test host (GET and POST, html and lite endpoints, browser and custom user agents) answered 202 with a bot challenge, so it is not in the default set; explicit provider=ddg_html also opts in.", "server-tools", default_source="measured: 2026-12-14 DuckDuckGo answered 202 anomaly challenge to 20/20 and to every endpoint variant tried; off until it works from the host")
_add("YUNSHU_WEB_MWMBL", "bool", False, "Opt in to Mwmbl's open small-web index in auto metasearch. Dataset is CC-BY-NC-SA 4.0 (noncommercial, attribution/share-alike); code is not vendored. Explicit provider=mwmbl also opts in.", "server-tools", default_source="off: off by default; CC-BY-NC-SA data is explicit opt-in")
_add("YUNSHU_WEB_KEYLESS", "bool", True, "Allow the keyless sources in auto metasearch, no API keys: Wikipedia and, for weather or news questions, wttr.in and Google News RSS. DuckDuckGo HTML also needs YUNSHU_WEB_DDG=1 and Mwmbl YUNSHU_WEB_MWMBL=1. On by default (decided 2026-11-09). Query text and IP leave the machine.", "server-tools", default_source="design: decided 2026-11-09 (description): keyless sources on")
_add("YUNSHU_MOJEEK_API_KEY", "str", None, "Mojeek independent-index API key. Configured keys participate in auto metasearch.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_MARGINALIA_API_KEY", "str", None, "Explicit opt-in to Marginalia small-web search. Noncommercial/public API data is CC-BY-NC-SA 4.0; commercial keys have separate terms. No implicit public key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_SERPER_API_KEY", "str", None, "Serper Google SERP API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_PERPLEXITY_API_KEY", "str", None, "Perplexity Search API key (raw results, not Sonar).", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_WEB_RESEARCH", "bool", False, "Enrich search snippets with origin pages, untrusted excerpts and local ranking. Stable opt-in pending quality evaluation; fetched URLs leave the machine.", "server-tools", default_source="off: off by default; opt-in pending quality evaluation")
_add("YUNSHU_WEB_RENDER", "bool", False, "Optional local Chromium fallback for short JavaScript shells in advanced Tavily extract/crawl/map. Requires the web-render extra and an installed Playwright Chromium; same-origin GET resources only, no cookies. Never downloads a browser automatically.", "server-tools", default_source="off: off by default; never downloads a browser")
_add("YUNSHU_WEB_RESEARCH_BUDGET", "float", 4.0, "Overall enrichment deadline in seconds (maximum 4).", "server-tools", minimum=0.1, default_source="design: 4 s overall enrichment deadline, stated maximum 4")
_add("YUNSHU_WEB_RESEARCH_PAGES", "int", 6, "Maximum origin pages per enrichment (capped at 6).", "server-tools", minimum=1, default_source="design: 6 origin pages per enrichment, stated cap 6")
_add("YUNSHU_WEB_RESEARCH_MODEL", "str", None, "Already-loaded local embedding model ID. Never loads a model; absent/unavailable uses BM25 only. Qwen3-Embedding-0.6B is recommended.", "server-tools", default_source="off: unset = BM25 only")
_add("YUNSHU_SEARXNG_URL", "str", None, "Base URL of a self-hosted SearXNG instance (JSON output enabled), e.g. http://127.0.0.1:8080. Optional only; built-in metasearch needs no SearXNG setup.", "server-tools", default_source="off: unset = SearXNG not used")
_add("YUNSHU_BRAVE_API_KEY", "str", None, "Brave Search API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_TAVILY_API_KEY", "str", None, "Tavily API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_EXA_API_KEY", "str", None, "Exa API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_WEB_SEARCH_RESULTS", "int", 5, "Results returned per web_search call.", "server-tools", minimum=1, default_source="design: keeps the result list short in the context; chosen, not measured")
_add("YUNSHU_WEB_SEARCH_CACHE_TTL", "int", 300, "Seconds an identical web_search query is answered from memory before the backend is asked again. 0 disables the cache (every call reaches the backend).", "server-tools", minimum=0, default_source="design: a repeated query in one task is not sent again; chosen, not measured")
_add("YUNSHU_WEB_FETCH", "bool", True, "Serve the server-side web_fetch tool (needs no provider). Off: web_fetch requests get an 'unavailable' error.", "server-tools", default_source="design: needs no provider; server-side web_fetch tool served by default")
_add("YUNSHU_WEB_FETCH_ALLOW_PRIVATE", "bool", False, "Let web_fetch reach private, loopback and link-local addresses. Off (default) blocks them (SSRF protection), including after redirects and DNS resolution.", "server-tools", default_source="design: SSRF protection: private/loopback/link-local blocked unless opted in")
_add("YUNSHU_WEB_FETCH_MAX_BYTES", "int", 2000000, "Largest response body web_fetch downloads.", "server-tools", minimum=1024, default_source="design: bounds one download; chosen, not measured")
_add("YUNSHU_WEB_FETCH_TIMEOUT", "float", 20.0, "Seconds web_fetch waits for a page.", "server-tools", minimum=1.0, default_source="design: a slow page ends the call; chosen, not measured")
_add("YUNSHU_WEB_FETCH_MAX_TEXT_CHARS", "int", 40000, "Extracted page text handed to the model is cut to this many characters (a request's max_content_tokens can lower it).", "server-tools", minimum=1000, default_source="design: keeps one page from filling the context; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION", "bool", False, "Serve the server-side code execution tools on this machine (Anthropic code_execution_*; OpenAI Responses code_interpreter and hosted shell; the OpenAI /v1/containers API) inside the Anthropic sandbox-runtime (srt, optional: `npm i @anthropic-ai/sandbox-runtime`, Node >= 22.12). Off: requests that declare them get a 400. On without srt: 503, never an unsandboxed run. The sandbox writes only inside a per-container directory, reads nothing of your home, and has no network unless YUNSHU_CODE_EXECUTION_NETWORK_ALLOW lists hosts.", "server-tools", host_access=True, default_source="off: off by default; requests declaring code tools get a 400")
_add("YUNSHU_CODE_EXECUTION_ROOT", "path", "~/.yunshu/sandbox", "Directory holding the code execution containers (one sub-directory each). Created with mode 0700.", "server-tools", default_source="platform: ~/.yunshu/ home-directory path convention, mode 0700")
_add("YUNSHU_CODE_EXECUTION_TIMEOUT", "float", 60.0, "Wall-clock seconds one code execution call may run before its process group is killed (execution_time_exceeded). Also the CPU-time limit. A Python cell waiting for the client's tool results does not count.", "server-tools", minimum=1.0, default_source="design: ends a runaway call; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION_MEMORY_MB", "int", 2048, "Resident memory a code execution call may use (whole process group, sampled every 100 ms); above it the call is killed. An OpenAI container's memory_limit can only lower it.", "server-tools", minimum=64, default_source="design: bounds one sandboxed call beside a loaded model; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION_NETWORK_ALLOW", "str", None, "Comma-separated hosts the sandbox may reach (`example.com`, `*.example.com`, `host:443`). Unset: no network at all, loopback included. Private address ranges stay blocked even for allowed names. An OpenAI container's network_policy can only narrow this list.", "server-tools", default_source="off: unset = no network at all (sandbox deny-by-default)")
_add("YUNSHU_CODE_EXECUTION_TTL_MIN", "float", 20.0, "Minutes a code execution container may sit unused before it and its files are deleted. An OpenAI container's expires_after.minutes can only shorten it.", "server-tools", minimum=1.0, default_source="design: frees an unused container and its files; chosen, not measured")
_add("YUNSHU_MCP_CONNECTOR", "bool", True, "Serve the MCP connector: Anthropic mcp_servers and OpenAI Responses {type: mcp} tools are executed by this server, which connects to the named MCP servers over streamable HTTP / SSE.", "server-tools", default_source="spec: serves Anthropic mcp_servers / OpenAI Responses mcp tools so spec requests work")
_add("YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE", "bool", False, "Let the MCP connector reach private, loopback and link-local MCP servers named in a request (Anthropic mcp_servers / Responses {type: mcp}). Off (default): only public addresses, so an inference caller cannot probe the LAN or this Mac. MCP servers you configure yourself (YUNSHU_MCP_SERVERS / YUNSHU_MCP_CONFIG) are unaffected.", "server-tools", default_source="design: SSRF protection: caller cannot probe LAN or this Mac")
_add("YUNSHU_MCP_CONNECTOR_TIMEOUT", "float", 30.0, "Seconds an MCP connector call (initialize, tools/list, tools/call) may take, DNS included.", "server-tools", minimum=1.0, default_source="design: a silent remote server does not hold the request; chosen, not measured")
_add("YUNSHU_MCP_CONNECTOR_MAX_BYTES", "int", 8 * 1024 * 1024, "Largest single reply (JSON body, or one SSE event) an MCP connector server may send, after decompression.", "server-tools", minimum=1024, default_source="design: bounds what a remote server can put in memory; chosen, not measured")
_add("YUNSHU_SERVER_TOOL_DEADLINE", "float", 300.0, "Wall-clock seconds one server-side tool call (web search / fetch, MCP connector, code execution, shell) may take in total, whatever its own timeouts do. Past it the call ends with a typed error (`unavailable`, or `execution_time_exceeded` for code tools) that the model reads, and the request carries on.", "server-tools", minimum=1.0, default_source="design: a hung tool ends and the request carries on; chosen, not measured")
_add("YUNSHU_SERVER_TOOL_MAX_ITERATIONS", "int", 8, "Most generate, run-tool, continue rounds one request may take. The round that reaches it runs without the server tools, so the model answers from what it gathered.", "server-tools", minimum=1, default_source="design: ends a tool loop that does not converge; chosen, not measured")
_add("YUNSHU_MODEL_ALIASES", "json", None, "Multi-model mode: map the model names agents ask for (claude-sonnet-4-5, opus, gpt-5) onto a served model, as a JSON object {pattern: served model id}; patterns are exact names, prefix* or * (first match wins; a real model name always wins). Single-model mode answers to every name already.", "server-tools", default_source="off: unset: single-model mode answers every name, no aliasing")

# ── observability ──────────────────────────────────────────────────────
_add("YUNSHU_LOG_LEVEL", "enum", "INFO", "Log level for Yunshu's loggers (third-party loggers stay at WARNING).", "observability", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default_source="design: INFO conventional logging level; third-party loggers kept at WARNING")
_add("YUNSHU_TELEMETRY", "enum", "off", "Unprivileged Apple power/GPU/temperature sampler (on/off); off by default (the 27B A/B showed a small, consistent follow-up TTFT cost when on); 1 Hz when on, restart required.", "observability", choices=("on", "off"), default_source="measured: off: 27B A/B showed small consistent follow-up TTFT cost when on (setting description)")
_add("YUNSHU_TELEMETRY_INTERVAL_S", "float", 1.0, "Host telemetry sampling interval in seconds (restart required).", "observability", minimum=0.1, default_source="design: 1 Hz sampling, matching the 1 s console history resolution")
_add("YUNSHU_AUDIT_LOG_FILE", "path", None, "Also write the audit log to this file.", "observability", default_source="off: unset: no extra audit file")
_add("YUNSHU_LOG_MAX_MB", "float", 50.0, "Service log (launchd): rotate the log file at this size in MiB; 0 turns size rotation off.", "observability", minimum=0.0, default_source="design: bounds service log disk use via size rotation")
_add("YUNSHU_LOG_ROTATE_HOURS", "float", 24.0, "Service log: also rotate when this many hours passed since the last rotation; 0 turns time rotation off.", "observability", minimum=0.0, default_source="design: daily rotation bounds service log age")
_add("YUNSHU_LOG_KEEP", "int", 7, "Service log: rotated (gzip, secrets redacted) files kept.", "observability", minimum=0, default_source="design: bounds rotated log count (7 = a week of daily files)")
_add("YUNSHU_LOG_RETENTION_DAYS", "float", 14.0, "Service log: delete rotated files older than this many days; 0 keeps them until YUNSHU_LOG_KEEP prunes them.", "observability", minimum=0.0, default_source="design: bounds rotated log age (2 x 7-day keep)")
_add("YUNSHU_REPLAY_TOKEN_IDS", "bool", False, "Include exact token_id in requested chat logprobs for local lossless replay verification. Off by default; never writes token IDs to the serve log.", "observability", default_source="off: off; only adds token_id to requested logprobs, never to serve log")
_add("YUNSHU_RESEARCH_ACTIVITY_FILE", "path", None, "Opt-in local gpuq pause handshake file. Configure the same file in gpuq serving.json activity_files. No request content is written. Requests wait for a fresh safe acknowledgement before inference; timeout returns 503.", "observability", default_source="off: unset: opt-in gpuq handshake disabled")
_add("YUNSHU_RESEARCH_PAUSE_TIMEOUT_S", "float", 2.0, "Maximum pre-admission wait for gpuq pause acknowledgement in seconds.", "observability", minimum=0.01, default_source="design: bounds pre-admission wait; timeout returns 503 (2 s value itself unmeasured)")
_add("YUNSHU_SERVE_LOG", "bool", False, "Write one numbers-only JSON line per finished generation request (timings, token counts, speculative acceptance, cache tier, concurrency, arm, build) to a local, size-capped, rotated file. Never prompts, outputs or token ids. Off by default; nothing leaves the machine.", "observability", default_source="off: off by default; nothing leaves the machine")
_add("YUNSHU_SERVE_LOG_DIR", "path", None, "Directory of the serve log. Unset: ~/.yunshu/logs.", "observability", default_source="platform: unset: ~/.yunshu/logs home-directory convention")
_add("YUNSHU_SERVE_LOG_MAX_MB", "float", 4.0, "Serve log: rotate at this size in MiB; with YUNSHU_SERVE_LOG_KEEP the directory is capped at max * (keep + 1).", "observability", minimum=0.01, default_source="design: size cap bounds disk: max * (keep + 1)")
_add("YUNSHU_SERVE_LOG_RETENTION_DAYS", "int", 30, "History API metadata retention window in days; 0 disables age filtering. File storage remains bounded by SERVE_LOG_MAX_MB and SERVE_LOG_KEEP.", "observability", minimum=0, default_source="design: bounds history metadata age; 30 days (value itself unmeasured)")
_add("YUNSHU_SERVE_LOG_KEEP", "int", 4, "Serve log: rotated files kept.", "observability", minimum=0, default_source="design: bounds rotated file count: disk capped at max * (keep + 1)")
_add("YUNSHU_CONSOLE", "bool", True, "`yunshu serve` also starts the console process (the web console, the docs, and the metrics history recorder) as a sibling on YUNSHU_CONSOLE_PORT. The console is its own light process that never loads MLX: it keeps running and recording while the engine restarts or crashes, and an engine fault cannot take it down. `--no-console` turns it off; `yunshu console` runs it on its own.", "console", default_source="design: crash-isolated light sibling process that never loads MLX; --no-console opts out")
_add("YUNSHU_CONSOLE_PORT", "int", 8100, "Port of the console process (the web console at /console/, its reverse proxy to the engine API, and the history endpoints). 8100 stays clear of the engine's 8000 and of the usual dev servers (3000, 5173, 8080, 8888).", "console", minimum=1, default_source="platform: 8100 chosen to avoid 8000 and common dev ports (3000, 5173, 8080, 8888)")
_add("YUNSHU_CONSOLE_HTTPS_PORT", "int", None, "Port on which the console answers in HTTPS as well, with a certificate it makes itself. Browsers give the microphone, the camera and notifications of a page opened from another device only to HTTPS. Unset: the port after YUNSHU_CONSOLE_PORT when the console listens beyond this Mac, none otherwise; 0: off.", "console", minimum=0, default_source="platform: browsers' secure-context rule; the next port is free of the engine's")
_add("YUNSHU_CONSOLE_HOST", "str", None, "Bind host of the console process. Unset: the engine's own host for the sibling, 127.0.0.1 for a standalone `yunshu console`; 0.0.0.0 serves the local network too.", "console", default_source="off: unset: engine host for sibling, 127.0.0.1 standalone (loopback-safe)")
_add("YUNSHU_CONSOLE_ENGINE", "str", None, "Engine URL the console process watches and proxies to. Unset: the engine that started it, else http://127.0.0.1:8000. Point it at a LAN or remote engine to watch that one. `auto` follows whichever local engine is running (see YUNSHU_CONSOLE_DISCOVER_PORTS).", "console", default_source="off: unset: engine that started it, else http://127.0.0.1:8000")
_add("YUNSHU_CONSOLE_DISCOVER_PORTS", "str", "all", "Where the console looks for Yunshu engines with `--engine auto` (or YUNSHU_CONSOLE_ENGINE=auto). `all` (default): every TCP port listening on this Mac (read in-process, refreshed every 10 s), minus console processes; one engine reached through a proxy port is listed once. Or comma-separated ports and ranges on 127.0.0.1, e.g. `8000,18990-18999`. A port counts only when its /health answers like a Yunshu engine; a port that answered as something else is re-probed after 60 s. The console keeps the engine it follows while that one is healthy, then follows the most recently started one; pin one in the status island.", "console", default_source="design: all local listening ports, health-probed so only real Yunshu engines count")
_add("YUNSHU_CONSOLE_DISCOVER_S", "float", 2.0, "Seconds between the console's engine discovery probes in `--engine auto` mode (short-timeout GET /health on each candidate, asynchronous).", "console", minimum=0.5, default_source="design: an engine that starts shows up within a few seconds; chosen, not measured")
_add("YUNSHU_HOME", "path", None, "State directory: API keys, console tokens, stored conversations, files and logs. Environment only (not the config file or the console). A second instance with its own value leaves the first one's state alone.", "server", host_access=True, default_source="platform: ~/.yunshu")
_add("YUNSHU_OPEN_LAN_TOOLS", "bool", False, "With no token and no API key (open mode): let callers from other machines use paid web search, code execution and MCP servers. Off: those are for this Mac only.", "auth", host_access=True, default_source="off: off by default (they spend money or act from this Mac)")
_add("YUNSHU_AGENT_FROM_LAN", "bool", False, "Let a caller on another machine drive the console's coding agent with the admin token or an admin-scope key. Off: the agent answers only this Mac (the agent edits files and runs shell commands here).", "console", host_access=True, default_source="off: off by default (the agent acts on this Mac)")
_add("YUNSHU_AGENT_ROOTS", "list", ("~/Projects",), "Directories the console's embedded coding agent may work in, comma-separated. An agent is started in a project inside one of them (symlinks and `..` are resolved before the check). This is where it starts, not a wall around it: the agent is a program of your user, can read other files without asking, and a command you allow can change anything you can. Listing a directory here lets any console user with the admin scope start an agent in it. Directories that do not exist are ignored; with none left the agent refuses to start.", "console", sensitive=True, default_source="design: the home Projects folder; the operator lists the directories an agent may work in")
_add("YUNSHU_CONSOLE_ENGINE_TOKEN", "str", None, "Bearer token the console process uses to read the engine while it records history. Unset: YUNSHU_AUTH_TOKEN, then the secret in ~/.yunshu/console-engine-token (0600; `yunshu service install` writes it as an admin-scope key named `console` when the engine has API keys). The browser's own token is passed through to the engine unchanged.", "console", secret=True, default_source="off: unset: falls back to YUNSHU_AUTH_TOKEN")
_add("YUNSHU_CONSOLE_DRAIN_TIMEOUT", "float", 5.0, "Seconds the console process lets open proxied streams finish after SIGTERM / Ctrl-C; then it cancels them and exits. 0 cancels at once. Without a bound uvicorn waits for open streams until launchd kills the job.", "console", minimum=0.0, default_source="design: bounded so a restart is prompt; shorter than the engine's 30 s drain because the console only relays")
_add("YUNSHU_CONSOLE_PAUSE_FILE", "path", None, "Path of a JSON pause file `{\"pause\": true, \"until\": <epoch or null>, \"reason\": \"...\"}`. While it exists and is not stale (past `until`, or older than 2 h when `until` is null) the console process sends no request to any engine (no status polling, no discovery probes) so a timing A/B is not perturbed by an asymmetric monitor; the proxy still forwards user-initiated requests and the status island shows the reason. gpuq writes `$GPUQ_DIR/console-pause.json` while a timing (--quiet or `-speed`) job runs.", "console", default_source="off: unset: no pause file, console never silenced")
_add("YUNSHU_DOCS_ASK_MAX_QUESTION", "int", 2000, "Maximum characters in a console documentation question or each history message. Ask AI uses only the attached engine's already loaded text model and caller credentials.", "console", minimum=1, default_source="design: input size bound for Ask AI; 2000-char value unmeasured")
_add("YUNSHU_DOCS_ASK_MAX_HISTORY", "int", 8, "Maximum prior user/assistant messages accepted by console Ask AI. Recent messages are additionally trimmed to the model context budget.", "console", minimum=0, default_source="design: bounds prompt size; also trimmed to model context budget")
_add("YUNSHU_DOCS_ASK_MAX_TOKENS", "int", 1024, "Maximum generated tokens for console Ask AI, additionally capped to a quarter of the attached model context. Documentation retrieval is local BM25; no model is loaded implicitly. Measurement pause blocks Ask AI.", "console", minimum=1, default_source="design: bounded output, capped to a quarter of the model context")
_add("YUNSHU_CONSOLE_POLL_S", "float", 1.0, "Seconds between the console process's reads of the engine (status and finished requests, the same cheap endpoints the console page uses). 1 s gives the 1 s history resolution.", "console", minimum=0.25, default_source="design: 1 s read interval gives the 1 s history resolution")
_add("YUNSHU_CONSOLE_HISTORY", "bool", True, "Record the metrics history (1 s for 1 h, 10 s for 24 h, 1 min for the retention) and the request log (metadata only, never prompts or outputs) to ~/.yunshu/console-history.sqlite, with engine outages kept as explicit gaps and events. Off keeps the console live-only.", "console", default_source="design: history recording on by default; metadata only, never prompts or outputs")
_add("YUNSHU_CONSOLE_DB", "path", None, "Where the console process keeps its history (SQLite, WAL). Unset: ~/.yunshu/console-history.sqlite.", "console", default_source="platform: unset: ~/.yunshu/console-history.sqlite home-directory convention")
_add("YUNSHU_VERIFY_RESULTS", "path", None, "Directory of the verification result store (`yunshu-verify` writes it; the console's QA page reads it through its QA routes). Unset: those routes answer 404 and say so. The same variable moves the store the `yunshu-verify` command writes to.", "console", default_source="off: unset: QA routes answer 404")
_add("YUNSHU_VERIFY_GOLDEN", "path", None, "Directory of the recorded golden outputs the verification quality cells compare against (per checkpoint). Unset: `golden` inside the verification result store.", "console", default_source="off: unset: golden dir inside the verification result store")
_add("YUNSHU_CONSOLE_RETENTION_DAYS", "float", 30.0, "Days the console keeps 1-minute history rows, the request log and the engine events.", "console", minimum=1.0, default_source="design: bounds history size/age; 30 days value unmeasured")
_add("YUNSHU_CONSOLE_DB_MAX_MB", "float", 64.0, "Size cap of the console history file in MiB: when exceeded, the oldest request rows and then the oldest 1-minute rows are dropped.", "console", minimum=1.0, default_source="design: size cap on history file, oldest rows dropped first")
_add("YUNSHU_HISTORY_INTERVAL_S", "float", 5.0, "Console history: seconds between samples of the in-memory ring behind GET /v1/yunshu/history (throughput, request counts, memory, TTFT percentiles); 0 turns the sampler off. The ring is fixed-size and never grows: 12 columns, 4 bytes each (timestamp 8), per slot.", "observability", minimum=0.0, default_source="design: 5 s sample; fixed-size ring, memory bounded (about 0.4 MiB)")
_add("YUNSHU_HISTORY_HOURS", "float", 12.0, "Console history: hours the history ring keeps (capacity = hours * 3600 / YUNSHU_HISTORY_INTERVAL_S slots, preallocated; 12 h at 5 s is 8,640 slots, about 0.4 MiB).", "observability", minimum=0.0, default_source="design: 12 h ring, preallocated 8,640 slots, about 0.4 MiB")
_add("YUNSHU_ARM", "str", None, "Label recorded in the serve log for the configuration arm this server runs (for offline A/B analysis); it changes no behaviour.", "observability", default_source="off: unset: label only, changes no behaviour")

# ── CLI ────────────────────────────────────────────────────────────────
_add("YUNSHU_GATEWAY_URL", "str", "http://localhost:8000", "Server URL used by the yunshu CLI client commands.", "cli", default_source="platform: http://localhost:8000 matches engine default port")
_add("YUNSHU_API_KEY", "str", None, "Client side: the Bearer key the yunshu CLI sends to the server (`yunshu statusline`) and passes to the coding agents `yunshu launch` starts (Codex reads it as its provider key). The server never reads it; set YUNSHU_AUTH_TOKEN there.", "cli", secret=True, default_source="off: unset: client sends no key")
_add("YUNSHU_HF_ENDPOINT", "str", None, "Hugging Face Hub endpoint for `yunshu serve` (exported as HF_ENDPOINT).", "cli", default_source="off: unset: Hugging Face default endpoint")

# fmt: on

# ── when a change applies ──────────────────────────────────────────────
# Classified from each setting's read sites (the strictest site wins):
#   live    re-read on every use (per request / call), or rebuilt when it
#           changes; a changed value applies now.
#   reload  read when an engine, runner or connection is built; applies on the
#           next model load.
#   restart read once at process start (create_app, lifespan, serve, module
#           import); applies after a restart.
# A new setting must be added here (import fails otherwise; unit-tested).
APPLIES_CLASSES = ("live", "reload", "restart")
_LIVE = frozenset(
    {
        "YUNSHU_AGENT_FROM_LAN",
        "YUNSHU_BEHIND_PROXY",
        "YUNSHU_OPEN_LAN_TOOLS",
        "YUNSHU_AGENT_ROOTS",
        "YUNSHU_APC_DISK_PREFETCH",
        "YUNSHU_RESPONSES_STORE_MAX_BYTES",
        "YUNSHU_VIDEO_FPS",
        "YUNSHU_VIDEO_MAX_FRAMES",
        "YUNSHU_VIDEO_DECODE_MB",
        "YUNSHU_BG_STREAM_MAX_FRAMES",
        "YUNSHU_STREAM_STALL_S",
        "YUNSHU_BG_STREAMS_MAX_LIVE",
        "YUNSHU_NEXT_TURN_DELAY_S",
        "YUNSHU_DEBUG_TREE_PROFILE",
        "YUNSHU_AUTH_TOKEN",
        "YUNSHU_AUTH_DISABLED",
        "YUNSHU_ADMIN_WRITE_EXEC_SETTINGS",
        "YUNSHU_ACTOR_IDENTITY",
        "YUNSHU_CORS_ORIGINS",
        "YUNSHU_VERIFY_RESULTS",
        "YUNSHU_VERIFY_GOLDEN",
        "YUNSHU_ALLOWED_HOSTS",
        "YUNSHU_HF_CACHE_MODELS",
        "YUNSHU_BACKGROUND_LINGER_S",
        "YUNSHU_QUEUE_LIMIT",
        "YUNSHU_MEMORY_PRESSURE_REJECT",
        "YUNSHU_MAX_PREFILL_TOKENS",
        "YUNSHU_ORPHAN_GRACE_SECONDS",
        "YUNSHU_ORPHAN_MAX",
        "YUNSHU_WS_MAX_INFLIGHT",
        "YUNSHU_WS_PING_INTERVAL",
        "YUNSHU_WS_SEND_QUEUE",
        "YUNSHU_PROGRESS_INTERVAL_S",
        "YUNSHU_BATCH_MAX_ITEMS",
        "YUNSHU_BATCH_TIMEOUT",
        "YUNSHU_ALLOW_LOCAL_FILES",
        "YUNSHU_TTS_CACHE_DIR",
        "YUNSHU_MEDIA_DIR",
        "YUNSHU_FILES_DIR",
        "YUNSHU_FILES_MAX_BYTES",
        "YUNSHU_FILES_TTL_DAYS",
        "YUNSHU_FILES_MAX_TOTAL_BYTES",
        "YUNSHU_CONVERSATIONS_DIR",
        "YUNSHU_CONVERSATION_MAX_ITEMS",
        "YUNSHU_COMPACT_MAX_TOKENS",
        "YUNSHU_DEBUG_STREAM_CAPTURE",
        "YUNSHU_CACHE_RESERVE_PCT",
        "YUNSHU_CACHE_RESERVE_GB",
        "YUNSHU_CACHE_STALE_DAYS",
        "YUNSHU_MEDIA_MAX_IMAGE_BYTES",
        "YUNSHU_IMAGE_METADATA",
        "YUNSHU_MEDIA_INSECURE_SSL",
        "YUNSHU_JUMP_FORWARD",
        "YUNSHU_JSON_SCHEMA_ENGINE",
        "YUNSHU_GRAMMAR_PREWARM",
        "YUNSHU_OMNI_PERSONA",
        "YUNSHU_REALTIME_SILENCE_MS",
        "YUNSHU_REALTIME_BARGE_IN_MS",
        "YUNSHU_REALTIME_VAD_THRESHOLD",
        "YUNSHU_REALTIME_PREFIX_PADDING_MS",
        "YUNSHU_REALTIME_VAD",
        "YUNSHU_REALTIME_VAD_MODEL",
        "YUNSHU_REALTIME_TURN_MODEL",
        "YUNSHU_REALTIME_TURN_SESSIONS",
        "YUNSHU_REALTIME_AUDIO_INPUT",
        "YUNSHU_TTS_STREAM_INTERVAL",
        "YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES",
        "YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS",
        "YUNSHU_AUX_SLICE_MS",
        "YUNSHU_WEB_SEARCH_PROVIDER",
        "YUNSHU_WEB_SEARCH_DISABLED",
        "YUNSHU_WEB_DDG",
        "YUNSHU_SEARXNG_URL",
        "YUNSHU_BRAVE_API_KEY",
        "YUNSHU_TAVILY_API_KEY",
        "YUNSHU_EXA_API_KEY",
        "YUNSHU_WEB_SEARCH_RESULTS",
        "YUNSHU_WEB_SEARCH_CACHE_TTL",
        "YUNSHU_WEB_FETCH",
        "YUNSHU_WEB_FETCH_ALLOW_PRIVATE",
        "YUNSHU_WEB_FETCH_MAX_BYTES",
        "YUNSHU_WEB_FETCH_TIMEOUT",
        "YUNSHU_WEB_FETCH_MAX_TEXT_CHARS",
        "YUNSHU_CODE_EXECUTION",
        "YUNSHU_CODE_EXECUTION_ROOT",
        "YUNSHU_CODE_EXECUTION_TIMEOUT",
        "YUNSHU_CODE_EXECUTION_MEMORY_MB",
        "YUNSHU_CODE_EXECUTION_NETWORK_ALLOW",
        "YUNSHU_CODE_EXECUTION_TTL_MIN",
        "YUNSHU_MCP_CONNECTOR",
        "YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE",
        "YUNSHU_MCP_CONNECTOR_TIMEOUT",
        "YUNSHU_MCP_CONNECTOR_MAX_BYTES",
        "YUNSHU_SERVER_TOOL_DEADLINE",
        "YUNSHU_SERVER_TOOL_MAX_ITERATIONS",
        "YUNSHU_MODEL_ALIASES",
        "YUNSHU_LOG_MAX_MB",
        "YUNSHU_LOG_ROTATE_HOURS",
        "YUNSHU_LOG_KEEP",
        "YUNSHU_LOG_RETENTION_DAYS",
        "YUNSHU_REPLAY_TOKEN_IDS",
        "YUNSHU_RESEARCH_ACTIVITY_FILE",
        "YUNSHU_RESEARCH_PAUSE_TIMEOUT_S",
        "YUNSHU_SERVE_LOG",
        "YUNSHU_SERVE_LOG_DIR",
        "YUNSHU_SERVE_LOG_MAX_MB",
        "YUNSHU_SERVE_LOG_KEEP",
        "YUNSHU_SERVE_LOG_RETENTION_DAYS",
        "YUNSHU_ARM",
        "YUNSHU_GATEWAY_URL",
        "YUNSHU_API_KEY",
    }
)
_RELOAD = frozenset(
    {
        "YUNSHU_IMAGE_QUANTIZE",
        "YUNSHU_AUX_PLACEMENT",
        "YUNSHU_MEMORY_ADMISSION",
        "YUNSHU_MEMORY_RESERVE_GB",
        "YUNSHU_SDPA_CHUNK",
        "YUNSHU_ESTREAM_RESIDENT",
        "YUNSHU_ESTREAM_CONTEXT_TOKENS",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE",
        "YUNSHU_ESTREAM_PRUNE_MODE",
        "YUNSHU_ESTREAM_PRUNE_CRITERION",
        "YUNSHU_GC_POLICY",
        "YUNSHU_NEXT_TURN_PREFILL",
        "YUNSHU_PLE_READ_THREADS",
        "YUNSHU_PLE_ROW_CACHE",
        "YUNSHU_PLE_STORAGE",
        "YUNSHU_PLE_ROWS_DIR",
        "YUNSHU_GIL_SWITCH_MS",
        "YUNSHU_MAX_LORAS",
        "YUNSHU_TRUST_REMOTE_CODE",
        "YUNSHU_WARM_PROMPTS",
        "YUNSHU_DECODE_TAIL_SHARE",
        "YUNSHU_DEFAULT_MAX_TOKENS",
        "YUNSHU_SAMPLING_DEFAULTS",
        "YUNSHU_APC_MEMORY_GB",
        "YUNSHU_APC_CONVERSATION_IDLE_S",
        "YUNSHU_APC_RESERVE_GB",
        "YUNSHU_APC_DISK",
        "YUNSHU_APC_DISK_DIR",
        "YUNSHU_APC_PERSIST",
        "YUNSHU_KV_PRECISION",
        "YUNSHU_DECODE_ATTN_QUANT",
        "YUNSHU_YARN_FACTOR",
        "YUNSHU_BF16_ACTIVATIONS",
        "YUNSHU_APC_DISK_GB",
        "YUNSHU_APC_DISK_CHUNKS",
        "YUNSHU_PREFILL_MATMUL",
        "YUNSHU_PREFILL_BUFFER_CACHE_GB",
        "YUNSHU_VISION_CACHE_GB",
        "YUNSHU_PREFILL_GDN",
        "YUNSHU_PREFILL_ATTENTION",
        "YUNSHU_APC_DISK_TIERS",
        "YUNSHU_APC_DISK_ENCODING",
        "YUNSHU_APC_WARM",
        "YUNSHU_APC_WARM_SHARE",
        "YUNSHU_MTP",
        "YUNSHU_DRAFT",
        "YUNSHU_SPEC_CALIBRATE",
        "YUNSHU_MTP_BLOCK_SIZE",
        "YUNSHU_SPEC_COPY_ROWS",
        "YUNSHU_DRAFT_BITS",
        "YUNSHU_DFLASH_POSITIONS",
        "YUNSHU_SPEC_TREE",
        "YUNSHU_NGRAM_DEFAULT",
        "YUNSHU_GEMMA4_ASSISTANT",
        "YUNSHU_QUANT_MODE",
        "YUNSHU_QUANT_CONFIG",
        "YUNSHU_QSA_SPARSE_PREFILL",
        "YUNSHU_QSA_ZEN_SELECT",
        "YUNSHU_QSA_SCORE_BUDGET_MB",
        "YUNSHU_QWEN4_OMLX_DECODE",
        "YUNSHU_APC_REFERENCE_MIN_GB",
        "YUNSHU_DRAFT_MODEL",
        "YUNSHU_OMNI_THINKER_MAX",
    }
)
_RESTART = frozenset(
    {
        "YUNSHU_HOME",
        "YUNSHU_MLX_MAX_OPS_PER_BUFFER",
        "YUNSHU_MLX_MAX_MB_PER_BUFFER",
        "YUNSHU_MLX_INT8_QMM",
        "YUNSHU_ANE_FFN_SPLIT",
        "YUNSHU_GENERIC_HEAD",
        "YUNSHU_ANE_FFN_SHARE",
        "YUNSHU_ANE_FFN_MIN_ROWS",
        "YUNSHU_ANE_FFN_CACHE",
        "YUNSHU_ANE_FFN_TRACE",
        "YUNSHU_APC_DRAFT_WINDOW_GB",
        "YUNSHU_MODEL",
        "YUNSHU_MULTI_MODEL",
        "YUNSHU_MODELS_DIR",
        "YUNSHU_MODEL_TTL_SECONDS",
        "YUNSHU_CONFIG",
        "YUNSHU_STARTUP_TIMEOUT",
        "YUNSHU_DRAIN_TIMEOUT",
        "YUNSHU_KEEP_ALIVE_TIMEOUT",
        "YUNSHU_REPEAT_STOP_TOKENS",
        "YUNSHU_CHINESE_ENGLISH_PENALTY",
        "YUNSHU_PREVENT_SLEEP",
        "YUNSHU_UDS",
        "YUNSHU_MAX_REQUEST_SIZE",
        "YUNSHU_SLOW_REQUEST_THRESHOLD",
        "YUNSHU_RESPONSE_CACHE",
        "YUNSHU_OBSERVE",
        "YUNSHU_DEBUG_ROUTES",
        "YUNSHU_RATE_LIMIT_RPM",
        "YUNSHU_TRUSTED_PROXIES",
        "YUNSHU_FOOTPRINT_SAMPLE_MS",
        "YUNSHU_MAX_MEMORY_GB",
        "YUNSHU_REALTIME_OMNI",
        "YUNSHU_OMNI_MODEL",
        "YUNSHU_OMNI_PRELOAD",
        "YUNSHU_MCP_CONFIG",
        "YUNSHU_MCP_SERVERS",
        "YUNSHU_LOG_LEVEL",
        "YUNSHU_AUDIT_LOG_FILE",
        "YUNSHU_HISTORY_INTERVAL_S",
        "YUNSHU_HISTORY_HOURS",
        "YUNSHU_ICON_LOOKUP",
        "YUNSHU_HUB_LOOKUP",
        "YUNSHU_CONSOLE",
        "YUNSHU_CONSOLE_PORT",
        "YUNSHU_CONSOLE_HTTPS_PORT",
        "YUNSHU_HOST",
        "YUNSHU_CONSOLE_HOST",
        "YUNSHU_CONSOLE_ENGINE",
        "YUNSHU_CONSOLE_ENGINE_TOKEN",
        "YUNSHU_CONSOLE_DISCOVER_PORTS",
        "YUNSHU_CONSOLE_DISCOVER_S",
        "YUNSHU_CONSOLE_POLL_S",
        "YUNSHU_DOCS_ASK_MAX_QUESTION",
        "YUNSHU_DOCS_ASK_MAX_HISTORY",
        "YUNSHU_DOCS_ASK_MAX_TOKENS",
        "YUNSHU_CONSOLE_DRAIN_TIMEOUT",
        "YUNSHU_CONSOLE_PAUSE_FILE",
        "YUNSHU_CONSOLE_HISTORY",
        "YUNSHU_CONSOLE_DB",
        "YUNSHU_CONSOLE_RETENTION_DAYS",
        "YUNSHU_CONSOLE_DB_MAX_MB",
        "YUNSHU_TELEMETRY",
        "YUNSHU_TELEMETRY_INTERVAL_S",
        "YUNSHU_HF_ENDPOINT",
        "YUNSHU_EVALS_DIR",
        "YUNSHU_CHAT_COMPLETIONS_DIR",
        "YUNSHU_CHAT_COMPLETIONS_MAX",
        "YUNSHU_MEDIA_MAX_VIDEO_BYTES",
        "YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT",
        "YUNSHU_WEB_SEARCH_HEALTH_FILE",
        "YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT",
        "YUNSHU_WEB_MWMBL",
        "YUNSHU_WEB_KEYLESS",
        "YUNSHU_MOJEEK_API_KEY",
        "YUNSHU_MARGINALIA_API_KEY",
        "YUNSHU_SERPER_API_KEY",
        "YUNSHU_PERPLEXITY_API_KEY",
        "YUNSHU_WEB_RESEARCH",
        "YUNSHU_WEB_RENDER",
        "YUNSHU_WEB_RESEARCH_BUDGET",
        "YUNSHU_WEB_RESEARCH_PAGES",
        "YUNSHU_WEB_RESEARCH_MODEL",
    }
)


def _classify() -> None:
    from dataclasses import replace

    for cls, group in (("live", _LIVE), ("reload", _RELOAD), ("restart", _RESTART)):
        for name in group:
            REGISTRY[name] = replace(REGISTRY[name], applies=cls)
    missing = [n for n, s in REGISTRY.items() if not s.applies]
    if missing:
        raise RuntimeError(f"settings without an applies class: {missing}")


_classify()

# ── resolution ─────────────────────────────────────────────────────────

_overrides: dict[str, str] = {}
_file_values: dict[str, str] | None = None
_file_path_loaded: tuple[str | None, int | None] | None = None
# The config file is re-stat'ed at most every _FILE_RECHECK_S (hot paths call get() per row per
# step); in-process writers invalidate at once, and changed YUNSHU_CONFIG inputs recheck at once.
_FILE_RECHECK_S = 0.5
_file_checked: tuple[float, tuple] | None = (
    None  # (time of the last stat, explicit config inputs)
)
_now = time.monotonic  # tests patch this to age the cache


class ConfigFileError(ValueError):
    """The config file cannot be read or is not TOML; the message names the file and what to do."""


def _setting(name: str) -> Setting:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"{name} is not a registered Yunshu setting") from None


def _to_text(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value)
    return str(value)


def set_override(name: str, value: Any) -> None:
    """Highest-precedence value (CLI flags, ``--set``)."""
    _setting(name)
    if name in ENV_ONLY:
        raise SettingError(ENV_ONLY[name])
    _overrides[name] = _to_text(value)
    _invalidate_file_cache()


def clear_overrides() -> None:
    _overrides.clear()
    _invalidate_file_cache()


def _invalidate_file_cache() -> None:
    global _file_checked
    _file_checked = None


# read from the environment only: the state directory decides which config file and key file are read, so a
# value inside it (or written by the console) would split the state, and a server would start with no keys
ENV_ONLY = {
    "YUNSHU_HOME": "YUNSHU_HOME is read from the environment only (export it for the server, or before the "
    "service is installed); a config file or the console cannot set it",
}


def state_dir() -> Path:
    """The state directory: ``YUNSHU_HOME`` of the environment, else ``~/.yunshu``."""
    configured = os.environ.get("YUNSHU_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".yunshu"


def user_config_path() -> Path:
    """The per-user config file (``yunshu config set`` writes it)."""
    return state_dir() / "config.toml"


def _config_path() -> str | None:
    if "YUNSHU_CONFIG" in _overrides:
        return _overrides["YUNSHU_CONFIG"] or None
    explicit = os.environ.get("YUNSHU_CONFIG")
    if explicit:
        return explicit
    user = user_config_path()
    return str(user) if user.is_file() else None


def _normalize_key(key: str) -> str:
    key = key.strip().upper().replace("-", "_")
    return key if key.startswith("YUNSHU_") else f"YUNSHU_{key}"


def load_config_file(path: str | os.PathLike | None) -> dict[str, str]:
    """Parse a TOML config into ``{YUNSHU_NAME: text}``.

    Keys may be full names (``YUNSHU_MTP``) or short ones (``mtp``); tables only
    group entries (their names are ignored).
    """
    if not path:
        return {}
    data = tomllib.loads(Path(path).expanduser().read_text())
    flat: dict[str, str] = {}

    def walk(table: Mapping[str, Any]) -> None:
        for key, value in table.items():
            if isinstance(value, Mapping):
                walk(value)
            else:
                flat[_normalize_key(key)] = _to_text(value)

    walk(data)
    for name in ENV_ONLY.keys() & flat.keys():
        logger.warning("%s: %s is ignored. %s", path, name, ENV_ONLY[name])
        del flat[name]
    return flat


def _file() -> dict[str, str]:
    global _file_values, _file_path_loaded, _file_checked
    # everything that decides which file is read: a change rechecks at once
    inputs = (
        _overrides.get("YUNSHU_CONFIG"),
        os.environ.get("YUNSHU_CONFIG"),
        os.environ.get("HOME"),
        os.environ.get("YUNSHU_HOME"),
        user_config_path,
    )
    now = _now()
    if (
        _file_values is not None
        and _file_checked is not None
        and _file_checked[1] == inputs
        and now - _file_checked[0] < _FILE_RECHECK_S
    ):
        return _file_values
    same_inputs = _file_checked is not None and _file_checked[1] == inputs
    _file_checked = (now, inputs)
    path = _config_path()
    try:
        key = (path, Path(path).expanduser().stat().st_mtime_ns) if path else None
    except OSError:
        key = (path, None)
    if key != _file_path_loaded or _file_values is None:
        try:
            values = load_config_file(path) if path else {}
        except (OSError, ValueError) as exc:  # TOMLDecodeError is a ValueError
            message = f"Cannot read {path}: {exc}. Fix the file, then try again."
            if _file_values is None or not same_inputs:
                _file_checked = None  # never answer from another file's values
                raise ConfigFileError(message) from exc
            # a running server whose file is being edited keeps the values it has
            logger.error("%s The settings read before stay in use.", message)
            values = _file_values
        _file_values = values
        _file_path_loaded = key
    return _file_values


def active_config_path() -> Path:
    """The file a write lands in: the config file in use (``--config`` /
    ``YUNSHU_CONFIG``), else the user file."""
    path = _config_path()
    return Path(path).expanduser() if path else user_config_path()


def _list_items(text: str) -> tuple[str, ...]:
    """A list setting's items: comma-separated, or a JSON array of strings. Before 12-22 the console saved
    the JSON text of a list unchanged (``["a","b"]``), which the comma split read as ``["a"`` and ``"b"]``."""
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
        except ValueError:
            items = None
        if isinstance(items, list) and all(isinstance(i, str) for i in items):
            return tuple(i.strip() for i in items if i.strip())
    return tuple(p.strip() for p in stripped.split(",") if p.strip())


def check_list_write(name: str, text: str) -> None:
    """Refuse to store list items that carry quoting or half a bracket: they are a mistyped JSON list, not a
    host, path or address (``[::1]`` is whole and allowed)."""
    if _setting(name).type != "list":
        return
    for item in (p.strip() for p in text.split(",")):
        if '"' in item or item.count("[") != item.count("]"):
            raise SettingError(
                f"{name}: {item!r} is not a list item. Separate items with commas, without brackets or quotes."
            )


def write_config_values(
    changes: Mapping[str, Any | None], path: Path | None = None
) -> Path:
    """Set (``None`` removes) several settings in a TOML config file in one
    write, validating every value against the registry first (nothing is
    written when one is bad). Entries are written flat."""
    target = Path(path).expanduser() if path else user_config_path()
    values = load_config_file(target) if target.is_file() else {}
    for name, value in changes.items():
        s = _setting(name)
        if value is not None and s.name in ENV_ONLY:
            raise SettingError(ENV_ONLY[s.name])
        if value is None:
            values.pop(name, None)
        else:
            text = _to_text(value)
            check_list_write(s.name, text)
            _parse(s, text)  # raises SettingError on a bad value
            values[name] = text
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Yunshu settings (`yunshu config set KEY VALUE`); listed on the Configuration page of the documents in the console"
    ]
    lines += [f"{k} = {json.dumps(v)}" for k, v in sorted(values.items())]
    # Atomic replacement keeps credentials owner-readable even with a permissive umask
    # or a previously world-readable config. mkstemp creates mode 0600.
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write("\n".join(lines) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)
    _invalidate_file_cache()
    return target


def write_config_value(name: str, value: Any | None, path: Path | None = None) -> Path:
    """Set (or with ``value=None`` remove) one setting in a TOML config file,
    validating it against the registry first."""
    return write_config_values({name: value}, path)


def _observe_values() -> dict[str, str]:
    base = str(state_dir() / "logs")
    return {
        "YUNSHU_DEBUG_ROUTES": "1",
        "YUNSHU_TELEMETRY": "on",
        "YUNSHU_SERVE_LOG": "1",
        "YUNSHU_AUDIT_LOG_FILE": os.path.join(base, "audit.log"),
        "YUNSHU_REPLAY_TOKEN_IDS": "1",
    }


OBSERVE_SETTINGS = (
    "YUNSHU_DEBUG_ROUTES",
    "YUNSHU_TELEMETRY",
    "YUNSHU_SERVE_LOG",
    "YUNSHU_AUDIT_LOG_FILE",
    "YUNSHU_REPLAY_TOKEN_IDS",
)


def raw(name: str) -> tuple[str | None, str]:
    """``(text, source)`` for a setting; source is cli / env / file / observe / default.

    ``observe`` is the value ``YUNSHU_OBSERVE`` gives an observability setting
    nobody set explicitly (one place, so every reader sees the same value).
    """
    text, source = _raw(name)
    if source == "default" and name in OBSERVE_SETTINGS:
        obs_text, _ = _raw("YUNSHU_OBSERVE")
        if obs_text is not None and obs_text.strip().lower() in _TRUE:
            return _observe_values()[name], "observe"
    return text, source


def _raw(name: str) -> tuple[str | None, str]:
    s = _setting(name)
    if name in _overrides:
        return _overrides[name], "cli"
    env = os.environ.get(name)
    if env is not None and (env.strip() != "" or s.empty_is_value):
        return env, "env"
    file_value = _file().get(name)
    if file_value is not None:
        return file_value, "file"
    return None, "default"


def _parse(s: Setting, text: str) -> Any:
    value = text.strip()
    try:
        if s.type == "bool":
            low = value.lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            raise ValueError("expected 1/true/yes/on or 0/false/no/off")
        if s.type == "int":
            out: Any = int(value)
        elif s.type == "float":
            out = float(value)
            if not math.isfinite(out):
                raise ValueError("expected a finite number")
        elif s.type == "gb":
            # GiB with an optional "GB" suffix; "disabled" = 0 (no limit).
            if value.lower() == "disabled":
                return 0.0
            out = float(value.upper().removesuffix("GB").strip())
            if not math.isfinite(out) or out <= 0:
                raise ValueError("expected a positive size in GB or 'disabled'")
        elif s.type == "enum":
            # Choices are lower-case except the log level, which is upper-case.
            out = (
                value.upper() if s.choices and s.choices[0].isupper() else value.lower()
            )
            if out not in s.choices:
                raise ValueError(
                    f"expected one of {', '.join(repr(c) for c in s.choices)}"
                )
            return out
        elif s.type == "list":
            return _list_items(value)
        elif s.type == "json":
            return json.loads(value)
        elif s.type == "path":
            return os.path.expanduser(value)
        else:
            return text if s.empty_is_value else value
    except (ValueError, json.JSONDecodeError) as exc:
        raise SettingError(f"{s.name}={text!r}: {exc}") from None
    if s.minimum is not None and out < s.minimum:
        raise SettingError(f"{s.name}={text!r}: must be >= {s.minimum:g}")
    return out


def get(name: str) -> Any:
    """Typed value of a setting (its registry default when unset)."""
    text, _ = raw(name)
    s = REGISTRY[name]
    if text is None:
        if s.type == "path" and isinstance(s.default, str):
            # defaults under "~/.yunshu" follow the state directory (``YUNSHU_HOME``); other "~/..." defaults name
            # the user's home, never a directory called "~".
            if s.default.startswith("~/.yunshu/"):
                return str(state_dir() / s.default.removeprefix("~/.yunshu/"))
            return os.path.expanduser(s.default)
        return s.default
    return _parse(s, text)


def get_bool(name: str) -> bool:
    return bool(get(name))


def get_int(name: str) -> int | None:
    return get(name)


def get_float(name: str) -> float | None:
    return get(name)


def get_str(name: str) -> str | None:
    return get(name)


def is_set(name: str) -> bool:
    """True when any source (not the default) provides a value."""
    return raw(name)[1] != "default"


# ── validation and reporting ───────────────────────────────────────────


def close_matches(name: str) -> list[str]:
    """Registered names closest to ``name`` (typo hints). The common prefix is left out: it alone made
    names alike that share nothing else."""
    bare = {n.removeprefix("YUNSHU_"): n for n in REGISTRY}
    found = difflib.get_close_matches(
        name.upper().removeprefix("YUNSHU_"), bare, n=3, cutoff=0.6
    )
    return [bare[n] for n in found]


#: Settings of a released version that are gone, and what holds now. Read only to tell a person whose
#: configuration still names one; the value is ignored.  Named without the prefix: these are not settings.
RETIRED = {
    "ALLOW_AUTO_LOAD": "an audio request loads the model it names, as chat does",
    "AUXILIARY_SCHEDULING": "background requests always give way to interactive ones",
    "DIFFUSION_SCHEDULER": "a picture model uses the schedule it was made with",
    "SHARED_PREFIX": "every conversation restores from the prefix cache the ordinary way",
}


def unknown_names(
    environ: Mapping[str, str] | None = None,
) -> list[tuple[str, list[str]]]:
    """``YUNSHU_*`` names in the environment/config that nothing reads, with
    the closest registered names (typo guard)."""
    env = os.environ if environ is None else environ
    names = {k for k in env if k.startswith("YUNSHU_")} | set(_file())
    out = []
    for name in sorted(names - REGISTRY.keys()):
        out.append((name, close_matches(name)))
    return out


def validate(
    environ: Mapping[str, str] | None = None, *, warn: bool = True
) -> list[str]:
    """Parse every provided value (raise ``SettingError`` listing all bad ones)
    and warn about unregistered ``YUNSHU_*`` names. Returns the warnings."""
    errors = []
    for name in REGISTRY:
        try:
            get(name)
        except SettingError as exc:
            errors.append(str(exc))
    if errors:
        raise SettingError("Invalid Yunshu settings:\n  " + "\n  ".join(errors))
    warnings = []
    for name, close in unknown_names(environ):
        hint = f" (did you mean {', '.join(close)}?)" if close else ""
        msg = f"{name} is not a Yunshu setting and is ignored{hint}"
        if now := RETIRED.get(name.removeprefix("YUNSHU_")):
            msg = f"{name} no longer exists and is ignored: {now}"
        warnings.append(msg)
        if warn:
            logger.warning(msg)
    return warnings


_URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)[^/?#\s@]*@")


def mask_url_userinfo(value: Any) -> Any:
    """Replace ``user:pass@`` in URL-shaped strings with ``***@`` (host stays visible).

    A URL setting (SearXNG, gateway, Hub endpoint, console engine) can embed
    basic-auth credentials; the effective-config views must not echo them.
    """
    if isinstance(value, str) and "@" in value and "://" in value:
        return _URL_USERINFO.sub(r"\g<scheme>***@", value)
    return value


def effective(include: tuple[str, ...] = ("stable",)) -> list[dict[str, Any]]:
    """Rows for ``yunshu config``: name, value, source, stability, category."""
    rows = []
    for s in REGISTRY.values():
        if s.stability not in include:
            continue
        text, source = raw(s.name)
        try:
            value = get(s.name)
        except SettingError as exc:
            value = f"<invalid: {exc}>"
        value = "***" if s.secret and text else mask_url_userinfo(value)
        rows.append(
            {
                "name": s.name,
                "value": value,
                "source": source,
                "stability": s.stability,
                "category": s.category,
                "description": s.description,
                "default": s.default,
                "type": s.type,
                "choices": list(s.choices),
                "applies": s.applies,
                "minimum": s.minimum,
                "secret": s.secret,
                "host_access": s.host_access,
                "sensitive": s.sensitive,
            }
        )
    return rows
