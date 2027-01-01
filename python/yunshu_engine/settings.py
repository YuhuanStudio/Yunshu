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
_add("YUNSHU_ICON_LOOKUP", "bool", True, "Downloads missing model and provider icons and keeps them on this Mac. Turn it off to avoid those requests.", "console", default_source="design: enabled by default")
_add("YUNSHU_HUB_LOOKUP", "bool", True, "Looks up your models on Hugging Face to show who made them, their licence and languages. Only public model names are sent.", "console", default_source="design: enabled by default, like the icons")
_add("YUNSHU_MODEL", "path", None, "The one model the server serves. Give a folder or a Hugging Face id. Every request gets this model, whatever name it asks for.", "model", default_source="off: unset = no single-model serving")
_add("YUNSHU_YARN_FACTOR", "float", 1.0, "Lets a Qwen3.5-family model read longer prompts than it was trained for. 1 keeps the normal limit and 4 makes it four times longer. Short chats may get slightly worse, so raise it only when you need the length.", "model", minimum=1.0, default_source="off: 1.0 = checkpoint native rope, no YaRN")
_add("YUNSHU_BF16_ACTIVATIONS", "bool", False, "Makes a model that stores its normalization weights in 32-bit run its calculations in 16-bit. Replies come faster but differ slightly from the original. Only checkpoints like the converted Fish model are affected.", "model", default_source="off: the exact form is the default; a lossy speed option")
_add("YUNSHU_MULTI_MODEL", "bool", False, "Serves every model in the models folder, loading each when it is first asked for. It is ignored when `YUNSHU_MODEL` is set.", "model", default_source="off: off by default")
_add("YUNSHU_MODELS_DIR", "path", None, "Where your models live, one folder per model. Unset means `~/.yunshu/models`, which is also where `yunshu pull` downloads. Point it at another drive to save space.", "model", default_source="platform: unset = ~/.yunshu/models (home-dir convention)")
_add("YUNSHU_HF_CACHE_MODELS", "bool", True, "Also offers the models already in your Hugging Face cache. Turn it off to list only the models folder.", "model", default_source="design: offer already-downloaded HF cache models; models dir wins on clash")
_add("YUNSHU_MODEL_TTL_SECONDS", "float", None, "Unloads a model that nobody has used for this many seconds, to free memory. Unset keeps models loaded. It applies when serving several models.", "model", minimum=0.0, default_source="off: unset = never unload")
_add("YUNSHU_MAX_LORAS", "int", 4, "How many LoRA add-ons a text model keeps loaded at once. Raise it if you switch between many of them.", "model", minimum=1, default_source="design: bounds the adapters held in memory; chosen, not measured")
_add("YUNSHU_TRUST_REMOTE_CODE", "bool", False, "Lets a model run its own Python code for tokenizing or input processing. Turn it on only for a model whose source you trust.", "model", host_access=True, default_source="off: off by default (safety)")
_add("YUNSHU_WARM_PROMPTS", "str", None, "Text the server reads at startup so that later requests beginning the same way start sooner. Give text or file paths separated by `||`.", "model", default_source="off: unset = no warmup")

# ── server ─────────────────────────────────────────────────────────────
_add("YUNSHU_CONFIG", "path", None, "The TOML settings file to read. Environment variables and command options win over it.", "server", default_source="off: unset = no config file")
_add("YUNSHU_DECODE_TAIL_SHARE", "float", 0.5, "When a new request arrives while replies are being written, this splits the GPU between them. Higher keeps running replies fast. Lower starts the new one sooner.", "server", minimum=0.0, default_source="measured: 27B 3-rep interleaved 0.25/0.5/1.0 tradeoff in description")
_add("YUNSHU_QUEUE_LIMIT", "int", 64, "How many generation requests may run or wait at once. Further ones are refused with an error telling the app to retry later. 0 means no limit.", "server", minimum=0, default_source="design: 64 in flight bounds queue; 429 + Retry-After instead of unbounded wait")
_add("YUNSHU_BACKGROUND_LINGER_S", "float", 1.5, "How long background jobs wait after your last interactive request before they start. This keeps the GPU free for the next step of an agent. 0 starts them at once.", "server", minimum=0.0, default_source="measured: serve-log gaps (90 % under 1 s, 93 % under 2 s) and a 9B 190K probe at 0 / 5 s")
_add("YUNSHU_MEMORY_PRESSURE_REJECT", "float", 0.95, "Refuses new requests when GPU memory is this full while others are running, so the server does not crash. It is a share from 0 to 1, and 0 turns it off.", "server", minimum=0.0, default_source="design: 0.95 of Metal working set: refuse before OOM; idle never refuses")
_add("YUNSHU_ORPHAN_GRACE_SECONDS", "float", 120.0, "When an app disconnects mid-reply, the server keeps writing this many seconds. If the same request is sent again, it picks up that reply. 0 stops at once.", "server", minimum=0.0, default_source="design: covers observed Claude Code re-sends (5 s to 14 min); 120 s itself is a chosen bound")
_add("YUNSHU_ORPHAN_MAX", "int", 2, "The most disconnected replies kept going at once. Each one holds memory, and the oldest is dropped first.", "server", minimum=1, default_source="design: 2: each orphan holds a decode row and KV until adopted or expired")
_add("YUNSHU_SAMPLING_DEFAULTS", "enum", "model", "Where a request gets temperature and similar values when it does not give them. `model` uses the model's recommended values. `api` uses the API standard ones, such as temperature 1.0.", "server", choices=("model", "api"), default_source="card: 'model' = published per-mode recommendation then generation_config.json")
_add("YUNSHU_DEFAULT_MAX_TOKENS", "int", 0, "Caps the length of replies to requests that give no `max_tokens`. 0 uses the model's own output limit. Set it to stop very long replies.", "server", minimum=0, default_source="spec: 0 = model output limit 262144 (Qwen3.8 card); API specs define as default")
_add("YUNSHU_MAX_PREFILL_TOKENS", "int", 0, "Rejects prompts longer than this many tokens. 0 leaves only the model's own limit.", "server", minimum=0, default_source="off: 0 = no limit beyond model context")
_add("YUNSHU_STARTUP_TIMEOUT", "float", 300.0, "Seconds to wait for a model to load before startup fails. Raise it for very large models or slow drives.", "server", minimum=0.0, default_source="design: a large checkpoint from a cold disk has five minutes; chosen, not measured")
_add("YUNSHU_DRAIN_TIMEOUT", "float", 30.0, "Seconds that running requests get to finish when the server shuts down.", "server", minimum=0.0, default_source="design: shutdown does not wait for ever on a long reply; chosen, not measured")
_add("YUNSHU_KEEP_ALIVE_TIMEOUT", "int", 5, "Seconds an idle HTTP connection stays open.", "server", minimum=0, default_source="card: 5 s = uvicorn timeout_keep_alive default")
_add("YUNSHU_CHINESE_ENGLISH_PENALTY", "float", 0.0, "Discourages stray English words and Simplified characters in Chinese answers. 0 is off. Names, code and math are left alone.", "engine", minimum=0.0, default_source="off: changes output, so only on request")
_add("YUNSHU_REPEAT_STOP_TOKENS", "int", 0, "Ends a reply that keeps repeating the same block over this many tokens. 0 never does. 512 is a sensible value.", "engine", minimum=0, default_source="off: changes output, so only on request")
_add("YUNSHU_PREVENT_SLEEP", "bool", True, "Keeps the Mac awake while a reply is being generated. The display can still sleep. Turn it off if the Mac should sleep anyway.", "server", default_source="design: a sleeping Mac cuts a remote client's reply")
_add("YUNSHU_UDS", "path", None, "Listens on a Unix socket file instead of a network port, for programs on this Mac.", "server", default_source="off: unset = serve on TCP port")
_add("YUNSHU_WS_MAX_INFLIGHT", "int", 16, "How many requests one WebSocket connection may run at once.", "server", minimum=1, default_source="design: bounds the work one connection can queue; chosen, not measured")
_add("YUNSHU_WS_PING_INTERVAL", "float", 15.0, "Seconds between the server's keep-alive pings on a WebSocket. 0 turns them off.", "server", minimum=0.0, default_source="design: finds a dead connection within seconds; chosen, not measured")
_add("YUNSHU_WS_SEND_QUEUE", "int", 256, "How many outgoing messages may pile up on a WebSocket before generation pauses for a slow client.", "server", minimum=1, default_source="design: 256 events bounds outbound buffer, then backpressure pauses generation")
_add("YUNSHU_MAX_REQUEST_SIZE", "int", 32 * 1024 * 1024, "The largest request body in bytes. The default is 32 MiB. Raise it if long chats with images are refused as too large.", "server", minimum=1, default_source="spec: 32 MiB = Anthropic Messages API request limit (API errors reference)")
_add("YUNSHU_PROGRESS_INTERVAL_S", "float", 2.0, "While a streamed reply has not started yet, sends a progress note this often, in seconds. 0 turns the notes off.", "server", minimum=0.0, default_source="design: a waiting client hears something every few seconds; chosen, not measured")
_add("YUNSHU_SLOW_REQUEST_THRESHOLD", "float", 30.0, "Writes a warning in the log for requests slower than this many seconds.", "server", minimum=0.0, default_source="design: log threshold only, changes no behaviour; chosen, not measured")
_add("YUNSHU_CORS_ORIGINS", "str", "http://localhost:3000,http://localhost:8000", "The web pages that may call the server from a browser, separated by commas. `*` allows any. Add your web app's address here if the browser blocks it.", "server", default_source="platform: the 3000 / 8000 dev-port convention; loopback only")
_add("YUNSHU_RESPONSE_CACHE", "bool", False, "Remembers non-streaming answers in memory and returns the same one for an identical request.", "server", default_source="off: off by default")
_add("YUNSHU_RESPONSES_STORE_MAX_BYTES", "int", 256 * 1024 * 1024, "Memory limit for saved Responses API replies, used to continue a conversation by id. The oldest are dropped first and can no longer be continued. 0 removes the limit.", "server", minimum=0, default_source="design: 256 MiB bounds memory; typical turn 2-20 KiB, agent turn up to 1 MiB (description)")
_add("YUNSHU_BATCH_MAX_ITEMS", "int", 100000, "The most requests one batch may hold. The API's own limits of 50,000 and 100,000 still apply.", "server", minimum=1, default_source="spec: 100,000 = Anthropic Batches limit (OpenAI 50,000 also enforced)")
_add("YUNSHU_BATCH_TIMEOUT", "float", 0.0, "Seconds each request in a batch may take before it is recorded as failed. 0 means no limit.", "server", minimum=0.0, default_source="off: 0 = no timeout")
_add("YUNSHU_ALLOW_LOCAL_FILES", "bool", False, "Lets requests name any file on this Mac. When off, only files under the media folder can be read. Turn it on only if every caller is you.", "server", host_access=True, default_source="off: off by default (safety)")
_add("YUNSHU_TTS_STREAM_INTERVAL", "float", 0.32, "Seconds of audio in each piece of streamed speech. Shorter pieces start and stop sooner. 0 sends a whole sentence at a time.", "voice", minimum=0.0, default_source="card: mlx-audio's Drama-3 streaming interval")
_add("YUNSHU_TTS_CACHE_DIR", "path", "~/.yunshu/cache/tts", "Where downloaded language data for speech is kept.", "server", default_source="platform: ~/.yunshu/cache/tts")
_add("YUNSHU_MEDIA_DIR", "path", None, "The folder that local image, audio and video paths must be under. Unset means a folder in the system's temporary directory.", "server", default_source="platform: unset = $TMPDIR/yunshu_media (macOS temp convention)")
_add("YUNSHU_FILES_DIR", "path", None, "Where files uploaded through the Files and Batch APIs are stored. Unset means `~/.yunshu/files`.", "server", default_source="platform: unset = ~/.yunshu/files (home-dir convention)")
_add("YUNSHU_FILES_MAX_BYTES", "int", 536870912, "The largest single file that may be uploaded, in bytes.", "server", minimum=1, default_source="spec: 512 MB = OpenAI Files API per-file limit")
_add("YUNSHU_FILES_TTL_DAYS", "float", None, "Deletes uploaded files, and finished batches with their results, after this many days. Unset means keep forever.", "server", minimum=0.0, default_source="off: unset = keep forever")
_add("YUNSHU_FILES_MAX_TOTAL_BYTES", "int", 0, "The total space the file store may use, in bytes. An upload beyond it is refused. 0 means no limit.", "server", minimum=0, default_source="off: 0 = unlimited")
_add("YUNSHU_EVALS_DIR", "path", None, "Where Evals API data is stored. Unset means `~/.yunshu/evals`.", "server", default_source="platform: unset = ~/.yunshu/evals (home-dir convention)")
_add("YUNSHU_CONVERSATIONS_DIR", "path", None, "Where Conversations API data is stored. Unset means `~/.yunshu/conversations`.", "server", default_source="platform: unset = ~/.yunshu/conversations (home-dir convention)")
_add("YUNSHU_CHAT_COMPLETIONS_DIR", "path", None, "Where chat completions saved with `store` are kept. Unset means `~/.yunshu/chat_completions`.", "server", default_source="platform: unset = ~/.yunshu/chat_completions (home-dir convention)")
_add("YUNSHU_CHAT_COMPLETIONS_MAX", "int", 5000, "How many saved chat completions are kept. The oldest are deleted first.", "server", minimum=1, default_source="design: bounds the stored completion history; chosen, not measured")
_add("YUNSHU_CONVERSATION_MAX_ITEMS", "int", 10000, "The most items one saved conversation may hold.", "server", minimum=1, default_source="design: bounds one stored conversation; chosen, not measured")
_add("YUNSHU_COMPACT_MAX_TOKENS", "int", 2048, "The longest summary written when a long conversation is compacted.", "server", minimum=64, default_source="design: a summary has to be much shorter than what it replaces; chosen, not measured")

# ── auth ───────────────────────────────────────────────────────────────
_add("YUNSHU_HOST", "str", "127.0.0.1", "The address the server listens on. `127.0.0.1` allows only this Mac. `0.0.0.0` also allows your network, so set a token or API key first.", "auth", default_source="design: 127.0.0.1 = this Mac only; safe default, 0.0.0.0 needs auth token")
_add("YUNSHU_AUTH_TOKEN", "str", None, "A password-like token that every request must send, except health, version and documentation pages. Set one before opening the server to your network.", "auth", secret=True, default_source="off: unset = inference open, operational endpoints denied")
_add("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS", "bool", False, "Lets the console change settings that can run programs or reach any file on this Mac. Off, change those in the settings file on this Mac instead.", "auth", default_source="off: off by default (host-code settings read-only over HTTP)")
_add("YUNSHU_AUTH_DISABLED", "bool", False, "Turns off all access checks, including management. Use it only for local development.", "auth", default_source="off: off by default (auth enforced)")
_add("YUNSHU_OBSERVE", "bool", False, "Turns on the recording features below that you have not set yourself, for troubleshooting. It does not record prompts or replies.", "observability", default_source="off: off by default; +1.8% follow-up TTFT at 1K (27B A/B) in description")
_add("YUNSHU_DEBUG_ROUTES", "bool", False, "Adds the `/debug/` diagnostic pages to the server.", "observability", default_source="off: off by default")
_add("YUNSHU_DEBUG_TREE_PROFILE", "bool", False, "Times each step of DFlash checking and logs it. It slows replies and is for developers.", "observability", default_source="off: off by default (debug aid)")
_add("YUNSHU_DEBUG_STREAM_CAPTURE", "path", None, "Writes the full text of every reply to this file, for debugging. The file holds private content.", "observability", stability="internal", default_source="off: unset = off")
_add("YUNSHU_ACTOR_IDENTITY", "str", "owner", "The name written in the audit log for requests made as the owner.", "auth", default_source="design: 'owner' = single-user audit label for authenticated requests")
_add("YUNSHU_RATE_LIMIT_RPM", "int", 0, "Limits how many requests one client may send per minute. 0 means no limit. Set it when other people can reach the server.", "auth", minimum=0, default_source="off: off by default (0 = no rate limit)")
_add("YUNSHU_BEHIND_PROXY", "bool", False, "Turn this on when a reverse proxy or tunnel sits in front of the server. Management then asks for an admin token or key, even from this Mac.", "auth", host_access=True, default_source="off: off by default (no proxy in front; a direct caller on this Mac is the owner)")
_add("YUNSHU_TRUSTED_PROXIES", "list", (), "IP addresses of proxies whose forwarded client address is believed, separated by commas.", "auth", default_source="off: off by default (empty = trust no proxy)")

_add("YUNSHU_ALLOWED_HOSTS", "list", (), "Extra host names the server answers to, separated by commas. A server on `127.0.0.1` answers only local names unless you list more. `*` turns the check off.", "auth", default_source="design: empty: loopback-only Host check on loopback bind to stop DNS rebinding")

# ── memory ─────────────────────────────────────────────────────────────
_add("YUNSHU_FOOTPRINT_SAMPLE_MS", "int", 0, "Measures the server's memory this often, in milliseconds, and reports the peak at `/metrics`. 0 turns it off. It is for measuring.", "memory", minimum=0, default_source="off: off by default (0 = no sampler)")
_add("YUNSHU_MAX_MEMORY_GB", "gb", None, "The most memory models may use, in GiB, such as `48`. Requests wait rather than go over it. Unset means 80% of the Mac's memory, and `disabled` removes the model eviction limit.", "memory", default_source="design: unset = 80% of unified memory, safety bound under the macOS working set")
_add("YUNSHU_MEMORY_ADMISSION", "bool", True, "Makes a new request wait while the Mac is short of memory, instead of letting it swap or crash. The first request on an idle server always runs. Leave it on.", "memory", default_source="design: on: queue instead of overcommit; scheduling only, output unchanged")
_add("YUNSHU_MEMORY_RESERVE_GB", "float", None, "Memory in GiB that the waiting rule above keeps free for macOS and other apps. Unset means 5% of memory, at least 4 GiB. Raise it if the Mac feels slow.", "memory", minimum=0.0, default_source="design: 5% of RAM, min 4 GiB, headroom kept free for macOS (stated in description)")

# ── cache (text engine) ────────────────────────────────────────────────
_add("YUNSHU_CACHE_RESERVE_PCT", "float", 10.0, "Free space, as a percentage of the drive, that the disk caches never fill. The larger of this and the GiB value below applies.", "cache", minimum=0.0, default_source="design: free-space safety reserve (10%) so cache writes never fill the volume; KV_CACHE_MATRIX.md")
_add("YUNSHU_CACHE_RESERVE_GB", "float", 20.0, "The least free space in GiB the disk caches leave on the drive. Writes that would leave less are skipped.", "cache", minimum=0.0, default_source="design: free-space safety reserve (20 GiB) so cache writes never fill the volume; KV_CACHE_MATRIX.md")
_add("YUNSHU_CACHE_STALE_DAYS", "float", 7.0, "Deletes cache data for a model not used for this many days, or that no longer exists. 0 never deletes by age.", "cache", minimum=0.0, default_source="design: a checkpoint unused for a week gives up its SSD cache first; chosen, not measured")

# ── batch runner ─────────────────────────────────────────────────────────
_add("YUNSHU_APC_DRAFT_WINDOW_GB", "float", 0.25, "Memory in GiB for what the DFlash helper model needs to stay effective when a conversation is reused. 0 turns it off.", "engine", minimum=0.0, default_source="design: 0.25 GiB RAM budget sized as ~0.1 GiB per window at 2047 positions (description)")
_add("YUNSHU_APC_CONVERSATION_IDLE_S", "float", 1800.0, "Keeps the latest saved state of a conversation in memory while it has been active within this many seconds. Raise it if your pauses are long.", "cache", minimum=0.0, default_source="measured: production turn gaps 3-17 min (post-deploy serve_log 12-20) vs the 120 s store-freshness window that aged tips out; ~30 min covers the gap class with margin")
_add("YUNSHU_APC_MEMORY_GB", "float", None, "Memory in GiB for remembering what has already been read, so follow-up messages start faster. Unset lets Yunshu choose, and 0 turns it off.", "engine", minimum=0.0, default_source="measured: Qwen4 32K cold peak 54.4 -> 40.9 GB at 1 GiB, warm 32K +23 ms (SSD tier)")
_add("YUNSHU_APC_DISK", "bool", True, "Also keeps that memory of what was read on disk, so it survives restarts. Turn it off to keep it in memory only.", "engine", default_source="measured: on: 27B checkpoint reloads ~20x faster than prefill (description; lossless)")
_add("YUNSHU_APC_RESERVE_GB", "float", None, "Memory in GiB that must stay free before something read is kept in memory. Unset lets Yunshu work it out from the model.", "engine", minimum=0.0, default_source="card: unset = upstream mlx-vlm APC default (a tenth of the working set) or measured prefill workspace")
_add("YUNSHU_APC_PERSIST", "enum", "store", "When the saved reading goes to disk. `store` writes it soon after it is made, so a crash keeps most of it. `evict` writes only when memory fills or at shutdown, which wears the drive less.", "engine", choices=("store", "evict"), default_source="design: store: survive crash/kill restart; off request path, atomic rename (description)")
_add("YUNSHU_APC_DISK_DIR", "path", None, "Folder for the disk copy of what was read. Unset means `~/.yunshu/cache/apc`. Put it on a fast drive to spare the built-in one.", "engine", default_source="platform: unset = ~/.yunshu/cache/apc (home-dir convention)")
_add("YUNSHU_DECODE_ATTN_QUANT", "enum", "off", "For Inkling-2 models, uses smaller copies of some weights while writing a reply to gain speed. `8` or `6` bits is lossy and `off` keeps full quality.", "engine", choices=("off", "8", "6"), default_source="off: off: lossless default; 8 / 6 are lossy user options (precision-is-user-choice)")
_add("YUNSHU_KV_PRECISION", "enum", "bf16", "How precisely the model stores the conversation it is reading. `bf16` is full quality. `int8`, `auto`, `q2`, `q3` and `q4` save memory but are lossy. Lower it only when long prompts run out of memory.", "engine", choices=("bf16", "int8", "auto", "q2", "q3", "q4"), default_source="off: bf16: lossless default; lossy KV is a user option (precision-is-user-choice)")
_add("YUNSHU_APC_DISK_GB", "float", None, "Largest total size of the disk cache in GiB. Old entries are removed first. Unset means a quarter of the drive, at most 64 GiB, and 0 removes the cap.", "engine", minimum=0.0, default_source="design: unset = 1/4 of the volume, at most 64 GiB (sizing bound)")
_add("YUNSHU_APC_DISK_PREFETCH", "bool", True, "Reads a saved conversation from disk in the background so other replies do not pause. Leave it on.", "engine", default_source="measured: production stall reports 12-14: 102 of 105 restore stalls of 2.3-2.5 s sat under the synchronous SSD load")
_add("YUNSHU_APC_DISK_CHUNKS", "bool", True, "Stores long conversations in shared pieces, so each turn writes only the new part to disk.", "engine", default_source="design: lossless layout (content-addressed, byte-identical restore); removes the per-turn full rewrite measured at 13.9 GB / 4-11 s per turn in production 12-11")
_add("YUNSHU_PREFILL_MATMUL", "enum", "stock", "Chooses the math routine used while reading a prompt on Qwen3.5-family models. `stock` is the fast one. Change it only to investigate a problem.", "engine", choices=("stock", "lane"), default_source="measured: 927b9e5d6 27B cold 8K forward 10.6 to about 8.2 s")
_add("YUNSHU_PREFILL_BUFFER_CACHE_GB", "float", None, "Memory in GiB that the GPU library may keep for reuse between steps of reading a prompt. Unset is chosen for your Mac, and 0 releases it after every step.", "engine", minimum=0.0, default_source="measured: 5% of RAM max 1 GiB (Qwen4 peak -5 GB, 32K cold +2.5%); cuts 74 GB model long-prefill peak 5-10 GB (description)")
_add("YUNSHU_PREFILL_GDN", "enum", "step", "Chooses how Qwen3.5-family and Flash-Next models process the recurrent part of a prompt. `step` is the accurate default. `chunked` is faster per layer but less accurate, and `off` uses plain reading.", "engine", choices=("step", "chunked", "off"), default_source="measured: step: fp32 recurrence, kld_ref 0.0001 vs chunked 0.61 on 27B; cost 0.7-0.9% TTFT (description)")
_add("YUNSHU_PREFILL_ATTENTION", "enum", "tile", "Chooses the attention routine used while reading a prompt on supported Macs. `tile` is the fast one. Change it only to investigate a problem.", "engine", choices=("tile", "stock"), stability="stable", default_source="measured: 395a18858 yv long prefillspeed-attn2-long, cold TTFT 32K/64K/128K -2.9/-4.0/-5.2 %, output bit-identical")
_add("YUNSHU_ANE_FFN_SPLIT", "enum", "off", "Lets the Neural Engine share some of the work of reading a prompt on Qwen3.5-family models. `splash` makes the first reply start sooner, uses more memory and changes results slightly. Models need whole 2560-channel segments.", "engine", choices=("off", "splash"), default_source="off: off by default (lossy Splash port)")
_add("YUNSHU_ANE_FFN_SHARE", "float", None, "With the Neural Engine split on, fixes the share of work it takes, from 0 to 1. Unset lets Yunshu measure it on your Mac.", "engine", minimum=0.0, default_source="off: unset = calibrate on this Mac")
_add("YUNSHU_ANE_FFN_TRACE", "bool", False, "Logs timings of the Neural Engine split, for troubleshooting.", "engine", default_source="off: off by default (diagnostics)")
_add("YUNSHU_ANE_FFN_CACHE", "path", None, "Folder for the Neural Engine split's compiled programs and measured values. Unset means `~/.yunshu/ane_cache/ffn`.", "engine", default_source="platform: unset = ~/.yunshu/ane_cache/ffn (home-dir convention)")
_add("YUNSHU_ANE_FFN_MIN_ROWS", "int", None, "With a fixed share set, the smallest amount of prompt text processed with the split, from 512 to 2048. Unset means 512.", "engine", minimum=512, default_source="design: unset takes 512, the low end of the accepted range; chosen, not measured")
_add("YUNSHU_APC_DISK_TIERS", "str", None, "Extra, slower places where old cache entries move instead of being deleted, such as an external drive. Give `PATH@GiB` items separated by commas. Unset means the main cache only.", "engine", default_source="off: unset = SSD only")
_add("YUNSHU_APC_DISK_ENCODING", "enum", "auto", "How those extra places store entries. `raw` copies them, `zstd` compresses them without loss, and `auto` picks compression only where it helps.", "engine", choices=("auto", "raw", "zstd"), default_source="measured: auto picks zstd only when measured read-bandwidth gain beats raw on that device")
_add("YUNSHU_APC_WARM", "enum", "off", "Adds a compressed middle layer in memory before entries go to disk. `off` skips it, `lossless` compresses exactly, and `int8` or `int4` save more but can change replies.", "engine", choices=("off", "lossless", "int8", "int4"), default_source="off: off by default (straight to SSD)")
_add("YUNSHU_APC_WARM_SHARE", "float", 0.4, "The part of the cache memory that the compressed layer may use, from 0 to 1. The total does not grow.", "engine", minimum=0.05, default_source="design: the warm tier is off by default and the hot tier keeps the larger part; chosen, not measured")
_add("YUNSHU_MEDIA_MAX_IMAGE_BYTES", "int", 25 * 1024 * 1024, "The largest image a request may link to, in bytes.", "engine", minimum=1, default_source="design: 25 MiB cap on URL image fetch (DoS bound); no external spec found")
_add("YUNSHU_IMAGE_QUANTIZE", "int", 0, "Shrinks a picture model as it loads to save memory. It is lossy: 8 stays close to the original, 4 changes the picture more, and 0 keeps the model as it is.", "image-video", choices=(0, 4, 8), minimum=0, applies="reload", default_source="design: off = the checkpoint's own (precision-is-user-choice); 8 measured against the same checkpoint with nothing asked")
_add("YUNSHU_IMAGE_METADATA", "bool", False, "Writes the prompt and settings into each generated picture. Anyone who gets the file can read them.", "image-video", default_source="design: off by default (a prompt inside a shared file is told to everybody)")
_add("YUNSHU_MEDIA_MAX_VIDEO_BYTES", "int", 100 * 1024 * 1024, "The largest video a request may link to, in bytes.", "engine", minimum=1, default_source="design: 100 MiB cap on URL video fetch (DoS bound); no external spec found")
_add("YUNSHU_VIDEO_FPS", "float", 0.0, "Frames per second taken from a video sent to a model that understands video. 0 uses the model's own rate.", "engine", minimum=0.0, stability="stable", default_source="card: 0 = the video processor's own rate (Qwen3-VL: 2)")
_add("YUNSHU_VIDEO_MAX_FRAMES", "int", 0, "The most frames taken from one video. More frames make a longer prompt. 0 uses the model's limit.", "engine", minimum=0, stability="stable", default_source="card: 0 = the video processor's own limit (Qwen3-VL: 768)")
_add("YUNSHU_VIDEO_DECODE_MB", "int", 512, "Memory limit in MiB for the frames of one video. Fewer frames are taken if it would be exceeded.", "engine", minimum=16, stability="stable", default_source="design: 512 MiB bound because processor default 768 frames would hold several GiB (description)")
_add("YUNSHU_MLX_MAX_OPS_PER_BUFFER", "int", None, "How many GPU operations are grouped together before being sent. Unset follows the model. There is normally no reason to change it.", "engine", minimum=4, stability="stable", default_source="card: unset = family-declared value or MLX's own default (Flash-Next 200)")
_add("YUNSHU_MLX_MAX_MB_PER_BUFFER", "int", None, "How much data is grouped together before being sent to the GPU, in MB. There is normally no reason to change it.", "engine", minimum=1, stability="stable", default_source="measured: 65536 on Qwen4-35B-A3B oQ4e (M5 Max, 2026-12-05 omlx-gap): plain decode +4.8 %, MTP +0..4 %, DFlash2 +4..9 %, 4-row batch +4..7 %; Qwen3.8-27B +1.5 % solo, +10 % 4-row batch")
_add("YUNSHU_MEDIA_INSECURE_SSL", "bool", False, "Retries an image download without checking the site's certificate when the check fails. Turn it on only for sites you trust.", "engine", default_source="off: off by default (TLS verification kept)")

# ── speculative decoding ───────────────────────────────────────────────
_add("YUNSHU_MTP", "bool", True, "Lets a Qwen3.5-family model guess several words ahead with its built-in helper and check them, which is faster. Turn it off to compare without it. Replies may differ between runs.", "speculative", default_source="design: on: checkpoint MTP head is lossless (spec on == spec off), Qwen3.5 family; PERF_TREND.md")
_add("YUNSHU_SPEC_CALIBRATE", "bool", True, "Lets the server test, while idle, whether guessing ahead actually helps this model on this Mac, and remember the answer.", "speculative", default_source="design: lossless choice by measurement; 0.8B MTP 81.9 vs plain 243.5 tok/s, 2B 30.6 vs 107.2, 9B 62.4 vs 72.5 (invcost-svs3/4)")
_add("YUNSHU_DRAFT", "path", None, "Which helper does the guessing ahead: `mtp`, `dmtp`, a DFlash drafter folder, or `off`. Unset lets Yunshu choose. `yunshu tune spec MODEL --write` measures and saves the best one.", "speculative", default_source="off: unset = auto DFlash2 drafter if present else MTP head")
_add("YUNSHU_MTP_BLOCK_SIZE", "int", None, "How many words are guessed at a time. Unset is 2 for Flash-Next (qwen4) MTP, 6 for other MTP, and the drafter's own size for DFlash.", "speculative", minimum=2, default_source="measured: default 6 (MTP) kept after the spec-k8-copyrows probe; Flash-Next / Qwen4 2 checked 2026-12-11 (Qwen4-35B-A3B, 1K prose/code/math + code c8, 3 reps, quiet: block 3 and 4 within -6..+1.5% of 2, math -12% at 3)")
_add("YUNSHU_SPEC_COPY_ROWS", "int", 32, "Speeds up replies that quote text already in the conversation, such as code edits. It sets how far ahead to copy, and values below 3 turn copying off.", "speculative", minimum=0, default_source="measured: 32 rows from 2026-10-20 32K screen, DFlash code +14.5%, identical output (description)")
_add("YUNSHU_BG_STREAM_MAX_FRAMES", "int", 65536, "How much of a background streamed reply is kept so an app can reconnect to it. Older parts beyond this are dropped.", "server", minimum=1, default_source="design: 65536 frames covers a 64K-token reply, ~13 MB per stream (description)")
_add("YUNSHU_STREAM_STALL_S", "float", 60.0, "Treats a client as gone when it stops reading for this many seconds, and frees its memory. 0 waits forever.", "server", minimum=0.0, default_source="design: 60 s = oMLX b7997456 _CLIENT_WRITE_STALL_S (same fix, 2026-12-18); no measurement of ours")
_add("YUNSHU_BG_STREAMS_MAX_LIVE", "int", 64, "How many background streamed replies may run at once. More are refused until one finishes.", "server", minimum=1, default_source="design: 64 concurrent background streams memory bound; no measurement cited")
_add("YUNSHU_GIL_SWITCH_MS", "float", 0.5, "How quickly the server switches between its internal tasks, in milliseconds. There is normally no reason to change it. 0 uses Python's own value.", "server", minimum=0.0, stability="stable", default_source="measured: 0.5 ms: loop wake-up lag p99 5.3 -> 2.0 ms on 27B decode, TTFT -1.4 ms (description)")
_add("YUNSHU_PLE_STORAGE", "enum", "auto", "Where a Qwen3.8-Flash-Next model keeps its large word table. `auto` chooses for your memory, `memory` loads it, `ssd` reads it from disk as needed, and `ssd-rows` uses a faster prepared copy. The replies are the same.", "engine", choices=("auto", "ssd", "ssd-rows", "memory"), stability="stable", default_source="measured: auto: ssd-rows after prepare, cold TTFT -22..-26% at 1K; ssd peak 82.9 -> 54.5 GB (description)")
_add("YUNSHU_PLE_ROWS_DIR", "path", None, "Folder for the prepared copy of that table, about 32 GB per model. Unset means `~/.yunshu/cache/ple`.", "engine", stability="stable", default_source="platform: unset = ~/.yunshu/cache/ple (home-dir convention)")
_add("YUNSHU_PLE_READ_THREADS", "int", 64, "How many threads read that table from disk at the same time. 0 reads one at a time.", "engine", minimum=0, stability="stable", default_source="measured: 64: yv pleon-thr64 vs 16, cold TTFT 8K -4.7..-11.8%, identity 0 mismatches (2026-11-12)")
# default from yv pledec-cache 2026-11-13 (identity 0 mismatches, decode +6.4% at 8K code)
_add("YUNSHU_PLE_ROW_CACHE", "int", 200000, "How many table rows are remembered in memory to avoid reading them again, about 0.5 KB each. 0 turns it off.", "engine", minimum=0, stability="stable", default_source="measured: 200000 rows: yv pledec-cache, decode code@8K +6.4%, identity 0 mismatches (2026-11-13)")
_add("YUNSHU_DFLASH_POSITIONS", "int", 0, "Flash-Next only: the most guesses a DFlash round may use. 0 means the drafter's own size.", "speculative", minimum=0, applies="reload", stability="stable", default_source="measured: ceiling 7 with the depth table: an ABBA run against the previous default gave math1k +1.9%, code_c8 +2.3%, prose/code within noise; a ceiling of 3 measured lower on math (2026-12-14)")
_add("YUNSHU_DRAFT_BITS", "int", 8, "Precision of the DFlash helper model on Qwen3.5-family: 8 bits, 4 bits, or 0 to keep it as shipped. Replies stay the same, only speed and memory change.", "speculative", minimum=0, stability="stable", default_source="measured: 8: token digests equal for 4 and 8; 4-bit loses -7% on 32K code (PERF_TREND.md 1054-1074)")
_add("YUNSHU_GC_POLICY", "enum", "defer", "When Python tidies up unused objects. `defer` avoids doing it just before a reply starts. `freeze` and `default` are other choices for troubleshooting.", "engine", choices=("default", "freeze", "defer"), stability="stable", default_source="measured: defer: yv ttftfloor-gc-defer32, warm TTFT -2.3%, identity 0 mismatches (description)")
_add("YUNSHU_SPEC_TREE", "enum", "auto", "`auto` prepares extra GPU programs at load so the first long request with copying does not wait. `off` and `tree` skip that step. Replies do not change.", "speculative", choices=("off", "tree", "auto"), stability="stable", default_source="measured: auto only pre-compiles kernels; kept after a probe")
_add("YUNSHU_NGRAM_DEFAULT", "bool", False, "Guesses ahead by copying earlier text, without any helper model. It helps repetitive output and can slow ordinary writing.", "speculative", default_source="measured: n-gram on is slower than off on free prose and code on Qwen2.5-7B (-9.5 % / -6.4 %) and Gemma-4 (-7.1 % / -3.6 %); off by default, opt-in per request or setting")
_add("YUNSHU_GENERIC_HEAD", "enum", "off", "Lets other model families use the guessing helper shipped with them. `off` never loads it, `request` uses it when a request asks, and `default` uses it for every greedy reply.", "speculative", choices=("off", "request", "default"), stability="stable", default_source="off: off by default (head not loaded)")
_add("YUNSHU_GEMMA4_ASSISTANT", "path", None, "Folder of the helper model for Gemma 4, used to guess ahead.", "speculative", default_source="off: unset = no assistant drafter")

# ── text engine ────────────────────────────────────────────────────────
_add("YUNSHU_SDPA_CHUNK", "bool", False, "On older Macs without the newer GPU (M1 to M4), lowers peak memory for some long prompts. Results can differ very slightly.", "kernels", default_source="off: off by default; opt-in lossy-class option")
_add("YUNSHU_JUMP_FORWARD", "bool", False, "Writes text that a format rule makes certain in one go. It is faster, but some models may round slightly differently.", "text-engine", default_source="off: off by default")
_add("YUNSHU_JSON_SCHEMA_ENGINE", "enum", "llguidance", "Which engine forces replies to follow your JSON schema. `llguidance` is fast. `inhouse` is slower and accepts properties in any order.", "text-engine", choices=("llguidance", "inhouse"), default_source="measured: llguidance mask 0.25 ms vs in-house 3 ms median (description)")
_add("YUNSHU_GRAMMAR_PREWARM", "bool", True, "Prepares structured output when a model loads, so the first such request is not slow. Turn it off to save memory until needed.", "text-engine", default_source="design: hides ~1 s first-constrained-request vocab walk; same memory it would take anyway")
_add("YUNSHU_QUANT_MODE", "enum", "", "Shrinks the model's weights as it loads to save memory. This is lossy: quality can drop. Empty keeps the model as it is, and the choices are `mxfp4`, `nvfp4`, `mxfp8` and `affine`.", "text-engine", choices=("", "mxfp4", "nvfp4", "mxfp8", "affine"), default_source="off: unset = checkpoint weights kept")
_add("YUNSHU_QUANT_CONFIG", "str", None, "Bits and group size for `affine` shrinking, written as `bits` or `bits,group`. JSON with `bits` and `group_size` fields also works.", "text-engine", default_source="off: unset = quant mode defaults")

# ── kernels / experiments ──────────────────────────────────────────────
_add("YUNSHU_QSA_SPARSE_PREFILL", "bool", True, "Flash-Next on M5-class Macs: a faster way of reading prompts. Turn it off only to investigate a problem.", "kernels", stability="stable", default_source="measured: cold TTFT 8K/32K/128K -25/-24/-20% on Flash-Next oQ2.5e; kld gate (description)")
_add("YUNSHU_QSA_ZEN_SELECT", "bool", True, "Flash-Next and Qwen4: a faster way of picking which parts of a long prompt to attend to. Turn it off only to investigate a problem.", "kernels", stability="stable", default_source="measured: select 1.271x/1.311x/1.336x at 32K/64K/128K (2048-row chunk, median of 3 interleaved rounds, contended=false); 128K cold TTFT 35.48 -> 32.92 s (-7.2%, identical output sha, 2 interleaved rounds); yunshu-verify quality PASS bit-identical on all nine paths (c=2.68); opt-out kept for A/B and bisecting")
_add("YUNSHU_QSA_SCORE_BUDGET_MB", "int", 256, "Scratch memory in MiB for the picking step above. Lower it to save memory at some cost in speed. 0 uses the default.", "kernels", minimum=0, stability="stable", default_source="measured: decomposition job 1212-040023 (bare: 450K/2048 rows -- 32 MiB = 28.97 ms/call, 256 MiB = 15.73, 1 GiB = 14.41) + engine diag2 job 1212-080825 (same engine context, backlog flushed: the 944 MB buffer call costs 32.2 ms in-engine vs 15.0 bare; the 267 MB buffer call 23.1 vs 15.7 -- the buffer-size-proportional allocation cost cancels the 1 GiB default's gain) + served 128K arm with 268 MB buffers: indexer_kernel 43.32 -> 34.24 us/token; peak transient <= ~268 MB per indexer call at the default; picks identical at every budget")
_add("YUNSHU_MLX_INT8_QMM", "enum", "off", "A faster but less accurate way to read prompts on some Macs with compressed models. `off` keeps accuracy. `on` uses it, and `auto` follows the MLX library.", "engine", choices=("auto", "on", "off"), stability="stable", default_source="measured: bisect 2026-12-18/19: MLX c91080830 alone moves prefill KLD, MLX_ENABLE_INT8_QMM=0 restores bit identity; off is 20-25 % faster prefill and bit-identical to the earlier MLX (jobs 1219-011215/-011220)")
_add("YUNSHU_QWEN4_OMLX_DECODE", "bool", True, "Flash-Next and Qwen4: uses alternative GPU programs when writing a single reply. Turn it off only to compare or investigate.", "kernels", default_source="measured: GPU busy 7.95 -> 7.61 ms a token at 1 row (kern8 capture: the direct-model-step harness at <=600 ctx, NOT the served decode path -- the served gain is a different measurement, recorded in the commit that last touched this default); opt-out kept to A/B against the engine's own kernels")
_add("YUNSHU_APC_REFERENCE_MIN_GB", "float", 4.0, "Saves memory for very long prompts by keeping their saved state without making a second copy. It applies above this size in GiB. 0 always copies.", "cache", minimum=0.0, default_source="measured: Qwen4-35B-A3B 4-turn 1M run 1205-033144-00-q4-conv-4turn-1m-b (cached 1,032,448 / 1,032,512 / 1,032,512 tokens, TTFT 2.54 / 2.56 / 2.53 s, job_swap 0) against the copy path's 55.6 GB swap and re-prefill (1205-015212-00-q4-warm-turn-1m); 4 GiB is the K/V of about 200K tokens on Qwen4, below it a copy costs seconds and nothing swaps")
_add("YUNSHU_ESTREAM_RESIDENT", "float", -1.0, "For large expert-based (MoE) models that do not fit in memory, sets the share of experts kept loaded. The rest are read from disk when needed, which is slower but gives the same output. -1 decides automatically and 0 never does this.", "memory", minimum=-1.0, default_source="design: -1 = automatic: stream only when weights plus KV do not fit the memory budget")
_add("YUNSHU_ESTREAM_CONTEXT_TOKENS", "int", 32768, "The prompt length that automatic expert streaming plans memory for. Raise it to fit longer prompts, and more experts will be read from disk. 0 plans for the shortest.", "memory", minimum=0, default_source="design: planning context for auto streaming; no measurement cited for 32768")
_add("YUNSHU_ESTREAM_PRUNE_COVERAGE", "float", 0.0, "Never loads the experts a large MoE model uses least, which saves memory but changes the output. 0 is off. A value such as 0.97 keeps the most used experts covering 97% of past picks. Compare the quality before relying on it.", "memory", minimum=0.0, default_source="off: 0 = off; lossy option")
_add("YUNSHU_ESTREAM_PRUNE_MODE", "enum", "mask", "What happens when the model asks for a dropped expert. `mask` picks the next best one, `alias` uses the most similar one, and `skip` adds nothing. It only matters when pruning is on.", "memory", choices=("mask", "alias", "skip"), default_source="off: inert unless PRUNE_COVERAGE > 0")
_add("YUNSHU_ESTREAM_PRUNE_CRITERION", "enum", "frequency", "How pruning decides which experts to keep. `frequency` keeps the most used. `reap` and `contribution` weigh how much each one matters and need extra measured data.", "memory", choices=("frequency", "reap", "contribution"), default_source="off: inert unless PRUNE_COVERAGE > 0")
_add("YUNSHU_DRAFT_MODEL", "path", None, "A separate small model used to guess ahead for requests that ask for it. It must use the same vocabulary as the main model.", "speculative", stability="stable", default_source="off: unset = no external draft model")
_add("YUNSHU_NEXT_TURN_PREFILL", "enum", "decode", "How a reply is remembered so the next message starts faster. `decode` saves it as it was written. `stride`, `boundary` and `exact` read it again while the server is idle, and `off` does neither.", "engine", choices=("off", "decode", "stride", "boundary", "exact"), stability="stable", default_source="design: decided 2026-11-02: reuse the decode KV of the reply, as other local servers do")
_add("YUNSHU_NEXT_TURN_DELAY_S", "float", 0.3, "Seconds to wait after a reply before re-reading it in the idle time. It only matters for the idle re-reading modes.", "engine", minimum=0.0, default_source="measured: 0 costs an immediate follow-up 0.15-0.25 s (description); 0.3 lets agent loops arrive")

# ── voice ──────────────────────────────────────────────────────────────
_add("YUNSHU_REALTIME_OMNI", "enum", "auto", "Whether live voice uses a model that hears and speaks itself. `auto` does so when such a model is served. `off` uses separate speech recognition and speech synthesis.", "voice", choices=("auto", "on", "off", "1", "0", "true", "false", "yes", "no"), default_source="design: auto = native speech only when a speakable model is served, else cascade")
_add("YUNSHU_OMNI_MODEL", "path", None, "A different model to use for voice. Unset reuses the served model if it can speak.", "voice", default_source="off: unset = served model reused")
_add("YUNSHU_OMNI_PRELOAD", "bool", True, "Loads the voice model at startup so the first voice request does not wait.", "voice", default_source="design: warm at boot so first voice request is not cold")
_add("YUNSHU_OMNI_THINKER_MAX", "int", 256, "The longest spoken reply per turn, in tokens.", "voice", minimum=1, default_source="design: a spoken reply is short; chosen, not measured")
_add("YUNSHU_OMNI_PERSONA", "str", None, "How the voice assistant should talk when a session gives no instructions. Empty removes it. Unset uses a short spoken style.", "voice", empty_is_value=True, default_source="off: unset = built-in concise spoken style")
_add("YUNSHU_REALTIME_SILENCE_MS", "int", 500, "How long you must pause before the assistant answers, in milliseconds. Raise it if it cuts you off.", "voice", minimum=0, default_source="spec: OpenAI Realtime server_vad silence_duration_ms default 500")
_add("YUNSHU_REALTIME_BARGE_IN_MS", "int", 120, "How long you must speak to interrupt the assistant, in milliseconds. Raise it if noises interrupt it.", "voice", minimum=0, default_source="design: a shorter noise does not interrupt the reply; chosen, not measured")
_add("YUNSHU_REALTIME_VAD_THRESHOLD", "float", 0.5, "How loud or clear sound must be to count as speech. Raise it in a noisy room.", "voice", minimum=0.0, default_source="spec: OpenAI Realtime server_vad threshold default 0.5")
_add("YUNSHU_REALTIME_PREFIX_PADDING_MS", "int", 300, "Audio kept from just before speech is detected, in milliseconds, so the first word is not cut.", "voice", minimum=0, default_source="spec: OpenAI Realtime server_vad prefix_padding_ms default 300")
_add("YUNSHU_REALTIME_TURN_MODEL", "path", None, "Folder of a converted Fish turn-detection model, used to tell when you have finished speaking. Unset judges by sound level.", "voice", default_source="off: unset = no ATD checkpoint, the energy VAD answers")
_add("YUNSHU_REALTIME_AUDIO_INPUT", "enum", "auto", "In the separate-models voice mode, whether a chat model that hears audio gets your voice (`direct`) or the transcript (`transcript`). `auto` currently sends the transcript.", "voice", choices=("auto", "direct", "transcript"), default_source="design: unchanged behaviour until scripts/research/realtime_audio_modes.py has measured both ways")
_add("YUNSHU_REALTIME_TURN_SESSIONS", "int", 0, "How many voice sessions may use the turn-detection model at once. 0 means no limit. The others use sound level instead.", "voice", minimum=0, default_source="design: 0 = unlimited, as before the limit existed; a limit is the operator's choice")
_add("YUNSHU_REALTIME_VAD", "enum", "energy", "How speech is detected. `energy` uses loudness. `silero` uses a small model and copes better with noise.", "voice", choices=("energy", "silero"), default_source="design: energy VAD needs no model download or dependency")
_add("YUNSHU_REALTIME_VAD_MODEL", "str", "mlx-community/silero-vad", "The model used when speech detection is `silero`.", "voice", default_source="card: mlx-community silero-vad MLX conversion of Silero VAD")
_add("YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES", "int", 10 * 1024 * 1024, "The most audio a voice session holds before it is processed, in bytes.", "voice", minimum=1, default_source="design: bounds the audio one session can make the server hold; chosen, not measured")
_add("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", "int", 1000, "How many conversation items a voice session keeps.", "voice", minimum=1, default_source="design: bounds one voice session; chosen, not measured")

# ── embeddings ─────────────────────────────────────────────────────────
_add("YUNSHU_AUX_PLACEMENT", "str", "", "Where helper engines such as embeddings or OCR run, as pairs like `rerank=ane,ocr=ane`. Moving them off the GPU leaves it to the chat model, and `ane` results differ slightly. Unset keeps everything on the GPU.", "embeddings", default_source="off: unset = every engine on the shared MLX thread; the ane and cpu backends are lossy options, measured (never a default)")
_add("YUNSHU_VISION_CACHE_GB", "float", None, "Memory for pictures already processed, so each turn only processes new ones. Unset is chosen for the model, and 0 processes every picture again.", "engine", minimum=0.0, default_source="measured: production screenshot turns grew the prompt by about 4700 tokens each and one agent conversation held 35 images (serve_log 12-22); the bytes follow the model's out_hidden_size")
_add("YUNSHU_AUX_SLICE_MS", "float", 40.0, "Splits embedding, speech and image work into pieces this long, in milliseconds, so chat replies keep flowing. 0 runs each call in one go.", "embeddings", minimum=0.0, default_source="measured: an embedding batch beside Qwen4 decode kept its solo throughput 8% -> 50% of the round rate, worst decode gap 283 -> 44 ms, outputs identical")

# ── MCP ────────────────────────────────────────────────────────────────
_add("YUNSHU_MCP_CONFIG", "path", None, "The file listing your MCP tool servers. Unset uses `~/.yunshu/mcp.json` if it exists.", "mcp", default_source="design: the file `yunshu mcp add` writes; no file = no MCP servers")
_add("YUNSHU_MCP_SERVERS", "json", None, "MCP tool servers written as a JSON list, instead of a file.", "mcp", secret=True, host_access=True, default_source="off: unset = no MCP servers")

# ── server-side tools (web search / web fetch / MCP connector) ──────────
_add("YUNSHU_WEB_SEARCH_PROVIDER", "enum", "auto", "Which service web search uses. `auto` combines free sources and any you have keys for, `none` turns search off, and you can name one such as `tavily` or `searxng`. Search words leave your Mac.", "server-tools", choices=("auto", "none", "searxng", "brave", "tavily", "exa", "serper", "perplexity", "ddg_html", "wikipedia", "mwmbl", "wttr_in", "google_news", "mojeek", "marginalia"), default_source="design: auto = parallel keyless plus configured providers with health backoff and RRF")
_add("YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT", "float", 4.0, "Seconds to wait for each search service.", "server-tools", minimum=0.1, default_source="measured: 2026-12-14, at 1 s DuckDuckGo and Wikipedia both timed out on a cold connection in production (Wikipedia's API alone takes 0.64 s by curl), so web_search failed with no keyed provider; 4 s covers a cold TLS connection")
_add("YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT", "int", 30, "Daily calls allowed to each paid search service in `auto` mode, so you do not run up a bill. 0 means no limit.", "server-tools", minimum=0, default_source="spec: Tavily's free plan is 1,000 credits a month, about 33 a day; 30 keeps a free key alive through the month (12-17: uncapped fan-out used a user's month in two days)")
_add("YUNSHU_WEB_SEARCH_HEALTH_FILE", "path", "~/.yunshu/cache/websearch-health.json", "Where the status of search services is noted for `yunshu config` to show. No searches are saved.", "server-tools", default_source="platform: ~/.yunshu/cache path convention")
_add("YUNSHU_WEB_SEARCH_DISABLED", "str", None, "Search services to leave out of `auto`, separated by commas, such as `ddg_html,mwmbl`.", "server-tools", default_source="off: unset = every configured provider takes part")
_add("YUNSHU_WEB_DDG", "bool", False, "Adds DuckDuckGo to `auto` search. It often blocks automated requests.", "server-tools", default_source="measured: 2026-12-14 DuckDuckGo answered 202 anomaly challenge to 20/20 and to every endpoint variant tried; off until it works from the host")
_add("YUNSHU_WEB_MWMBL", "bool", False, "Adds the Mwmbl search index to `auto` search. Its data may only be used non-commercially.", "server-tools", default_source="off: off by default; CC-BY-NC-SA data is explicit opt-in")
_add("YUNSHU_WEB_KEYLESS", "bool", True, "Lets `auto` search use sources that need no key, such as Wikipedia and weather or news feeds. Your search words and address leave the Mac.", "server-tools", default_source="design: decided 2026-11-09 (description): keyless sources on")
_add("YUNSHU_MOJEEK_API_KEY", "str", None, "Your Mojeek search API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_MARGINALIA_API_KEY", "str", None, "Your Marginalia search API key. The public data may only be used non-commercially.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_SERPER_API_KEY", "str", None, "Your Serper (Google results) API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_PERPLEXITY_API_KEY", "str", None, "Your Perplexity Search API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_WEB_RESEARCH", "bool", False, "Also opens the pages behind search results to give the model better excerpts. The page addresses are fetched from your Mac.", "server-tools", default_source="off: off by default; opt-in pending quality evaluation")
_add("YUNSHU_WEB_RENDER", "bool", False, "Uses a local browser for pages that need JavaScript in the Tavily-style extract and crawl calls. You must install it yourself.", "server-tools", default_source="off: off by default; never downloads a browser")
_add("YUNSHU_WEB_RESEARCH_BUDGET", "float", 4.0, "Total seconds allowed for opening result pages, at most 4.", "server-tools", minimum=0.1, default_source="design: 4 s overall enrichment deadline, stated maximum 4")
_add("YUNSHU_WEB_RESEARCH_PAGES", "int", 6, "How many result pages are opened, at most 6.", "server-tools", minimum=1, default_source="design: 6 origin pages per enrichment, stated cap 6")
_add("YUNSHU_WEB_RESEARCH_MODEL", "str", None, "A loaded local embedding model used to choose the best excerpts. Without one, word matching is used.", "server-tools", default_source="off: unset = BM25 only")
_add("YUNSHU_SEARXNG_URL", "str", None, "Address of your own SearXNG server, such as `http://127.0.0.1:8080`, with JSON output on. It is optional.", "server-tools", default_source="off: unset = SearXNG not used")
_add("YUNSHU_BRAVE_API_KEY", "str", None, "Your Brave Search API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_TAVILY_API_KEY", "str", None, "Your Tavily API key. It adds Tavily to web search.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_EXA_API_KEY", "str", None, "Your Exa API key.", "server-tools", secret=True, default_source="off: unset = provider not configured")
_add("YUNSHU_WEB_SEARCH_RESULTS", "int", 5, "How many results each search returns.", "server-tools", minimum=1, default_source="design: keeps the result list short in the context; chosen, not measured")
_add("YUNSHU_WEB_SEARCH_CACHE_TTL", "int", 300, "Seconds the same search is answered from memory. 0 always searches again.", "server-tools", minimum=0, default_source="design: a repeated query in one task is not sent again; chosen, not measured")
_add("YUNSHU_WEB_FETCH", "bool", True, "Lets the model read a web page by address. Turn it off to stop all page fetching by the model.", "server-tools", default_source="design: needs no provider; server-side web_fetch tool served by default")
_add("YUNSHU_WEB_FETCH_ALLOW_PRIVATE", "bool", False, "Lets web fetch reach this Mac and your local network. Keep it off unless you need it.", "server-tools", default_source="design: SSRF protection: private/loopback/link-local blocked unless opted in")
_add("YUNSHU_WEB_FETCH_MAX_BYTES", "int", 2000000, "The largest page that is downloaded, in bytes.", "server-tools", minimum=1024, default_source="design: bounds one download; chosen, not measured")
_add("YUNSHU_WEB_FETCH_TIMEOUT", "float", 20.0, "Seconds to wait for a page.", "server-tools", minimum=1.0, default_source="design: a slow page ends the call; chosen, not measured")
_add("YUNSHU_WEB_FETCH_MAX_TEXT_CHARS", "int", 40000, "How much page text is given to the model, in characters.", "server-tools", minimum=1000, default_source="design: keeps one page from filling the context; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION", "bool", False, "Lets the model run code on this Mac inside a sandbox. It needs the sandbox runtime installed, and refuses rather than run without it. The sandbox cannot read your home folder.", "server-tools", host_access=True, default_source="off: off by default; requests declaring code tools get a 400")
_add("YUNSHU_CODE_EXECUTION_ROOT", "path", "~/.yunshu/sandbox", "Folder that holds the sandbox working directories.", "server-tools", default_source="platform: ~/.yunshu/ home-directory path convention, mode 0700")
_add("YUNSHU_CODE_EXECUTION_TIMEOUT", "float", 60.0, "Seconds one code run may take before it is stopped.", "server-tools", minimum=1.0, default_source="design: ends a runaway call; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION_MEMORY_MB", "int", 2048, "Memory one code run may use, in MB. It is stopped if it uses more.", "server-tools", minimum=64, default_source="design: bounds one sandboxed call beside a loaded model; chosen, not measured")
_add("YUNSHU_CODE_EXECUTION_NETWORK_ALLOW", "str", None, "Web hosts the sandbox may reach, separated by commas. Unset means no network at all.", "server-tools", default_source="off: unset = no network at all (sandbox deny-by-default)")
_add("YUNSHU_CODE_EXECUTION_TTL_MIN", "float", 20.0, "Minutes an unused sandbox and its files are kept before deletion.", "server-tools", minimum=1.0, default_source="design: frees an unused container and its files; chosen, not measured")
_add("YUNSHU_MCP_CONNECTOR", "bool", True, "Lets API requests name MCP servers whose tools the server then calls.", "server-tools", default_source="spec: serves Anthropic mcp_servers / OpenAI Responses mcp tools so spec requests work")
_add("YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE", "bool", False, "Lets such requests reach MCP servers on this Mac or your local network. Servers you configured yourself are always allowed.", "server-tools", default_source="design: SSRF protection: caller cannot probe LAN or this Mac")
_add("YUNSHU_MCP_CONNECTOR_TIMEOUT", "float", 30.0, "Seconds each call to such a server may take.", "server-tools", minimum=1.0, default_source="design: a silent remote server does not hold the request; chosen, not measured")
_add("YUNSHU_MCP_CONNECTOR_MAX_BYTES", "int", 8 * 1024 * 1024, "The largest reply one MCP server may send, in bytes.", "server-tools", minimum=1024, default_source="design: bounds what a remote server can put in memory; chosen, not measured")
_add("YUNSHU_SERVER_TOOL_DEADLINE", "float", 300.0, "Total seconds one tool call (search, fetch, MCP or code) may take. The model then gets an error and continues.", "server-tools", minimum=1.0, default_source="design: a hung tool ends and the request carries on; chosen, not measured")
_add("YUNSHU_SERVER_TOOL_MAX_ITERATIONS", "int", 8, "How many rounds of tool use one request may take before the model must answer.", "server-tools", minimum=1, default_source="design: ends a tool loop that does not converge; chosen, not measured")
_add("YUNSHU_MODEL_ALIASES", "json", None, "Maps model names your apps ask for onto a model you serve, as a JSON object from name to model. A name may end in `*`, such as `claude-*`. Use it when apps insist on a fixed name.", "server-tools", default_source="off: unset: single-model mode answers every name, no aliasing")

# ── observability ──────────────────────────────────────────────────────
_add("YUNSHU_LOG_LEVEL", "enum", "INFO", "How much Yunshu writes to its log: `DEBUG`, `INFO`, `WARNING` or `ERROR`.", "observability", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default_source="design: INFO conventional logging level; third-party loggers kept at WARNING")
_add("YUNSHU_TELEMETRY", "enum", "off", "Samples GPU, power and temperature for the console's charts. `on` can make follow-up replies slightly slower.", "observability", choices=("on", "off"), default_source="measured: off: 27B A/B showed small consistent follow-up TTFT cost when on (setting description)")
_add("YUNSHU_TELEMETRY_INTERVAL_S", "float", 1.0, "Seconds between those samples.", "observability", minimum=0.1, default_source="design: 1 Hz sampling, matching the 1 s console history resolution")
_add("YUNSHU_AUDIT_LOG_FILE", "path", None, "Also writes the audit log of who did what to this file.", "observability", default_source="off: unset: no extra audit file")
_add("YUNSHU_LOG_MAX_MB", "float", 50.0, "Starts a new background-service log file when it reaches this size in MiB. 0 never does it by size.", "observability", minimum=0.0, default_source="design: bounds service log disk use via size rotation")
_add("YUNSHU_LOG_ROTATE_HOURS", "float", 24.0, "Also starts a new log file after this many hours. 0 never does it by time.", "observability", minimum=0.0, default_source="design: daily rotation bounds service log age")
_add("YUNSHU_LOG_KEEP", "int", 7, "How many old log files are kept, compressed and with secrets removed.", "observability", minimum=0, default_source="design: bounds rotated log count (7 = a week of daily files)")
_add("YUNSHU_LOG_RETENTION_DAYS", "float", 14.0, "Deletes old log files after this many days. 0 keeps them until the count above is reached.", "observability", minimum=0.0, default_source="design: bounds rotated log age (2 x 7-day keep)")
_add("YUNSHU_REPLAY_TOKEN_IDS", "bool", False, "Adds the exact token numbers to requested log probabilities, for checking that replies are reproducible.", "observability", default_source="off: off; only adds token_id to requested logprobs, never to serve log")
_add("YUNSHU_RESEARCH_ACTIVITY_FILE", "path", None, "A file used to pause the server while a benchmarking queue runs on this Mac. Leave it unset unless you run one.", "observability", default_source="off: unset: opt-in gpuq handshake disabled")
_add("YUNSHU_RESEARCH_PAUSE_TIMEOUT_S", "float", 2.0, "Seconds a request waits for that pause handshake before it is refused.", "observability", minimum=0.01, default_source="design: bounds pre-admission wait; timeout returns 503 (2 s value itself unmeasured)")
_add("YUNSHU_SERVE_LOG", "bool", False, "Keeps one line of numbers, such as timing and token counts, for every request on this Mac. No prompts or replies are stored.", "observability", default_source="off: off by default; nothing leaves the machine")
_add("YUNSHU_SERVE_LOG_DIR", "path", None, "Folder for that request log. Unset means `~/.yunshu/logs`.", "observability", default_source="platform: unset: ~/.yunshu/logs home-directory convention")
_add("YUNSHU_SERVE_LOG_MAX_MB", "float", 4.0, "Size in MiB at which the request log starts a new file.", "observability", minimum=0.01, default_source="design: size cap bounds disk: max * (keep + 1)")
_add("YUNSHU_SERVE_LOG_RETENTION_DAYS", "int", 30, "How many days of request history the history API returns. 0 shows all that is still stored.", "observability", minimum=0, default_source="design: bounds history metadata age; 30 days (value itself unmeasured)")
_add("YUNSHU_SERVE_LOG_KEEP", "int", 4, "How many old request log files are kept.", "observability", minimum=0, default_source="design: bounds rotated file count: disk capped at max * (keep + 1)")
_add("YUNSHU_CONSOLE", "bool", True, "Starts the web console together with `yunshu serve`. Turn it off to run the server alone.", "console", default_source="design: crash-isolated light sibling process that never loads MLX; --no-console opts out")
_add("YUNSHU_CONSOLE_PORT", "int", 8100, "Port of the web console. Change it if 8100 is taken.", "console", minimum=1, default_source="platform: 8100 chosen to avoid 8000 and common dev ports (3000, 5173, 8080, 8888)")
_add("YUNSHU_CONSOLE_HTTPS_PORT", "int", None, "Port for HTTPS access to the console, which other devices need to use the microphone and camera. Unset picks the next port when other devices can connect, and 0 turns it off.", "console", minimum=0, default_source="platform: browsers' secure-context rule; the next port is free of the engine's")
_add("YUNSHU_CONSOLE_HOST", "str", None, "The address the console listens on. Unset follows the server, or `127.0.0.1` on its own. `0.0.0.0` allows your network.", "console", default_source="off: unset: engine host for sibling, 127.0.0.1 standalone (loopback-safe)")
_add("YUNSHU_CONSOLE_ENGINE", "str", None, "The server the console shows. Unset means the one that started it, or `http://127.0.0.1:8000`. `auto` follows whichever local server is running.", "console", default_source="off: unset: engine that started it, else http://127.0.0.1:8000")
_add("YUNSHU_CONSOLE_DISCOVER_PORTS", "str", "all", "Where `auto` mode looks for servers: `all` open ports, or a list such as `8000,18990-18999`.", "console", default_source="design: all local listening ports, health-probed so only real Yunshu engines count")
_add("YUNSHU_CONSOLE_DISCOVER_S", "float", 2.0, "Seconds between those searches.", "console", minimum=0.5, default_source="design: an engine that starts shows up within a few seconds; chosen, not measured")
_add("YUNSHU_HOME", "path", None, "The folder for API keys, saved conversations, files and logs. Set it as an environment variable only. A second server with its own folder leaves the first one alone.", "server", host_access=True, default_source="platform: ~/.yunshu")
_add("YUNSHU_OPEN_LAN_TOOLS", "bool", False, "Only matters when no token or API key exists. Turning it on lets other computers use paid web search, code execution and MCP servers.", "auth", host_access=True, default_source="off: off by default (they spend money or act from this Mac)")
_add("YUNSHU_AGENT_FROM_LAN", "bool", False, "Lets other computers use the console's coding agent with an admin token or key. The agent edits files and runs commands on this Mac, so leave it off unless needed.", "console", host_access=True, default_source="off: off by default (the agent acts on this Mac)")
_add("YUNSHU_AGENT_ROOTS", "list", ("~/Projects",), "Folders the console's coding agent may be started in, separated by commas. It is a starting place, not a wall: the agent can still read other files.", "console", sensitive=True, default_source="design: the home Projects folder; the operator lists the directories an agent may work in")
_add("YUNSHU_CONSOLE_ENGINE_TOKEN", "str", None, "Token the console uses to read a protected server. Unset falls back to `YUNSHU_AUTH_TOKEN` or the one saved by `yunshu service install`.", "console", secret=True, default_source="off: unset: falls back to YUNSHU_AUTH_TOKEN")
_add("YUNSHU_CONSOLE_DRAIN_TIMEOUT", "float", 5.0, "Seconds open streams may finish when the console stops. 0 cuts them at once.", "console", minimum=0.0, default_source="design: bounded so a restart is prompt; shorter than the engine's 30 s drain because the console only relays")
_add("YUNSHU_CONSOLE_PAUSE_FILE", "path", None, "A file that makes the console stop asking the server for data, used during speed measurements. Leave it unset normally.", "console", default_source="off: unset: no pause file, console never silenced")
_add("YUNSHU_DOCS_ASK_MAX_QUESTION", "int", 2000, "The longest question, in characters, that the documentation assistant accepts.", "console", minimum=1, default_source="design: input size bound for Ask AI; 2000-char value unmeasured")
_add("YUNSHU_DOCS_ASK_MAX_HISTORY", "int", 8, "How many earlier messages the documentation assistant keeps in mind.", "console", minimum=0, default_source="design: bounds prompt size; also trimmed to model context budget")
_add("YUNSHU_DOCS_ASK_MAX_TOKENS", "int", 1024, "The longest answer the documentation assistant writes, in tokens.", "console", minimum=1, default_source="design: bounded output, capped to a quarter of the model context")
_add("YUNSHU_CONSOLE_POLL_S", "float", 1.0, "Seconds between the console's reads of the server.", "console", minimum=0.25, default_source="design: 1 s read interval gives the 1 s history resolution")
_add("YUNSHU_CONSOLE_HISTORY", "bool", True, "Saves charts and the request list to disk, without prompts or replies. Turn it off for a live view only.", "console", default_source="design: history recording on by default; metadata only, never prompts or outputs")
_add("YUNSHU_CONSOLE_DB", "path", None, "Where the console history is saved. Unset means `~/.yunshu/console-history.sqlite`.", "console", default_source="platform: unset: ~/.yunshu/console-history.sqlite home-directory convention")
_add("YUNSHU_VERIFY_RESULTS", "path", None, "For developers: the folder of `yunshu-verify` results shown on the console's QA page.", "console", default_source="off: unset: QA routes answer 404")
_add("YUNSHU_VERIFY_GOLDEN", "path", None, "For developers: the folder of reference outputs that quality checks compare against.", "console", default_source="off: unset: golden dir inside the verification result store")
_add("YUNSHU_CONSOLE_RETENTION_DAYS", "float", 30.0, "How many days the console keeps its history and request list.", "console", minimum=1.0, default_source="design: bounds history size/age; 30 days value unmeasured")
_add("YUNSHU_CONSOLE_DB_MAX_MB", "float", 64.0, "Largest size of the console history file in MiB. The oldest data is removed first.", "console", minimum=1.0, default_source="design: size cap on history file, oldest rows dropped first")
_add("YUNSHU_HISTORY_INTERVAL_S", "float", 5.0, "Seconds between samples of the server's recent-activity charts. 0 turns sampling off.", "observability", minimum=0.0, default_source="design: 5 s sample; fixed-size ring, memory bounded (about 0.4 MiB)")
_add("YUNSHU_HISTORY_HOURS", "float", 12.0, "How many hours of those samples are kept in memory.", "observability", minimum=0.0, default_source="design: 12 h ring, preallocated 8,640 slots, about 0.4 MiB")
_add("YUNSHU_ARM", "str", None, "A label written into the request log, to tell test setups apart. It changes nothing else.", "observability", default_source="off: unset: label only, changes no behaviour")

# ── CLI ────────────────────────────────────────────────────────────────
_add("YUNSHU_GATEWAY_URL", "str", "http://localhost:8000", "The server the `yunshu` commands talk to.", "cli", default_source="platform: http://localhost:8000 matches engine default port")
_add("YUNSHU_API_KEY", "str", None, "The key `yunshu` commands send to the server and pass on to coding tools. The server itself does not read it. Set `YUNSHU_AUTH_TOKEN` there instead.", "cli", secret=True, default_source="off: unset: client sends no key")
_add("YUNSHU_HF_ENDPOINT", "str", None, "Another Hugging Face address for `yunshu serve` to download from, such as a mirror.", "cli", default_source="off: unset: Hugging Face default endpoint")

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
