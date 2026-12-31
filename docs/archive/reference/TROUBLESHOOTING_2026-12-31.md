# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/troubleshooting.mdx).

# Troubleshooting


> Console docs: the maintained, translated version of this page is `/docs/guides/troubleshooting` (source `frontend/docs/guides/troubleshooting.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/guides/troubleshooting.mdx`](../../../frontend/docs/guides/troubleshooting.mdx)); this file is its GitHub-facing counterpart.

Start with `yunshu doctor` (add `-m <model>` to check a model too). It checks the platform, MLX /
Metal, memory, settings, the models directory, the port and the service, and prints a fix for each
problem. It exits 1 when something blocks serving.

```sh runnable
yunshu doctor
yunshu doctor -m <model>
yunshu status                      # is a server answering, and with which model
yunshu config                      # effective settings and where each came from
yunshu cache status                # SSD prefix-cache entries
yunshu service logs -n 100         # when running as the login service
yunshu diagnose bundle --out diag.json   # local support bundle, never uploaded
```

## Install

**`cannot import mlx` / Python runs under Rosetta.** MLX ships arm64 wheels only. An x86_64 Python,
for example an old Homebrew under `/usr/local`, cannot load it. Install a native interpreter with
`uv python install 3.13`, then reinstall Yunshu with it.

**`requires-python >=3.13`.** Yunshu needs Python 3.13 or later. `uv tool install` picks up a uv-managed
3.13 automatically.

**A Qwen3.5 / 3.6 / 3.8 or vision model fails to load, and doctor shows `mlx-vlm: not installed`.**
Install the `vision` extra: `uv tool install "yunshu[vision]"`, or `uv sync --extra vision` in a
source checkout.

## Starting the server

**`Error: /path: no such directory`.** `yunshu serve` checks the model before loading it:

- `yunshu model list` shows what is on disk (the models directory and the Hugging Face cache).
- `yunshu pull <org/name>` downloads a model.
- A directory that holds several models goes to `--models-dir`, not `--model`.

**`interrupted download` / `N weight shard(s) missing`.** Run the same `yunshu pull` again. It
resumes and fetches only the missing files.

**`weights ... > ... memory`.** The model cannot fit in unified memory. Use a smaller or more
quantized build, for example a 4-bit MLX conversion.

**A warning that weights use most of the GPU working set.** The model loads, but long prompts may
run out of memory. macOS gives the GPU a working set somewhat below total RAM; `yunshu doctor`
prints both numbers.

**`port ... is used by another program`.** Pick another port with `--port`. If the program on the
port is Yunshu (for example the background service), `yunshu status` reports it.

**The server starts but `/health/ready` returns 503.** When a model fails to load (wrong path,
truncated or damaged weights, not enough memory) the server stays up instead of exiting, so a
supervisor does not restart-loop. `curl http://127.0.0.1:8000/health/ready` returns 503 with a
`reason` field, for example `weights are damaged or incomplete; run yunshu pull again`; chat
requests get a 503 `No model loaded` until you fix it and restart. The full traceback is in the
server log (the terminal, or `yunshu service logs`); look for `FATAL: model ... load failed`. The
probe also returns 503 while shutting down or when GPU memory use is above 95%.

**Which speculative path is in use.** `yunshu doctor -m <model>` prints a `speculative` row, and the
startup log has a `Speculative decoding:` line. A DFlash2 drafter that matches the model (for
Qwen3.8-27B: `yunshu pull incoai/Qwen3.8-27B-DFlash2`) is picked up automatically from the models
directory or the Hugging Face cache. `YUNSHU_DRAFT=mtp` forces the checkpoint's MTP head,
`YUNSHU_DRAFT=off` turns drafting off, and a directory path picks a specific drafter. If an
automatic drafter cannot be loaded, the server logs a warning and falls back to MTP.

**A request returns 400 about the prompt or `max_tokens`.** The prompt is longer than the model's
context window, or `max_tokens` is above the validation cap (1,048,576). The model's own context and output limits can be lower still.
Shorten the prompt or lower `max_tokens`; the message states both numbers.

**Stopping the server.** Ctrl-C or `kill` (SIGINT / SIGTERM) stops accepting new requests and lets
running ones finish for up to `YUNSHU_DRAIN_TIMEOUT` seconds (default 30). After that the remaining
connections are cut and the server exits.

A client that disconnects mid-request cancels its generation at the next chunk, streaming or not.
During prefill the cancel takes effect after the current 2048-token chunk, so the next request
waited 0.8 s on a 0.8B model and 1.9 s on Qwen3.8-27B.

**429 `Rate limit exceeded`.** Rate limiting is off by default. It is on only if
`YUNSHU_RATE_LIMIT_RPM` is set above 0.

**429 `queue_full`, or 503 under memory pressure.** The server keeps at most `YUNSHU_QUEUE_LIMIT` generation
requests in flight (default 64; 0 turns the limit off). It answers the next one with 429 and a `Retry-After` header.

While other requests are running, a new request that would push the Metal working set past
`YUNSHU_MEMORY_PRESSURE_REJECT` (default 0.95) gets 503 and `Retry-After`. This ratio never refuses on an idle server; admission there answers `503` `memory_busy` when other programs leave no room for 5 s.
Retry after the header, or lower `max_tokens` or shorten the prompt.

**`context_length_exceeded` for a prompt that is shorter than the model's window.** At load, Yunshu measures how much
memory the cache and the prefill need per token. It refuses a prompt that would not fit beside the weights instead of
swapping (for example GLM-5.3-Flash at 64K on a 128 GB Mac). The error carries `yunshu.reason: "memory_limit"` and
`fits_tokens`, the longest prompt that fits with the same `max_tokens`. Shorten the prompt, lower `max_tokens`, or use a
smaller or more quantized build.

**The CLI cannot reach a local server while a system proxy is set.** The CLI sends requests to a loopback address
(`localhost`, `127.0.0.0/8`, `::1`) without `HTTP_PROXY` / `ALL_PROXY`, so a local proxy app does not intercept them;
other hosts use the proxy settings.

**Cold first tokens are slow on Qwen3.8-Flash-Next.** `yunshu prepare <model>` repacks the n-gram table once (about
32 GB of disk, a few minutes; `--remove` undoes it) and the server uses the repack automatically; see
[model support](../../guides/MODEL_SUPPORT.md).

**A bad setting stops startup.** `yunshu config` shows every effective value and where it came
from. A misspelled `YUNSHU_*` name only produces a warning with the closest match.

## Clients

**401 `Missing or invalid Authorization header`.** The server was started with `--auth-token`.
Send `Authorization: Bearer <token>`, or `x-api-key: <token>` from Anthropic clients.

**`Cannot connect to http://localhost:8000: nothing is listening there` (exit 1, JSON `kind: unreachable`).** No server answers at
that address. Start one with `yunshu serve` (or `yunshu service start`), or point the command at the right one with `--url` /
`YUNSHU_GATEWAY_URL`. A `--url` that is not an http(s) address is a usage error (exit 2), not this message.

**A client in Docker cannot connect.** By default the server listens on `127.0.0.1` only. Start it
with `--host 0.0.0.0 --auth-token <secret>` and connect to `http://host.docker.internal:8000`.

**`model not found` in multi-model mode.** Use an id from `GET /v1/models` (`yunshu model list
--url http://127.0.0.1:8000`). In single-model mode, any name works.

**A reasoning model's answer is empty.** Its tokens went to thinking. Raise `max_tokens`, lower
`reasoning_effort`, or pass `chat_template_kwargs: {"enable_thinking": false}`.

**A request answers 400.** The body says why. Typical causes: `context_length_exceeded` (the
system prompt and the latest user turn do not fit the context; shorten them or use a
model with a longer context), a regex construct or JSON-schema keyword the
engine cannot enforce (`uniqueItems`, `not`, `if / then / else`, `contains` are rejected rather than
ignored), or a feature the model lacks (tools, images, audio, logprobs). `GET /v1/models` lists
what each model supports.

**The SSD cache fills the disk or `yunshu doctor` warns about it.** The prefix cache stores checkpoints on SSD in
`~/.yunshu/cache/apc`, within one size budget, and keeps a free-space reserve (the larger of 10% and 20 GiB).
When a write fails, it stops writing to SSD and logs one warning. `yunshu cache
status` lists entries per namespace, `yunshu cache gc` removes truncated, corrupt and old-format
entries and trims to the cap, and `YUNSHU_APC_DISK=0` turns the tier off.

## Reporting a bug

`yunshu diagnose bundle --out <file>` writes a local bundle (version, redacted settings, doctor output, recent errors
with trace ids). It never contains prompts and is never uploaded; attach it if you are comfortable.

Include:

- the output of `yunshu --json doctor -m <model>`
- the model folder name
- the command or request that failed
- the last ~50 lines of the server log

Use the issue template at https://github.com/YuhuanStudio/Yunshu/issues.
