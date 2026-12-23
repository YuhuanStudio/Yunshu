# Yunshu CLI


> Console docs: the maintained, translated version of this page is `/docs/guides/cli` (source `frontend/docs/guides/cli.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/guides/cli.mdx`](../../frontend/docs/guides/cli.mdx)); this file is its GitHub-facing counterpart.

Install on an Apple Silicon Mac with Python 3.13 or later and macOS 14 or later. An M5-class Mac needs macOS 26.2 or later for its NAX kernels; without it the startup log says `NAX disabled`.

```sh
uv tool install 'yunshu[vision]'
# Or: brew install yuhuanstudio/tap/yunshu
```

## First run

```sh runnable
yunshu doctor
yunshu setup                  # select a complete local model or enter an MLX HF repo
yunshu serve                  # same selection when no model/directory is configured
```

Yunshu never downloads a recommended checkpoint on its own. Enter a repository whose MLX weights fit your memory.
`setup` prints a serve command; it does not start the server or install a service.
In a script, `serve` without a model fails with an error and next steps, so name the model explicitly:

```sh runnable
yunshu pull Jundot/Qwen3.8-27B-oQ4e-mtp          # same as: yunshu model pull
yunshu serve -m Jundot/Qwen3.8-27B-oQ4e-mtp
```

Models default to `~/.yunshu/models`. Change the directory with
`yunshu config set models_dir /Volumes/Models`. Complete HF cache snapshots are
reused in place. Explicit `--revision <tag-or-sha>` resolves that revision even if
another version is already downloaded. An interrupted pull resumes on retry.

## Models

| Command | Result |
|---|---|
| `yunshu model list` | Local models and HF cache; `--no-hf-cache` excludes cache |
| `yunshu model list --url http://localhost:8000` | Running server inventory |
| `yunshu model pull org/name` | Download or resume; `--dir`, `--revision`, `--force` |
| `yunshu model show org/name` | Config, type, bytes and weight-file count |
| `yunshu model rm org/name --yes` | Remove exactly this name from the configured models directory |
| `yunshu model load <model>` / `unload <id>` | Load/unload on the running server |

`rm` asks for confirmation unless you pass `--yes`, and JSON mode requires `--yes`.
It does not remove external paths, symlinked models or Hugging Face cache entries.
Unload a model before removing its files.

## Server and service

```sh runnable
yunshu serve -m org/name --port 8000   # also starts the console process on :8100
yunshu serve -m org/name --no-console
yunshu console --engine http://127.0.0.1:8000
yunshu console --engine auto      # follow whichever local engine is running
yunshu status
yunshu keys create laptop     # API keys: list, create NAME [--scope admin], revoke ID_OR_NAME
yunshu top                    # live dashboard: models, requests, tokens/s, memory, cache (q quits, ? lists keys)
yunshu top --once              # one frame of text, for a pipe or a log
yunshu --json top              # one machine-readable snapshot

yunshu service install -m org/name --dry-run  # review launchd plist
yunshu service install -m org/name           # start at login, restart after crashes
yunshu service status
yunshu service logs -n 100
yunshu service logs -f
yunshu service logs --console
yunshu service restart
yunshu service stop
yunshu service uninstall
```

`top` redraws every `--interval` seconds (default 2) and reads the same endpoints as `status` plus the telemetry ones: the
Power line shows host power, GPU clock and temperature when the host reports them ([telemetry guide](TELEMETRY.md)), unknown otherwise.
Set the configured auth token for protected endpoints.
All install methods use `yunshu service`, rather than a second Homebrew service.
`service install --no-start` only writes the agent; `--force` replaces it.
launchd starts the service without your shell's environment, so `install` adds the `YUNSHU_*` settings set
there to the config file the service reads (`--config`, else `~/.yunshu/config.toml`), lists them, and leaves
values already in the file alone. Secrets are never copied (save those with `yunshu config set`), nor are
settings that lower protection (auth off, trust_remote_code, code execution, local files, CORS, ...): pass
those with `--set`. It refuses what the server would
refuse (a non-loopback `--host` with no saved token or API key, unless `--allow-unauthenticated`; a port in
use), then waits up to `--wait` seconds for the engine to answer and fails with the log tail if it exits.
Models and logs survive uninstall. Logs can be rotated with `service rotate-logs`.
For development, `service --instance dev-<name> --state-dir <dir> <command>` runs a second copy with its own
launchd labels, plists, logs and console history in `<dir>`, apart from the main service. It takes ports
18990–18999 only, the console included (`--console-port`, or `--no-console`).

The web console is its own light process. `yunshu serve` starts it next to the engine (port 8100, or
`--console-port`; `--no-console` skips it) and stops it with the engine; `yunshu console --engine URL`
runs it alone, for example against an engine on another machine (`--engine-token`, `--host`,
`--no-history`). `service install` installs two launchd jobs, the engine and the console, so the console keeps
serving and recording while the engine restarts (`--no-console` installs the engine only,
`--console-port` moves it; `service logs --console` reads its log, and `service restart` restarts both, or
the engine alone with `--engine-only`). See the [console guide](../CONSOLE.md#the-console-process).

## JSON and errors

`--json` and `--url` work anywhere on the command line (`yunshu status --json` equals `yunshu --json status`):

```sh runnable
yunshu --json models list
yunshu --json service status
yunshu --json service logs -n 50
yunshu --json top
yunshu --json doctor --no-metal
yunshu --url http://localhost:8000 --json complete 'Hello'
yunshu status --json --url http://localhost:8000
```

Successful finite commands produce a JSON result on stdout. Human progress goes
to stderr. Failures produce `{"error": "..."}` and a nonzero exit code: 2 for usage errors
(an unknown option, a `--url` that is not an http(s) address, a directory given as an input file, `--out` into a missing
directory), 1 for failures, including a server that is not there. That one prints a single message (what failed, why, what to
do) and, with `--json`, `{"error": "...", "kind": "unreachable", "url": "..."}`. A `--url` without a port means port 80. Interactive chat rejects
JSON with a pointer to `complete`. `top --json` is one snapshot; JSON logs reject
`--follow`. `serve --json` emits a `starting` event, then remains running; readiness
comes from `/health`, not the startup event. `--json` is not a server-log format.
`--version`, `--help` and shell completion control options retain Typer's normal text behavior.

`yunshu model starters` lists verified starter checkpoints (each backed by a passing row in MODEL_SUPPORT.md) with the memory they need and whether they fit this Mac.

`doctor` checks platform, dependencies, model fit/completeness, storage, settings,
auth, server tools, launchd and APC tiers. Its checks also cover writable Evals and
stored-completion directories, and explain Realtime secret/Decisions prerequisites. Realtime secrets follow inference
auth: a configured server token is required when auth is enabled; the default
local open-inference mode also permits minting them.
`doctor` also reports where the models and the SSD cache sit (startup disk or an external volume) and warns when the cache volume is inside its free-space reserve (`YUNSHU_CACHE_RESERVE_PCT` / `YUNSHU_CACHE_RESERVE_GB`), because cache writes are then dropped.
`--no-metal` skips the MLX import and GPU availability probe; it cannot prove that
Metal or a checkpoint works.

## Chat

`yunshu chat` is an interactive terminal chat with the running server (`-m` model, `-s` system prompt,
`--thinking`, `--url`). It streams the answer as Markdown that grows in place, keeps the model's reasoning
apart from the answer (a dim live window while it thinks, then one line, `/reasoning` expands it), shows tool
calls the model makes, and prints a dim footer from the server's `x_yunshu` stats (TTFT, tok/s, tokens, cached
prompt tokens).

- Input: Enter sends; Esc+Enter or Ctrl-J adds a line; a paste keeps its line breaks and is one message; up/down
  and Ctrl-R search a history kept in `~/.yunshu/chat/history`; Tab completes slash commands and `/model` names.
- Ctrl-C while an answer streams stops it on the server (`/v1/cancel`) and returns to the prompt with the partial
  answer kept; at the prompt it clears the line (twice, or Ctrl-D, leaves).
- If the server stops answering, the REPL stays up and puts your message back in the input line.
- Commands: `/model [name]`, `/system [text]`, `/clear`, `/retry`, `/undo`, `/image <path>` (vision models),
  `/thinking`, `/reasoning`, `/set temperature|max_tokens <n>`, `/tools <file.json>` with `/result <text>` for
  tool calls, `/save [file]`, `/load <file>` (saved chats are JSON under `~/.yunshu/chat/saved`), `/stats`,
  `/help`, `/exit`.
- `echo "question" | yunshu chat` answers once in plain text and exits.

## Prepare and tune

`yunshu prepare <model>` repacks a Qwen3.8-Flash-Next model's n-gram (PLE) table once, so the first tokens after a cold start arrive sooner.
It checks free disk, shows progress and skips a model that is already prepared. The server uses the repack automatically.
`--remove` deletes it. A model without that table exits 1.

`yunshu tune spec <model>` measures no speculation, the checkpoint's MTP head and a matching DFlash2 drafter on one and several
concurrent rows (`--rows`, `--tokens`, `--prompts FILE`) and shows which is fastest; output does not change with the mode.
`--drafters` and `--targets` also compare drafter precisions and other quantizations on disk, `--list` only lists the
modes, and `--write` saves the winner as `YUNSHU_DRAFT` / `YUNSHU_DRAFT_BITS` in the user config file.

## Local requests and connection errors

Requests from the CLI to a loopback address (`127.0.0.0/8`, `::1`, `localhost`) never go through `HTTP_PROXY` / `ALL_PROXY`
from the environment; other hosts keep the httpx defaults. When nothing listens at the URL, server-facing commands (`status`,
`top`, `chat`, the inference commands, `launch`, `diagnose server`) exit 1 with one message naming what failed and what to
do, and `kind: "unreachable"` under `--json`.

## Shell completion

```sh runnable
mkdir -p ~/.zfunc
yunshu completion zsh > ~/.zfunc/_yunshu
# Add to ~/.zshrc before compinit: fpath=(~/.zfunc $fpath)
# Then: autoload -Uz compinit; compinit

yunshu completion bash > ~/.yunshu-completion.bash
# Add to ~/.bashrc: source ~/.yunshu-completion.bash

mkdir -p ~/.config/fish/completions
yunshu completion fish > ~/.config/fish/completions/yunshu.fish
```

Scripts derive options/subcommands from the installed command tree. `completion`
prints a script without editing shell configuration; `--json completion zsh`
returns `{shell, script}`.

## Other commands and prior art

Inference: `complete`, `embed`, `tokenize`, `detokenize`, `rerank`, `classify`, `score`, `transcribe`,
`speak`, `voices`, `ocr`, `image`, `image-edit`, `image-variations`. Use each command's `--help` for model, payload and output arguments.
`config`, `cache`, `prepare`, `launch`, `statusline`, `eval`, `bench`, and `diagnose` keep
their interfaces; GPU diagnostics/benchmarks execute inference work.

The model lifecycle follows familiar [Ollama CLI](https://docs.ollama.com/cli) and
[LM Studio lms](https://lmstudio.ai/docs/cli) operations. Explicit repository/path
startup is also used by [llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
and [mlx_lm.server](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md).
The serve/inference/benchmark grouping was compared with the
[vLLM CLI](https://docs.vllm.ai/en/latest/cli/). These are UX references; Yunshu
accepts MLX checkpoints and does not imply checkpoint or runtime compatibility
with their other weight formats.
