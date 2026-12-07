# Your first local conversation


> Console docs: the maintained, translated version of this page is `/docs/getting-started/quickstart` (source `frontend/docs/getting-started/quickstart.mdx`). This file stays as the repository-side reference read by tooling.
Yunshu needs an Apple Silicon Mac with macOS 14 or later. An M5-class Mac needs macOS 26.2 or later for its NAX matrix-unit kernels.
On an older macOS, Yunshu still runs without them and logs `NAX disabled: macOS 26.2+ required (found X) — update macOS for full speed` at startup.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then install Yunshu with the vision runtime. Qwen3.5 and Qwen3.8 models need it, and it also serves their text requests:

```bash
uv tool install "yunshu[vision]" --python 3.13
yunshu --version
yunshu doctor
```

The base `yunshu` install serves text-only `mlx-lm` models. The `vision` extra adds support for vision-capable checkpoints. Audio, image generation and embeddings are separate extras; see the [package extras](../../pyproject.toml).

## Choose a model before downloading

Check what is already on disk:

```bash
yunshu model list
```

`yunshu model starters` lists the checkpoints that passed the real-server receipt in [model support](MODEL_SUPPORT.md) and marks which fit this Mac's memory.

A small first-run checkpoint is `mlx-community/Qwen3.5-0.8B-MLX-bf16`. It is a smoke-test model; choose a larger checkpoint for coding quality. Download once, then serve:

```bash
yunshu pull mlx-community/Qwen3.5-0.8B-MLX-bf16
yunshu doctor -m mlx-community/Qwen3.5-0.8B-MLX-bf16
yunshu serve -m mlx-community/Qwen3.5-0.8B-MLX-bf16
```

`pull` resumes an interrupted download and reuses complete models in Yunshu's model directory or the Hugging Face cache. You can also pass a local directory to `serve -m`, or use `yunshu serve /path/to/model`. Options such as `--port` work before or after the positional model; `--model` remains supported. For external model storage, set the directory **before** downloading:

```bash
yunshu config set models_dir /Volumes/MyModels/models
```

This changes where future downloads go; it does not move existing weights. An existing Hugging Face cache remains discoverable. [Configuration](../CONFIGURATION.md) shows effective values and their sources.

Which model to pick:

- Qwen3.8-27B, Qwen3.8-Flash-Next and the official Qwen4-35B-A3B are the fully tuned first-tier models.
- The rest of the Qwen3.5 family gets the same engine and speculative decoding.
- Every other mlx-lm or mlx-vlm model runs on the generic path: prefix cache, tools, constrained decoding and concurrency work, but there is no MTP or DFlash2 drafting.

[Model support](MODEL_SUPPORT.md) lists what each family gets.
A mixture-of-experts checkpoint larger than this Mac's memory budget loads with its rarely used experts streamed from disk ([expert streaming](EXPERT_STREAMING.md)). It is slower but gives the same output.
`yunshu doctor -m <model>` shows whether a model fits before you download it.

To choose between no speculation, the MTP head and a DFlash2 drafter by measurement, run `yunshu tune spec <model>` once the server setup works ([CLI guide](CLI.md#prepare-and-tune)).

For Qwen3.8-27B, pick a checkpoint from the [supported models table](../../README.md#supported-models) and check `doctor -m` for memory fit and drafter availability. Do not download an MTP sidecar as if it were a complete model.

## Check readiness, then chat

Keep the server terminal open. In another terminal:

```bash
curl --fail http://127.0.0.1:8000/health/ready
curl --fail http://127.0.0.1:8000/v1/models
yunshu chat
```

The readiness check returns HTTP 503 while the model loads, or if it cannot load. Wait for HTTP 200 before your first request.

`chat` connects to a running server. It does not download a model or start a server. Type `/help` for commands, `/clear` to clear the conversation and `/exit` (or Ctrl-D) to leave; see the [CLI guide](CLI.md#chat). Stop the server with Ctrl-C in its terminal.

If port 8000 is occupied, choose another explicit port:

```bash
yunshu serve -m mlx-community/Qwen3.5-0.8B-MLX-bf16 --port 8001
yunshu chat --url http://127.0.0.1:8001
```

Use the same port in readiness checks and client URLs. `serve` reports an unavailable port before it loads the model. If another process takes the port after that check, the final bind error is the one to trust.

## Send an API request

OpenAI clients use `/v1`; Anthropic clients use the host URL without `/v1`.

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'
```

For an agent, review the generated launch settings first:

```bash
yunshu launch claude --dry-run
yunshu launch codex --dry-run
yunshu launch opencode --dry-run
```

Then run the same command without `--dry-run`. The launcher reads the served model's real context window and capabilities. See [coding-agent compatibility](AGENT_COMPAT.md) for exact route coverage and configuration behavior, or [clients](CLIENTS.md) for SDK examples.

## Upgrade or run at login

```bash
uv tool upgrade yunshu
yunshu service install -m mlx-community/Qwen3.5-0.8B-MLX-bf16 --dry-run
```

Remove `--dry-run` to install the login service. See [service management](SERVICE.md) for logs, start/stop and uninstall. For a failure, run `yunshu doctor -m <model>` and follow [troubleshooting](TROUBLESHOOTING.md); check `/health/ready` rather than treating an open port as proof that a model is ready.
