# AGENTS.md

Guidance for coding agents working in this repository. `CLAUDE.md` is the full version; this is a short one.

## What Yunshu is

An **AI workbench that runs on one Mac**: chat, live talk, agents, a studio for pictures, video and speech, projects,
groups and notes, in the browser. Underneath is an inference engine for Apple Silicon (MLX) that other programs use through
the OpenAI, Anthropic, Gemini and Ollama APIs, with or without the workbench.

What matters: answers as good as the model gives them; time to the first token and decode speed, cold and cached; several
jobs at once on one Mac without choking it; complete APIs; pages that look and behave like YunUI's own. Several Macs working
as one is not current work. Describe only what the code verifiably does.

## Layout

| Folder | What is in it |
|---|---|
| `python/yunshu_engine/` | models, the round driver that serves every request, prefix cache, kernels |
| `python/yunshu_gateway/` | the APIs (FastAPI) |
| `python/yunshu_console/` | the workbench's own light process; it never imports MLX |
| `python/yunshu_cli/`, `yunshu_client/`, `yunshu_common/` | commands, a small WebSocket client, shared helpers |
| `python/yunshu_verify/` | the verification tool; not in the wheel |
| `frontend/` | the workbench's pages (React, YunUI) and the documents shown in it |
| `tests/`, `scripts/`, `docs/` | tests, tools, reference documents |

## Commands

```bash
just setup        # install with uv, the only package manager
just dev          # server on :8000 (YUNSHU_MODEL=/path/to/mlx-model)
just test-unit    # unit tests
just lint && just format
```

## Rules

- Settings: every `YUNSHU_*` goes through `python/yunshu_engine/settings.py`, never `os.environ`. After adding one:
  `uv run python scripts/gen_config_docs.py`.
- Every model runs on the same path: `round_driver/`, on one MLX thread. No second generation loop.
- A detokenizer belongs to one request; never pool it.
- A change of kernels, caches or scheduling needs `yunshu-verify quality` against the version before it
  ([how](docs/guides/VERIFICATION.md)). What lowers quality is an option, never the default.
- Pages use YunUI's own components and look. Texts exist in English, 繁體中文 and 简体中文.
- A repaired fault gets a test that fails without the repair. What users notice goes into `CHANGELOG.md`.
