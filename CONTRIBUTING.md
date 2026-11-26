# Contributing to Yunshu

Thank you for your interest in contributing to Yunshu! This guide covers the minimum you need to get a
working dev loop. Read [AGENTS.md](AGENTS.md) for the architectural scope and settings rules. By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Prerequisites

- macOS with Apple Silicon (M-series) — Yunshu requires macOS and a native arm64 Python.
- Python 3.13+ (the dev environment uses 3.14: `just setup` runs `uv sync --python 3.14`, and CI tests both 3.13 and 3.14)
- [uv](https://github.com/astral-sh/uv) package manager
- [just](https://github.com/casey/just) command runner (`brew install just`)

## Setup

```bash
git clone https://github.com/YuhuanStudio/Yunshu.git
cd Yunshu
just setup
```

This runs `uv sync --python 3.14 --all-extras --dev`. For a lighter
checkout, pick just the extras you need instead of `--all-extras`:

```bash
uv sync --extra omni          # mlx-vlm + torch — native Qwen3-Omni speech-to-speech (a supported capability)
uv sync --extra vision        # mlx-vlm (VLM / OCR)
uv sync --extra audio         # mlx-audio (ASR / TTS / Realtime voice cascade)
uv sync --extra generation    # torch + Pillow (image generation)
uv sync --extra embeddings    # mlx-embeddings (/v1/embeddings, /v1/rerank)
uv sync --all-extras          # everything — what most contributors want
```

## Development loop

```bash
just lint              # ruff check + mypy baseline gate
just format            # ruff format
just test-unit         # unit tests only (fast — no models needed)
just test              # unit suite (integration tests are opt-in, ignored by default)
just test-single tests/unit/test_foo.py   # one file
just test-tier cpu     # one tier of tests/unit: cpu (any host, no MLX), mlx, e2e (whole app / server) or gpu (real GPU / M5)
python3 scripts/dev/test_tiers.py          # how many test files each tier holds (--list cpu names them)
```

Every unit test carries one tier marker (`cpu`, `mlx`, `e2e`, `gpu`), decided per file by `tests/support/tiers.py` (an import of MLX, direct or through a
module that imports it at import time, makes a file `mlx`). The full suite (`just test-unit`, the M3 command) runs all tiers and keeps the skip budget.

Run `just dev` to start the gateway on `:8000` against a local model. CI runs lint, type, frontend and package checks on pushes/PRs; the macOS unit suite runs on
release/manual triggers. Run the full unit suite locally before handoff. See
[the hardware validation plan](docs/guides/HARDWARE_VALIDATION.md) for planned coverage.

## Where things live

Yunshu is a flat monorepo (no `yunshu/` subdir):

| Package | Directory | Responsibility |
|---------|-----------|----------------|
| Gateway | `python/yunshu_gateway/` | FastAPI HTTP server, OpenAI/Anthropic/MCP/Realtime routers |
| Engine | `python/yunshu_engine/` | Inference engine (text + vision + audio + image) |
| CLI | `python/yunshu_cli/` | `yunshu serve / chat / model / ...` |
| Console server | `python/yunshu_console/` | The console process: serves the web console and docs, proxies to the engine, records history; never imports MLX |
| Client | `python/yunshu_client/` | Minimal Python client for the text WebSocket (`/v1/stream`) |
| Console UI | `frontend/` | Web console and its docs section (`frontend/docs/`, MDX in en, zh-TW and zh-CN) |

> **Note:** `python/yunshu_engine/` is being actively refactored by the owner. If your change is
> engine-side, coordinate before opening a large PR.

Yunshu builds on MLX and includes custom and vendored Metal kernels. They compile at runtime;
there is no separate kernel build step. Adopt a kernel only with a same-checkpoint end-to-end
A/B and output checks. Performance priorities are decode, cold/cached TTFT and prefix reuse.

Whether a fast kernel may take a call (shape, dtype, quantization, device capability) is one registry,
`python/yunshu_engine/kernels/select.py`. A kernel module registers a rule once with
`select.register(op, impl, rule)`; a rule is a pure function returning `None` to accept or a short constant
reason to decline, and call sites ask `select.accepts(op, impl, shape, dtype, quant, ...)` or
`select.select(op, ...)` instead of keeping a private `eligible()` / `supported()` predicate. Every decline is
counted as the engagement counter `select.decline.<op>.<impl>.<reason>` (`select.declines()` returns them); a
call that no impl of an op takes also records a `select_<op>` fallback, shown by `GET /debug/kernel-fallbacks` (with `YUNSHU_DEBUG_ROUTES=1`);
asking for an unregistered `(op, impl)` counts an `unregistered` decline. Reasons are constants because they
become counter names. `tests/unit/test_eligibility_registry.py` replays recorded decision tables
(`tests/fixtures/eligibility/`, written by `scripts/research/elig_oracle.py record`) and checks that every
call site queries a registered rule, so a new gate belongs in the registry, not in a private function.

## Commit & PR conventions

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(cli): add `yunshu pull` subcommand
fix(gateway): correct streaming SSE keepalive interval
docs(readme): clarify non-goals
```

Open a PR against `main`. Include:

- **What** changed and **why**
- `just test-unit` output (counts)
- A benchmark comparison only if your change touches the hot path

## Code style

- **Python:** ruff-formatted, 88-char line, Python 3.13+ (develop on 3.14). `just lint` is authoritative.
- Comments explain the **why** (hidden constraint, subtle invariant, workaround), not the what.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE).


## Review expectations

Keep changes focused and explain the user-visible before/after behavior. Fixes
need a regression test that fails before the fix. Document commands, results and
anything unverified; doc-only changes do not need model benchmarks. Disclose AI
assistance and review the result yourself, including sources and license notices.

A reviewer checks correctness, project scope, compatibility, failure/cancellation
behavior and evidence before recommending a merge. Maintainers resolve substantive
objections and record tradeoffs. Hot-path changes need same-checkpoint output
checks and end-to-end measurements; a faster isolated kernel alone is insufficient.

Public settings belong in the settings registry; regenerate CONFIGURATION.md.
List API/CLI/default changes and migration steps in Unreleased. Stable interfaces
follow the [deprecation policy](RELEASING.md#compatibility-and-deprecation-policy).
Large architecture changes use the [RFC process](docs/ROADMAP.md#lightweight-rfc-process).
Triage uses the [label vocabulary](.github/LABELS.md).

## Standing engineering rules and where they are enforced

| Rule | Enforced by |
|---|---|
| A deleted path needs a parity row (mechanism, where it lives now or why it is not needed, evidence) | `yunshu_verify.refactor_parity`, `tests/unit/test_refactor_parity.py` |
| Tests verify behaviour, not the implementation's source text | `tests/unit/test_no_new_source_text_tests.py` (new offenders fail; the known list in `tests/fixtures/source_text_tests_known.txt` only shrinks; a repo-wide structure guard carries `# source-scan: reason`) |
| Every `YUNSHU_*` setting is registered and documented | `python/yunshu_engine/settings.py`, `scripts/gen_config_docs.py`, the configuration-doc test |
| Machine paths live in one module | `tests/unit/test_hostpaths_single_source.py` |
| Gateway code does not reach into engine private names | `tests/unit/test_gateway_engine_private_names.py` (known list only shrinks) |
| A fast kernel's eligibility is a rule in `kernels/select.py`, never a private predicate; every decline is counted | `tests/unit/test_eligibility_registry.py` |
| Every shipped feature is indexed and linked from the READMEs | `tests/unit/test_feature_index.py` |
| Upstream copies, patches and pins are registered and checked | `vendor.json`, `just vendor-check`, run weekly by the daily verification tick ([guide](docs/guides/VENDOR_SYNC.md#weekly-check)) |
| Lossless optimizations are never deleted for being small, and a lossy option never becomes the default | review rule; the settings registry carries `decide=` / `added=` for experimental flags |
| Look at prior work (guides, `ORIGINAL_IDEAS`, git log) before starting a direction; improve Yunshu before measuring others | review rule |

## Local CI and shared GPU verification

`scripts/dev/ci-local <commit-sha>` reproduces release build-and-check in a clean
Python 3.14 checkout: lint/format/mypy, frontend type/tests/build and YunUI checks, sandboxed unit tests, package build, twine validation
and wheel-install smoke. It is CPU only. Use `nice -n 15` for heavy test/build
commands on a shared benchmark Mac. The user docs live in the console (`frontend/docs/`);
`docs/*.md` stay the GitHub-facing reference. Focused public-doc checks are:

```bash
nice -n 15 uv run pytest tests/unit/test_public_docs.py tests/unit/test_doc_source_consistency.py -q
uv run python scripts/gen_config_docs.py --check
PYTHONPATH=python uv run python frontend/scripts/gen_docs_config.py   # regenerate the console's configuration pages
nice -n 15 uv run pytest tests/unit/test_docs_routes.py -q   # docs name only routes the server registers
(cd frontend && pnpm test)   # includes the docs link and heading-anchor check
uv run python scripts/dev/api_coverage.py
```

On the project's shared test machine, every model run goes through
`scripts/dev/gpuq`; run candidate comparisons through [`yunshu-verify ab`](docs/guides/VERIFICATION.md)
with distinct committed base/candidate SHAs. A queue job being done is insufficient:
read its exit status and complete output record. Timing jobs use `--quiet`;
correctness jobs do not. Labels identify their owner; experimental work uses
priority -1 (>=80 GB uses -2). Priority 0 is reserved for designated snapshot/sync
work; do not use positive priorities. Servers share ports 18990–18999 and wait
for a free port. Never stop a user's server to make a test fit.

`gpuq submit --gate` moves a gate ahead of same-priority backlog. Declared short
jobs (`--timeout` <=10 minutes or `--short`) may interleave between long cells,
without preempting active work. See `scripts/dev/gpuq --help` for current options.
On the M3 helper, `scripts/dev/m3_provision_srt.sh` installs the `srt` sandbox CLI and a standalone Node into the helper checkout's git-excluded `.m3-home/` and copies the Qwen vocab-only GGUF; `m3run` then exports `YUNSHU_TEST_SRT_BIN` and `QWEN_VOCAB_GGUF` when those files exist, so the code-execution tests and the CPU-lane tests (a tiny Qwen tokenizer built from that GGUF by `tests/support/cpu_models.py`) run there instead of skipping. The suite carries a skip budget (the run fails with `SKIP BUDGET EXCEEDED` above it); the remaining skips are hardware-only (M5 GPU / NAX / gpuq-only) or need M5-only data.
Documentation-only changes can use `scripts/dev/yunshu-verify preflight --base <parent> --cand <commit>` without GPU jobs (CPU only; it maps the changed modules to unit tests).

For release planning, `scripts/dev/release_check <commit-sha> --dry-run` prints the
SHA-pinned checklist without CI, trees or GPU jobs. Maintainers run the real command
only when ready to schedule model checks: ci-local first, then gate, M3 sweep,
agent compatibility and a separately collected informational agentbench (priority -3).
See [Releasing](RELEASING.md) for the blocking stages and collection steps.
