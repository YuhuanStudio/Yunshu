# Contributing to Yunshu

Thank you for helping. [AGENTS.md](AGENTS.md) says what the project is for. By taking part you agree to the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Set up

You need an Apple Silicon Mac, [uv](https://github.com/astral-sh/uv) and [just](https://github.com/casey/just).

```bash
git clone https://github.com/YuhuanStudio/Yunshu.git
cd Yunshu
just setup
uv run python -m tests.support.cpu_models
```

`just setup` installs Python 3.14 dependencies with every extra. The last line downloads the small vocabulary the model
tests use. To run the server from your checkout: `YUNSHU_MODEL=/path/to/mlx-model just dev`.

## Check your change

```bash
just format
just lint
just test-unit
uv run scripts/dev/yunshu-verify preflight --base main --cand HEAD
```

- `just test-unit` uses 12 workers. With little memory, run `uv run pytest tests/unit -q`, which uses one process.
- `preflight` lists changed Python modules that no unit test covers. It runs no tests and needs no GPU.
- Changes to kernels, caches or scheduling also need the [quality check](frontend/docs/developers/verification.mdx).
- Changes in `frontend/`: `pnpm install --frozen-lockfile`, `pnpm test`, `pnpm build` and `pnpm test:browser`, with
  Node 22.18 or newer.

CI checks lint, types, the web console and the package on every pull request. It does not run the Python unit tests
there, so run them yourself.

`scripts/dev/ci-local <commit>` repeats the release build in a clean checkout. Set `YV_BUILD_ROOT` to a folder such as
`$HOME/yunshu-ci/build` first; the tests are run without access to its parent folder. `YUNSHU_CI_STAGE=cpu` leaves out
the unit tests. The full run uses the GPU and asks for the job queue, or for `YUNSHU_CI_OUTSIDE_GPUQ=1`.

## Where things live

| Folder | What is in it |
|---|---|
| `python/yunshu_engine/` | models, the round driver that serves every request, prefix cache, kernels |
| `python/yunshu_gateway/` | the APIs |
| `python/yunshu_console/` | the web console's own process; it never imports MLX |
| `python/yunshu_cli/`, `yunshu_client/`, `yunshu_common/` | commands, a small WebSocket client, shared helpers |
| `python/yunshu_verify/` | the verification tool; not in the package |
| `frontend/` | the web console and the documents shown in it |
| `tests/`, `scripts/`, `docs/` | tests, tools, reference documents |

## Rules and what enforces them

| Rule | Enforced by |
|---|---|
| Every `YUNSHU_*` setting is registered in `settings.py` and documented | `scripts/gen_config_docs.py` and its test |
| A deleted code path records where its function went | `tests/unit/test_refactor_parity.py` |
| Tests check behaviour, not source text | `tests/unit/test_no_new_source_text_tests.py` |
| Machine paths live in one module | `tests/unit/test_hostpaths_single_source.py` |
| The gateway does not use private names of the engine | `tests/unit/test_gateway_engine_private_names.py` |
| A fast kernel's conditions are a rule in `kernels/select.py` | `tests/unit/test_eligibility_registry.py` |
| Every feature is indexed and its guide linked | `tests/unit/test_feature_index.py` |
| Copied and patched code is recorded | `vendor.json` and `just vendor-check` |
| A lossless speed-up is kept however small; a lossy option is never the default | review |

After adding a setting, run `uv run python scripts/gen_config_docs.py` and
`PYTHONPATH=python uv run python frontend/scripts/gen_docs_config.py`.

## Kernel selection

Metal kernels compile at run time, so there is no build step. One registry, `python/yunshu_engine/kernels/select.py`,
decides whether a fast kernel may take a call.

- A kernel module registers a rule with `select.register(op, impl, rule)`. The rule returns `None` to accept, or a short
  constant reason to decline.
- Call sites ask `select.accepts(...)` or `select.select(...)`. Do not write a private check.
- Declines are counted by reason. With `YUNSHU_DEBUG_ROUTES=1`, `GET /debug/kernel-fallbacks` shows calls that no kernel
  accepted.

A new kernel needs a comparison of the same model before and after, covering both speed and output.

## Pull requests

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), for example
`fix(gateway): correct streaming keepalive interval`.

Open the pull request against `main` and fill in the template.

- Say what changes for the user.
- A bug fix has a test that fails without the fix.
- Say what you ran and what you did not check.
- Say if an AI tool helped, and review the result yourself, including sources and licences.
- Add user-visible changes to `[Unreleased]` in `CHANGELOG.md`. Removals and changed defaults follow the
  [compatibility policy](RELEASING.md#compatibility-and-deprecation-policy).
- Large architecture changes use the [RFC process](frontend/docs/developers/roadmap.mdx#lightweight-rfc-process).

Reviewers check correctness, scope, compatibility, failure and cancel behaviour, and the evidence. Code is ruff-formatted
with 88-character lines. Comments explain why. Labels are listed in [.github/LABELS.md](.github/LABELS.md).

## Licence

Contributions are licensed under the [Apache License 2.0](LICENSE).
