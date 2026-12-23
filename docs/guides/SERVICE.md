# Running Yunshu as a background service


> Console docs: the maintained, translated version of this page is `/docs/getting-started/service` (source `frontend/docs/getting-started/service.mdx`). This file stays as the repository-side reference read by tooling.
> The console's Docs section carries this guide in English, 繁體中文 and 简体中文 ([`frontend/docs/getting-started/service.mdx`](../../frontend/docs/getting-started/service.mdx)); this file is its GitHub-facing counterpart.

`yunshu service` manages per-user launchd agents (the engine and, as its own job, the console). It starts Yunshu at login, restarts it after a
crash (not after a clean stop), and writes its output to a rotating log file. It does not need root.
The primary files are:

| What | Where |
|---|---|
| launchd agent (engine) | `~/Library/LaunchAgents/com.yuhuanstudio.yunshu.plist` |
| launchd agent (console) | `~/Library/LaunchAgents/com.yuhuanstudio.yunshu.console.plist` (skipped with `--no-console`) |
| log | `~/Library/Logs/Yunshu/yunshu.log` (console: `console.log`) |

## Install

```bash
yunshu doctor -m ~/.yunshu/models/mlx-community/Qwen3.5-9B-MLX-4bit   # optional pre-check
yunshu service install -m ~/.yunshu/models/mlx-community/Qwen3.5-9B-MLX-4bit
```

`install` takes the options `yunshu serve` takes for what to serve and where (with no model or directory, the models directory is served, as `yunshu serve` does):

- `--model/-m`: a model folder or a Hugging Face repo id
- `--models-dir/-d`: a directory of models
- `--host`, `--port`: default `127.0.0.1:8000`
- `--config/-c`: a TOML settings file. The service reads this file on every start, so this is the
  place for settings you want to change later.
- `--set KEY=VALUE`: fixed at install time

More options:

- `--dry-run` prints the agent and changes nothing.
- `--no-start` writes the agent without starting it.
- `--force` replaces an installed agent.
- `--no-console` installs the engine only; `--console-port` sets the console job's port (default 8100).

When the engine has API keys, `install` also creates an admin key named `console` and saves its secret in
`~/.yunshu/console-engine-token` (0600, never in a plist) so the console job can read a keyed engine. A working
credential is kept on reinstall, a revoked one replaced; `YUNSHU_CONSOLE_ENGINE_TOKEN` and `YUNSHU_AUTH_TOKEN` take
precedence. Keys added after install need `yunshu service install --force`. On stop or restart the console job lets open
streams finish for `YUNSHU_CONSOLE_DRAIN_TIMEOUT` seconds (default 5, `0` cancels at once).

`install` runs the same model check as `yunshu doctor -m` first and refuses (exit 2) a model that fails it. `--set` refuses
secrets such as the auth token (exit 2), because a `--set` value is written into the launchd plist: save them in the user config
file (`yunshu config set YUNSHU_AUTH_TOKEN <value>`, a 0600 file) or in a `--config` file of your own.

The service runs `python -m yunshu_cli serve ...` with the Python of the installation that ran
`install`. After upgrading Yunshu in the same environment, run `yunshu service restart`. After
moving to a different environment, run `yunshu service install --force ...` again.

Settings exported in your shell are **not** copied into the service. Put them in the `--config`
file or pass them with `--set`. `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT` and `HF_HUB_OFFLINE` are
the exception: they are copied, so the service finds the same Hugging Face cache.

A config file looks like this (every name is in [CONFIGURATION.md](../CONFIGURATION.md)):

```toml
# ~/.yunshu/yunshu.toml
YUNSHU_AUTH_TOKEN = "change-me"
YUNSHU_DEFAULT_MAX_TOKENS = 4096
```

## Everyday commands

```bash
yunshu service status        # installed / running (pid) / healthy, plus paths
yunshu service logs -f       # follow the log
yunshu service logs -n 200 --console   # the last 200 lines of the console job's log (default 50 lines of the engine's)
yunshu service restart       # e.g. after editing the config file
yunshu service stop          # stop until the next login or `service start`
yunshu service start
yunshu service uninstall     # stop and remove the agent; models and logs stay
```

## Log rotation

`yunshu service rotate-logs` rotates the service log manually. Size / age rotation,
gzip archives and count / age retention use `YUNSHU_LOG_MAX_MB`,
`YUNSHU_LOG_ROTATE_HOURS`, `YUNSHU_LOG_KEEP` and `YUNSHU_LOG_RETENTION_DAYS`.
Secrets are redacted. The optional numbers-only serve log (`YUNSHU_SERVE_LOG`) is separate; see
[configuration](../CONFIGURATION.md).

## Uninstalling Yunshu completely

```bash
yunshu service uninstall
uv tool uninstall yunshu               # or: pipx uninstall yunshu
rm -rf ~/Library/Logs/Yunshu
rm -rf ~/.yunshu                       # downloaded models: check before deleting
rm -rf ~/.cache/yunshu                 # leftover text-engine SSD prefix cache of older versions
```

The prefix-cache SSD tier lives in `~/.yunshu/cache/apc` (covered by the line above) or in `YUNSHU_APC_DISK_DIR` if you set it; delete that directory too.
