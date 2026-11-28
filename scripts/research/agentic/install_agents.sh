#!/bin/sh
# Install the latest copies (override: OPENCODE_V, CLAUDE_V, CODEX_V) of the three coding-agent CLIs under the build volume, isolated from the user's Mac.
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
YVP_TEST_ENVS=${YV_TEST_ENVS:-$(dirname "$YVP_BUILD_ROOT")/yunshu-test-envs}

set -e
ROOT=${AGENTIC_CLIS:-${YVP_TEST_ENVS}/agentic-clis}
HOMEDIR=${AGENTIC_INSTALL_HOME:-${YVP_BUILD_ROOT}/agentic/install-home}
mkdir -p "$ROOT" "$HOMEDIR"
export HOME="$HOMEDIR" npm_config_cache="$ROOT/npm-cache" npm_config_update_notifier=false
npm install --prefix "$ROOT" --no-audit --no-fund \
  opencode-ai@"${OPENCODE_V:-latest}" @anthropic-ai/claude-code@"${CLAUDE_V:-latest}" @openai/codex@"${CODEX_V:-latest}"
# npm 12 blocks install scripts; run the two native-binary fetchers by hand.
(cd "$ROOT/node_modules/@anthropic-ai/claude-code" && node install.cjs)
(cd "$ROOT/node_modules/opencode-ai" && node postinstall.mjs)
for c in claude opencode codex; do "$ROOT/node_modules/.bin/$c" --version; done
# Anthropic sandbox-runtime (srt): the harness runs every agent under it (agents.py SRT_DIR); same isolated HOME.
SRTDIR=${AGENTIC_SRT:-${YVP_BUILD_ROOT}/srt}
mkdir -p "$SRTDIR"
npm install --prefix "$SRTDIR" --no-audit --no-fund @anthropic-ai/sandbox-runtime@"${SRT_V:-latest}"
test -f "$SRTDIR/node_modules/@anthropic-ai/sandbox-runtime/dist/cli.js"
