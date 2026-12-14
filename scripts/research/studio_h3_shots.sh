#!/bin/zsh
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
# One real H3 clip through the console's Studio Video section: start `yunshu serve -m H3` on a port in 18990-18999, run the
# Studio's real-engine browser spec against it (Turbo, 5 s), kill -9 the server whatever happens.
#   usage: studio_h3_shots.sh SHOTS_DIR [H3_DIR]
# Run it through the GPU queue (quiet slot, the H3 q8 SSD-streamed peak is about 27 GiB):
#   scripts/dev/gpuq run --label studio-h3 --quiet --mem-gb 36 --timeout 25 -- scripts/research/studio_h3_shots.sh DIR
SHOTS=${1:?shots dir}; H3=${2:-${YVP_MODELS_SECONDARY}/H3-aux}
ROOT=${0:A:h:h:h}; PORT=18993
cd "$ROOT" || exit 2
export PYTHONPATH=$ROOT/python
# a test port on this machine only: the account key store would otherwise answer the browser with 401
export YUNSHU_AUTH_DISABLED=1
PY=${YUNSHU_PY:-$ROOT/.venv/bin/python}
LOG=${TMPDIR:-/tmp}/studio_h3_$PORT.log
$PY -m yunshu_cli serve -m "$H3" -p "$PORT" --host 127.0.0.1 > "$LOG" 2>&1 &
SP=$!
trap 'kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT INT TERM
for i in $(seq 1 300); do
  curl -s "localhost:$PORT/health" >/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -30 "$LOG"; exit 3; }
  sleep 1
done
curl -s "localhost:$PORT/health" >/dev/null || { echo "server never became healthy"; tail -30 "$LOG"; exit 3; }
echo "server up"
cd frontend || exit 2
export DOCS_PYTHON=$PY STUDIO_REAL=$SHOTS STUDIO_REAL_SECTIONS=video VITE_CONSOLE_PROXY=http://127.0.0.1:$PORT PLAYWRIGHT_PORT=18994 PLAYWRIGHT_PASS=rest
pnpm exec playwright test browser/studio-real.spec.ts --project=chromium -g "real video light-1440"
RC=$?
[ $RC -ne 0 ] && tail -30 "$LOG"
exit $RC
