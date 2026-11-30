#!/bin/bash
# Run a command (a Playwright run, whose config starts a vite preview) so that nothing it started outlives it: the command runs in its own
# process group, and on exit, Ctrl-C or a TERM the whole group is stopped, the preview server included. Usage: scripts/pw-clean.sh npx playwright test ...
set -u
set -m
"$@" &
child=$!
stop() {
  trap - EXIT INT TERM
  kill -TERM -- "-$child" 2>/dev/null
  sleep 1
  kill -KILL -- "-$child" 2>/dev/null
}
trap stop EXIT INT TERM
wait "$child"
exit $?
