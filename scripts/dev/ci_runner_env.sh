# The environment of a GitHub Actions macOS runner step, as the unit suite sees it (sourced by ci-local and
# ci_emulate_runner). Actions sets CI / GITHUB_ACTIONS (typer then forces a boxed, ANSI-coloured help even without a
# TTY), exports no TERM / COLUMNS / LINES, and no colour switch.
ci_runner_env_args() {
  printf '%s\n' "-u" "TERM" "-u" "COLUMNS" "-u" "LINES" "-u" "NO_COLOR" "-u" "FORCE_COLOR" \
    "CI=true" "GITHUB_ACTIONS=true" "RUNNER_OS=macOS"
}
