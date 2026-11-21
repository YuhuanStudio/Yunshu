# sourced by m3run: push a tree to the helper under a ref of its own, waiting out a contended ref lock (bounded).
# m3_push TOP SHA REF REMOTE   (env M3_PUSH_TRIES default 20, M3_PUSH_SLEEP default 3 seconds, GIT_BIN default git)
m3_push() {
  local top=$1 sha=$2 ref=$3 remote=$4 tries=${M3_PUSH_TRIES:-20} n=0 err
  while :; do
    if err=$(${GIT_BIN:-git} -C "$top" push -q -f "$remote" "$sha:$ref" 2>&1 >/dev/null); then return 0; fi
    n=$((n + 1))
    case $err in *"cannot lock ref"*|*"Unable to create"*|*"lock"*) ;; *) echo "m3run: push failed: $err" >&2; return 1 ;; esac
    [ $n -lt "$tries" ] || { echo "m3run: push still locked after $n tries: $err" >&2; return 1; }
    sleep "${M3_PUSH_SLEEP:-3}$(printf '.%d' $((RANDOM % 10)))"
  done
}
