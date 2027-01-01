#!/bin/zsh
# Yunshu release gate: is main usable enough to ship? (frontend/docs/developers/release-gate.mdx)
#
#   zsh scripts/release/gate.sh                         # install, serve-27b, families, soak
#   STAGE=install,serve-27b zsh scripts/release/gate.sh # any subset, comma-separated
#   STAGE=service GATE_SERVICE=1 zsh scripts/release/gate.sh   # loads a real launchd agent
#
# Stages: install serve-27b families soak agent-sessions service (soak = soak-mmlu + soak-realistic, selectable
# separately: `yunshu-verify gate` runs and records each stage on its own so a rerun skips what passed). Model paths come from the environment
# or scripts/research/local.env (gitignored; names in scripts/release/local.env.example).
# Everything the gate installs or writes lives under $GATE_ROOT (HOME, uv tool dirs,
# caches), never in your real ~/.yunshu or ~/.local. Every check prints PASS/FAIL/SKIP
# into $OUT/results-<time>.jsonl; the run ends with a table and exits 1 on any FAIL.
set -u
setopt NULL_GLOB
cd "$(dirname "$0")/../.."
ROOT=$PWD
[ -f scripts/research/local.env ] && source scripts/research/local.env
eval "$(python3 python/yunshu_verify/paths.py --sh)"   # YVP_* machine paths: one source (release snapshots have no local.env)

GATE_ROOT=${GATE_ROOT:-$HOME/.cache/yunshu/gate}
OUT=${OUT:-docs/research/runs/$(date +%Y-%m-%d)-release-gate}
STAGE=${STAGE:-install,serve-27b,families,soak,agent-sessions}
PORT=${PORT:-18764}
URL=http://127.0.0.1:$PORT
PY=${PY:-$ROOT/.venv/bin/python}           # harness interpreter (the repo venv)
MODELS_DIR=${GATE_MODELS_DIR:-$HOME/.yunshu/models}
PULL_REPO=${PULL_REPO:-Jundot/Qwen3.8-27B-oQ4e-mtp}   # already in MODELS_DIR: must not download
SOAK_MINUTES=${SOAK_MINUTES:-30}
MMLU_BASELINE=${MMLU_BASELINE:-249}        # 27B MMLU-Pro 300 b8, 2026-09-29 (ragged default)
MMLU_TOLERANCE=${MMLU_TOLERANCE:-3}
# families that only the Flash-Next / generic layers serve: speed rows against stock mlx-vlm (checkpoints may be overridden)
M_FLASHNEXT=${M_FLASHNEXT:-$YVP_M_FLASHNEXT}
M_GEMMA_E2B=${M_GEMMA_E2B:-$YVP_M_GEMMA_E2B}

mkdir -p $OUT $GATE_ROOT
OUT=${OUT:A}
RESULTS=$OUT/results-$(date +%H%M%S).jsonl
GH=$GATE_ROOT/home                         # HOME for every yunshu command and server
rm -rf $GH/.yunshu/cache                   # each gate starts cold; caches from earlier gates are not kept
trap 'rm -rf $GH/.yunshu/cache' EXIT
BV=$GATE_ROOT/bin-vision/yunshu            # README quickstart install: yunshu[vision]
BA=$GATE_ROOT/bin-all/yunshu               # yunshu[all]: audio, omni, generation too
export UV_CACHE_DIR=$GATE_ROOT/uv-cache UV_PYTHON_INSTALL_DIR=$GATE_ROOT/uv-python
YENV=(env HOME=$GH HF_HOME=$GH/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      YUNSHU_MODELS_DIR=$MODELS_DIR)
CLIENT=(uv run --no-project --quiet --python 3.14 --with openai --with anthropic
        --with httpx --with pillow python $ROOT/scripts/release/gate_checks.py
        --results $RESULTS)

log(){ echo "$(date +%H:%M:%S) $*"; }
has(){ [[ ",$STAGE," == *",$1,"* ]]; }
rec(){ $PY $ROOT/scripts/release/gate_checks.py --results $RESULTS record "$@"; }
# A client process that dies before recording its rows (dependency resolve, SDK import) must fail the stage.
client(){  # $1 check prefix, rest: gate_checks.py subcommand + args
  local pfx=$1; shift
  ${CLIENT[@]} --prefix $pfx "$@" || rec ${pfx}client FAIL "client step '$1' exited non-zero"
}
jget(){ $PY -c "import json,sys; d=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; s=[x for x in d if x.get('kind')=='summary'][-1]; print(eval(sys.argv[2], {}, s))" "$@" 2>/dev/null; }
# Memory returns: the footprint after the idle must come back to within 4 GiB of the start
# once the prefix cache's resident bytes (APC, held by design up to its RAM budget) are
# subtracted from both ends; without APC figures the raw footprints are compared.
mem_returns(){  # $1 check name, $2 start, $3 end, $4 start ex-APC, $5 end ex-APC, $6 start APC, $7 end APC
  local a=$2 b=$3 detail
  if [[ $4 != None && $5 != None && -n $4 && -n $5 ]]; then a=$4 b=$5
    detail="start $2, end $3 GiB; prefix cache + allocator pool hold $6 -> $7 GiB, so $4 -> $5 GiB without them"
  else detail="start $2, end $3 GiB after idle (no prefix-cache figure)"; fi
  $PY -c "import sys; sys.exit(0 if float('$b') - float('$a') < 4 else 1)" \
    && rec $1 PASS "$detail" || rec $1 FAIL "$detail"
}
port_free(){ ! curl -s -m 2 -o /dev/null $URL/health; }
serve(){  # $1 binary, $2 model, $3 log -> sets YP; 0 when ready
  ${YENV[@]} $1 serve -m $2 -p $PORT > $3 2>&1 &
  YP=$!
  for i in $(seq 1 450); do
    curl -s -m 2 $URL/health/ready 2>/dev/null | grep -q '"ready":true' && return 0
    kill -0 $YP 2>/dev/null || return 1
    sleep 2
  done
  return 1
}
stop(){ kill -INT $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || return 0; sleep 1; done; kill -9 $1 2>/dev/null; }
log_clean(){  # $1 check name, $2 server log
  local n=$(grep -c "Traceback" $2)
  if [ $n = 0 ]; then rec $1 PASS "no Traceback in $(basename $2)"
  else rec $1 FAIL "$n Traceback(s) in $(basename $2): $(grep -m1 -E '^[A-Za-z_.]+(Error|Exception)' $2 | cut -c1-160)"; fi
}
record_refs(){  # $1 label, $2 model dir: the in-process engine and the stock server measured ALONE, before the Yunshu server loads
  # (Flash-Next is a 77 GB checkpoint: server + in-process engine + stock server together peaked at 138 GB and swapped)
  local label=$1 mpath=$2
  ${YENV[@]} $GATE_ROOT/tool-all/yunshu/bin/python scripts/release/check_server_path.py --url $URL --model $mpath \
    --record $OUT/family-$label-inproc.json > /dev/null 2> $OUT/family-$label-record-inproc.log \
    || rec families.$label.record_inprocess FAIL "in-process reference run failed (family-$label-record-inproc.log)"
  ${YENV[@]} $PY scripts/release/check_stock_speed.py --url $URL --model $mpath --served-name x \
    --stock-log $OUT/family-$label-stock-server.log --record $OUT/family-$label-stock-rec.json > $OUT/family-$label-record-stock.json \
    2> $OUT/family-$label-record-stock.log \
    || rec families.$label.record_stock FAIL "stock reference run failed (family-$label-record-stock.log)"
}
family_speed(){  # $1 label, $2 model dir, then: identity (server vs in-process text + speed) and/or stock (floor vs mlx-vlm)
  local label=$1 mpath=$2; shift 2
  local sname=$(curl -s -m 5 $URL/v1/models | $PY -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
  local kind out sj sps spc detail
  for kind in "$@"; do
    out=$OUT/family-$label-$kind.json
    if [ $kind = identity ]; then
      sj=$(${YENV[@]} $GATE_ROOT/tool-all/yunshu/bin/python scripts/release/check_server_path.py --url $URL \
        --retry-contended --text-check ${TEXT_CHECK:-exact} ${REPLAY_INPROC:+--replay} ${REPLAY_INPROC:-} --model $mpath --served-name "$sname" --server-log $OUT/family-$label-server.log \
        --output $out 2> $OUT/family-$label-$kind.log | tail -1)
    else
      sj=$(${YENV[@]} $PY scripts/release/check_stock_speed.py --url $URL --retry-contended --model $mpath \
        --served-name "$sname" --stock-log $OUT/family-$label-stock-server.log ${REPLAY_STOCK:+--replay} ${REPLAY_STOCK:-} --output $out 2> $OUT/family-$label-$kind.log | tail -1)
    fi
    sps=$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["status"])' "$sj" 2>/dev/null)
    spc=$($PY -c 'import json,sys; print(str(json.loads(sys.argv[1]).get("contended", False)).lower())' "$sj" 2>/dev/null)
    detail=$($PY -c "import json,sys; d=json.loads(sys.argv[1]); print(f\"geomean {d['geomean_ratio']} (min {d['min_geomean']}), worst {d['worst_ratio']} (floor {d['min_ratio']}), same text {d['same_text']}, text sane {d.get('text_sane')}\")" "$sj" 2>/dev/null)
    case $sps in
      PASS|CONTENDED) rec families.$label.$kind $sps "${detail:-CPU contention; rerun}" --contended "${spc:-true}" ;;
      *) rec families.$label.$kind FAIL "${detail:-could not measure ($label-$kind.log)}" --contended "${spc:-false}" ;;
    esac
  done
}
need_bin(){ [ -x $1 ] && return 0; rec $2 FAIL "$1 missing: run STAGE=install first"; return 1; }

STAGE=$($PY $ROOT/scripts/release/gate_stages.py "$STAGE") || exit 2   # the stage table python/yunshu_verify/gate_stages.toml is the one vocabulary
log "gate: stages=$STAGE out=$OUT"
port_free || { rec gate.port FAIL "something already answers on $URL"; STAGE=; }

# ── 1. install: build, clean isolated installs, first-run commands ───────────────────
if has install; then
  log "stage install"
  rm -rf $GATE_ROOT/dist $GATE_ROOT/tool-* $GATE_ROOT/bin-* $GH
  mkdir -p $GATE_ROOT/dist $GH
  # the package as the release workflow makes it: pinned, and without what cannot be a requirement
  cp pyproject.toml $OUT/pyproject.before
  if $PY scripts/release/release_metadata.py pin > $OUT/install-build.log 2>&1 \
      && uv build --out-dir $GATE_ROOT/dist >> $OUT/install-build.log 2>&1; then
    rec install.build PASS "$(cd $GATE_ROOT/dist && ls | tr '\n' ' ')"
  else rec install.build FAIL "uv build failed (install-build.log)"; fi
  cp $OUT/pyproject.before pyproject.toml
  WHEEL=$(ls $GATE_ROOT/dist/*.whl 2>/dev/null | head -1)
  # the published package pins these exactly (release_metadata.py pin); an unpinned install would test newer versions
  $PY scripts/release/release_metadata.py constraints > $OUT/install-constraints.txt \
    || rec install.constraints FAIL "no tested versions in uv.lock"
  for flavor in vision all; do
    parts=$flavor; [ $flavor = all ] && parts=all,imagegen  # the picture engines are installed by name
    if [ -n "$WHEEL" ] && UV_TOOL_DIR=$GATE_ROOT/tool-$flavor UV_TOOL_BIN_DIR=$GATE_ROOT/bin-$flavor \
        uv tool install --python 3.14 --constraints $OUT/install-constraints.txt "yunshu[$parts] @ $WHEEL" > $OUT/install-$flavor.log 2>&1; then
      rec install.uv_tool_$flavor PASS "$GATE_ROOT/bin-$flavor/yunshu"
    else rec install.uv_tool_$flavor FAIL "uv tool install failed (install-$flavor.log)"; fi
  done
  # and, as the page says, their own step: mflux asks for an older MLX, so no published package can require it
  if ${YENV[@]} $GATE_ROOT/bin-all/yunshu install imagegen > $OUT/install-imagegen.log 2>&1 \
      && $GATE_ROOT/tool-all/yunshu/bin/python -c 'import mflux' 2>> $OUT/install-imagegen.log; then
    rec install.imagegen PASS "yunshu install imagegen"
  else rec install.imagegen FAIL "the picture engines could not be installed (install-imagegen.log)"; fi
  if need_bin $BV install.cli; then
    want=$($PY -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
    got=$(${YENV[@]} $BV --version 2>&1)
    [[ $got == *$want* ]] && rec install.version PASS "$got" || rec install.version FAIL "want $want, got $got"
    if ${YENV[@]} $BV --json doctor --port $PORT > $OUT/install-doctor.json 2>$OUT/install-doctor.err; then
      rec install.doctor PASS "no failed checks"
    else rec install.doctor FAIL "$($PY -c "import json;d=json.load(open('$OUT/install-doctor.json'));print([c['name']+': '+c['detail'] for c in d['checks'] if c['status']=='fail'])" 2>&1 | cut -c1-300)"; fi
    n=$(${YENV[@]} $BV --json model list 2>/dev/null | $PY -c "import json,sys; print(len(json.load(sys.stdin)['models']))" 2>/dev/null)
    [ "${n:-0}" -gt 0 ] && rec install.model_list PASS "$n models in $MODELS_DIR" || rec install.model_list FAIL "no models listed in $MODELS_DIR"
    st=$(${YENV[@]} $BV --json pull $PULL_REPO 2>/dev/null | $PY -c "import json,sys; print(json.load(sys.stdin).get('status'))" 2>/dev/null)
    [ "$st" = present ] && rec install.pull_refuses_redownload PASS "$PULL_REPO already on disk" \
      || rec install.pull_refuses_redownload FAIL "status=$st (expected present, offline so nothing downloaded)"
    tmpdir=$GATE_ROOT/models-elsewhere
    if ${YENV[@]} $BV config set models_dir $tmpdir > /dev/null 2>&1 \
        && grep -q "$tmpdir" $GH/.yunshu/config.toml 2>/dev/null \
        && ${YENV[@]} $BV config unset models_dir > /dev/null 2>&1; then
      rec install.config_set_models_dir PASS "written to $GH/.yunshu/config.toml and removed"
    else rec install.config_set_models_dir FAIL "config set/unset models_dir did not round-trip"; fi
    if ${YENV[@]} $BV service install -m $PULL_REPO --port $PORT --dry-run > $OUT/install-service.txt 2>&1 \
        && grep -q "plist\|Label" $OUT/install-service.txt && [ ! -e $GH/Library/LaunchAgents ]; then
      rec install.service_dry_run PASS "plist printed, nothing written"
    else rec install.service_dry_run FAIL "see install-service.txt"; fi
  fi
fi

# ── 2. serve-27b: the tier-1 model on the installed quickstart binary ───────────────
if has serve-27b; then
  log "stage serve-27b"
  if [ -z "${M:-}" ] || [ ! -d "$M" ]; then rec serve-27b.model FAIL "M (Qwen3.8-27B) not set or missing"
  elif need_bin $BV serve-27b.boot; then
    if serve $BV $M $OUT/27b-server.log; then
      rec serve-27b.boot PASS "ready on $URL (pid $YP)"
      rm -f $OUT/27b-matrix.jsonl $OUT/27b-concurrency.jsonl
      $PY scripts/research/bench_engine_matrix.py --url $URL --model Qwen3.8-27B --engine gate-27b \
        --checkpoint $M --pid $YP --note "release gate" --output $OUT/27b-matrix.jsonl > $OUT/27b-matrix.log 2>&1
      ok=$(jget $OUT/27b-matrix.jsonl "f\"{ok}/{total} {failed}\"")
      [[ $ok == 34/34* ]] && rec serve-27b.matrix PASS "$ok" || rec serve-27b.matrix FAIL "${ok:-no summary (27b-matrix.log)}"
      client serve-27b. sdk --url $URL
      client serve-27b. cancel --url $URL
      client serve-27b. long --url $URL --tokens 32768
      $PY scripts/research/probe_concurrency.py --url $URL --model Qwen3.8-27B --n 8 \
        --note "release gate" --output $OUT/27b-concurrency.jsonl > /dev/null 2>&1
      qa=$(jget $OUT/27b-concurrency.jsonl "f\"{qa_concurrent_ok}/{qa_n} agg {aggregate_tps} tok/s\"")
      [[ $qa == 8/8* ]] && rec serve-27b.concurrency PASS "$qa" || rec serve-27b.concurrency FAIL "${qa:-no summary}"
      # In-process side runs on the INSTALLED tool interpreter: the repo venv can pin different
      # mlx / mlx-vlm builds, and a different build shifts greedy near-ties (same text fails).
      # The server must decode as fast as the engine in-process on the same prompt
      # (same greedy tokens); a per-token serving overhead fails the gate.
      sp=$(${YENV[@]} $GATE_ROOT/tool-vision/yunshu/bin/python scripts/release/check_server_path.py --url $URL \
        --retry-contended --model $M --server-log $OUT/27b-server.log --output $OUT/27b-server-path.json 2> $OUT/27b-server-path.log | tail -1)
      spd=$($PY -c "import json,sys; d=json.loads(sys.argv[1]); print(f\"server/in-process geomean {d['geomean_ratio']} (min {d['min_geomean']}), worst {d['worst_ratio']} (floor {d['min_ratio']}), same text {d['same_text']}, spec {d['spec']}: \" + ', '.join(f\"{c['task']}@{c['context']} {c['server_tps']}/{c['inprocess_tps']}\" for c in d['cases']))" "$sp" 2>/dev/null)
      # The checker preserves both attempts, retries contamination once, and
      # reports CONTENDED when no quiet timing result was obtained (gate rc 3).
      sps=$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["status"])' "$sp" 2>/dev/null)
      spc=$($PY -c 'import json,sys; print(str(json.loads(sys.argv[1]).get("contended", False)).lower())' "$sp" 2>/dev/null)
      case $sps in
        PASS|CONTENDED) rec serve-27b.server_path $sps "${spd:-CPU contention; rerun}" --contended "${spc:-true}" ;;
        *) rec serve-27b.server_path FAIL "${spd:-could not measure (27b-server-path.log)}" --contended "${spc:-false}" ;;
      esac
    else rec serve-27b.boot FAIL "server did not become ready (27b-server.log)"; fi
    stop $YP
    log_clean serve-27b.log_clean $OUT/27b-server.log
  fi
fi

# ── 3. families: one server per model, short smoke per modality ─────────────────────
if has families; then
  log "stage families"
  say -o $OUT/asr.wav --file-format=WAVE --data-format=LEI16@16000 \
    "The quick brown fox jumps over the lazy dog." 2>/dev/null
  FAMILIES=(
    "qwen35-0.8b|M_QWEN35_08B|chat,stream"
    "qwen35-9b-4bit|M_QWEN35_9B|chat,stream,tools,schema,image"
    "text-lm|M_TEXT_LM|chat,stream,tools,schema"
    "gemma4-e4b|M_GEMMA|chat,stream,tools,image"
    "gemma4-e2b|M_GEMMA_E2B|chat,stream"
    "flashnext|M_FLASHNEXT|chat,stream"
    "glm-ocr|M_OCR|ocr"
    "asr|M_ASR|asr"
    "tts|M_TTS|tts"
    "qwen3-omni|M_OMNI|chat"
    "image-gen|M_IMAGE|imagegen"
  )
  if need_bin $BA families.binary; then
    for spec in $FAMILIES; do
      label=${spec%%|*}; rest=${spec#*|}; var=${rest%%|*}; kinds=${rest#*|}
      mpath=${(P)var:-}
      if [ -z "$mpath" ] || [ ! -e "$mpath" ]; then
        rec families.$label SKIP "$var not set or missing (scripts/research/local.env)"; continue
      fi
      log "family $label"
      unset REPLAY_INPROC REPLAY_STOCK
      rm -f $OUT/family-$label-inproc.json $OUT/family-$label-stock-rec.json
      if [ $label = flashnext ]; then
        record_refs $label $mpath
        [ -s $OUT/family-$label-inproc.json ] && REPLAY_INPROC=$OUT/family-$label-inproc.json
        [ -s $OUT/family-$label-stock-rec.json ] && REPLAY_STOCK=$OUT/family-$label-stock-rec.json
      fi
      if serve $BA $mpath $OUT/family-$label-server.log; then
        rec families.$label.boot PASS "$(basename $mpath)"
        client families.$label. family --url $URL --kinds $kinds --audio $OUT/asr.wav
        case $label in
          flashnext) TEXT_CHECK=sane family_speed $label $mpath identity stock ;;  # Qwen4 prefill = stock quantized matmul (quality gate, not bit identity): sane text + speed, then the stock floor
          gemma4-e2b) family_speed $label $mpath stock ;;          # generic layer: speed floor against stock mlx-vlm
        esac
      else rec families.$label.boot FAIL "not ready (family-$label-server.log)"; fi
      stop $YP
      log_clean families.$label.log_clean $OUT/family-$label-server.log
      sleep 3
    done
  fi
fi

# ── 4. soak: MMLU-Pro 300 b8 accuracy + a mixed realistic soak, memory returns ───────
if has soak || has soak-mmlu || has soak-realistic; then
  log "stage soak"
  SOAK_MMLU=0; SOAK_REAL=0
  { has soak || has soak-mmlu; } && SOAK_MMLU=1
  { has soak || has soak-realistic; } && SOAK_REAL=1
  MMLU_DATA=${MMLU_DATA:-$ROOT/reference/omlx/omlx/eval/data/mmlu_pro_test.jsonl}  # inputs of the MMLU-Pro soak
  MMLU_IDS=${MMLU_IDS:-$HOME/Downloads/Qwen3.8-27B-oQ4e-mtp_mmlu_pro.json}
  if [ -z "${M:-}" ] || [ ! -d "$M" ]; then rec soak.model FAIL "M (Qwen3.8-27B) not set or missing"
  elif [ ! -f $MMLU_DATA ] || [ ! -f $MMLU_IDS ]; then
    rec soak.inputs FAIL "need $MMLU_DATA (reference/omlx clone) and the question-id file $MMLU_IDS"
  elif need_bin $BV soak.boot; then
    if serve $BV $M $OUT/soak-server.log; then
      rm -f $OUT/soak-mmlu.jsonl $OUT/soak-realistic.jsonl
      if [ $SOAK_MMLU = 1 ]; then
      log "soak mmlu"
      $PY scripts/research/soak_mmlu_pro.py --url $URL --model Qwen3.8-27B --pid $YP \
        --ids $MMLU_IDS --note "release gate" --output $OUT/soak-mmlu.jsonl 2>&1 | tee $OUT/soak-mmlu.log
      s=$(jget $OUT/soak-mmlu.jsonl "f\"{correct} {errors} {n} {time_s} {tok_per_s} {start_footprint_gib} {max_footprint_gib} {end_footprint_gib} {start_footprint_ex_apc_gib} {end_footprint_ex_apc_gib} {start_apc_gib} {end_apc_gib}\"")
      if [ -z "$s" ]; then rec soak.mmlu FAIL "no summary (soak-mmlu.log)"
      else
        read correct errors n secs tps m0 mmax m1 x0 x1 q0 q1 <<< "$s"
        d=$(( MMLU_BASELINE - correct ))  # only a drop fails; a rise past the band is noise or a better baseline
        detail="$correct/$n, $errors errors, $(( ${secs%.*} / 60 )) min, $tps tok/s, footprint $m0 -> max $mmax -> $m1 GiB"
        [ $n = 300 ] && [ $errors = 0 ] && [ $d -le $MMLU_TOLERANCE ] \
          && rec soak.mmlu PASS "$detail" || rec soak.mmlu FAIL "$detail (baseline $MMLU_BASELINE, allowed drop $MMLU_TOLERANCE)"
        mem_returns soak.mmlu_memory_returns $m0 $m1 $x0 $x1 $q0 $q1
      fi
      fi
      if [ $SOAK_REAL = 1 ]; then
      log "soak realistic $SOAK_MINUTES min"
      $PY scripts/research/soak_realistic.py --url $URL --model Qwen3.8-27B --pid $YP \
        --minutes $SOAK_MINUTES --note "release gate" --output $OUT/soak-realistic.jsonl 2>&1 | tee $OUT/soak-realistic.log
      # A summary is not sufficient: short/aborted runs and retained idle pool fail closed.
      complete=$(jget $OUT/soak-realistic.jsonl "str(complete and passed)")
      [[ $complete == True ]] && rec soak.realistic_complete PASS "full duration, streams and idle ledger verified" \
        || rec soak.realistic_complete FAIL "incomplete run, request failure or idle memory not returned"
      s=$(jget $OUT/soak-realistic.jsonl "f\"{requests} {ok} {errors} {start_footprint_gib} {max_footprint_gib} {end_footprint_gib} {start_footprint_ex_apc_gib} {end_footprint_ex_apc_gib} {start_apc_gib} {end_apc_gib}\"")
      if [ -z "$s" ]; then rec soak.realistic FAIL "no summary (soak-realistic.log)"
      else
        read reqs okn errs m0 mmax m1 x0 x1 q0 q1 <<< "$s"
        detail="$okn/$reqs ok, $errs errors, footprint $m0 -> max $mmax -> $m1 GiB"
        [ $errs = 0 ] && [ $(( okn * 100 )) -ge $(( reqs * 95 )) ] \
          && rec soak.realistic PASS "$detail" || rec soak.realistic FAIL "$detail (need 0 errors, >=95% ok)"
        mem_returns soak.realistic_memory_returns $m0 $m1 $x0 $x1 $q0 $q1
      fi
      fi
    else rec soak.boot FAIL "server did not become ready (soak-server.log)"; fi
    stop $YP
    log_clean soak.log_clean $OUT/soak-server.log
  fi
fi

# ── 4b. agent-sessions: what long agent traffic does (frontend/docs/developers/release-gate.mdx) ───
# Each check starts its own server (isolated HOME, cold cache) on the installed binary and
# ends with a RESULT PASS/FAIL line. The first three need the 27B; the stock-parity ones use small models.
if has agent-sessions; then
  log "stage agent-sessions"
  if need_bin $BV agent.binary; then
    export COVAUDIT_BIN=$BV
    agent_check(){  # $1 check name, rest: script under scripts/research and its arguments
      local name=$1; shift
      $PY $ROOT/scripts/research/"$@" > $OUT/agent-$name.log 2>&1
      local last=$(grep -E '^RESULT' $OUT/agent-$name.log | tail -1)
      if [[ $last == "RESULT PASS" ]]; then
        rec agent.$name PASS "$(grep -E '^req|^after|^solo|^agree' $OUT/agent-$name.log | tail -1 | cut -c1-200)"
      else
        rec agent.$name FAIL "${last:-no RESULT line} $(grep -E 'JUDGE FAIL|FAIL:' $OUT/agent-$name.log | head -2 | cut -c1-200 | tr '\n' ' ')"
      fi
    }
    agent_optional(){  # $1 check name, $2 model var, rest: script + args (model path appended by --model)
      local name=$1 var=$2; shift 2
      local mp=${(P)var:-}
      if [ -n "$mp" ] && [ -e "$mp" ]; then agent_check $name "$1" run --model $mp "${@:2}"
      else rec agent.$name SKIP "$var not set or missing"; fi
    }
    if [ -n "${M:-}" ] && [ -d "$M" ]; then
      agent_check tool_session covaudit_session.py run --model $M --home $GATE_ROOT/covaudit-session --out $OUT/agent-session.jsonl --turns ${AGENT_TURNS:-6} --file-tokens ${AGENT_FILE_TOKENS:-8000}
      agent_check concurrent_long covaudit_conc.py run --model $M --out $OUT/agent-conc.json
      agent_check restart_idle covaudit_session.py restart --model $M --home $GATE_ROOT/covaudit-restart --out $OUT/agent-restart.json --turns ${AGENT_RESTART_TURNS:-3} --file-tokens ${AGENT_FILE_TOKENS:-8000}
    else rec agent.model FAIL "M (Qwen3.8-27B) not set or missing"; fi
    agent_optional stock_text_lm M_TEXT_LM covaudit_stock.py --kind lm --out $OUT/agent-stock-lm.json
    agent_optional stock_qwen35_9b M_QWEN35_9B covaudit_stock.py --kind vlm --out $OUT/agent-stock-q35.json
    agent_optional stock_gemma_image M_GEMMA covaudit_stock.py --kind vlm --image --out $OUT/agent-stock-gemma.json
  fi
fi

# ── 5. service: a real launchd agent (only with GATE_SERVICE=1) ──────────────────────
if has service; then
  if [ "${GATE_SERVICE:-0}" != 1 ]; then
    rec service.launchd SKIP "loads a real launchd agent; run with GATE_SERVICE=1 after the user agrees" --optional
  elif need_bin $BV service.launchd && [ -n "${M:-}" ]; then
    log "stage service"
    if ${YENV[@]} $BV service install -m $M --port $PORT --force > $OUT/service.log 2>&1; then
      up=0
      for i in $(seq 1 300); do curl -s -m 2 $URL/health/ready | grep -q '"ready":true' && { up=1; break; }; sleep 2; done
      ${YENV[@]} $BV service status >> $OUT/service.log 2>&1
      [ $up = 1 ] && rec service.launchd PASS "agent started and served $URL" || rec service.launchd FAIL "not ready (service.log)"
    else rec service.launchd FAIL "service install failed (service.log)"; fi
    ${YENV[@]} $BV service uninstall >> $OUT/service.log 2>&1
    sleep 3
    port_free && rec service.uninstall PASS "agent removed, port free" || rec service.uninstall FAIL "port still answering after uninstall"
  fi
fi

log "gate done"
$PY $ROOT/scripts/release/gate_checks.py --results $RESULTS summary | tee $OUT/summary-$(basename $RESULTS .jsonl).txt
exit ${pipestatus[1]}
