#!/bin/bash
# Where does HiSparse's per-step time go? Runs the multi-turn workload of
# bench_hisparse.sh (WORKLOAD=multiturn) at one concurrency, HiSparse off and
# on, with one of three tools:
#
#   TOOL=torch     torch profiler, MAX_ITERS engine steps from DELAY s after
#                  the client starts  -> analyze_torch_prof.py OUT_DIR
#   TOOL=pyspy     DUMPS py-spy stack dumps of the EngineCore (where does the
#                  engine thread wait?) -> analyze_pyspy.py OUT_DIR/on
#   TOOL=hooktime  per-method wall time of the scheduler, model runner and
#                  HiSparse classes (hooktime_site/sitecustomize.py), snapshot
#                  every 10 s         -> analyze_hooktime.py OUT_DIR
#
#   PYTHONPATH=<xpu-kernels build> CARDS=4 TOOL=torch ./profile_mt.sh
#
# Defaults match the 2026-12-05 study: DS-V3.2 4-bit first 3 layers, GPU KV
# 0.375 GiB, C=2, 8 conversations of a 24k first turn + 8 turns of 1.5-2.5k.
#
# Knobs: TOOL, MODES="off on", C=2, CARDS=4, MODEL, LAYERS=3, KV_CACHE_GIB,
#   MT_PREFIX_TOKENS, MT_USER_TURNS, DELAY=120, RUN_SECS=260 (pyspy/hooktime),
#   MAX_ITERS=300 (torch), DUMPS=200 (pyspy), PYSPY=py-spy, OUT_DIR.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(dirname "$HERE")
TOOL=${TOOL:?TOOL=torch|pyspy|hooktime}
read -r -a modes <<< "${MODES:-off on}"
C=${C:-2}
CARDS=${CARDS:-4}
MODEL=${MODEL:-/fanli/models/DS-V3.2-w4a16-first4}
LAYERS=${LAYERS-3}
KV_CACHE_GIB=${KV_CACHE_GIB:-0.375}
MT_PREFIX_TOKENS=${MT_PREFIX_TOKENS:-24000}
MT_USER_TURNS=${MT_USER_TURNS:-8}
MT_TEXT=${MT_TEXT:-$BENCH/data/gsm8k_text.txt}
DELAY=${DELAY:-120}
RUN_SECS=${RUN_SECS:-260}
MAX_ITERS=${MAX_ITERS:-300}
DUMPS=${DUMPS:-200}
PYSPY=${PYSPY:-py-spy}
PORT=${PORT:-9997}
OUT_DIR=${OUT_DIR:-$HERE/out/${TOOL}_c$C}
MAX_MODEL_LEN=$((MT_PREFIX_TOKENS + MT_USER_TURNS * (2500 + 240) + 1024))
MT_SCRIPT=$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')/benchmarks/multi_turn/benchmark_serving_multi_turn.py
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_XPU_INC_WNA16_BACKEND=${VLLM_XPU_INC_WNA16_BACKEND:-w4a16}
[[ -f "$MT_TEXT" ]] || python3 "$BENCH/make_mt_text.py" "$MT_TEXT" || exit 1
mkdir -p "$OUT_DIR"

conf="$OUT_DIR/mt_conf.json"
cat > "$conf" <<JSON
{
  "filetype": "generate_conversations",
  "num_conversations": $(( 2 * C > 8 ? 2 * C : 8 )),
  "text_files": ["$MT_TEXT"],
  "print_stats": false,
  "prompt_input": {
    "num_turns": {"distribution": "constant", "value": $((2 * MT_USER_TURNS))},
    "common_prefix_num_tokens": {"distribution": "constant", "value": 0},
    "prefix_num_tokens": {"distribution": "constant", "value": $MT_PREFIX_TOKENS},
    "num_tokens": {"distribution": "uniform", "min": 1500, "max": 2500}
  },
  "prompt_output": {"num_tokens": {"distribution": "uniform", "min": 200, "max": 240}}
}
JSON

SPID=""
stop_server() {  # only our own process group
  [[ -n "$SPID" ]] || return 0
  kill -9 -"$SPID" 2>/dev/null; sleep 10; SPID=""
}
trap stop_server EXIT

for mode in "${modes[@]}"; do
  d="$OUT_DIR/$mode"; rm -rf "$d"; mkdir -p "$d"
  args=(--host 0.0.0.0 --port "$PORT" --trust-remote-code
        --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 32 --max-num-batched-tokens 8192
        --kv-cache-memory-bytes "$(awk -v g="$KV_CACHE_GIB" 'BEGIN {printf "%d", g * 2^30}')")
  [[ -n "$LAYERS" ]] && args+=(--hf-overrides "{\"num_hidden_layers\": $LAYERS}")
  [[ $mode == on ]] && args+=(--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":16}}')
  [[ $TOOL == torch ]] && args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$d\",\"ignore_frontend\":true,\"max_iterations\":$MAX_ITERS,\"torch_profiler_with_stack\":false}")
  pp=${PYTHONPATH:-}
  [[ $TOOL == hooktime ]] && pp="$HERE/hooktime_site${pp:+:$pp}"

  HOOKTIME_DIR=$([[ $TOOL == hooktime ]] && echo "$d") PYTHONPATH="$pp" \
    setsid env ZE_AFFINITY_MASK="$CARDS" vllm serve "$MODEL" "${args[@]}" > "$d/server.log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 240); do curl -s -m 2 "0.0.0.0:$PORT/health" > /dev/null && break; sleep 5; done
  curl -s -m 2 "0.0.0.0:$PORT/health" > /dev/null || { echo "== $mode server did not start, see $d/server.log"; stop_server; continue; }
  echo "== $mode ready"

  python3 "$MT_SCRIPT" --model "$MODEL" --url "http://0.0.0.0:$PORT" --input-file "$conf" \
    --seed 101 --num-clients "$C" --max-active-conversations "$C" --request-timeout-sec 7200 \
    --stats-json-output "$d/mt.json" > "$d/mt.log" 2>&1 &
  cpid=$!
  case $TOOL in
    torch)
      sleep "$DELAY"
      curl -s -X POST "0.0.0.0:$PORT/start_profile"; echo "== $mode profiling"
      sleep 60
      curl -s -X POST "0.0.0.0:$PORT/stop_profile"; echo "== $mode stopped"
      sleep 30 ;;
    pyspy)
      sleep "$DELAY"
      core=$(pgrep -g "$SPID" -f EngineCore | head -1)
      [[ -n "$core" ]] || core=$(pgrep -f EngineCore | head -1)
      echo "== $mode py-spy on EngineCore pid $core"
      for i in $(seq 1 "$DUMPS"); do
        "$PYSPY" dump --pid "$core" > "$d/dump_$i.txt" 2>&1; sleep 0.13
      done ;;
    hooktime)
      sleep "$RUN_SECS" ;;
  esac
  kill "$cpid" 2>/dev/null
  stop_server
done
echo "== results in $OUT_DIR"
