#!/bin/bash
# HiSparse A/B serving benchmark: HiSparse on vs off at the SAME GPU KV budget,
# swept over client concurrency (the method of vLLM PRs #60103 / #60358).
#
# HiSparse's gain is capacity: requests that already decode read their old KV
# pages from host, so more requests run at once than the GPU KV alone holds.
# That only shows under online load, where requests arrive staggered (a batch
# submitted all at once is admitted at the full per-request footprint). So:
# one server per mode, `vllm bench serve` at fixed --max-concurrency C with
# 2*C prompts, C swept past the HiSparse-off capacity. Expect on ~= off while C
# fits the GPU, then off queueing (TTFT explodes, throughput flattens) while on
# keeps running up to its "steady-state maximum concurrency" (startup log).
#
# Default: first 3 layers (all dense) of the local 4-bit DeepSeek-V3.2 on one
# B60 -- real attention dims (128 heads, index_topk 2048) and real indexer
# weights; GPU KV capped at 0.16 GiB so HiSparse-off holds ~5 requests of 8k:
#   PYTHONPATH=/fanli/hisparse/xk_src ./bench_hisparse.sh
# Shorter smoke test:
#   CONCURRENCIES="2 8" OUTPUT_LEN=128 TAG=smoke ./bench_hisparse.sh
#
# Read the results (each run also prints this at the end):
#   python3 analyze_hs.py hs_bench_results/xpu
#
# Knobs (env vars):
#   MODEL=/path LAYERS=3          checkpoint and hf_overrides num_hidden_layers
#                                 (LAYERS= empty keeps the full model)
#   KV_CACHE_GIB=0.16             GPU KV budget for BOTH modes (--kv-cache-memory-bytes)
#   CONCURRENCIES="1 2 4 6 8 12"  load sweep; NUM_PROMPTS = PROMPTS_PER_C * C
#   INPUT_LEN=8192 OUTPUT_LEN=1024  random dataset lengths (--ignore-eos)
#   HOST_POOL_GIB=16              HiSparse host pool per replica
#   DEVICE_BUFFER_SIZE=           HiSparse hot buffer rows (empty = vLLM default,
#                                 two top-k)
#   MODES="off on" REPEATS=1      which arms; rerun points to measure noise
#   EXEC_MODE=graph|eager         graph = vLLM default compile + graph capture
#   EXTRA_SERVER_ARGS=... TAG=x   feature combinations; TAG names the result tree
#   CARDS=4 TP=1                  devices (cards 1/2/5 here have degraded PCIe,
#                                 which is exactly what HiSparse copies over)
#   SERVER_NUMA= CLIENT_NUMA=     NUMA nodes (default: no binding; check
#                                 `numactl -H` -- node ids differ per machine)
#   SKIP_EXISTING=1               resume: skip runs whose result json exists
#
#   WORKLOAD=random|multiturn     random: single-turn `vllm bench serve` (#60103).
#                                 multiturn: benchmarks/multi_turn (#60358): each
#                                 conversation keeps a long context and adds a
#                                 short turn; past capacity HiSparse-off evicts
#                                 and re-prefills whole contexts. 2*C
#                                 conversations (at least 8), C clients. Knobs:
#     MT_PREFIX_TOKENS=24000      first-turn context per conversation
#     MT_USER_TURNS=8             user turns per conversation
#     MT_TURN_TOKENS="1500 2500"  user message length, uniform min max
#     MT_OUTPUT_TOKENS="200 240"  assistant reply length, uniform min max
#     MT_TEXT=data/gsm8k_text.txt  source text (made by make_mt_text.py if missing)
#     MT_SCRIPT=<vllm>/benchmarks/multi_turn/benchmark_serving_multi_turn.py
#
# Results: hs_bench_results_<exec_mode>/<platform>[_multiturn][_<TAG>]/<model>[_L<layers>]/
#   bench_<mode>_c<C>_r<k>.json   vllm bench serve result
#   mt_<mode>_c<C>_r<k>.json      multiturn: per-request stats (+ .log, _conf.json)
#   hs_metrics_<mode>_c<C>_r<k>_{before,after}.txt  vllm:hisparse_* scrapes
#   server_<mode>.log, run_meta_<mode>.json

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a modes <<< "${MODES:-off on}"
for m in "${modes[@]}"; do
  [[ "$m" == "on" || "$m" == "off" ]] || { echo "mode must be on|off, got '$m'"; exit 1; }
done

MODEL=${MODEL:-/fanli/models/DS-V3.2-w4a16-first4}
LAYERS=${LAYERS-3}
KV_CACHE_GIB=${KV_CACHE_GIB:-0.16}
read -r -a concurrencies <<< "${CONCURRENCIES:-1 2 4 6 8 12}"
PROMPTS_PER_C=${PROMPTS_PER_C:-2}
INPUT_LEN=${INPUT_LEN:-8192}
OUTPUT_LEN=${OUTPUT_LEN:-1024}
HOST_POOL_GIB=${HOST_POOL_GIB:-16}
DEVICE_BUFFER_SIZE=${DEVICE_BUFFER_SIZE:-}
REPEATS=${REPEATS:-1}
PORT=${PORT:-9998}
CARDS=${CARDS:-4}
TP=${TP:-1}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
WORKLOAD=${WORKLOAD:-random}
MT_PREFIX_TOKENS=${MT_PREFIX_TOKENS:-24000}
MT_USER_TURNS=${MT_USER_TURNS:-8}
read -r mt_turn_min mt_turn_max <<< "${MT_TURN_TOKENS:-1500 2500}"
read -r mt_out_min mt_out_max <<< "${MT_OUTPUT_TOKENS:-200 240}"
MT_TEXT=${MT_TEXT:-$SCRIPT_DIR/data/gsm8k_text.txt}
case "$WORKLOAD" in
  random) MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((INPUT_LEN + OUTPUT_LEN + 128))}; wl_suffix="" ;;
  multiturn)
    # Longest request: the whole conversation before its last reply.
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MT_PREFIX_TOKENS + MT_USER_TURNS * (mt_turn_max + mt_out_max) + 1024))}
    # The warm-up prefills one first turn.
    INPUT_LEN=$MT_PREFIX_TOKENS
    MT_SCRIPT=${MT_SCRIPT:-$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')/benchmarks/multi_turn/benchmark_serving_multi_turn.py}
    [[ -f "$MT_SCRIPT" ]] || { echo "missing $MT_SCRIPT"; exit 1; }
    [[ -f "$MT_TEXT" ]] || python3 "$SCRIPT_DIR/make_mt_text.py" "$MT_TEXT" || exit 1
    wl_suffix=_multiturn ;;
  *) echo "WORKLOAD must be random|multiturn, got '$WORKLOAD'"; exit 1 ;;
esac
SKIP_EXISTING=${SKIP_EXISTING:-1}
EXEC_MODE=${EXEC_MODE:-graph}
case "$EXEC_MODE" in
  graph) exec_flag="" ;;
  eager) exec_flag="--enforce-eager" ;;
  *)     echo "EXEC_MODE must be graph|eager, got '$EXEC_MODE'"; exit 1 ;;
esac
EXTRA_SERVER_ARGS=${EXTRA_SERVER_ARGS:-}
TAG=${TAG:-}
[[ -z "$EXTRA_SERVER_ARGS" || -n "$TAG" ]] || {
  echo "set TAG when using EXTRA_SERVER_ARGS, so its results don't mix with the defaults"; exit 1; }
SERVER_NUMA=${SERVER_NUMA:-}
CLIENT_NUMA=${CLIENT_NUMA:-}
server_numa=(); [[ -n "$SERVER_NUMA" ]] && server_numa=(numactl --cpunodebind="$SERVER_NUMA" --preferred="$SERVER_NUMA")
client_numa=(); [[ -n "$CLIENT_NUMA" ]] && client_numa=(numactl --cpunodebind="$CLIENT_NUMA" --membind="$CLIENT_NUMA")

if [[ -z "${PLATFORM:-}" ]]; then
  if command -v nvidia-smi > /dev/null 2>&1; then PLATFORM=cuda; else PLATFORM=xpu; fi
fi
case "$PLATFORM" in
  cuda) DEVICE_ENV_VAR=CUDA_VISIBLE_DEVICES; platform_env=() ;;
  # The 4-bit checkpoint needs the oneDNN W4A16 path on XPU (ARK is wrong).
  xpu)  DEVICE_ENV_VAR=ZE_AFFINITY_MASK
        platform_env=("VLLM_XPU_INC_WNA16_BACKEND=${VLLM_XPU_INC_WNA16_BACKEND:-w4a16}") ;;
  *)    echo "PLATFORM must be cuda|xpu"; exit 1 ;;
esac

OUTROOT=${OUTDIR:-"$SCRIPT_DIR/hs_bench_results_$EXEC_MODE/$PLATFORM$wl_suffix${TAG:+_$TAG}"}
model_dir="$(basename "$MODEL")${LAYERS:+_L$LAYERS}"
outdir="$OUTROOT/${model_dir//\//_}"
mkdir -p "$outdir"

kv_bytes=$(awk -v g="$KV_CACHE_GIB" 'BEGIN {printf "%d", g * 2^30}')
hf_overrides=(); [[ -n "$LAYERS" ]] && hf_overrides=(--hf-overrides "{\"num_hidden_layers\": $LAYERS}")

SERVER_PID=""
# Only ever reaps our own process group (shared box: never pkill by name).
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill -9 -$SERVER_PID 2>/dev/null || true
  kill -9 $SERVER_PID 2>/dev/null || true
  for _ in $(seq 1 20); do
    pgrep -g $SERVER_PID > /dev/null 2>&1 || break
    sleep 1
  done
  pkill -9 -g $SERVER_PID 2>/dev/null || true
  SERVER_PID=""
  sleep 3
}
# Run from a root container, results would be root-owned on the host: hand
# them to the owner of this folder.
fix_owner() {
  [[ $(id -u) -eq 0 ]] && chown -R --reference="$SCRIPT_DIR" "$OUTROOT" 2>/dev/null
  return 0
}
trap 'stop_server; fix_owner' EXIT

# run_bench <seed> <concurrency> <num_prompts> <input_len> <output_len> [args...]
run_bench() {
  local seed=$1 c=$2 n=$3 il=$4 ol=$5; shift 5
  "${client_numa[@]}" vllm bench serve \
    --model "$MODEL" --host 0.0.0.0 --port "$PORT" \
    --dataset-name random --random-input-len "$il" --random-output-len "$ol" \
    --num-prompts "$n" --request-rate inf --max-concurrency "$c" \
    --seed "$seed" --ignore-eos "$@"
}

# run_mt <seed> <concurrency> <run>: one multi-turn benchmark run.
run_mt() {
  local seed=$1 c=$2 run=$3 n=$(( 2 * $2 > 8 ? 2 * $2 : 8 ))
  local conf="$outdir/mt_${run}_conf.json"
  cat > "$conf" <<JSON
{
  "filetype": "generate_conversations",
  "num_conversations": $n,
  "text_files": ["$MT_TEXT"],
  "print_stats": false,
  "prompt_input": {
    "num_turns": {"distribution": "constant", "value": $((2 * MT_USER_TURNS))},
    "common_prefix_num_tokens": {"distribution": "constant", "value": 0},
    "prefix_num_tokens": {"distribution": "constant", "value": $MT_PREFIX_TOKENS},
    "num_tokens": {"distribution": "uniform", "min": $mt_turn_min, "max": $mt_turn_max}
  },
  "prompt_output": {
    "num_tokens": {"distribution": "uniform", "min": $mt_out_min, "max": $mt_out_max}
  }
}
JSON
  "${client_numa[@]}" python3 "$MT_SCRIPT" --model "$MODEL" --url "http://0.0.0.0:$PORT" \
    --input-file "$conf" --seed "$seed" --num-clients "$c" --max-active-conversations "$c" \
    --request-timeout-sec 7200 --stats-json-output "$outdir/mt_$run.json"
}

start_server() {
  local mode=$1 log="$outdir/server_$mode.log"
  local hs_args=()
  if [[ "$mode" == on ]]; then
    hs_args=(--kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$HOST_POOL_GIB}}")
    [[ -n "$DEVICE_BUFFER_SIZE" ]] && hs_args+=(--attention-config "{\"hisparse_config\":{\"device_buffer_size\":$DEVICE_BUFFER_SIZE}}")
  fi
  echo "== launching $MODEL${LAYERS:+ (first $LAYERS layers)} on $PLATFORM ($EXEC_MODE, HiSparse $mode, GPU KV $KV_CACHE_GIB GiB) cards $CARDS =="
  # Prefix caching stays on (vLLM default, as upstream benchmarks it): random
  # prompts share nothing, but a preempted request restores its own prefix
  # from the HiSparse host pool instead of recomputing it. With it off, every
  # preemption re-prefills the whole prompt.
  local server_args=(vllm serve "$MODEL"
      $exec_flag --host 0.0.0.0 --port "$PORT" --trust-remote-code
      --tensor-parallel-size "$TP" "${hf_overrides[@]}"
      --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
      --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
      --kv-cache-memory-bytes "$kv_bytes"
      "${hs_args[@]}" $EXTRA_SERVER_ARGS)
  SERVER_CMD="${platform_env[*]} $DEVICE_ENV_VAR=$CARDS ${server_numa[*]} ${server_args[*]}"
  setsid env "${platform_env[@]}" "$DEVICE_ENV_VAR=$CARDS" "${server_numa[@]}" "${server_args[@]}" > "$log" 2>&1 &
  SERVER_PID=$!

  echo -n "waiting for server"
  for i in $(seq 1 240); do
    if curl -s -m 2 "http://0.0.0.0:$PORT/health" > /dev/null 2>&1; then echo " ready ($((i*5))s)"; break; fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo " DIED, see $log"; tail -40 "$log"; return 1; fi
    sleep 5; echo -n "."
  done
  curl -s -m 2 "http://0.0.0.0:$PORT/health" > /dev/null || { echo " timeout"; tail -40 "$log"; return 1; }
  curl -s 0.0.0.0:$PORT/metrics | grep -E "^vllm:cache_config_info" > "$outdir/cache_config_$mode.txt"
  # The capacity each mode starts with (analyze_hs.py reads them from the log).
  grep -aE "Maximum concurrency|steady-state maximum concurrency" "$log" | sed 's/^.*\] //'
  # Discarded warm-up at the real input length, so prefill compiles stay out.
  echo "== warm-up =="
  run_bench 1 2 2 "$INPUT_LEN" 16 > "$outdir/warmup_$mode.log" 2>&1 || true
}

scrape_hs() {
  curl -s 0.0.0.0:$PORT/metrics \
    | grep -E "^vllm:(hisparse_|prefix_cache_|num_preemptions|prompt_tokens|generation_tokens)" > "$1"
}

write_meta() {
  local mode=$1 status=$2
  env "$DEVICE_ENV_VAR=$CARDS" python3 "$SCRIPT_DIR/../prefix_caching/run_meta.py" \
    --out "$outdir/run_meta_$mode.json" --log "$outdir/server_$mode.log" \
    --metrics "$outdir/cache_config_$mode.txt" \
    --field model="$MODEL" --field layers="${LAYERS:-all}" --field hisparse="$mode" \
    --field status="$status" --field platform="$PLATFORM" --field exec_mode="$EXEC_MODE" \
    --field tag="$TAG" --field extra_server_args="$EXTRA_SERVER_ARGS" \
    --field cards="$CARDS" --field tp="$TP" --field kv_cache_gib="$KV_CACHE_GIB" \
    --field host_pool_gib="$HOST_POOL_GIB" --field device_buffer_size="${DEVICE_BUFFER_SIZE:-default}" \
    --field input_len="$INPUT_LEN" --field output_len="$OUTPUT_LEN" --field workload="$WORKLOAD" \
    --field mt="prefix=$MT_PREFIX_TOKENS turns=$MT_USER_TURNS turn_tokens=$mt_turn_min-$mt_turn_max out=$mt_out_min-$mt_out_max" \
    --field concurrencies="${concurrencies[*]}" --field prompts_per_c="$PROMPTS_PER_C" \
    --field repeats="$REPEATS" --field max_model_len="$MAX_MODEL_LEN" \
    --field max_num_seqs="$MAX_NUM_SEQS" --field max_num_batched_tokens="$MAX_NUM_BATCHED_TOKENS" \
    --field server_numa="$SERVER_NUMA" --field client_numa="$CLIENT_NUMA" \
    --field pythonpath="${PYTHONPATH:-}" --field server_cmd="$SERVER_CMD" \
    || echo "WARN: run_meta.py failed [$mode]"
}

[[ "$WORKLOAD" == multiturn ]] && res_prefix=mt_ || res_prefix=bench_
SERVER_CMD=""
summary=()
failures=0
for mode in "${modes[@]}"; do
  todo=0
  for c in "${concurrencies[@]}"; do
    for rep in $(seq 1 "$REPEATS"); do
      [[ -s "$outdir/$res_prefix${mode}_c${c}_r$rep.json" ]] || todo=$((todo + 1))
    done
  done
  if [[ "$SKIP_EXISTING" == "1" && $todo -eq 0 ]]; then
    echo "== skip HiSparse $mode: all runs exist =="
    summary+=("SKIP $mode")
    continue
  fi

  mode_status=OK
  if ! start_server "$mode"; then
    summary+=("FAIL $mode: server did not start")
    failures=$((failures + 1))
    stop_server
    write_meta "$mode" FAIL
    continue
  fi

  seed=100
  for c in "${concurrencies[@]}"; do
    n=$((PROMPTS_PER_C * c))
    for rep in $(seq 1 "$REPEATS"); do
      seed=$((seed + 1))
      run="${mode}_c${c}_r$rep"
      if [[ "$SKIP_EXISTING" == "1" && -s "$outdir/$res_prefix$run.json" ]]; then
        summary+=("SKIP $run")
        continue
      fi
      kill -0 "$SERVER_PID" 2>/dev/null || { summary+=("FAIL $run: server died"); failures=$((failures + 1)); mode_status=FAIL; break 2; }
      scrape_hs "$outdir/hs_metrics_${run}_before.txt"
      if [[ "$WORKLOAD" == multiturn ]]; then
        echo "== $run (multi-turn, $c clients) =="
        run_mt "$seed" "$c" "$run" > "$outdir/mt_$run.log" 2>&1
        rc=$?
        [[ -s "$outdir/mt_$run.json" ]] || rc=1
        scrape_hs "$outdir/hs_metrics_${run}_after.txt"
        note=$(grep -aE "runtime_sec =|requests_per_sec =" "$outdir/mt_$run.log" | tr -s ' ' | paste -sd' ')
      else
        echo "== $run ($n prompts) =="
        run_bench "$seed" "$c" "$n" "$INPUT_LEN" "$OUTPUT_LEN" \
          --label "${PLATFORM}_hs_${mode}" \
          --save-result --result-dir "$outdir" --result-filename "bench_$run.json" \
          > "$outdir/bench_$run.log" 2>&1
        rc=$?
        scrape_hs "$outdir/hs_metrics_${run}_after.txt"
        note=$(awk -F: '/^Output token throughput/ {gsub(/ /, "", $2); o=$2} /^Median TTFT/ {gsub(/ /, "", $2); t=$2} /^Mean TPOT/ {gsub(/ /, "", $2); p=$2} END {printf "out %s tok/s  ttft_p50 %s ms  tpot %s ms", o, t, p}' "$outdir/bench_$run.log")
      fi
      if (( rc != 0 )); then st=FAIL; failures=$((failures + 1)); mode_status=FAIL; else st=OK; fi
      summary+=("$(printf '%-5s' "$st") $run  $note")
      echo "   $st  $note"
    done
  done
  stop_server
  write_meta "$mode" "$mode_status"
done

echo
echo "==== sweep summary ($outdir) ===="
printf '%s\n' "${summary[@]}"
echo
if [[ "$WORKLOAD" == multiturn ]]; then
  python3 "$SCRIPT_DIR/analyze_mt.py" "$outdir" || echo "WARN: analyze_mt.py failed"
else
  python3 "$SCRIPT_DIR/analyze_hs.py" "$outdir" || echo "WARN: analyze_hs.py failed"
fi
exit $((failures > 0))
