#!/bin/bash
# HiSparse correctness: per-layer sparse MLA outputs with HiSparse on must be
# bit-identical to a HiSparse-off golden, in eager and graph mode, with the
# host read path forced; a 1.01x softmax-scale perturbation must FAIL (proves
# the check can see a difference).
#
# Tiny dummy-weight DeepSeek-V3.2 (run_dsv32_tiny.py, 8 layers, 8 heads,
# index_topk 128), ~3k-token prompts. HiSparse runs with a 128-row hot buffer
# and 380 GPU blocks, so decode and prefill both read rows from host.
#
#   PYTHONPATH=<xpu-kernels build> CARDS=4 ./check_attn.sh          # TP=1
#   PYTHONPATH=<xpu-kernels build> CARDS=4,6 TP=2 ./check_attn.sh   # TP=2
#
# TP > 1 runs one process per rank (torchrun + vLLM external_launcher); each
# rank compares its own heads against its own golden file.
#
# Knobs: CARDS, TP=1, OUT=out (goldens and logs), REGOLDEN=1 re-records the
# golden. Goldens are ~300 MB per rank; they stay in OUT (gitignored).
#
# Caveats seen on B60 (2026-12-05):
#   * --count-ops (device counters wrapped around the HiSparse ops) breaks
#     TP > 1 graph replay (DEVICE_LOST / segfault in XPUGraph replay), so graph
#     runs count host rows only at TP=1; the eager run always counts them.
#   * Dummy weights give every rank nearly identical heads, so a rank swap
#     would not be detected.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TP=${TP:-1}
CARDS=${CARDS:-4}
OUT=${OUT:-$HERE/out}
REGOLDEN=${REGOLDEN:-0}
mkdir -p "$OUT/logs"
export ZE_AFFINITY_MASK=$CARDS VLLM_XPU_INC_WNA16_BACKEND=${VLLM_XPU_INC_WNA16_BACKEND:-w4a16}

GOLDEN="$OUT/attn_long_nohs_tp$TP.pt"
HS=(--hisparse --device-buffer-size 128 --num-gpu-blocks 380)
COUNT=(--count-ops)

# launch <name> <args...>: prints one line per rank with the ATTN/OPS results.
launch() {
  local name=$1; shift
  local log="$OUT/logs/tp${TP}_$name"
  rm -rf "$log"; mkdir -p "$log"
  if (( TP > 1 )); then
    torchrun --nproc-per-node "$TP" --master-port 29531 --log-dir "$log" --redirects 3 \
      "$HERE/run_dsv32_tiny.py" --tp "$TP" --long "$@" > "$log.out" 2>&1
  else
    python3 "$HERE/run_dsv32_tiny.py" --long "$@" > "$log/stdout.log" 2> "$log/stderr.log"
  fi
  local rc=$?
  for f in $(find "$log" -name stdout.log | sort); do
    local r; r=$(basename "$(dirname "$f")"); [[ "$r" =~ ^[0-9]+$ ]] || r=0
    local res; res=$(grep -hoE "ATTN RESULT: [A-Z]+" "$f" | tail -1)
    grep -q "^ATTN saved" "$f" && res="golden saved"
    local diff; diff=$(grep -hoE "max rel diff [0-9.e+-]+" "$f" | tail -1)
    local ops; ops=$(grep -h "^OPS" "$f" | grep -oE '"(compact|plan)_host_rows": [0-9]+' | tr '\n' ' ')
    local replay; replay=$(grep -hoE "\([0-9]+ graph replays\)" "$f")
    echo "  $name rank$r rc=$rc ${res:-NO RESULT} ${diff} ${ops}${replay}"
    grep -l "Segfault encountered\|DEVICE_LOST" "${f%stdout.log}stderr.log" > /dev/null 2>&1 \
      && echo "  $name rank$r CRASHED, see ${f%stdout.log}stderr.log"
  done
}

if [[ "$REGOLDEN" == 1 || ! -f "$GOLDEN" && ! -f "$GOLDEN.rank0" ]]; then
  echo "== golden: TP=$TP, eager, HiSparse off"
  launch golden --save-attn "$GOLDEN"
fi

graph_count=(); (( TP == 1 )) && graph_count=("${COUNT[@]}")
cmp=(--attn-rtol 0 --compare-attn "$GOLDEN")
echo "== expect PASS (bit-identical)"
launch hs_eager "${HS[@]}" "${COUNT[@]}" "${cmp[@]}"
launch hs_graph --graph "${HS[@]}" "${graph_count[@]}" "${cmp[@]}"
echo "== expect FAIL (sm_scale x1.01)"
launch hs_eager_perturb "${HS[@]}" "${cmp[@]}" --selftest-perturb-scale 1.01
launch hs_graph_perturb --graph "${HS[@]}" "${cmp[@]}" --selftest-perturb-scale 1.01
