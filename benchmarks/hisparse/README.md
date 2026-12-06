# HiSparse benchmarks

Tools for measuring HiSparse (sparse-MLA KV offload to host memory) on XPU, and for checking that it is correct. They also run on CUDA where noted. Every script describes its options in its header.

Most scripts need the vllm-xpu-kernels build that has the `hisparse_*` ops on `PYTHONPATH`. Pick idle cards with `CARDS` (it sets `ZE_AFFINITY_MASK`).

| Path | What it does |
|---|---|
| `bench_hisparse.sh` | Serving A/B: HiSparse on vs off at the same GPU KV budget, swept over concurrency. `WORKLOAD=random` is single-turn `vllm bench serve` (PR #60103). `WORKLOAD=multiturn` is `benchmarks/multi_turn` with long conversations (PR #60358). |
| `analyze_hs.py`, `analyze_mt.py` | Result tables for the random and multi-turn workloads. `bench_hisparse.sh` runs the right one at the end. |
| `make_mt_text.py` | Writes `data/gsm8k_text.txt`, the source text for synthetic conversations, from the local GSM8K cache. `bench_hisparse.sh` runs it when the file is missing. |
| `correctness/check_attn.sh` | Checks that HiSparse on gives bit-identical per-layer sparse MLA outputs to HiSparse off, in eager and graph mode, at TP=1 or TP>1, with the host read path forced. A 1.01x scale perturbation must FAIL. |
| `correctness/run_dsv32_tiny.py` | The tiny dummy-weight DeepSeek-V3.2 that `check_attn.sh` drives. It records and replays goldens, counts host rows, and traces calls. |
| `kernels/bench_sparse_mla.py` | Variants and tile sweeps of the XPU sparse MLA Triton kernel against the vLLM one. |
| `kernels/bench_dsv4_warps.py` | `num_warps` 4 vs 8 at DeepSeek-V4 shapes. |
| `kernels/bench_swap_blocks_batch.py` | `swap_blocks_batch` D2H/H2D bandwidth and submission cost. |
| `profile/profile_mt.sh` | Finds where HiSparse's per-step time goes under the multi-turn load, using `TOOL=torch`, `TOOL=pyspy` or `TOOL=hooktime`. Each tool has an `analyze_*.py` next to it. |

## Typical runs

```bash
export PYTHONPATH=/fanli/hisparse/xk_src      # xpu-kernels build with hisparse_* ops

# Is it correct? (TP=1, then TP=2)
CARDS=4 correctness/check_attn.sh
CARDS=4,6 TP=2 correctness/check_attn.sh

# What does it gain? 24k-token conversations, 8 turns, GPU KV 0.375 GiB
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 CARDS=4 WORKLOAD=multiturn \
  CONCURRENCIES="2 4 6 8" KV_CACHE_GIB=0.375 TAG=x nohup ./bench_hisparse.sh > mt.log 2>&1 &

# Where does the time go? (C=2)
CARDS=4 TOOL=torch profile/profile_mt.sh && python3 profile/analyze_torch_prof.py profile/out/torch_c2
```

## Notes

- The default model is the first 3 layers of a 4-bit DeepSeek-V3.2 (`LAYERS=3`). That checkpoint's `config.json` caps `max_seq_len` at 16384, so inputs past 16k need `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. The model supports 163840 positions.
- HiSparse only wins when the load exceeds what the GPU KV holds and the requests can reuse context:
  - **Multi-turn** (B60, 3 layers, C=4 to 6): about 5x throughput, and median TTFT drops from 40 to 80 s to 2.7 s.
  - **Random single-turn**: about 5%.
  - **When everything fits**: a small cost, about 1.2 ms of Python work per step in this 3-layer setup.
- **Pinned host memory:** on this XPU stack one pinned host allocation tops out at 16 GiB, and each rank pins its own pool. Keep `HOST_POOL_GIB` at or below 16.
- **Cards to avoid on this machine:** cards 1, 2 and 5 have degraded PCIe links. Don't use them for anything that copies between host and device.
- **Generated files:** goldens (`correctness/out`, about 300 MB per rank), profiles (`profile/out`), results (`hs_bench_results_*`) and `data/` are generated and gitignored.
