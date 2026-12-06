#!/usr/bin/env python3
"""Summarize bench_hisparse.sh WORKLOAD=multiturn results: HiSparse on vs off.

A result folder holds mt_<on|off>_c<C>_r<k>.json (per-request stats from
benchmarks/multi_turn), the vllm:* counters scraped around each run, and
server_<mode>.log.

Per concurrency (C clients, C active conversations), median over repeats:
  tok/s       - (prompt + output tokens) / runtime, the metric of PR #60358.
                Prompt tokens count the whole conversation resent every turn,
                so this rewards reusing it instead of recomputing it.
  gain        - on / off tok/s.
  TTFT p50/p90, TPOT mean.
  prefix hit% - server prefix-cache hits / queries over the run: how much of
                each resent conversation did not need recomputing.
  preempt     - scheduler preemptions during the run.
  host MB/req - HiSparse host->device bytes per request.

Usage: python3 analyze_mt.py RESULT_DIR [RESULT_DIR ...]
"""

import glob
import json
import os
import re
import statistics
import sys

from analyze_hs import capacity, fmt


def counters(path: str) -> dict[str, float]:
    """Sum each vllm:* counter over its label sets."""
    out: dict[str, float] = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = re.match(r"^(vllm:[a-z_]+?)(?:_total)?(?:\{.*\})?\s+(\S+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def load(d: str) -> dict[tuple[str, int], list[dict]]:
    runs: dict[tuple[str, int], list[dict]] = {}
    for f in sorted(glob.glob(os.path.join(d, "mt_*_c*_r*.json"))):
        m = re.match(r"mt_(on|off)_c(\d+)_r(\d+)\.json$", os.path.basename(f))
        if not m:
            continue
        mode, c = m.group(1), int(m.group(2))
        reqs = json.load(open(f))
        if not reqs:
            continue
        start = min(r["start_time_ms"] for r in reqs)
        end = max(r["start_time_ms"] + r["latency_ms"] for r in reqs)
        runtime = (end - start) / 1e3
        toks = sum(r["input_num_tokens"] + r["output_num_tokens"] for r in reqs)
        ttft = sorted(r["ttft_ms"] for r in reqs)
        run = os.path.join(d, os.path.basename(f)[: -len(".json")].replace("mt_", "hs_metrics_", 1))
        before, after = counters(run + "_before.txt"), counters(run + "_after.txt")
        delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
        queries = delta.get("vllm:prefix_cache_queries", 0.0)
        runs.setdefault((mode, c), []).append(
            {
                "n": len(reqs),
                "runtime": runtime,
                "tok_s": toks / runtime,
                "out_s": sum(r["output_num_tokens"] for r in reqs) / runtime,
                "ttft50": statistics.median(ttft) / 1e3,
                "ttft90": ttft[int(0.9 * (len(ttft) - 1))] / 1e3,
                "tpot": statistics.mean(r["tpot_ms"] for r in reqs),
                "hit": 100 * delta.get("vllm:prefix_cache_hits", 0.0) / queries if queries else None,
                "preempt": delta.get("vllm:num_preemptions"),
                "h2d_mb": delta.get("vllm:hisparse_host_to_device_bytes", 0.0) / len(reqs) / 1e6,
            }
        )
    return runs


def med(xs: list[dict], k: str):
    vals = [x[k] for x in xs if x.get(k) is not None]
    return statistics.median(vals) if vals else None


def report(d: str) -> None:
    print(f"== {d}")
    for mode in ("off", "on"):
        for line in capacity(os.path.join(d, f"server_{mode}.log")):
            print(f"  [{mode:3}] {line}")
    runs = load(d)
    if not runs:
        print("  no results")
        return
    hdr = (
        f"{'C':>3} | {'off tok/s':>9} {'on tok/s':>9} {'gain':>5} | "
        f"{'TTFT50 off':>10} {'on':>6} | {'TTFT90 off':>10} {'on':>6} | "
        f"{'TPOT off':>8} {'on':>6} | {'hit% off':>8} {'on':>5} | "
        f"{'preempt off':>11} {'on':>4} | {'host MB/req':>11} | reqs | runtime s off/on"
    )
    print(hdr)
    print("-" * len(hdr))
    for c in sorted({c for _, c in runs}):
        off, on = runs.get(("off", c), []), runs.get(("on", c), [])
        o, n = med(off, "tok_s"), med(on, "tok_s")
        g = n / o if o and n else None
        print(
            f"{c:>3} | {fmt(o, '9.0f')} {fmt(n, '9.0f')} {fmt(g, '5.2f')} | "
            f"{fmt(med(off, 'ttft50'), '10.1f')} {fmt(med(on, 'ttft50'), '6.1f')} | "
            f"{fmt(med(off, 'ttft90'), '10.1f')} {fmt(med(on, 'ttft90'), '6.1f')} | "
            f"{fmt(med(off, 'tpot'), '8.1f')} {fmt(med(on, 'tpot'), '6.1f')} | "
            f"{fmt(med(off, 'hit'), '8.1f')} {fmt(med(on, 'hit'), '5.1f')} | "
            f"{fmt(med(off, 'preempt'), '11.0f')} {fmt(med(on, 'preempt'), '4.0f')} | "
            f"{fmt(med(on, 'h2d_mb'), '11.1f')} | "
            f"{fmt(med(off + on, 'n'), '4.0f')} | "
            f"{fmt(med(off, 'runtime'), '.0f')}/{fmt(med(on, 'runtime'), '.0f')}"
        )
    print("tok/s = (prompt + output) / runtime; TTFT in s; TPOT in ms (mean)")


def main() -> None:
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    for d in dirs:
        subs = [s for s in sorted(glob.glob(os.path.join(d, "*"))) if os.path.isdir(s)]
        if not glob.glob(os.path.join(d, "mt_*.json")) and subs:
            for s in subs:
                report(s)
        else:
            report(d)


if __name__ == "__main__":
    main()
