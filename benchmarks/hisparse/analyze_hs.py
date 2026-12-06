#!/usr/bin/env python3
"""Summarize bench_hisparse.sh results: HiSparse on vs off per concurrency.

A result folder holds bench_<on|off>_c<C>_r<k>.json (vllm bench serve), the
vllm:hisparse_* counters scraped around each run, and server_<mode>.log.

Per concurrency, median over repeats:
  out tok/s   - output throughput; gain = on / off. Below the HiSparse-off
                capacity expect ~1.0 (minus HiSparse overhead), above it > 1.
  TTFT p50    - queueing shows here first: once off cannot admit C requests,
                new ones wait for a whole request to finish.
  TPOT        - mean decode time per token (includes prefill interference).
  host MB/req - HiSparse host->device bytes per request (0 = everything stayed
                resident, i.e. the host path was not exercised at this load).
  hit%        - HiSparse hot-cache hit rate, hits / (hits + misses).
Capacity lines are the engine's own startup estimates at max_model_len.

Usage: python3 analyze_hs.py RESULT_DIR [RESULT_DIR ...]
"""

import glob
import json
import os
import re
import statistics
import sys


def counters(path: str) -> dict[str, float]:
    """Sum each vllm:hisparse_* counter over its label sets."""
    out: dict[str, float] = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = re.match(r"^(vllm:hisparse_[a-z_]+?)(?:_total)?(?:\{.*\})?\s+(\S+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def capacity(log: str) -> list[str]:
    if not os.path.exists(log):
        return []
    lines = []
    for line in open(log, errors="replace"):
        if "Maximum concurrency" in line or "steady-state maximum concurrency" in line:
            lines.append(re.sub(r"^.*?\] ", "", line.strip()))
    return lines


def load(d: str) -> dict[tuple[str, int], list[dict]]:
    runs: dict[tuple[str, int], list[dict]] = {}
    for f in sorted(glob.glob(os.path.join(d, "bench_*_c*_r*.json"))):
        m = re.match(r"bench_(on|off)_c(\d+)_r(\d+)\.json$", os.path.basename(f))
        if not m:
            continue
        mode, c = m.group(1), int(m.group(2))
        r = json.load(open(f))
        name = os.path.basename(f)[: -len(".json")]
        run = os.path.join(d, name.replace("bench_", "hs_metrics_", 1))
        before, after = counters(run + "_before.txt"), counters(run + "_after.txt")
        delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
        hits = delta.get("vllm:hisparse_cache_hits", 0.0)
        misses = delta.get("vllm:hisparse_cache_misses", 0.0)
        done = max(r.get("completed", 0), 1)
        runs.setdefault((mode, c), []).append(
            {
                "out": r.get("output_throughput", 0.0),
                "ttft": r.get("median_ttft_ms", 0.0),
                "ttft99": r.get("p99_ttft_ms", 0.0),
                "tpot": r.get("mean_tpot_ms", 0.0),
                "failed": r.get("failed", 0),
                "h2d_mb": delta.get("vllm:hisparse_host_to_device_bytes", 0.0) / done / 1e6,
                "hit": 100 * hits / (hits + misses) if hits + misses else None,
            }
        )
    return runs


def med(xs: list[dict], k: str):
    vals = [x[k] for x in xs if x[k] is not None]
    return statistics.median(vals) if vals else None


def fmt(v, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def report(d: str) -> None:
    print(f"== {d}")
    for mode in ("off", "on"):
        for line in capacity(os.path.join(d, f"server_{mode}.log")):
            print(f"  [{mode:3}] {line}")
    runs = load(d)
    if not runs:
        print("  no results")
        return
    cs = sorted({c for _, c in runs})
    hdr = (
        f"{'C':>4} | {'off tok/s':>9} {'on tok/s':>9} {'gain':>6} | "
        f"{'off TTFT':>9} {'on TTFT':>9} | {'off TPOT':>8} {'on TPOT':>8} | "
        f"{'host MB/req':>11} {'hit%':>6} | n"
    )
    print(hdr)
    print("-" * len(hdr))
    for c in cs:
        off, on = runs.get(("off", c), []), runs.get(("on", c), [])
        o_out, n_out = med(off, "out") if off else None, med(on, "out") if on else None
        gain = n_out / o_out if o_out and n_out else None
        flags = []
        if any(x["failed"] for x in off + on):
            flags.append("FAILED REQUESTS")
        for name, xs in (("off", off), ("on", on)):
            if len(xs) > 1:
                lo, hi = min(x["out"] for x in xs), max(x["out"] for x in xs)
                if hi > 1.1 * lo:
                    flags.append(f"{name} noisy")
        print(
            f"{c:>4} | {fmt(o_out, '9.1f')} {fmt(n_out, '9.1f')} {fmt(gain, '6.2f')} | "
            f"{fmt(med(off, 'ttft') if off else None, '9.0f')} "
            f"{fmt(med(on, 'ttft') if on else None, '9.0f')} | "
            f"{fmt(med(off, 'tpot') if off else None, '8.2f')} "
            f"{fmt(med(on, 'tpot') if on else None, '8.2f')} | "
            f"{fmt(med(on, 'h2d_mb') if on else None, '11.2f')} "
            f"{fmt(med(on, 'hit') if on else None, '6.1f')} | "
            f"{len(off)}/{len(on)}" + (f"  <- {', '.join(flags)}" if flags else "")
        )
    print("TTFT in ms (median); TPOT in ms (mean); n = repeats off/on")


def main() -> None:
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    for d in dirs:
        # Accept a platform root holding several model folders.
        subs = [s for s in sorted(glob.glob(os.path.join(d, "*"))) if os.path.isdir(s)]
        if not glob.glob(os.path.join(d, "bench_*.json")) and subs:
            for s in subs:
                report(s)
        else:
            report(d)


if __name__ == "__main__":
    main()
