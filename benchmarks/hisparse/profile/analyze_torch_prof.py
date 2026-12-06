#!/usr/bin/env python3
"""Compare HiSparse off/on torch-profiler traces from profile_mt.sh TOOL=torch.

Uses the steady decode steps (the most frequent execute_* annotation, e.g.
"execute_context_0(0)_generation_2(2)" for C=2) and reports per step:

  * step period, CPU span of execute_model, GPU busy time over the whole
    period (merged kernel + memcpy intervals) and GPU idle time;
  * GPU kernel time per step by kernel name, sorted by on - off;
  * CPU op time per step by op name (inclusive), sorted by on - off;
  * the main thread's CPU ops that were running while the GPU sat idle.

A step that is CPU-bound shows GPU idle > 0: extra CPU work in that loop
lengthens the period one for one.

  python3 analyze_torch_prof.py out/torch_c2        # holds off/ and on/
"""

import bisect
import collections
import glob
import gzip
import json
import os
import statistics as st
import sys


def load(d: str) -> list[dict]:
    f = sorted(glob.glob(os.path.join(d, "*.pt.trace.json.gz")))
    if not f:
        sys.exit(f"no *.pt.trace.json.gz in {d}")
    # The engine-core trace (not the frontend one) holds the step annotations.
    best = None
    for path in f:
        ev = json.load(gzip.open(path))["traceEvents"]
        n = sum(1 for e in ev if e.get("cat") == "user_annotation"
                and e["name"].startswith("execute_"))
        if best is None or n > best[0]:
            best = (n, ev)
    return best[1]


def analyze(ev: list[dict]) -> dict:
    ann = collections.Counter(e["name"] for e in ev if e.get("cat") == "user_annotation"
                              and e["name"].startswith("execute_"))
    target = ann.most_common(1)[0][0]
    cpu_steps = sorted((e["ts"], e["ts"] + e["dur"], e["tid"]) for e in ev
                       if e.get("cat") == "user_annotation" and e["name"] == target)
    tid = cpu_steps[0][2]
    starts = [s for s, _, _ in cpu_steps]
    kern = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                  if e.get("cat") in ("kernel", "gpu_memcpy"))
    kts = [k[0] for k in kern]
    cpu = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                 if e.get("cat") == "cpu_op" and e.get("tid") == tid)
    cts = [c[0] for c in cpu]

    periods, busy, spans = [], [], []
    kper, cper, idle_ops = (collections.defaultdict(float) for _ in range(3))
    n = 0
    for i in range(len(cpu_steps) - 1):
        s, e_cpu, _ = cpu_steps[i]
        t = starts[i + 1]
        if t - s > 3 * st.median(b - a for a, b in zip(starts, starts[1:])):
            continue  # a non-decode step happened in between
        n += 1
        periods.append(t - s)
        spans.append(e_cpu - s)
        j = bisect.bisect_left(kts, s)
        b, last, intervals = 0.0, s, []
        while j < len(kern) and kern[j][0] < t:
            a, z, name = kern[j]
            kper[name] += z - a
            if z > last:
                b += z - max(a, last)
                if a > last:
                    intervals.append((last, a))
                last = z
            j += 1
        if t > last:
            intervals.append((last, t))
        busy.append(b)
        j = bisect.bisect_left(cts, s)
        while j < len(cpu) and cpu[j][0] < t:
            a, z, name = cpu[j]
            cper[name] += z - a
            if z - a < 5000:  # leaf-ish ops only
                for ia, iz in intervals:
                    ov = min(z, iz) - max(a, ia)
                    if ov > 0:
                        idle_ops[name] += ov
            j += 1
    ms = lambda d: {k: v / n / 1e3 for k, v in d.items()}  # noqa: E731
    return {
        "target": target,
        "steps": n,
        "period": st.median(periods) / 1e3,
        "span": st.median(spans) / 1e3,
        "busy": st.median(busy) / 1e3,
        "kernels": ms(kper),
        "cpu": ms(cper),
        "idle_ops": ms(idle_ops),
    }


def delta_table(title: str, off: dict, on: dict, top: int = 12) -> None:
    print(f"\n{title} (ms per step), sorted by on - off:")
    keys = sorted(set(off) | set(on), key=lambda k: on.get(k, 0) - off.get(k, 0), reverse=True)
    for k in keys[:top]:
        a, b = off.get(k, 0.0), on.get(k, 0.0)
        print(f"  {b - a:+8.3f}  off {a:8.3f}  on {b:8.3f}  {k[:100]}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    res = {m: analyze(load(os.path.join(root, m))) for m in ("off", "on")}
    for m, r in res.items():
        print(f"{m:3}: {r['steps']} x {r['target']}: period {r['period']:.2f} ms, "
              f"execute_model CPU span {r['span']:.2f} ms, GPU busy {r['busy']:.2f} ms, "
              f"GPU idle {r['period'] - r['busy']:.2f} ms")
    delta_table("GPU kernels", res["off"]["kernels"], res["on"]["kernels"])
    delta_table("CPU ops on the engine thread (inclusive)", res["off"]["cpu"], res["on"]["cpu"])
    delta_table("CPU ops running while the GPU was idle", res["off"]["idle_ops"], res["on"]["idle_ops"])


if __name__ == "__main__":
    main()
