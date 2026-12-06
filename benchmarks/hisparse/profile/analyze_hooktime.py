#!/usr/bin/env python3
"""Per-step CPU time by method, HiSparse off vs on (profile_mt.sh TOOL=hooktime).

hooktime_site/sitecustomize.py appends cumulative (calls, seconds) per method
every 10 s to <pid>.jsonl. This takes the EngineCore process (the one with the
most Scheduler.schedule calls), diffs a steady window (from --skip s after its
first snapshot to its second-to-last snapshot) and divides by the number of
schedule calls in it. Times are inclusive: nested calls count in both.

  python3 analyze_hooktime.py out/hooktime_c2        # holds off/ and on/
"""

import argparse
import glob
import json
import os


def window(d: str, skip: float) -> tuple[int, float, dict]:
    runs = [[json.loads(l) for l in open(f)] for f in glob.glob(os.path.join(d, "*.jsonl"))]
    snaps = max(runs, key=lambda s: s[-1]["stats"].get("Scheduler.schedule", [0])[0])
    a = next(s for s in snaps if s["t"] - snaps[0]["t"] >= skip)
    b = snaps[-2]
    d_ = {k: (v[0] - a["stats"].get(k, [0, 0])[0], v[1] - a["stats"].get(k, [0, 0])[1])
          for k, v in b["stats"].items()}
    n = d_["Scheduler.schedule"][0]
    return n, b["t"] - a["t"], {k: (c / n, s / n * 1e3) for k, (c, s) in d_.items() if c}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--skip", type=float, default=90, help="seconds to skip at the start")
    p.add_argument("--top", type=int, default=30)
    args = p.parse_args()
    res = {m: window(os.path.join(args.root, m), args.skip) for m in ("off", "on")}
    for m, (n, dt, _) in res.items():
        print(f"{m:3}: {n} schedule calls in {dt:.0f} s -> {dt / n * 1e3:.2f} ms per step")
    off, on = res["off"][2], res["on"][2]
    keys = sorted(set(off) | set(on), key=lambda k: on.get(k, (0, 0))[1] - off.get(k, (0, 0))[1],
                  reverse=True)
    print(f"\n{'on-off ms/step':>14} {'off':>7} {'on':>7} {'calls/step on':>13}  method")
    for k in keys[: args.top]:
        o, n = off.get(k, (0, 0)), on.get(k, (0, 0))
        print(f"{n[1] - o[1]:14.3f} {o[1]:7.3f} {n[1]:7.3f} {n[0]:13.2f}  {k}")


if __name__ == "__main__":
    main()
