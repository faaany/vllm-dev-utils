#!/usr/bin/env python3
"""Where does the EngineCore main thread spend its time? (profile_mt.sh TOOL=pyspy)

Counts the innermost frame of the main thread over all dump_*.txt in a
folder, plus how often chosen frames appear anywhere in its stack.

  python3 analyze_pyspy.py out/pyspy_c2/on [--frames finish_forward,synchronize]
"""

import argparse
import collections
import glob
import os
import re


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--frames", default="_finish_mirror_phase,_enqueue_layer_mirror,"
                   "finish_forward,get_output,sample_tokens,schedule")
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()
    top, anywhere, n = collections.Counter(), collections.Counter(), 0
    for f in sorted(glob.glob(os.path.join(args.dir, "dump_*.txt"))):
        m = re.search(r'Thread \d+ \([a-z]+\): "MainThread"\n(.*?)(?:\nThread |\Z)',
                      open(f).read(), re.S)
        if not m:
            continue
        frames = [l.strip() for l in m.group(1).splitlines() if l.strip()]
        if not frames:
            continue
        n += 1
        top[frames[0]] += 1
        for key in args.frames.split(","):
            if any(key in fr for fr in frames):
                anywhere[key] += 1
    print(f"{n} main-thread samples in {args.dir}")
    for fr, c in top.most_common(args.top):
        print(f"  {c:5d} ({100 * c / n:4.1f}%)  {fr[:130]}")
    print("frames anywhere in the stack:")
    for k, c in anywhere.most_common():
        print(f"  {c:5d} ({100 * c / n:4.1f}%)  {k}")


if __name__ == "__main__":
    main()
