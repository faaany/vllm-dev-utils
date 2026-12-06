#!/usr/bin/env python3
"""num_warps 4 vs 8 for triton_bf16_mla_sparse_interface at DeepSeek-V4 shapes.

DSv4 calls it with d_qk = d_v = 512, block_dpe = 0 and an fp32 attn_sink; the
index width is top-k + sliding window (Flash 512 + 128, Pro 1024 + 128, SWA-only
layers 128), with -1 padding past each row's valid length. Heads per rank
depend on TP, so 8..128 are all swept.

The kernel is launched through the unmodified interface; only the launch's
num_warps is forced, so this works on a tree with or without the change.

  ZE_AFFINITY_MASK=5 python bench_dsv4_warps.py
"""

import itertools
import time

import torch

import vllm.v1.attention.ops.xpu_mla_sparse as m

JIT = m._bf16_mla_sparse_kernel


class Launch:
    def __init__(self, warps):
        self.warps = warps

    def __getitem__(self, grid):
        def run(*a, **k):
            k["num_warps"] = self.warps  # overrides the interface's value, if any
            return JIT[grid](*a, **k)

        return run


def call(warps, q, kv, idx, sink):
    m._bf16_mla_sparse_kernel = Launch(warps)
    try:
        return m.triton_bf16_mla_sparse_interface(
            q, kv, idx, 512**-0.5, d_v=512, block_dpe=0, attn_sink=sink
        )
    finally:
        m._bf16_mla_sparse_kernel = JIT


def bench(fn, iters):
    fn()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    dev = "xpu"
    s_kv = 32768
    print(f"{'H':>4} {'width':>6} {'T':>6} | {'w4 ms':>9} {'w8 ms':>9} {'speedup':>7} | "
          f"{'max|dout|':>9} {'max|dlse|':>9}")
    worst = None
    for h, width, t in itertools.product(
        (8, 16, 32, 64, 128), (128, 640, 1152), (1, 4, 16, 64, 256, 2048)
    ):
        torch.manual_seed(0)
        q = torch.randn(t, h, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(s_kv, 1, 512, dtype=torch.bfloat16, device=dev)
        idx = torch.randint(0, s_kv, (t, 1, width), dtype=torch.int32, device=dev)
        # Valid length per row in [1, width]; the rest is -1 padding.
        lens = torch.randint(1, width + 1, (t, 1, 1), device=dev)
        idx[torch.arange(width, device=dev).view(1, 1, -1) >= lens] = -1
        sink = torch.randn(h, dtype=torch.float32, device=dev)

        o4, _, l4 = call(4, q, kv, idx, sink)
        o8, _, l8 = call(8, q, kv, idx, sink)
        d_out = (o4.float() - o8.float()).abs().max().item()
        d_lse = (l4 - l8).abs().max().item()
        iters = max(3, min(100, int(4e5 / (t * h * width / 64))))
        ms4 = bench(lambda: call(4, q, kv, idx, sink), iters)
        ms8 = bench(lambda: call(8, q, kv, idx, sink), iters)
        sp = ms4 / ms8
        worst = sp if worst is None else min(worst, sp)
        print(f"{h:>4} {width:>6} {t:>6} | {ms4:9.3f} {ms8:9.3f} {sp:7.2f} | "
              f"{d_out:9.2e} {d_lse:9.2e}")
    print(f"worst speedup (w4 / w8): {worst:.2f}")


if __name__ == "__main__":
    main()
