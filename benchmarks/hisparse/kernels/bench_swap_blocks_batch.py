#!/usr/bin/env python3
"""vllm-xpu-kernels swap_blocks_batch bandwidth: what HiSparse's host mirror
(D2H) and page restore (H2D) copies cost per call.

One entry per 64-token bf16 MLA page of one layer (73,728 B). Contiguous runs
of 16/128/1024 pages show the per-entry submission cost (entries contiguous in
both src and dst can be merged into one copy); the scattered case cannot be
merged. "host submit" is the time until the call returns, "total" until the
copies finish.

B60 card 4 (2026-12-05), 1024 pages:
  upstream main      D2H 14 GB/s,   H2D 7.4 GB/s, H2D host submit 10 ms
  merge contiguous   D2H 28.6 GB/s, H2D 8.3 GB/s (H2D still snapshots the
                     source on the CPU, the #265 mutation-safety contract)

  ZE_AFFINITY_MASK=4 PYTHONPATH=<xpu-kernels build> python3 bench_swap_blocks_batch.py
"""
import time, torch
import vllm_xpu_kernels._C  # noqa
page = 64 * 1152  # one 64-token bf16 MLA page of one layer
for n in (16, 128, 1024):
    dev = torch.empty(n * page, dtype=torch.uint8, device="xpu")
    host = torch.empty(n * page, dtype=torch.uint8, pin_memory=True)
    d = [dev.data_ptr() + i * page for i in range(n)]
    h = [host.data_ptr() + i * page for i in range(n)]
    sizes = torch.full((n,), page, dtype=torch.uint64)
    as_u64 = lambda xs: torch.tensor([x - (1 << 64) if x >= 1 << 63 else x for x in xs], dtype=torch.int64).view(torch.uint64)
    for name, src, dst in (("D2H", d, h), ("H2D", h, d)):
        s, t = as_u64(src), as_u64(dst)
        torch.ops._C_cache_ops.swap_blocks_batch(s, t, sizes); torch.xpu.synchronize()
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            torch.ops._C_cache_ops.swap_blocks_batch(s, t, sizes)
        t1 = time.perf_counter(); torch.xpu.synchronize(); t2 = time.perf_counter()
        mb = n * page / 1e6
        print(f"{name} {n:5d} pages ({mb:6.1f} MB): host submit {(t1-t0)/reps*1e3:8.2f} ms/call, "
              f"total {(t2-t0)/reps*1e3:8.2f} ms/call, {mb/((t2-t0)/reps)/1e3:5.1f} GB/s")

# Scattered pages: no two entries are contiguous, so nothing can be merged.
n = 1024
dev = torch.empty(2 * n * page, dtype=torch.uint8, device="xpu")
host = torch.empty(2 * n * page, dtype=torch.uint8, pin_memory=True)
perm = torch.randperm(n).tolist()
d = [dev.data_ptr() + 2 * i * page for i in range(n)]
h = [host.data_ptr() + 2 * perm[i] * page for i in range(n)]
sizes = torch.full((n,), page, dtype=torch.uint64)
for name, src, dst in (("D2H", d, h), ("H2D", h, d)):
    s, t = as_u64(src), as_u64(dst)
    torch.ops._C_cache_ops.swap_blocks_batch(s, t, sizes); torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        torch.ops._C_cache_ops.swap_blocks_batch(s, t, sizes)
    torch.xpu.synchronize(); dt = (time.perf_counter() - t0) / 20
    print(f"{name} {n} scattered pages: {dt*1e3:6.2f} ms/call, {n*page/dt/1e9:5.1f} GB/s")
