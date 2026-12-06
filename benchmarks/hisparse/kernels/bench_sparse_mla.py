#!/usr/bin/env python3
"""Variants of the XPU sparse MLA Triton kernel, checked and timed against the
one in vllm/v1/attention/ops/xpu_mla_sparse.py (imported as the reference).

Knobs (all constexpr / launch options of the variant kernel):
  head_fast  grid = (head_blocks, tokens): the programs that gather the same
             token's top-k rows run next to each other, so 7 of the 8 gathers
             can hit L2 (the original grid puts tokens on the fast axis).
  row_load   gather [N, d] tiles (d contiguous, the memory layout) and use
             the nope tile as V too; QK takes its transpose.
  reuse_v    PV uses the K nope tile (transposed) instead of a second load of
             the same rows: in MLA, V is K[:, :512].
  block_n / block_h / num_warps / grf_mode: tile shape and launch options.

  ZE_AFFINITY_MASK=5 python bench_sparse_mla.py --tokens 1 64 1024 8187
"""

import argparse
import itertools
import time

import torch

from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface


@triton.jit
def _kernel(
    q_buffer,
    kv_buffer,
    indices_ptr,
    out_ptr,
    lse_ptr,
    seq_kv,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_out_token,
    stride_out_head,
    stride_lse,
    stride_indices_token,
    sm_scale,
    index_topk: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    LOGE2: tl.constexpr,
    HEAD_FAST: tl.constexpr,
    REUSE_V: tl.constexpr,
    ROW_LOAD: tl.constexpr,
):
    # One kv head (MLA), so no kv-group bookkeeping.
    if HEAD_FAST:
        cur_head_id = tl.program_id(0)
        cur_q = tl.program_id(1)
    else:
        cur_q = tl.program_id(0)
        cur_head_id = tl.program_id(1)

    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)

    q_row = q_buffer + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q = tl.load(q_row + offs_d[None, :], mask=mask_h[:, None], other=0.0)
    qpe = tl.load(q_row + offs_dpe[None, :], mask=mask_h[:, None], other=0.0)

    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - 1.0e30
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    for start in range(0, index_topk, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        indices = tl.load(
            indices_ptr + cur_q * stride_indices_token + offs_n,
            mask=offs_n < index_topk,
            other=-1,
        )
        mask_kv = (indices >= 0) & (indices < seq_kv)
        rows = kv_buffer + indices * stride_kv_token

        if ROW_LOAD:
            # [N, d] tiles: d (contiguous in memory) is the fast axis.
            k_rows = tl.load(
                rows[:, None] + offs_d[None, :], mask=mask_kv[:, None], other=0.0
            )
            kpe_rows = tl.load(
                rows[:, None] + offs_dpe[None, :], mask=mask_kv[:, None], other=0.0
            )
            qk = tl.dot(q, tl.trans(k_rows)) + tl.dot(qpe, tl.trans(kpe_rows))
        else:
            k = tl.load(
                rows[None, :] + offs_d[:, None], mask=mask_kv[None, :], other=0.0
            )
            kpe = tl.load(
                rows[None, :] + offs_dpe[:, None], mask=mask_kv[None, :], other=0.0
            )
            qk = tl.dot(q, k) + tl.dot(qpe, kpe)
        qk *= sm_scale
        qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -1.0e30)

        if ROW_LOAD:
            v = k_rows
        elif REUSE_V:
            v = tl.trans(k)
        else:
            v = tl.load(
                rows[:, None] + offs_dv[None, :], mask=mask_kv[:, None], other=0.0
            )

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    lse = e_max * LOGE2 + tl.log2(e_sum) * LOGE2
    acc /= e_sum[:, None]
    o = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head
    tl.store(o + offs_dv[None, :], acc.to(tl.bfloat16), mask=mask_h[:, None])
    tl.store(lse_ptr + cur_q * stride_lse + cur_head, lse, mask=mask_h)


def variant(q, kv, indices, sm_scale, cfg):
    t, h, d = q.shape
    out = torch.empty((t, h, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((t, h), dtype=torch.float32, device=q.device)
    hb = triton.cdiv(h, cfg["block_h"])
    grid = (hb, t) if cfg["head_fast"] else (t, hb)
    opts = {"num_warps": cfg["num_warps"]}
    if cfg["grf_mode"]:
        opts["grf_mode"] = cfg["grf_mode"]
    _kernel[grid](
        q, kv, indices, out, lse,
        kv.shape[0], h,
        q.stride(0), q.stride(1), kv.stride(0),
        out.stride(0), out.stride(1), lse.stride(0), indices.stride(0),
        sm_scale * LOG2E,
        index_topk=indices.shape[-1],
        BLOCK_H=cfg["block_h"],
        BLOCK_N=cfg["block_n"],
        BLOCK_DV=512,
        BLOCK_DMODEL=d - 64,
        BLOCK_DPE=64,
        LOGE2=LOGE2,
        HEAD_FAST=cfg["head_fast"],
        REUSE_V=cfg["reuse_v"],
        ROW_LOAD=cfg.get("row_load", False),
        **opts,
    )
    return out, lse


def make_inputs(t, s, h, topk, causal, dev):
    torch.manual_seed(0)
    q = torch.randn(t, h, 576, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(s, 1, 576, dtype=torch.bfloat16, device=dev)
    if causal:
        # Prefill of the last t tokens of an s-token prompt: token i sees
        # [0, s - t + i]; keep topk of them, -1 padded when fewer exist.
        pos = torch.arange(s - t, s, device=dev)
        score = torch.rand(t, s, device=dev)
        score[torch.arange(s, device=dev)[None, :] > pos[:, None]] = -1
        val, idx = score.topk(topk, dim=-1)
        idx = torch.where(val < 0, -1, idx)
    else:
        idx = torch.stack(
            [torch.randperm(s, device=dev)[:topk] for _ in range(t)]
        )
    return q, kv, idx.to(torch.int32).view(t, 1, topk)


def bench(fn, iters):
    fn()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 1024, 8187])
    p.add_argument("--kv-len", type=int, default=16384)
    p.add_argument("--heads", type=int, default=128)
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--sweep", action="store_true", help="tile/launch sweep")
    p.add_argument("--only", help="comma list of variant names to run")
    p.add_argument(
        "--ref-warps",
        type=int,
        help="also time the unmodified vLLM kernel launched with this num_warps",
    )
    args = p.parse_args()
    dev = "xpu"
    sm_scale = 576**-0.5

    named = {
        "orig_layout": dict(head_fast=False, reuse_v=False),
        "head_fast": dict(head_fast=True, reuse_v=False),
        "reuse_v": dict(head_fast=False, reuse_v=True),
        "head_fast+reuse_v": dict(head_fast=True, reuse_v=True),
        "row_load": dict(head_fast=False, reuse_v=False, row_load=True),
        "row_load+head_fast": dict(head_fast=True, reuse_v=False, row_load=True),
    }
    base = dict(block_h=16, block_n=16, num_warps=4, grf_mode=None)
    cfgs = {k: {**base, **v} for k, v in named.items()}
    if args.sweep:
        for row, bh, bn, nw, grf in itertools.product(
            (False, True), (16, 32, 64), (16, 32, 64), (4, 8, 16), (None, "256")
        ):
            name = f"{'row' if row else 'col'} h{bh} n{bn} w{nw} grf{grf or 'def'}"
            cfgs[name] = dict(
                head_fast=False, reuse_v=not row, row_load=row, block_h=bh,
                block_n=bn, num_warps=nw, grf_mode=grf,
            )
    if args.only:
        keep = set(args.only.split(","))
        cfgs = {k: v for k, v in cfgs.items() if k in keep}

    for t in args.tokens:
        q, kv, idx = make_inputs(t, args.kv_len, args.heads, args.topk, args.causal, dev)
        iters = max(2, min(50, int(2e4 / t)))
        ref = lambda: triton_bf16_mla_sparse_interface(q, kv, idx, sm_scale)  # noqa: E731
        ref_out, _, ref_lse = ref()
        ref_ms = bench(ref, iters)
        ref_w = None
        if args.ref_warps:
            import vllm.v1.attention.ops.xpu_mla_sparse as m

            jit = m._bf16_mla_sparse_kernel

            class Launch:
                def __getitem__(self, grid):
                    return lambda *a, **k: jit[grid](*a, num_warps=args.ref_warps, **k)

            def ref_w():
                m._bf16_mla_sparse_kernel = Launch()
                try:
                    return triton_bf16_mla_sparse_interface(q, kv, idx, sm_scale)
                finally:
                    m._bf16_mla_sparse_kernel = jit
        flop = t * args.heads * args.topk * (576 + 512) * 2
        print(f"\n== T={t} H={args.heads} topk={args.topk} kv={args.kv_len} "
              f"causal={args.causal} iters={iters}")
        print(f"{'variant':38} {'ms':>9} {'speedup':>8} {'TFLOPS':>7} "
              f"{'max|dout|':>10} {'max|dlse|':>10}")
        print(f"{'reference (vllm)':38} {ref_ms:9.3f} {1.0:8.2f} "
              f"{flop / ref_ms / 1e9:7.2f}")
        if ref_w is not None:
            out, _, lse = ref_w()
            ms = bench(ref_w, iters)
            print(f"{'reference num_warps=' + str(args.ref_warps):38} {ms:9.3f} "
                  f"{ref_ms / ms:8.2f} {flop / ms / 1e9:7.2f} "
                  f"{(out.float() - ref_out.float()).abs().max().item():10.2e} "
                  f"{(lse - ref_lse).abs().max().item():10.2e}")
        for name, cfg in cfgs.items():
            try:
                fn = lambda: variant(q, kv, idx, sm_scale, cfg)  # noqa: E731
                out, lse = fn()
                ms = bench(fn, iters)
            except Exception as e:  # compile failures (e.g. out of registers)
                print(f"{name:38} FAILED {type(e).__name__}: {str(e)[:80]}")
                continue
            d_out = (out.float() - ref_out.float()).abs().max().item()
            d_lse = (lse - ref_lse).abs().max().item()
            print(f"{name:38} {ms:9.3f} {ref_ms / ms:8.2f} "
                  f"{flop / ms / 1e9:7.2f} {d_out:10.2e} {d_lse:10.2e}")


if __name__ == "__main__":
    main()
