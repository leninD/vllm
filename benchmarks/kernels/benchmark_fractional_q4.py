# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tile search for the fractional_q4 GEMMs on Muse Glimmer 1.5 shapes.

For each layer shape and token count M, times the current tile pick and every
candidate (BM, BN, num_warps, num_stages) under CUDA graphs with a cold L2,
keeps only candidates whose output is bit-equal to the current pick's, and
reports the best one, the fraction of memory bandwidth it reaches, and a
per-decode-step estimate.

    python benchmarks/kernels/benchmark_fractional_q4.py --out tiles.json
"""

import argparse
import itertools
import json
import time

import torch

from vllm.model_executor.layers.quantization.utils import fractional_q4_kernels as ops
from vllm.triton_utils import triton

MS = [16, 64, 256, 2048]
# (kernel, layer, N, K, GEMMs per decode step, largest M): the target model
# runs W4A8, its DFlash-2 drafter W4A16
SHAPES = [
    ("a8", "qkv", 4608, 6656, 52, 2048),
    ("a8", "out_gate", 4096, 6656, 52, 2048),
    ("a8", "o_proj", 6656, 4096, 52, 2048),
    ("a8", "gate_up", 39936, 6656, 52, 2048),
    ("a8", "down", 6656, 19968, 52, 2048),
    ("a8", "lm_head", 202048, 6656, 1, 256),
    ("a16", "d_qkv", 6144, 6656, 5, 2048),
    ("a16", "d_o_proj", 6656, 4096, 5, 2048),
    ("a16", "d_gate_up", 39936, 6656, 5, 2048),
    ("a16", "d_down", 6656, 19968, 5, 2048),
    ("a16", "d_fc", 6656, 33280, 1, 2048),
]
COLD_BYTES = 160 << 20  # weight copies cycled per timing, 4x the A100's L2


def weights(n: int, k: int):
    # Random codes are random in either layout, so generate the runtime one.
    qw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    ws = (torch.rand(k // 256, n, device="cuda") * 1e-2 + 1e-3).half()
    wo = (-15 * torch.rand(k // 256, n, device="cuda")).half()
    return qw, ws, wo


def candidates(m: int):
    bms = [64, 128] if m >= 1024 else [b for b in (16, 32, 64, 128) if b <= max(m, 16)]
    return itertools.product(bms, (32, 64, 128, 256), (4, 8), (2, 3, 4))


def gemm(kernel, x, act, w, out, cfg):
    qw, ws, wo = w
    m, k = x.shape
    n = qw.shape[0]
    bm, bn, warps, stages = cfg
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    meta = dict(BM=bm, BN=bn, GROUP_M=8, num_warps=warps, num_stages=stages)
    if kernel == "a8":
        xq, sa, asum = act
        ops._gemm_a8_kernel[grid](
            xq, sa, asum, qw, ws, wo, out, m, n, k, xq.stride(0),
            asum.stride(0), qw.stride(0), ws.stride(0), out.stride(0), **meta,
        )  # fmt: skip
    else:
        ops._gemm_a16_kernel[grid](
            x, qw, ws, wo, out, m, n, k, x.stride(0), qw.stride(0),
            ws.stride(0), out.stride(0), **meta,
        )  # fmt: skip
    return out


def bench(fn) -> float:
    fn()
    torch.accelerator.synchronize()
    return triton.testing.do_bench_cudagraph(fn, rep=10, return_mode="median")


def copy_bandwidth() -> float:
    """Device-to-device copy bandwidth, bytes/ms."""
    a = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    return 2 * a.numel() / triton.testing.do_bench(lambda: b.copy_(a))


def tune(kernel: str, m: int, copies: list) -> dict:
    n, k = copies[0][0].shape[0], 2 * copies[0][0].shape[1]
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    act = ops.act_quant(x) if kernel == "a8" else None

    def timed(cfg) -> float:
        return bench(lambda: [gemm(kernel, x, act, w, out, cfg) for w in copies]) / (
            len(copies)
        )

    current = ops._tile_config(m, n, kernel == "a8")
    expected = gemm(kernel, x, act, copies[0], out, current).clone()
    current_ms = timed(current)
    best, best_ms, mismatches, failed = current, current_ms, [], 0
    for cfg in candidates(m):
        try:
            out.fill_(float("nan"))
            if not torch.equal(gemm(kernel, x, act, copies[0], out, cfg), expected):
                mismatches.append(cfg)
                continue
            t = timed(cfg)
        except Exception:  # e.g. out of shared memory
            failed += 1
            continue
        if t < best_ms:
            best, best_ms = cfg, t
    act_ms = bench(lambda: ops.act_quant(x)) if kernel == "a8" else 0.0
    return dict(
        current=current, current_ms=current_ms, best=best, best_ms=best_ms,
        act_quant_ms=act_ms, mismatches=mismatches, failed=failed,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="fractional_q4_tiles.json")
    args = parser.parse_args()
    torch.manual_seed(0)
    free, total = torch.accelerator.get_memory_info()
    bw = copy_bandwidth()
    print(
        f"{torch.cuda.get_device_name()}: {free / 2**30:.1f} of "
        f"{total / 2**30:.0f} GiB free, copy bandwidth {bw / 1e6:.0f} GB/s"
    )

    results = []
    start = time.perf_counter()
    for kernel, name, n, k, count, max_m in SHAPES:
        weight_bytes = n * k // 2 + 2 * 2 * n * (k // 256)
        copies = [weights(n, k) for _ in range(max(1, COLD_BYTES // weight_bytes))]
        for m in (m for m in MS if m <= max_m):
            row = dict(kernel=kernel, layer=name, n=n, k=k, m=m, count=count)
            row |= tune(kernel, m, copies)
            row["bw_fraction"] = weight_bytes / bw / row["best_ms"]
            results.append(row)
            print(
                f"[{time.perf_counter() - start:5.0f}s] {kernel} {name:9s} M={m:<4d} "
                f"cur {row['current']} {row['current_ms'] * 1e3:7.1f}us | best "
                f"{row['best']} {row['best_ms'] * 1e3:7.1f}us "
                f"{row['current_ms'] / row['best_ms']:4.2f}x | "
                f"{row['bw_fraction']:4.0%} bw | "
                f"act {row['act_quant_ms'] * 1e3:4.1f}us | failed {row['failed']}"
                + (f" | MISMATCH {row['mismatches']}" if row["mismatches"] else ""),
                flush=True,
            )
        del copies
        torch.accelerator.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nwrote {args.out}\nGEMM time per decode step (target + drafter):")
    for m in (16, 64, 256):
        rows = [r for r in results if r["m"] == m]
        cur = sum(r["count"] * (r["current_ms"] + r["act_quant_ms"]) for r in rows)
        new = sum(r["count"] * (r["best_ms"] + r["act_quant_ms"]) for r in rows)
        print(f"  M={m:<3d}: current tiles {cur:6.2f} ms, best tiles {new:6.2f} ms")


if __name__ == "__main__":
    main()
