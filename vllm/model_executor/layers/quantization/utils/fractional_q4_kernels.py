# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from glimmer_q4 (Copyright 2026 Tech2wild, Apache-2.0),
# https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090
"""Triton GEMMs for Meta's fractional_q4 weights: uint4 codes with an fp16
scale and an fp16 fractional zero point per 256 weights,
W = (q + offset) * scale.

Runtime layout (`repack`, a bit permutation of the checkpoint's): qw uint8
[N, K/2], where byte c*64 + j of row n holds q[n, c*128 + j] in its low
nibble and q[n, c*128 + 64 + j] in its high nibble, so each 128-wide k chunk
is one 64-byte run per row; ws, wo fp16 [K/256, N].
"""

import torch

from vllm.triton_utils import tl, triton

GROUP_SIZE = 256
_GROUP: tl.constexpr = tl.constexpr(GROUP_SIZE)
# Nibble i of a 4-byte word as the fp32 2^23 + q: lop3 0xEA is (a & b) | c. Low
# nibbles go to outputs 0-3, high nibbles to outputs 4-7.
_NIBBLES_F32_ASM: tl.constexpr = tl.constexpr(
    "{.reg .b32 t;"
    + "".join(
        f" shr.b32 t, $8, {4 * i}; lop3.b32 ${i // 2 + 4 * (i % 2)}, t, 0xF,"
        " 0x4B000000, 0xEA;"
        for i in range(8)
    )
    + "}"
)


@triton.jit
def _dequant_bf16(q, offset, scale):
    # Meta's op order in fp32, then one RTNE rounding: bit-equal to the
    # checkpoint's reference BF16 weight.
    w = (q + offset[:, None]) * scale[:, None]
    return w.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _nibbles(p):
    # Low and high nibbles of uint8 codes, four bytes per 32-bit op.
    return tl.inline_asm_elementwise(
        "{.reg .b32 t; and.b32 $0, $2, 0x0F0F0F0F; shr.b32 t, $2, 4;"
        " and.b32 $1, t, 0x0F0F0F0F;}",
        "=r,=r,r",
        [p],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _nibbles_f32(p):
    # Exact fp32 of the low and high nibbles, without int-to-float conversions.
    lo, hi = tl.inline_asm_elementwise(
        _NIBBLES_F32_ASM,
        "=r,=r,=r,=r,=r,=r,=r,=r,r",
        [p],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=4,
    )
    return lo - 8388608.0, hi - 8388608.0


@triton.jit
def _i32_to_f32_exact(v):
    # exact for |v| < 2^22
    return (v + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0


@triton.jit
def _tile_offsets(M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    first_pid_m = (pid // num_pid_in_group) * GROUP_M
    group_size_m = min(tl.cdiv(M, BM) - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m * BM + tl.arange(0, BM), pid_n * BN + tl.arange(0, BN)


@triton.jit
def _gemm_a16_kernel(
    a_ptr,
    qw_ptr,
    ws_ptr,
    wo_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_qn,
    stride_sg,
    stride_cm,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    offs_m, offs_n = _tile_offsets(M, N, BM, BN, GROUP_M)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for c in range(0, K // 128):
        g = c // 2
        s = tl.load(ws_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0)
        o = tl.load(wo_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0)
        s = s.to(tl.float32)
        o = o.to(tl.float32)
        lo, hi = _nibbles_f32(tl.load(q_ptrs, mask=mask_n[:, None], other=0))
        a_lo = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        a_hi = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0.0)
        acc = tl.dot(a_lo, tl.trans(_dequant_bf16(lo, o, s)), acc)
        acc = tl.dot(a_hi, tl.trans(_dequant_bf16(hi, o, s)), acc)
        a_ptrs += 128
        q_ptrs += 64
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _gemm_a8_kernel(
    a_ptr,
    sa_ptr,
    asum_ptr,
    qw_ptr,
    ws_ptr,
    wo_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_asum_m,
    stride_qn,
    stride_sg,
    stride_cm,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Per 256-group: an exact int32 dot of int8 activations and uint4 codes,
    # then y += s_g * (dot + offset_g * sum(a)) in fp32.
    offs_m, offs_n = _tile_offsets(M, N, BM, BN, GROUP_M)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    asum_ptrs = asum_ptr + offs_m * stride_asum_m
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // _GROUP):
        s = tl.load(ws_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0)
        o = tl.load(wo_ptr + g * stride_sg + offs_n, mask=mask_n, other=0.0)
        lo, hi = _nibbles(tl.load(q_ptrs, mask=mask_n[:, None], other=0))
        a0 = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        d = tl.dot(a0, tl.trans(lo), out_dtype=tl.int32)
        a1 = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0)
        d = tl.dot(a1, tl.trans(hi), d, out_dtype=tl.int32)
        lo, hi = _nibbles(tl.load(q_ptrs + 64, mask=mask_n[:, None], other=0))
        a2 = tl.load(a_ptrs + 128, mask=mask_m[:, None], other=0)
        d = tl.dot(a2, tl.trans(lo), d, out_dtype=tl.int32)
        a3 = tl.load(a_ptrs + 192, mask=mask_m[:, None], other=0)
        d = tl.dot(a3, tl.trans(hi), d, out_dtype=tl.int32)
        asum = _i32_to_f32_exact(tl.load(asum_ptrs + g, mask=mask_m, other=0))
        acc += (_i32_to_f32_exact(d) + asum[:, None] * o.to(tl.float32)[None, :]) * (
            s.to(tl.float32)[None, :]
        )
        a_ptrs += _GROUP
        q_ptrs += 128
    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        (acc * sa[:, None]).to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _act_quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    asum_ptr,
    amax_ptr,
    K,
    stride_xm,
    stride_qm,
    stride_asum_m,
    HAS_AMAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Meta's per-token INT8 recipe: scale = fp16(max(amax / 127, 2^-24)),
    # q = rtne(x / scale) clamped to [-127, 127]; also the per-group sums of q.
    # One pass over the row, which fits in BLOCK.
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(x_ptr + m * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_AMAX:
        amax = tl.load(amax_ptr + m).to(tl.float32)
    else:
        amax = tl.max(tl.abs(x), axis=0)
    sc = tl.maximum(tl.math.div_rn(amax, 127.0), 5.960464477539063e-08)
    sc = sc.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(s_ptr + m, sc)
    v = tl.math.div_rn(x, sc)
    # clamp, then round half to even with the 1.5 * 2^23 trick
    v = tl.minimum(tl.maximum(v, -127.0), 127.0)
    q = ((v + 12582912.0) - 12582912.0).to(tl.int8)
    tl.store(q_ptr + m * stride_qm + offs, q, mask=mask)
    asum = tl.sum(tl.reshape(q.to(tl.int32), (BLOCK // _GROUP, _GROUP)), 1)
    g = tl.arange(0, BLOCK // _GROUP)
    tl.store(asum_ptr + m * stride_asum_m + g, asum, mask=g < K // _GROUP)


@triton.jit
def _embedding_kernel(
    ids_ptr,
    q_ptr,
    s_ptr,
    o_ptr,
    out_ptr,
    K,
    stride_q,
    stride_g,
    stride_out,
    BLOCK: tl.constexpr,
):
    m = tl.program_id(0)
    row = tl.load(ids_ptr + m).to(tl.int64)
    j = tl.arange(0, BLOCK)
    p = tl.load(q_ptr + row * stride_q + j, mask=j < K // 2, other=0)
    q = tl.reshape(tl.join(p & 0xF, p >> 4), (2 * BLOCK,)).to(tl.float32)
    k = tl.arange(0, 2 * BLOCK)
    mask = k < K
    g = row * stride_g + k // _GROUP
    o = tl.load(o_ptr + g, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + g, mask=mask, other=0.0).to(tl.float32)
    w = ((q + o) * s).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(out_ptr + m * stride_out + k, w, mask=mask)


def embedding(
    ids: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor
) -> torch.Tensor:
    """BF16 rows of a checkpoint-layout table, in one launch."""
    k = qw.shape[1] * 2
    flat = ids.reshape(-1)
    out = torch.empty((flat.numel(), k), dtype=torch.bfloat16, device=qw.device)
    if flat.numel():
        _embedding_kernel[(flat.numel(),)](
            flat,
            qw,
            ws,
            wo,
            out,
            k,
            qw.stride(0),
            ws.stride(0),
            out.stride(0),
            BLOCK=triton.next_power_of_2(k // 2),
        )
    return out.reshape(*ids.shape, k)


def repack(
    weight_packed: torch.Tensor, weight_scale: torch.Tensor, weight_offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checkpoint layout (low nibble = even column) -> runtime layout."""
    n, half_k = weight_packed.shape
    q = torch.stack([weight_packed & 0xF, weight_packed >> 4], dim=-1)
    q = q.reshape(n, half_k // 64, 2, 64)
    qw = (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(n, half_k)
    return qw, weight_scale.t().contiguous(), weight_offset.t().contiguous()


# Decode tiles (M <= 32) measured per Muse Glimmer 1.5 shape on a GA100,
# keyed by (int8, N, K): benchmarks/kernels/benchmark_fractional_q4.py.
_DECODE_TILES: dict[tuple[bool, int, int], tuple[int, int, int, int]] = {
    (True, 8704, 6656): (16, 128, 8, 3),  # qkv + output gate
    (True, 202048, 6656): (16, 128, 4, 2),  # lm_head
}


def _tile_config(m: int, n: int, k: int, int8: bool) -> tuple[int, int, int, int]:
    """BM, BN, num_warps, num_stages."""
    if m <= 32 and (int8, n, k) in _DECODE_TILES:
        return _DECODE_TILES[int8, n, k]
    if m <= 32:
        return (16, 128, 4, 3) if n >= 8192 else (16, 32, 4, 3 if int8 else 4)
    if m <= 64 and n < 8192:
        return 32, 64, 4, 3
    return (64, 128, 4, 2) if int8 else (64, 128, 8, 3)


def gemm_a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor
) -> torch.Tensor:
    """BF16 activations times the exactly rebuilt BF16 weight, fp32 accumulate."""
    m, k = x.shape
    n = qw.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    bm, bn, warps, stages = _tile_config(m, n, k, int8=False)
    _gemm_a16_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        x,
        qw,
        ws,
        wo,
        out,
        m,
        n,
        k,
        x.stride(0),
        qw.stride(0),
        ws.stride(0),
        out.stride(0),
        BM=bm,
        BN=bn,
        GROUP_M=8,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def act_quant(
    x: torch.Tensor, amax: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token INT8 codes, their fp32 scales and int32 per-group sums. `amax`
    overrides each row's own max, e.g. the full row's under row parallelism."""
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    asum = torch.empty((m, k // GROUP_SIZE), dtype=torch.int32, device=x.device)
    if m:
        block = triton.next_power_of_2(k)
        _act_quant_kernel[(m,)](
            x,
            q,
            s,
            asum,
            s if amax is None else amax,
            k,
            x.stride(0),
            q.stride(0),
            asum.stride(0),
            HAS_AMAX=amax is not None,
            BLOCK=block,
            num_warps=min(max(block // 512, 4), 32),
        )
    return q, s, asum


def gemm_a8(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    wo: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Meta's trained W4A8 recipe: per-token INT8 activations on the INT8
    tensor cores."""
    xq, sa, asum = act_quant(x, amax)
    m, k = x.shape
    n = qw.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    bm, bn, warps, stages = _tile_config(m, n, k, int8=True)
    _gemm_a8_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        xq,
        sa,
        asum,
        qw,
        ws,
        wo,
        out,
        m,
        n,
        k,
        xq.stride(0),
        asum.stride(0),
        qw.stride(0),
        ws.stride(0),
        out.stride(0),
        BM=bm,
        BN=bn,
        GROUP_M=8,
        num_warps=warps,
        num_stages=stages,
    )
    return out
