# SPDX-License-Identifier: Apache-2.0

"""Whole-K prefill projection for the DeepSeek-V4.1 mHC mix stats.

``lightop.hc_mix_stats_sinkhorn_bf16x3`` is the prefill path the V4.1 HCU
dispatch picks for 4096 <= rows <= 65536. It cuts K into 80 compensated slices
and pays a partial-buffer round trip per slice, about 1.0 ms for the live
``[4096, 20480]`` chunk on gfx938 / gfx938.

One K loop instead reads X once, accumulates the three bf16 weight parts in
fp32 with three ``tl.dot``s over the same operand tile, and keeps the row sum
of squares on that same load, so the projection and the RMS statistic cost one
pass over the activations. Tile ``BM=64, BK=128, BN=32, 4 warps, 2 stages`` is
the measured point for that shape; ``BN`` is 32 because the mfma tile is 16 and
the mix width is 24. Sinkhorn then runs on the single ``[M, 24]`` mix.

Measured at rows=4096: 361 us here against 1012 us for the sliced path, with
max relative deviation 1.6e-6 on the mix and 7.4e-7 on the square sum. Split-K,
weight pre-padding and epilogue fusion were each measured and all three were
neutral or slower at that row count, so this stays a single-pass kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_HC = 4
_MIX = 24
_BM = 64
_BK = 128
_BN = 32
_MIN_ROWS = 4096
_MAX_ROWS = 65536


@triton.jit
def _project(
    X,
    WH,
    WM,
    WL,
    MIX_OUT,
    SQ,
    M,
    K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < 24
    hi = tl.zeros((BM, BN), tl.float32)
    mid = tl.zeros((BM, BN), tl.float32)
    lo = tl.zeros((BM, BN), tl.float32)
    sq = tl.zeros((BM,), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + ks[None, :], row_mask[:, None], 0)
        offs = cols[None, :] * K + ks[:, None]
        wh = tl.load(WH + offs, col_mask[None, :], 0)
        wm = tl.load(WM + offs, col_mask[None, :], 0)
        wl = tl.load(WL + offs, col_mask[None, :], 0)
        hi = tl.dot(x, wh, hi)
        mid = tl.dot(x, wm, mid)
        lo = tl.dot(x, wl, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, 1)
    tl.store(
        MIX_OUT + rows[:, None] * 24 + cols[None, :],
        (hi + mid) + lo,
        row_mask[:, None] & col_mask[None, :],
    )
    tl.store(SQ + rows, sq, row_mask)


@triton.jit
def _sinkhorn(
    MIX_OUT,
    SQ,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    M,
    INV_K,
    RMS_EPS,
    HC: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    off = row * ((2 + HC) * HC)
    j = tl.arange(0, HC)
    rsqrt = 1.0 / tl.sqrt(tl.load(SQ + row) * INV_K + RMS_EPS)
    s0 = tl.load(SCALE + 0)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    pre = tl.sigmoid(tl.load(MIX_OUT + off + j) * rsqrt * s0 + tl.load(BASE + j)) + EPS
    post = 2.0 * tl.sigmoid(
        tl.load(MIX_OUT + off + HC + j) * rsqrt * s1 + tl.load(BASE + HC + j)
    )
    tl.store(PRE + row * HC + j, pre)
    tl.store(POST + row * HC + j, post)
    jj = tl.arange(0, HC)[:, None]
    kk = tl.arange(0, HC)[None, :]
    comb = tl.load(MIX_OUT + off + 2 * HC + jj * HC + kk) * rsqrt * s2 + tl.load(
        BASE + 2 * HC + jj * HC + kk
    )
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(COMB + row * HC * HC + jj * HC + kk, comb)


def supports_hc_parts_project(x: torch.Tensor, weight_parts, hc_mult: int) -> bool:
    """Whether this kernel may replace the sliced bf16x3 projection."""
    if hc_mult != _HC or x.dim() != 2:
        return False
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return False
    m, k = x.shape
    if not _MIN_ROWS <= m <= _MAX_ROWS or k % _BK:
        return False
    if weight_parts is None or len(weight_parts) != 3:
        return False
    return all(
        w.shape == (_MIX, k) and w.dtype == torch.bfloat16 and w.is_contiguous()
        for w in weight_parts
    )


def hc_parts_project(
    x: torch.Tensor,
    weight_parts,
    scale: torch.Tensor,
    base: torch.Tensor,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int = 4,
):
    """Drop-in for ``hc_mix_stats_sinkhorn_bf16x3`` at prefill M.

    Returns fp32 ``pre [M, hc_mult]``, ``post [M, hc_mult]`` and
    ``comb [M, hc_mult, hc_mult]``.
    """
    if hc_mult != _HC:
        raise ValueError(f"hc_mult {hc_mult} != {_HC}")
    if sinkhorn_iters < 1:
        raise ValueError("sinkhorn_iters must be positive")
    m, k = x.shape
    if k % _BK:
        raise ValueError(f"K {k} is not a multiple of {_BK}")
    if not scale.is_contiguous():
        scale = scale.contiguous()
    if not base.is_contiguous():
        base = base.contiguous()
    dev = x.device
    mix_out = torch.empty((m, _MIX), device=dev, dtype=torch.float32)
    sq = torch.empty((m,), device=dev, dtype=torch.float32)
    pre = torch.empty((m, _HC), device=dev, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((m, _HC, _HC), device=dev, dtype=torch.float32)
    if m == 0:
        return pre, post, comb
    _project[(triton.cdiv(m, _BM),)](
        x,
        weight_parts[0],
        weight_parts[1],
        weight_parts[2],
        mix_out,
        sq,
        m,
        k,
        BM=_BM,
        BK=_BK,
        BN=_BN,
        num_warps=4,
        num_stages=2,
    )
    _sinkhorn[(m,)](
        mix_out,
        sq,
        scale,
        base,
        pre,
        post,
        comb,
        m,
        1.0 / k,
        rms_eps,
        HC=_HC,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        num_warps=1,
    )
    return pre, post, comb
