"""Fast HCU BF16xBF16->FP32 Split-K MFMA router GEMM for small decode batches."""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import is_hcu


@triton.jit
def _hcu_router_gemm_mfma_kernel(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SX,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    k_per_split = tl.cdiv(K, SK)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = rm < M
    n_mask = rn < N

    for k0 in range(k_start, k_end, BK):
        kk = k0 + rk
        k_mask = kk < k_end
        x = tl.load(
            X + rm[:, None] * SX + kk[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            W + rn[:, None] * K + kk[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)

    out_ptrs = Y + rm[:, None] * N + rn[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    if SK == 1:
        tl.store(out_ptrs, acc, mask=out_mask)
    else:
        tl.atomic_add(out_ptrs, acc, mask=out_mask)


def resolve_bf16_router_weight(gate_module) -> Optional[torch.Tensor]:
    """Return a contiguous BF16 view/cache of ``gate_module.weight`` when exact.

    HY4 checkpoints store ``mlp.gate.weight`` in BF16 and upcast it to FP32 at
    load time (``router_fp32=True``). Caching an exact BF16 copy once outside
    graph capture lets the MFMA kernel avoid ``hidden_states.float()`` and
    halves weight bandwidth while preserving exact input values. Models whose
    FP32 router weights are not exact BF16 return ``None`` and stay on the
    native FP32 path.
    """
    weight = getattr(gate_module, "weight", None)
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
        return None
    if weight.dtype == torch.bfloat16:
        return weight if weight.is_contiguous() else None
    if weight.dtype != torch.float32:
        return None

    cache_key = (weight.data_ptr(), weight._version, weight.shape)
    if getattr(gate_module, "_hcu_router_bf16_weight_key", None) == cache_key:
        cached = getattr(gate_module, "_hcu_router_bf16_weight", None)
        return cached if isinstance(cached, torch.Tensor) else None

    if torch.cuda.is_current_stream_capturing():
        return None

    w_bf16 = weight.to(torch.bfloat16).contiguous()
    exact = bool(torch.equal(w_bf16.float(), weight))
    gate_module._hcu_router_bf16_weight_key = cache_key
    gate_module._hcu_router_bf16_weight = w_bf16 if exact else False
    return w_bf16 if exact else None


def can_use_hcu_router_gemm(
    hidden_states: torch.Tensor,
    weight_bf16: torch.Tensor,
) -> bool:
    """Check whether the HCU Split-K MFMA router GEMM supports this call."""
    if os.getenv("SGLANG_HCU_ROUTER_GEMM", "1") != "1":
        return False
    if not is_hcu():
        return False
    if (
        not isinstance(hidden_states, torch.Tensor)
        or not isinstance(weight_bf16, torch.Tensor)
        or not hidden_states.is_cuda
        or not weight_bf16.is_cuda
        or hidden_states.device != weight_bf16.device
        or hidden_states.ndim != 2
        or weight_bf16.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or weight_bf16.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or not weight_bf16.is_contiguous()
    ):
        return False
    m, k = hidden_states.shape
    n, wk = weight_bf16.shape
    return (
        0 < m <= 64
        and k == wk
        and k >= 2048
        and k % 128 == 0
        and n >= 64
        and n % 64 == 0
    )


def hcu_router_gemm(
    hidden_states: torch.Tensor,
    weight_bf16: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hidden_states @ weight_bf16.T`` in FP32 using Split-K BF16 MFMA."""
    m, k = hidden_states.shape
    n = weight_bf16.shape[0]

    bm = 16 if m <= 16 else 64
    bn = 64
    bk = 128
    sk = 16 if k >= 2048 else 1

    if sk > 1:
        output = torch.zeros((m, n), dtype=torch.float32, device=hidden_states.device)
    else:
        output = torch.empty((m, n), dtype=torch.float32, device=hidden_states.device)

    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), sk)
    _hcu_router_gemm_mfma_kernel[grid](
        hidden_states,
        weight_bf16,
        output,
        m,
        n,
        k,
        hidden_states.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        SK=sk,
        num_warps=4,
        num_stages=2,
    )
    return output




@triton.jit(do_not_specialize=("M",))
def _hcu_router_gemm_splitk_noatomic_kernel(
    X_ptr,
    W_ptr,
    P_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SX,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    """Non-atomic Split-K BF16 MFMA router GEMM writing FP32 partials [SK, M, N].

    Eliminates the per-layer ``torch.zeros`` (FillFunctor) and FP32 atomic
    contention of the atomic Split-K path; partials are reduced in-register by
    ``_router_reduce_sigmoid_topk_sort_kernel``.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    k_per = K // SK
    k_start = pid_k * k_per
    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k_per, BK):
        kk = k_start + k0 + rk
        x = tl.load(
            X_ptr + rm[:, None] * SX + kk[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w = tl.load(
            W_ptr + rn[:, None] * K + kk[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)

    tl.store(
        P_ptr + (pid_k * M + rm[:, None]) * N + rn[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=("M",))
def _router_reduce_sigmoid_topk_sort_kernel(
    P_ptr,
    B_ptr,
    W_out,
    I_out,
    M,
    scale,
    renorm_eps,
    N: tl.constexpr,
    SK: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    HAS_RENORM_EPS: tl.constexpr,
    ID_INT64: tl.constexpr = False,
):
    """Fused Split-K reduce + sigmoid + bias + bitonic-sort Top-K + renorm/scale.

    Replaces the 16-pass serial max/min/sum reduction loop with a single
    order-preserving uint64 bitonic sort ``(key_u32 << 10) | (N - 1 - idx)``
    that preserves exact lowest-expert-id tie breaking and exact FP32 weights.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    rn = tl.arange(0, N)

    scores = tl.zeros((N,), dtype=tl.float32)
    for s in tl.static_range(SK):
        scores += tl.load(P_ptr + (s * M + pid_m) * N + rn)

    act = tl.sigmoid(scores)
    if HAS_BIAS:
        b = tl.load(B_ptr + rn).to(tl.float32)
        biased = act + b
    else:
        biased = act
    # Match _router_triton_kernel NaN handling (sigmoid path replaces NaN with -1e30).
    biased = tl.where(biased == biased, biased, -1e30)

    # Reuse slot 0 of P_ptr (L1/L2 resident) to hold exact FP32 `act` for Top-K gather.
    tl.store(P_ptr + pid_m * N + rn, act)

    bits = biased.to(tl.uint32, bitcast=True)
    sign_bit = tl.full((N,), 0x80000000, dtype=tl.uint32)
    key_u32 = tl.where((bits & sign_bit) == 0, bits ^ sign_bit, ~bits)
    packed = (key_u32.to(tl.uint64) << 10) | ((N - 1 - rn).to(tl.uint64))
    sorted_p = tl.sort(packed, descending=True)
    top_idx_all = (N - 1 - (sorted_p & 0x3FF)).to(tl.int32)
    if ID_INT64:
        tl.store(I_out + pid_m * TOPK + rn, top_idx_all.to(tl.int64), mask=rn < TOPK)
    else:
        tl.store(I_out + pid_m * TOPK + rn, top_idx_all, mask=rn < TOPK)
    tl.debug_barrier()

    rk = tl.arange(0, TOPK)
    idx_k = tl.load(I_out + pid_m * TOPK + rk).to(tl.int32)
    w_k = tl.load(P_ptr + pid_m * N + idx_k)
    if RENORMALIZE:
        s_k = tl.sum(w_k, axis=0)
        if HAS_RENORM_EPS:
            norm = s_k + renorm_eps
        else:
            norm = tl.where(s_k > 0.0, s_k, 1.0)
        w_k = w_k / norm
    if APPLY_SCALE:
        w_k = w_k * scale
    tl.store(W_out + pid_m * TOPK + rk, w_k)


def _select_fused_router_tile(m: int, n: int, k: int):
    bk = 128
    if m <= 16:
        bm, bn, sk_pref = 16, 64, (8, 4, 2, 1)
    elif m <= 32:
        bm, bn, sk_pref = 32, 64, (8, 4, 2, 1)
    else:
        if n % 128 == 0 and k % (12 * bk) == 0:
            return 64, 128, bk, 12
        bm, bn, sk_pref = 64, 64, (8, 4, 2, 1)
    for sk in sk_pref:
        if k % (sk * bk) == 0:
            return bm, bn, bk, sk
    return None


def can_use_hcu_fused_router_sigmoid_topk(
    hidden_states: torch.Tensor,
    weight_bf16: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    topk: int,
    scoring_func: str,
    num_expert_group: int,
    topk_group: int,
    num_fused_shared_experts: int,
) -> bool:
    """Check eligibility for fused non-atomic Split-K MFMA router + bitonic-sort Top-K."""
    if os.getenv("SGLANG_HCU_FUSED_ROUTER_TOPK", "1") != "1":
        return False
    if not can_use_hcu_router_gemm(hidden_states, weight_bf16):
        return False
    m, k = hidden_states.shape
    n = weight_bf16.shape[0]
    if (
        scoring_func != "sigmoid"
        or num_expert_group != 1
        or topk_group != 1
        or num_fused_shared_experts != 0
        or n not in (64, 128, 256, 512, 1024)
        or topk not in (1, 2, 4, 8, 16, 32)
        or topk > n
    ):
        return False
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.device != hidden_states.device
        or bias.ndim != 1
        or bias.shape[0] != n
        or not bias.is_contiguous()
    ):
        return False
    return _select_fused_router_tile(m, n, k) is not None


def hcu_fused_router_sigmoid_topk(
    hidden_states: torch.Tensor,
    weight_bf16: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    topk: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    renormalize_epsilon: float = 0.0,
    ids_dtype: torch.dtype = torch.int32,
):
    """Run fused BF16 MFMA router GEMM + sigmoid + bias + bitonic-sort Top-K.

    Returns ``(topk_weights: fp32[M, topk], topk_ids: int32[M, topk], dummy_logits)``.
    """
    m, k = hidden_states.shape
    n = weight_bf16.shape[0]
    tile = _select_fused_router_tile(m, n, k)
    assert tile is not None
    bm, bn, bk, sk = tile

    partials = torch.empty((sk, m, n), dtype=torch.float32, device=hidden_states.device)
    topk_weights = torch.empty((m, topk), dtype=torch.float32, device=hidden_states.device)
    if ids_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Unsupported ids_dtype: {ids_dtype}")
    topk_ids = torch.empty((m, topk), dtype=ids_dtype, device=hidden_states.device)

    _hcu_router_gemm_splitk_noatomic_kernel[(triton.cdiv(n, bn), triton.cdiv(m, bm), sk)](
        hidden_states,
        weight_bf16,
        partials,
        m,
        n,
        k,
        hidden_states.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        SK=sk,
        num_warps=4,
        num_stages=2,
    )
    bias_arg = bias if bias is not None else partials
    _router_reduce_sigmoid_topk_sort_kernel[(m,)](
        partials,
        bias_arg,
        topk_weights,
        topk_ids,
        m,
        float(routed_scaling_factor),
        float(renormalize_epsilon),
        N=n,
        SK=sk,
        TOPK=topk,
        HAS_BIAS=bias is not None,
        RENORMALIZE=bool(renormalize),
        APPLY_SCALE=bool(apply_routed_scaling_factor_on_output),
        HAS_RENORM_EPS=float(renormalize_epsilon) > 0.0,
        ID_INT64=(ids_dtype == torch.int64),
        num_warps=4,
    )
    return topk_weights, topk_ids, partials[0]


__all__ = [
    "can_use_hcu_fused_router_sigmoid_topk",
    "can_use_hcu_router_gemm",
    "hcu_fused_router_sigmoid_topk",
    "hcu_router_gemm",
    "resolve_bf16_router_weight",
]
