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


__all__ = [
    "can_use_hcu_router_gemm",
    "hcu_router_gemm",
    "resolve_bf16_router_weight",
]
