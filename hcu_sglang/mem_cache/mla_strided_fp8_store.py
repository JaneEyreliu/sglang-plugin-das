"""Bit-exact strided FP8 E4M3FN MLA KV-cache quantize-and-store Triton kernel for HCU.

Avoids the two ``.contiguous()`` copies (~13 us/layer across 83 layers = ~1.1 ms/step)
triggered when passing non-contiguous ``k_nope`` / ``k_pe`` slices of ``latent_cache``
into ``lightop.kvcache.fused_quantize_and_store_mla_kv_cache``.

Exact 656-byte row layout matching LightOp ``fp8_e4m3`` (scale_eps=1e-6):
  - bytes [  0 : 512]: 4 x 128 float8_e4m3fn quantized k_nope (fmax=448.0, inv_scale=1/scale)
  - bytes [512 : 528]: 4 x float32 per-128-tile scales (max(amax / 448.0, 1e-6))
  - bytes [528 : 656]: 64 x bfloat16 k_pe
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _strided_mla_fp8_store_kernel(
    KN_PTR,
    KP_PTR,
    DST_U8_PTR,
    LOC_PTR,
    STRIDE_KN: tl.int64,
    STRIDE_KP: tl.int64,
    STRIDE_DST: tl.int64,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dst_idx = tl.load(LOC_PTR + row).to(tl.int64)
    if dst_idx < 0:
        return

    dst_offset = dst_idx * STRIDE_DST.to(tl.int64)
    dst_row = DST_U8_PTR + dst_offset
    kn_row = KN_PTR + row * STRIDE_KN.to(tl.int64)
    kp_row = KP_PTR + row * STRIDE_KP.to(tl.int64)

    # Load all 512 k_nope + 64 k_pe elements concurrently and quantize 4x128 tiles in parallel
    offs_kn = tl.arange(0, 512)
    offs_rp = tl.arange(0, 64)
    vals = tl.load(kn_row + offs_kn).to(tl.float32)
    rope = tl.load(kp_row + offs_rp)

    vals_4x128 = tl.reshape(vals, (4, 128))
    amax = tl.max(tl.abs(vals_4x128), axis=1)
    scale = tl.maximum(amax / 448.0, EPS)
    inv_scale = 1.0 / scale
    q_4x128 = tl.clamp(vals_4x128 * inv_scale[:, None], -448.0, 448.0).to(
        tl.float8e4nv
    )
    q = tl.reshape(q_4x128, (512,))

    tl.store(dst_row.to(tl.pointer_type(tl.float8e4nv)) + offs_kn, q)
    tl.store((dst_row + 512).to(tl.pointer_type(tl.float32)) + tl.arange(0, 4), scale)
    tl.store((dst_row + 528).to(tl.pointer_type(tl.bfloat16)) + offs_rp, rope)


def _squeeze_mla_k(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 3 and t.shape[1] == 1:
        return t.squeeze(1)
    return t


def can_use_strided_mla_fp8_store(
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    dst_buffer: torch.Tensor,
    loc: torch.Tensor,
) -> bool:
    if os.getenv("SGLANG_HCU_MLA_STRIDED_FP8_KV_STORE", "1") != "1":
        return False
    if (
        not cache_k_nope.is_cuda
        or not cache_k_rope.is_cuda
        or not dst_buffer.is_cuda
        or not loc.is_cuda
    ):
        return False
    if cache_k_nope.dtype != torch.bfloat16 or cache_k_rope.dtype != torch.bfloat16:
        return False
    if dst_buffer.dtype != torch.uint8:
        return False
    kn = _squeeze_mla_k(cache_k_nope)
    kp = _squeeze_mla_k(cache_k_rope)
    if kn.ndim != 2 or kp.ndim != 2:
        return False
    if kn.shape[0] == 0 or kn.shape[0] != kp.shape[0] or kn.shape[0] != loc.numel():
        return False
    if kn.shape[1] != 512 or kp.shape[1] != 64:
        return False
    if kn.stride(1) != 1 or kp.stride(1) != 1:
        return False
    if dst_buffer.shape[-1] != 656 or dst_buffer.stride(-1) != 1:
        return False
    if not loc.is_contiguous():
        return False
    # AMDGPU Triton lowers tensor pointer stores/loads to MUBUF instructions with
    # signed 32-bit byte offsets (< 2 GiB). Fall back to LightOp's 64-bit store
    # when the KV cache pool or inputs can reach >= 2 GiB (e.g. layer-split Prefill).
    max_mubuf_bytes = 1 << 31
    dst_span_bytes = dst_buffer.shape[0] * dst_buffer.stride(0) * dst_buffer.element_size()
    kn_span_bytes = kn.shape[0] * kn.stride(0) * kn.element_size()
    kp_span_bytes = kp.shape[0] * kp.stride(0) * kp.element_size()
    if (
        dst_span_bytes >= max_mubuf_bytes
        or kn_span_bytes >= max_mubuf_bytes
        or kp_span_bytes >= max_mubuf_bytes
    ):
        return False
    return True


def strided_mla_fp8_store(
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    dst_buffer: torch.Tensor,
    loc: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    kn = _squeeze_mla_k(cache_k_nope)
    kp = _squeeze_mla_k(cache_k_rope)
    num_tokens = kn.shape[0]
    with torch.cuda.device(kn.device):
        _strided_mla_fp8_store_kernel[(num_tokens,)](
            kn,
            kp,
            dst_buffer,
            loc,
            kn.stride(0),
            kp.stride(0),
            dst_buffer.stride(0),
            EPS=eps,
            num_warps=4,
        )


__all__ = [
    "can_use_strided_mla_fp8_store",
    "strided_mla_fp8_store",
]
