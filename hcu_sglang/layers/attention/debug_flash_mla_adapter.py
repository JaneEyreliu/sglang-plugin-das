# Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz

_DIM_NOPE = 448
_DIM_ROPE = 64
_DIM_K = _DIM_NOPE + _DIM_ROPE
_TILE_SIZE = 64
_NUM_TILES = _DIM_NOPE // _TILE_SIZE
_BYTES_PER_K_TOKEN = _DIM_NOPE + _DIM_ROPE * 2
_BYTES_PER_SCALE_TOKEN = _NUM_TILES + 1
_BYTES_PER_TOKEN = _BYTES_PER_K_TOKEN + _BYTES_PER_SCALE_TOKEN
_FP8_DTYPE = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn
_NATIVE_TILE_SIZE = int(os.environ.get("SGLANG_TORCH_NATIVE_FLASHMLA_TILE_SIZE", "64"))


def _unpack_nope_fp8_rope_bf16_parts(
    k_cache: torch.Tensor,
    loc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if k_cache.dtype == torch.bfloat16:
        if (
            k_cache.ndim not in (3, 4)
            or k_cache.shape[-1] != _DIM_K
            or (k_cache.ndim == 4 and k_cache.shape[-2] != 1)
        ):
            raise ValueError(
                "BF16 FlashMLA KV cache must have shape [pages, page_size, 512] "
                f"or [pages, page_size, 1, 512]; got {tuple(k_cache.shape)}"
            )
        keys = k_cache.reshape(-1, _DIM_K)[loc.to(torch.long).clamp_min(0)].float()
        return keys[..., :_DIM_NOPE], keys[..., _DIM_NOPE:]
    if k_cache.dtype != torch.uint8:
        k_cache = k_cache.view(torch.uint8)
    assert k_cache.shape[-1] == _BYTES_PER_TOKEN, f"{k_cache.shape=}"

    num_pages, page_size = k_cache.shape[:2]
    page_bytes = k_cache.reshape(num_pages, -1)

    loc = loc.to(torch.long)
    safe_loc = loc.clamp(min=0)
    page_idx = safe_loc // page_size
    token_offset = safe_loc % page_size

    nope_offsets = token_offset.unsqueeze(-1) * _BYTES_PER_K_TOKEN + torch.arange(
        _DIM_NOPE, device=loc.device
    )
    k_nope_fp8 = page_bytes[page_idx.unsqueeze(-1), nope_offsets].view(_FP8_DTYPE)

    rope_byte_offsets = (
        token_offset.unsqueeze(-1) * _BYTES_PER_K_TOKEN
        + _DIM_NOPE
        + torch.arange(_DIM_ROPE * 2, device=loc.device)
    )
    k_rope_bf16 = page_bytes[page_idx.unsqueeze(-1), rope_byte_offsets].view(
        torch.bfloat16
    )

    scale_offsets = (
        page_size * _BYTES_PER_K_TOKEN
        + token_offset.unsqueeze(-1) * _BYTES_PER_SCALE_TOKEN
        + torch.arange(_NUM_TILES, device=loc.device)
    )
    scale_u8 = page_bytes[page_idx.unsqueeze(-1), scale_offsets]
    scale = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)

    k_nope = k_nope_fp8.float().view(*loc.shape, _NUM_TILES, _TILE_SIZE)
    k_nope = (k_nope * scale.unsqueeze(-1)).flatten(-2)
    return k_nope, k_rope_bf16.float()


def _accumulate_cache_tiles(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    head_dim_v: int,
    softmax_scale: float,
    m: torch.Tensor,
    l: torch.Tensor,
    o: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if indices.ndim == 2:
        indices = indices.unsqueeze(1)
    if topk_length.ndim == 1:
        topk_length = topk_length.unsqueeze(1)

    total_len = indices.shape[-1]
    q_float = q.float()
    q_nope = q_float[..., :_DIM_NOPE]
    q_rope = q_float[..., _DIM_NOPE:]
    arange_full = torch.arange(total_len, device=indices.device).view(1, 1, -1)

    for start in range(0, total_len, _NATIVE_TILE_SIZE):
        end = min(start + _NATIVE_TILE_SIZE, total_len)
        tile_indices = indices[..., start:end]
        tile_positions = arange_full[..., start:end]

        valid = (tile_indices >= 0) & (
            tile_positions < topk_length.to(torch.long).unsqueeze(-1)
        )
        k_nope, k_rope = _unpack_nope_fp8_rope_bf16_parts(k_cache, tile_indices)
        invalid_keys = ~valid.unsqueeze(-1)
        k_nope = k_nope.masked_fill(invalid_keys, 0.0)
        k_rope = k_rope.masked_fill(invalid_keys, 0.0)
        logits = torch.einsum("bqhd,bqld->bqhl", q_nope, k_nope)
        logits = logits + torch.einsum("bqhd,bqld->bqhl", q_rope, k_rope)
        logits = logits * softmax_scale
        logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))

        tile_m = logits.amax(dim=-1, keepdim=True)
        new_m = torch.maximum(m, tile_m)
        old_scale = torch.where(
            torch.isfinite(new_m),
            torch.exp(m - new_m),
            torch.zeros_like(new_m),
        )
        p = torch.exp(logits - new_m).masked_fill(~valid.unsqueeze(2), 0.0)

        o.mul_(old_scale)
        nope_v_dim = min(head_dim_v, _DIM_NOPE)
        if nope_v_dim:
            o[..., :nope_v_dim].add_(
                torch.einsum("bqhl,bqld->bqhd", p, k_nope[..., :nope_v_dim])
            )
        rope_v_dim = head_dim_v - nope_v_dim
        if rope_v_dim > 0:
            o[..., nope_v_dim:head_dim_v].add_(
                torch.einsum("bqhl,bqld->bqhd", p, k_rope[..., :rope_v_dim])
            )
        l = l * old_scale + p.sum(dim=-1, keepdim=True)
        m = new_m

    return m, l, o


def torch_native_flash_mla_with_kvcache(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    softmax_scale: float,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    **_,
):
    if q.ndim == 3:
        q = q.unsqueeze(1)
    assert q.shape[-1] == _DIM_K, f"{q.shape=}"

    acc_shape = (*q.shape[:-1], 1)
    if attn_sink is not None:
        m = attn_sink.to(torch.float32).view(1, 1, -1, 1).expand(acc_shape)
        l = torch.ones(acc_shape, dtype=torch.float32, device=q.device)
    else:
        m = torch.full(acc_shape, float("-inf"), dtype=torch.float32, device=q.device)
        l = torch.zeros(acc_shape, dtype=torch.float32, device=q.device)
    o = torch.zeros(*q.shape[:-1], head_dim_v, dtype=torch.float32, device=q.device)

    m, l, o = _accumulate_cache_tiles(
        q=q,
        k_cache=k_cache,
        indices=indices,
        topk_length=topk_length,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        m=m,
        l=l,
        o=o,
    )

    if extra_k_cache is not None:
        assert extra_indices_in_kvcache is not None
        assert extra_topk_length is not None
        m, l, o = _accumulate_cache_tiles(
            q=q,
            k_cache=extra_k_cache,
            indices=extra_indices_in_kvcache,
            topk_length=extra_topk_length,
            head_dim_v=head_dim_v,
            softmax_scale=softmax_scale,
            m=m,
            l=l,
            o=o,
        )

    out = o / l.clamp_min(1e-20)
    return out.to(q.dtype), None


def torch_native_flash_mla_sparse_fwd(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise TypeError("Torch sparse prefill requires BF16 queries and keys")
    if q.ndim != 3 or kv.ndim != 3 or kv.shape[1] != 1:
        raise ValueError("Torch sparse prefill requires q[N,H,D] and kv[K,1,D]")
    rows, heads, _ = q.shape
    out = torch.empty((rows, heads, d_v), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((rows, heads), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(max_logits)
    width = indices.shape[-1]
    positions = torch.arange(width, device=q.device).view(1, -1)
    for start in range(0, rows, 64):
        end = min(start + 64, rows)
        ids = indices[start:end].reshape(end - start, width).to(torch.int64)
        valid = (ids >= 0) & (ids < kv.shape[0])
        if topk_length is not None:
            valid = valid & (positions < topk_length[start:end].reshape(-1, 1))
        keys = kv[:, 0, :][ids.clamp(0, kv.shape[0] - 1)].float()
        keys = keys.masked_fill(~valid.unsqueeze(-1), 0.0)
        scores = torch.bmm(q[start:end].float(), keys.transpose(1, 2)) * sm_scale
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        maximum = scores.amax(-1)
        real_lse = torch.logsumexp(scores, -1)
        denominator = real_lse
        if attn_sink is not None:
            denominator = torch.logaddexp(real_lse, attn_sink.float().reshape(1, -1))
        probabilities = torch.exp(scores - denominator.unsqueeze(-1))
        probabilities = probabilities.masked_fill(~valid.unsqueeze(1), 0)
        out[start:end] = torch.bmm(probabilities, keys[..., :d_v]).to(q.dtype)
        max_logits[start:end] = maximum
        lse[start:end] = real_lse
    return out, max_logits, lse


def kernel_flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
    width = indices.shape[-1]
    if topk_length is not None:
        positions = torch.arange(width, dtype=torch.int32, device=indices.device).view(1, 1, -1)
        indices = indices.masked_fill(positions >= topk_length.view(-1, 1, 1), -1)
    padded_width = (width + 127) // 128 * 128
    if padded_width != width:
        indices = torch.nn.functional.pad(indices, (0, padded_width - width), value=-1)
    try:
        from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    except ImportError:
        from flash_mla import flash_mla_sparse_fwd
    return flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length)


def flash_mla_sparse_fwd_entrypoint(*args, **kwargs):
    from sglang.srt.environ import envs

    sparse_backend = os.environ.get("SGLANG_HCU_SPARSE_PREFILL_BACKEND", "")
    if sparse_backend not in {"", "torch", "triton", "kernel"}:
        raise ValueError(f"Unsupported sparse-prefill backend {sparse_backend!r}")
    if sparse_backend == "triton":
        from hcu_sglang.utils.detection import is_hcu
        if not is_hcu():
            raise ValueError("The triton sparse-prefill override is qualified for HCU only")
        from hcu_sglang.layers.attention.dsv41_sparse_prefill_triton import sparse_prefill
        return sparse_prefill(*args, **kwargs)
    if sparse_backend == "torch":
        return torch_native_flash_mla_sparse_fwd(*args, **kwargs)
    if sparse_backend != "kernel" and envs.SGLANG_HACK_FLASHMLA_BACKEND.get() in {"torch", "native", "torch_native"}:
        return torch_native_flash_mla_sparse_fwd(*args, **kwargs)
    return kernel_flash_mla_sparse_fwd(*args, **kwargs)


def flash_mla_with_kvcache_entrypoint(backend: str, **kwargs):
    if backend in {"torch", "native", "torch_native"}:
        return torch_native_flash_mla_with_kvcache(**kwargs)

    assert backend == "kernel", f"unsupported backend {backend!r}"
    import flash_mla

    return flash_mla.flash_mla_with_kvcache(**kwargs)


def around_flash_mla_with_kvcache_entrypoint(original, backend: str, **kwargs):
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return original(backend=backend, **kwargs)
    from sglang.srt.environ import envs

    return flash_mla_with_kvcache_entrypoint(
        backend=envs.SGLANG_HACK_FLASHMLA_BACKEND.get(), **kwargs
    )


def around_hip_create_flashmla_metadata(original):
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return original()
    from hcu_sglang.layers.attention.current_dsa.flashmla_backend import get_flashmla_op

    return get_flashmla_op("get_mla_metadata", is_hcu=True)()[0]


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix._create_flashmla_metadata",
        around_hip_create_flashmla_metadata,
        HookType.AROUND,
    )

    HookRegistry.register(
        "sglang.srt.layers.attention.hip_flash_mla."
        "flash_mla_with_kvcache_entrypoint",
        around_flash_mla_with_kvcache_entrypoint,
        HookType.AROUND,
    )
