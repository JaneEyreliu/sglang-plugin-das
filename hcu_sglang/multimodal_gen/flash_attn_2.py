# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re

import torch
from flash_attn import flash_attn_varlen_func as flash_attn_varlen_func_interface
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn_2 import (
    FlashAttention2Backend, FlashAttention2Impl,
)
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

from hcu_sglang.utils.detection import get_gcn_arch


_H3_STRIDED_QKV_ENV = "SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FA2_STRIDED_QKV"
_H3_FP8_ENV = "SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FA2_FP8"


def _can_use_strided_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not q.is_cuda
        or q.device != k.device
        or q.device != v.device
        or not (q.dtype == k.dtype == v.dtype == torch.bfloat16)
        or q.ndim != 3
        or q.shape[1:] != (7, 128)
        or not q.shape[0]
        or q.shape[0] % 64
        or not (q.shape == k.shape == v.shape)
        or not (q.stride() == k.stride() == v.stride() == (2688, 384, 1))
        or get_gcn_arch(q.device.index).partition(":")[0] != "gfx938"
    ):
        return False
    base = q.data_ptr()
    return base % 16 == 0 and k.data_ptr() == base + 256 and v.data_ptr() == base + 512


class HcuFlashAttention2Backend(FlashAttention2Backend):
    @staticmethod
    def get_impl_cls():
        return HcuFlashAttention2Impl


class HcuFlashAttention2Impl(FlashAttention2Impl):
    def __init__(self, *args, **kwargs):
        self.dropout_p = float(kwargs.get("dropout_p", 0.0))
        super().__init__(*args, **kwargs)
        packed = (
            kwargs.get("packed_trailing_padding", False)
            and not self.causal
            and self.dropout_p == 0.0
        )
        self._strided_qkv = packed and get_bool_env_var(_H3_STRIDED_QKV_ENV)
        self._fp8_qkv = (
            packed
            and get_bool_env_var(_H3_FP8_ENV)
            and re.fullmatch(r"blocks\.[0-9]+\.attn", kwargs.get("prefix") or "") is not None
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        del cu_seqlens_host
        cu_seqlens = cu_seqlens.to(
            device=query.device, dtype=torch.int32
        ).contiguous()
        packed = (self._strided_qkv or self._fp8_qkv) and _can_use_strided_qkv(
            query, key, value
        )
        if packed and self._fp8_qkv:
            qkv = query.as_strided((*query.shape[:2], 384), query.stride())
            limit = torch.finfo(torch.float8_e4m3fn).max
            query, key, value = qkv.clamp(-limit, limit).to(torch.float8_e4m3fn).split(128, -1)
        elif not packed:
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
        output = flash_attn_varlen_func_interface(
            query,
            key,
            value,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=self.dropout_p,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
        )
        return output[0] if isinstance(output, tuple) else output
