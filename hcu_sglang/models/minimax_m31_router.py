import os
from functools import cache, partial

import torch

from hcu_sglang.config import minimax_batch_invariant_router_enabled
from hcu_sglang.layers.moe.minimax_router_gemv import (
    can_use_minimax_router_gemv,
    minimax_router_gemv,
)


@cache
def _is_gfx938(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


@cache
def _lightop_router():
    try:
        from lightop import _router_gemm
    except ImportError:
        return None
    return _router_gemm


def _compute_router_logits(original, layer, hidden_states, *, batch_invariant=False):
    weight = layer.gate.weight
    if (
        not batch_invariant
        and os.getenv("M31_HISPARSE_SPLIT_ROUTER_M144", "0") == "1"
        and layer.bf16_router_gemm
        and torch.version.hip
        and hidden_states.shape == (144, 6144)
        and weight.shape == (128, 6144)
        and hidden_states.dtype == weight.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hidden_states.device == weight.device
        and _is_gfx938(hidden_states.device)
    ):
        weight_t = weight.t()
        return torch.cat((
            torch.mm(hidden_states[:128], weight_t, out_dtype=torch.float32),
            torch.mm(hidden_states[128:], weight_t, out_dtype=torch.float32),
        ))
    if (
        not layer.bf16_router_gemm
        or not torch.version.hip
        or not can_use_minimax_router_gemv(
            hidden_states, weight, batch_invariant=batch_invariant
        )
        or hidden_states.device != weight.device
        or not _is_gfx938(hidden_states.device)
    ):
        return original(layer, hidden_states)
    if (
        not batch_invariant
        and hidden_states.shape[0] == 64
        and hidden_states.storage_offset() % 8 == 0
        and weight.storage_offset() % 8 == 0
    ):
        native = _lightop_router()
        if native is not None:
            return native.forward(hidden_states, weight)
    return minimax_router_gemv(
        hidden_states, weight, block_k=1024, num_warps=1, batch_invariant=batch_invariant
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.minimax_m3.MiniMaxM3MoE._compute_router_logits",
        partial(_compute_router_logits, batch_invariant=minimax_batch_invariant_router_enabled()),
        HookType.AROUND,
    )
