"""Fork-compatible HCU AITER W16A16 MoE routing."""

from __future__ import annotations

import logging
from typing import Any, Callable

import torch

from hcu_sglang.layers.moe import qwen4_verify
from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)


def _enabled() -> bool:
    from sglang.srt.utils import get_bool_env_var

    return (
        is_hcu()
        and get_bool_env_var("SGLANG_ROCM_USE_AITER_MOE")
        and not get_bool_env_var("SGLANG_USE_MARLIN_W16A16_MOE")
    )


def _weight_tensor(weight: Any) -> torch.Tensor:
    return weight[0] if isinstance(weight, tuple) else weight


def _select_config(w13, w2, tokens, topk, dtype, *, solution=None):
    from aiter.moe import MoeQuantType, get_aiter_moe_config

    return get_aiter_moe_config(
        M=tokens,
        E=w13.shape[0],
        N1=w13.shape[1],
        N2=w2.shape[2],
        K=w13.shape[2],
        top_k=topk,
        block_size=0,
        dtype=dtype,
        quant_type=MoeQuantType.W16A16,
        spec_sol_type=solution,
    )


def around_process_weights(original, method, layer):
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.utils import copy_or_rebind_param

    if not _enabled() or not get_moe_a2a_backend().is_none():
        return original(method, layer)
    dispatcher = getattr(layer, "dispatcher", None)
    if not (
        isinstance(dispatcher, StandardDispatcher)
        and dispatcher.use_aiter_moe_runner
        and dispatcher.moe_ep_size > 1
    ):
        return original(method, layer)

    w13, w2 = layer.w13_weight, layer.w2_weight
    config = layer.moe_runner_config
    if not (
        w13.dtype == w2.dtype == torch.bfloat16
        and w13.shape[0] == w2.shape[0] == config.num_local_experts
        and w13.shape[2] % 32 == 0
        and config.activation == "silu"
        and config.is_gated
        and not method.with_bias
        and config.gemm1_alpha is None
        and config.gemm1_clamp_limit is None
        and config.swiglu_limit is None
    ):
        return original(method, layer)

    from hcu_sglang.compat.aiter import install_aiter_compat

    install_aiter_compat()
    from aiter.moe import MoeSolutionType, aiter_moe_shfl_weight

    ok, moe_config = _select_config(
        w13, w2, 1, config.top_k, w13.dtype, solution=MoeSolutionType.MOE_C
    )
    if not ok:
        ok, moe_config = _select_config(
            w13, w2, 1, config.top_k, w13.dtype, solution=MoeSolutionType.TRITON
        )
    if not ok:
        return original(method, layer)
    skip_shuffle = layer._skip_aiter_moe_shuffle
    layer._skip_aiter_moe_shuffle = True
    try:
        result = original(method, layer)
    finally:
        layer._skip_aiter_moe_shuffle = skip_shuffle
    w13 = layer.w13_weight.data
    if method.w13_swiglu_interleaved:
        w13 = torch.cat((w13[:, 0::2], w13[:, 1::2]), dim=1)
    moe_c = moe_config.solution_type == MoeSolutionType.MOE_C
    if moe_c:
        w13, w2 = aiter_moe_shfl_weight(w13, layer.w2_weight.data, moe_config)
        copy_or_rebind_param(layer, "w2_weight", w2)
    if moe_c or method.w13_swiglu_interleaved:
        copy_or_rebind_param(layer, "w13_weight", w13)
    method.w13_swiglu_interleaved = False
    layer._hcu_w16a16_ep_solution = moe_config.solution_type
    return result


def around_forward_cuda(
    original: Callable[..., Any], method: Any, layer: Any, dispatch_output: Any
) -> Any:
    if not _enabled():
        return original(method, layer, dispatch_output)

    from hcu_sglang.compat.aiter import install_aiter_compat

    install_aiter_compat()
    from aiter.moe import MoeQuantType, MoeSolutionType, aiter_moe
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    hidden_states = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    w13_weight = _weight_tensor(layer.w13_weight)
    w2_weight = _weight_tensor(layer.w2_weight)
    config = method.moe_runner_config

    route = qwen4_verify._consume_route(layer, dispatch_output)
    if route is not None:
        output = qwen4_verify.run_asm(
            route, w13_weight, w2_weight,
            config.routed_scaling_factor if config.routed_scaling_factor is not None else 1.0,
        )
        return StandardCombineInput(hidden_states=output)

    if config.apply_router_weight_on_input:
        if topk_weights.ndim != 2 or topk_weights.shape[1] != 1:
            raise RuntimeError(
                "HCU AITER W16A16 apply_router_weight_on_input requires topk=1"
            )
        hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
        topk_weights = torch.ones_like(topk_weights, dtype=torch.float32)

    if hidden_states.ndim != 2:
        raise RuntimeError(
            "HCU AITER W16A16 MoE expects 2D hidden_states, "
            f"got shape={tuple(hidden_states.shape)}"
        )
    if w13_weight.ndim != 3 or w2_weight.ndim != 3:
        raise RuntimeError(
            "HCU AITER W16A16 MoE expects 3D expert weights, "
            f"got w13={tuple(w13_weight.shape)}, w2={tuple(w2_weight.shape)}"
        )

    num_tokens, hidden_size = hidden_states.shape
    num_experts = config.num_experts
    solution = getattr(layer, "_hcu_w16a16_ep_solution", None)
    local_experts = config.num_local_experts if solution is not None else num_experts
    if w13_weight.shape[0] != local_experts or w2_weight.shape[0] != local_experts:
        raise RuntimeError(
            "HCU AITER W16A16 expert count mismatch: "
            f"expected={local_experts}, w13={tuple(w13_weight.shape)}, "
            f"w2={tuple(w2_weight.shape)}"
        )
    if w13_weight.shape[2] != hidden_size or w2_weight.shape[1] != hidden_size:
        raise RuntimeError(
            "HCU AITER W16A16 hidden dimension mismatch: "
            f"hidden_size={hidden_size}, w13={tuple(w13_weight.shape)}, "
            f"w2={tuple(w2_weight.shape)}"
        )

    status, moe_config = _select_config(
        w13_weight, w2_weight, num_tokens, topk_ids.shape[1],
        hidden_states.dtype, solution=solution,
    )
    if not status:
        raise RuntimeError(
            "HCU AITER W16A16 did not find a suitable backend for "
            f"M={num_tokens}, E={local_experts}, K={hidden_size}, "
            f"N1={w13_weight.shape[1]}, N2={w2_weight.shape[2]}, "
            f"topk={topk_ids.shape[1]}"
        )
    supported = {solution} if solution is not None else {
        MoeSolutionType.ASM,
        MoeSolutionType.TRITON,
        MoeSolutionType.CK,
    }
    if moe_config.solution_type not in supported:
        raise RuntimeError(
            f"Unsupported HCU AITER W16A16 solution: {moe_config.solution_type}"
        )
    if moe_config.quant_type != MoeQuantType.W16A16:
        raise RuntimeError(f"Unexpected HCU AITER quant type: {moe_config.quant_type}")

    expert_map = layer.dispatcher.local_expert_mapping if solution is not None else None
    if solution is not None:
        if expert_map is None:
            raise RuntimeError("HCU AITER W16A16 EP requires the standard dispatcher expert map")
        if not getattr(around_forward_cuda, "reported_ep", False):
            logger.info(
                "HCU AITER W16A16 %s EP active: global_experts=%s local_experts=%s",
                solution, num_experts, local_experts,
            )
            around_forward_cuda.reported_ep = True

    output = aiter_moe(
        hidden_states=hidden_states,
        w1=w13_weight,
        w2=w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        moe_config=moe_config,
        inplace=config.inplace,
        w1_scale=None,
        w2_scale=None,
        activation="silu" if config.activation == "silu" else "gelu",
        block_shape=None,
        global_num_experts=num_experts,
        expert_map=expert_map,
        use_weight_shuffle=solution == MoeSolutionType.MOE_C,
        routed_scaling_factor=(config.routed_scaling_factor if config.routed_scaling_factor is not None else 1.0),
    )
    return StandardCombineInput(hidden_states=output)


def register_hooks() -> None:
    # forward_cuda registration moved to unquantized_moe_dispatch (the
    # aiter and marlin arms used to double-register the same target).
    return None
