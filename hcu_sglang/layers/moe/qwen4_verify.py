from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch

from hcu_sglang.utils.detection import get_gcn_arch


_ENABLED = "SGLANG_HCU_QWEN4_VERIFY_MOE_FUSION"
_AITER_BUILD = "0.1.9+dtk2610.torch2130.2612071641.g1de16f"
_LIGHTOP_BUILD = "0.6.0+dtk2610.torch2130.2612071123.g4ba1b6"
_capture_scratch = ContextVar("hcu_qwen4_verify_moe_capture", default=None)
_prepared_route = ContextVar("hcu_qwen4_verify_moe_route", default=None)


@dataclass
class _CaptureScratch:
    buffers: dict
    warmup_stream: int | None
    capture_stream: int | None


@dataclass(frozen=True)
class _Route:
    layer: object
    hidden_states: torch.Tensor
    topk_output: object
    sorted_ids: torch.Tensor
    sorted_experts: torch.Tensor
    num_valid: torch.Tensor
    output: torch.Tensor
    solution_ids: tuple[int, int]


def enabled():
    from sglang.srt.utils import get_bool_env_var

    return get_bool_env_var(_ENABLED, "false")


def use_for_batch(batch):
    return (
        enabled()
        and batch is not None
        and not torch.compiler.is_compiling()
        and batch.forward_mode.is_target_verify()
        and 1 <= batch.batch_size <= 64
        and getattr(batch.spec_info, "num_tokens_per_req", None) == 4
    )


@lru_cache(maxsize=1)
def _vendor_supported():
    try:
        return version("aiter") == _AITER_BUILD and version("lightop") == _LIGHTOP_BUILD
    except PackageNotFoundError:
        return False


def around_capture_one(original, backend, shape_key, forward_fn, *args, **kwargs):
    runner = backend._cuda_graph_runner
    mode = getattr(runner, "capture_forward_mode", None)
    memory_saver = getattr(backend, "_memory_saver_adapter", None)
    if (
        not enabled()
        or mode is None
        or not mode.is_target_verify()
        or getattr(runner, "captured_req_width", None) != 4
        or getattr(runner, "ragged_verify_mode", False)
        or getattr(memory_saver, "enabled", False)
    ):
        return original(backend, shape_key, forward_fn, *args, **kwargs)
    capture_stream = getattr(backend, "_capture_stream", None)
    scratch = _CaptureScratch(
        {},
        torch.cuda.current_stream().cuda_stream if capture_stream is not None else None,
        capture_stream.cuda_stream if capture_stream is not None else None,
    )

    def scoped_forward():
        token = _capture_scratch.set(scratch)
        try:
            return forward_fn()
        finally:
            _capture_scratch.reset(token)

    result = original(backend, shape_key, scoped_forward, *args, **kwargs)
    if scratch.buffers:
        backend._graphs[shape_key]._hcu_qwen4_verify_moe_scratch = scratch
    return result


def _scratch_for(layer, device, rows, words):
    capture = _capture_scratch.get()
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and capture is None:
        return None
    if rows == 4:
        return None, None
    stream = torch.cuda.current_stream(device).cuda_stream
    if capture is None:
        owner = getattr(layer, "_hcu_qwen4_verify_moe_scratch", None)
        if owner is None:
            owner = layer._hcu_qwen4_verify_moe_scratch = {}
    else:
        owner = capture.buffers
        if not capturing and stream == capture.warmup_stream:
            stream = capture.capture_stream
    key = (device, stream, words)
    if key not in owner:
        if capturing:
            return None
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        workspace = torch.zeros(words, dtype=torch.int32, device=device) if words else None
        owner[key] = counter, workspace
    return owner[key]


def _select_solution(mlp, hidden_states):
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_lora, get_parallel

    from hcu_sglang.layers.moe import topk_source
    from hcu_sglang.layers.quantization import unquantized_aiter

    if (
        not unquantized_aiter._enabled()
        or not get_moe_runner_backend().is_aiter()
        or not get_moe_a2a_backend().is_none()
        or is_in_tc_piecewise_cuda_graph()
        or is_in_breakable_cuda_graph()
        or get_lora().enable_lora
        or not topk_source._use_fused_topk_softmax
        or topk_source._use_aiter
        or topk_source._simulated_expert_balance
        or topk_source.is_expert_remapping_enabled()
        or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        or getattr(mlp, "is_nextn", False)
        or mlp.enable_shared_expert_fusion
    ):
        return None
    parallel = get_parallel()
    if (parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size, parallel.attn_cp_size) != (2, 1, 1, 1):
        return None
    layer = mlp.experts
    if (
        type(layer) is not FusedMoE
        or type(layer.quant_method) is not UnquantizedFusedMoEMethod
        or type(layer.dispatcher) is not StandardDispatcher
        or layer.dispatcher.local_expert_mapping is not None
        or not layer.dispatcher.use_aiter_moe_runner
        or getattr(layer, "_hcu_w16a16_ep_solution", None) is not None
        or type(mlp.topk) is not TopK
        or mlp.topk.enable_waterfill
    ):
        return None
    topk = mlp.topk.topk_config
    if (
        topk.top_k != 8
        or not topk.renormalize
        or topk.scoring_func != "softmax"
        or topk.use_grouped_topk
        or topk.num_shared_topk_slots
        or topk.custom_routing_function is not None
        or topk.correction_bias is not None
        or topk.apply_routed_scaling_factor_on_output
        or topk.fused_gate_packed_ids
        or topk.output_format not in (None, TopKOutputFormat.STANDARD)
    ):
        return None
    config = layer.quant_method.moe_runner_config
    if (
        config.num_experts != 256
        or config.num_local_experts != 256
        or config.activation != "silu"
        or not config.is_gated
        or config.inplace
        or config.no_combine
        or config.apply_router_weight_on_input
        or layer.quant_method.with_bias
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
        or config.swiglu_limit is not None
    ):
        return None
    w13, w2 = layer.w13_weight, layer.w2_weight
    if (
        not isinstance(w13, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or w13.shape != (256, 512, 2048)
        or w2.shape != (256, 2048, 256)
        or w13.device != hidden_states.device
        or w2.device != hidden_states.device
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return None

    from hcu_sglang.compat.aiter import install_aiter_compat

    install_aiter_compat()
    from aiter.moe import MoeQuantType, MoeSolutionType

    ok, result = unquantized_aiter._select_config(
        w13, w2, hidden_states.shape[0], 8, hidden_states.dtype
    )
    if not ok or result.solution_type != MoeSolutionType.ASM or result.quant_type != MoeQuantType.W16A16:
        return None
    selection = result.config
    if selection.get("PADDED_K") is not None:
        return None
    sol1, sol2 = selection["SOL_ID1"], selection["SOL_ID2"]
    if sol1 not in (10000, 10001, 10002) or sol2 not in (20000, 20001):
        return None
    return sol1, sol2


def try_route(mlp, hidden_states, batch):
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if (
        hidden_states.shape != (batch.batch_size * 4, 2048)
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
        or get_gcn_arch(hidden_states.device.index).split(":", 1)[0] != "gfx936"
        or not _vendor_supported()
    ):
        return None
    solution_ids = _select_solution(mlp, hidden_states)
    if solution_ids is None:
        return None

    from hcu_sglang.kernels.moe.qwen4_verify_routing import launch, workspace_words
    from hcu_sglang.layers.moe import topk_source

    rows = hidden_states.shape[0]
    scratch = _scratch_for(mlp.experts, hidden_states.device, rows, workspace_words(rows))
    if scratch is None:
        return None
    logits, _ = mlp.gate(hidden_states)
    if (
        logits.shape != (rows, 256)
        or logits.device != hidden_states.device
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return mlp.experts(hidden_states, mlp.topk(hidden_states, logits))
    capacity = rows * 8 + 256 * 16 - 8
    ids = logits.new_empty((rows, 8), dtype=torch.int32)
    weights = logits.new_empty((rows, 8), dtype=torch.float32)
    sorted_ids = ids.new_empty((capacity,))
    sorted_weights = weights.new_empty((capacity,))
    sorted_experts = ids.new_empty(((capacity + 15) // 16,))
    num_valid = ids.new_empty((1,))
    positions = ids.new_empty((512,))
    output = torch.empty_like(hidden_states)
    launch(logits, ids, weights, sorted_ids, sorted_weights, sorted_experts, num_valid,
           positions, output, *scratch)
    topk_source.capture_routed_experts_if_allowed(mlp.topk.topk_config, mlp.topk.layer_id, ids)
    topk_source.get_global_expert_distribution_recorder().on_select_experts(topk_ids=ids)
    topk_output = StandardTopKOutput(weights, ids, logits)
    route = _Route(mlp.experts, hidden_states, topk_output, sorted_ids, sorted_experts,
                   num_valid, output, solution_ids)
    token = _prepared_route.set(route)
    try:
        return mlp.experts(hidden_states, topk_output)
    finally:
        _prepared_route.reset(token)


def _consume_route(layer, dispatch_output):
    route = _prepared_route.get()
    if (
        route is None
        or route.layer is not layer
        or route.hidden_states is not dispatch_output.hidden_states
        or route.topk_output is not dispatch_output.topk_output
    ):
        return None
    return route


def run_asm(route, w13, w2, routed_scaling_factor):
    import aiter
    from aiter.fused_moe_asm_wna16 import moe_activation, triton_moe_sum

    hidden = route.hidden_states
    topk_weights, topk_ids, _ = route.topk_output
    rows = hidden.shape[0]
    routed_rows = rows * 8
    cache = hidden.new_empty((routed_rows * 2048,))
    gate_up = cache[:routed_rows * 512].view(routed_rows, 512)
    down = cache.view(rows, 8, 2048)
    activated = hidden.new_empty((routed_rows, 256))
    first, second = route.solution_ids

    aiter.asm_fmoe_a8(
        gate_up, hidden, w13, w13, route.sorted_ids, topk_weights,
        route.sorted_experts, route.num_valid, 8, None, None, None, 20, first, 1, 0, False,
    )
    moe_activation(activation="silu", is_gated=True, activated_out=activated,
                   ffn1_out_2d=gate_up, gemm1_alpha=None, gemm1_limit=None)
    aiter.asm_fmoe_a8(
        down, activated, w2, w2, route.sorted_ids, topk_weights,
        route.sorted_experts, route.num_valid, 8, None, None, None, 21, second, 1, 0, False,
    )
    triton_moe_sum(down, route.output, routed_scaling_factor,
                   topk_ids=topk_ids, num_experts=256, expert_mask=None)
    return route.output
