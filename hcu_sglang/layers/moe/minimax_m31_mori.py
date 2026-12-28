# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import os

import torch
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.deepep import (
    DeepEPLLDispatchOutput,
    DeepEPNormalDispatchOutput,
)
from sglang.srt.layers.moe.utils import (
    get_deepep_mode,
    get_moe_a2a_backend,
    is_sbo_enabled,
    is_tbo_enabled,
)
from sglang.srt.runtime_context import get_disagg, get_parallel

from hcu_sglang.config import mori_shared_oai_int8_enabled, mori_shared_oai_int8_min_rows
from hcu_sglang.layers.moe.minimax_m31_prefill_overlap import _shared_down, _shared_int8_kernel


_LOG = logging.getLogger(__name__)
_IN_FLIGHT = object()
_RECOVER_LL = object()


def _selected(config):
    return (
        get_moe_a2a_backend().is_mori()
        and config is not None
        and config.get_name() == "slimquant_w4a8_marlin"
    )


def _destroy_group(original, group):
    resources = getattr(group, "_hcu_mori_resources", None)
    if resources:
        for engine in reversed(resources.values()):
            engine.close()
        resources.clear()
        if hasattr(group, "_hcu_glm_ll_checked"):
            group._hcu_glm_ll_checked = False
    return original(group)


def _explicit_glm_split():
    return os.getenv("MOE_A2A_BACKEND") == "mori-ll" and os.getenv("HCU_MORI_SPLIT_LL") == "1"


def _engine(config, *, glm_loop=False):
    from hcu_adapter.kernels.mori_ep import EpShape, MoriLowLatency, MoriNormal

    group = get_parallel().moe_ep_group
    size = group.world_size
    if config.num_fused_shared_experts or size * config.num_local_experts != config.num_experts:
        raise ValueError("Mori requires evenly sharded routed experts and a replicated shared MLP")
    overlap = is_sbo_enabled() or is_tbo_enabled()
    normal = get_deepep_mode().is_normal()
    if not normal and not get_deepep_mode().is_low_latency():
        raise ValueError("Use --deepep-mode normal or low_latency for HCU Mori")
    split_requested = os.getenv("HCU_MORI_SPLIT_LL", "0") == "1"
    if glm_loop and normal and split_requested:
        raise ValueError("GLM Loop HCU_MORI_SPLIT_LL=1 requires --deepep-mode low_latency")
    if glm_loop and not normal and "HCU_MORI_SPLIT_LL" not in os.environ:
        split_requested = True
    split = split_requested and not normal
    capacity = envs.SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
    if normal and get_disagg().disaggregation_mode == "prefill":
        cap = int(os.getenv("HCU_MORI_PREFILL_CAPACITY", str(capacity)))
        if not 0 < cap <= capacity:
            raise ValueError(f"HCU_MORI_PREFILL_CAPACITY must be in [1,{capacity}], got {cap}")
        capacity = cap
    shape = EpShape(config.hidden_size, config.top_k, config.num_experts, capacity)
    key = torch.cuda.current_device(), shape, normal, split
    if not hasattr(group, "_hcu_mori_resources"):
        group._hcu_mori_resources = {}
    engines = group._hcu_mori_resources
    if glm_loop and not normal:
        if (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            and (key not in engines or not getattr(group, "_hcu_glm_ll_checked", False))
        ):
            raise RuntimeError("Initialize the GLM Mori LL engine before graph capture")
        cpu_group = getattr(group, "cpu_group", None)
        if (
            size > 1 and torch.distributed.is_initialized() and cpu_group is not None
            and not getattr(group, "_hcu_glm_ll_checked", False)
        ):
            settings = (
                config.hidden_size, config.top_k, config.num_experts, capacity,
                split, _explicit_glm_split(), overlap, key in engines,
            )
            proposals = [None] * size
            torch.distributed.all_gather_object(proposals, settings, group=cpu_group)
            if any(value != settings for value in proposals):
                raise RuntimeError("Inconsistent GLM Mori LL settings across EP ranks")
    if overlap:
        raise ValueError("HCU Mori does not support SBO or TBO")
    if key not in engines:
        engines[key] = MoriNormal(group, shape) if normal else MoriLowLatency(group, shape, split=split)
    if glm_loop and not normal:
        group._hcu_glm_ll_checked = True
    return engines[key]


def _local_routes(ids, total, first, experts):
    local = ids.to(torch.int64) - first
    positions = torch.arange(ids.shape[0], device=ids.device, dtype=torch.int32)
    valid = (positions[:, None] < total.reshape(1)) & (local >= 0) & (local < experts)
    local.masked_fill_(~valid, -1)
    counts = torch.zeros(experts + 1, dtype=torch.int32, device=ids.device)
    counts.scatter_add_(0, (local + 1).flatten(), torch.ones_like(local, dtype=torch.int32).flatten())
    return local, counts[1:]


def _quantize(x):
    if not x.shape[0]:
        return x.to(torch.int8), x.new_empty((0, 1), dtype=torch.float32)
    from lightop.quant import per_token_quant_int8

    quantized, scales = per_token_quant_int8(x)
    return quantized, scales.view(-1, 1)


class MiniMaxMoriDispatcher(BaseDispatcher):
    hcu_mori_hipc = True

    def __init__(self, config, *, glm_loop=False):
        super().__init__()
        self.engine = _engine(config, glm_loop=glm_loop)
        role = get_disagg().disaggregation_mode
        self.decode = role == "decode"
        normal_prefill = self.engine.normal and role == "prefill"
        self.chunk_prefill = normal_prefill and "HCU_MORI_PREFILL_CAPACITY" in os.environ
        self.prefill_shared_overlap = (
            normal_prefill and os.getenv("HCU_MORI_PREFILL_SHARED_OVERLAP", "0") == "1"
        )
        self.shared_oai_int8 = (
            self.prefill_shared_overlap or (self.decode and self.engine.split)
        ) and mori_shared_oai_int8_enabled()
        self.shared_min_rows = mori_shared_oai_int8_min_rows() if self.shared_oai_int8 else 0
        self.prefill_routes = None
        if normal_prefill and os.getenv("HCU_MORI_PREFILL_FUSED_ROUTES", "0") == "1":
            from hcu_adapter.kernels.mori_routes_triton import prefill_routes

            self.prefill_routes = prefill_routes
            if not getattr(self.engine, "logged_fused_routes", False):
                _LOG.info("HCU Mori prefill fused local routes enabled")
                self.engine.logged_fused_routes = True
        self.runner_backend = config.runner_backend
        self.local_experts = config.num_local_experts
        self.handle = None
        self.after_dispatch_send = None
        self.after_combine_send = None
        self._ll_pending = None
        self.glm_graph_split = (
            glm_loop and not self.engine.normal and self.engine.split and _explicit_glm_split()
            and (
                not torch.distributed.is_initialized()
                or get_parallel().moe_ep_group.world_size == 1
                or getattr(get_parallel().moe_ep_group, "cpu_group", None) is not None
            )
        )
        if glm_loop and not self.engine.normal and self.engine.split:
            self._glm_callbacks = self._glm_gate_up, self._glm_down
            self._glm_warmed = set()
            self._clear_glm_overlap()

    def _release_ll(self):
        if self.engine._hcu_ll_state is self:
            self._ll_pending = self.handle = self.engine._hcu_ll_state = None

    def run_ll(self, fn, *args, **kwargs):
        if self.handle is not None:
            raise RuntimeError("Mori dispatch before the previous combine")
        try:
            return fn(*args, **kwargs)
        finally:
            if self._ll_pending is not None and self.engine._hcu_ll_state is self:
                self._combine_ll(_RECOVER_LL)

    def dispatch(self, hidden_states, topk_output):
        if self.handle is not None:
            raise RuntimeError("Mori dispatch before the previous combine")
        if self.engine.normal:
            return self._dispatch_normal(hidden_states, topk_output)
        if isinstance(getattr(self.engine, "_hcu_ll_state", None), MiniMaxMoriDispatcher):
            raise RuntimeError("Mori engine dispatch before the previous combine")
        ids = topk_output.topk_ids.to(torch.int64).contiguous()
        weights = topk_output.topk_weights.float().contiguous()
        self.engine._hcu_ll_state = self
        self.handle = _IN_FLIGHT
        try:
            (x, scales), counts, self.handle = self.engine.dispatch(
                hidden_states.contiguous(), ids, weights, self.after_dispatch_send,
            )
        except BaseException:
            self._release_ll()
            raise
        self._ll_pending = x, ids, weights
        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(counts)
        expected = ids.numel() // self.local_experts + 1
        return DeepEPLLDispatchOutput(x, scales, ids, weights, counts, expected)

    def _dispatch_normal(self, hidden_states, topk_output):
        x, weights, _, ids, total, routing = self.engine.dispatch(
            hidden_states, topk_output.topk_ids, topk_output.topk_weights,
        )
        experts = self.local_experts
        stats = None
        if self.prefill_routes is not None:
            ids, stats = self.prefill_routes(ids, total, self.engine.first_expert, experts)
            counts = stats[1:]
        else:
            ids, counts = _local_routes(ids, total, self.engine.first_expert, experts)
        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(counts)
        if not self.decode:
            if stats is None:
                stats = torch.cat((total.reshape(1), counts))
            n, *sizes = stats.tolist()
            if n < 0 or n > x.shape[0]:
                raise RuntimeError(f"Mori received {n} rows with capacity {x.shape[0]}")
            quantized, scales = _quantize(x[:n])
            self.handle = routing, None
            return DeepEPNormalDispatchOutput(
                quantized, scales, ids[:n], weights[:n],
                [(size + 255) // 256 * 256 for size in sizes],
            )

        from hcu_sglang.layers.moe.deepep_fp8 import _ep_scatter_with_optional_lightop

        quantized, scales = _quantize(x)
        rows = (x.shape[0] + 255) // 256 * 256
        packed = quantized.new_empty((experts * rows, x.shape[1]))
        packed_scales = scales.new_empty((experts * rows, 1))
        _, gather_index = _ep_scatter_with_optional_lightop(
            quantized, scales, ids, torch.full_like(counts, rows),
            packed, packed_scales, experts * rows, counts_are_aligned=True,
        )
        self.handle = routing, gather_index
        expected = topk_output.topk_ids.numel() // experts + 1
        return DeepEPLLDispatchOutput(
            packed.view(experts, rows, -1), packed_scales.view(experts, rows, 1),
            ids, weights, counts, expected,
        )

    def combine(self, combine_input):
        if self.handle is None or self.handle is _IN_FLIGHT:
            raise RuntimeError("Mori combine without a matching dispatch")
        if self.engine.normal:
            routing, gather_index = self.handle
            x, ids, weights = combine_input
            if gather_index is not None:
                from hcu_sglang.layers.moe.deepep_fp8 import _ep_gather_with_optional_lightop

                output = x.new_empty((ids.shape[0], x.shape[-1]))
                _ep_gather_with_optional_lightop(x.flatten(0, 1), ids, weights, gather_index, output)
                x = output
            out = self.engine.combine(x, routing)
            self.handle = None
            return out
        return self._combine_ll(combine_input)

    def _combine_ll(self, combine_input):
        handle, self.handle = self.handle, _IN_FLIGHT
        pending, self._ll_pending = self._ll_pending, None
        try:
            if combine_input is _RECOVER_LL:
                x, ids, weights = pending
                zeros = x.new_zeros(x.shape, dtype=torch.bfloat16)
                return self.engine.combine(zeros, ids, weights, handle, None)
            return self.engine.combine(
                combine_input.hidden_states, combine_input.topk_ids, combine_input.topk_weights,
                handle, self.after_combine_send,
            )
        finally:
            self._release_ll()

    def _clear_glm_overlap(self):
        self.after_dispatch_send = self.after_combine_send = None
        self._glm_shared = self._glm_input = self._glm_gate = None
        self._glm_output = self._glm_error = None

    def _glm_gate_up(self):
        if self._glm_error is not None:
            return
        try:
            if self.handle is not _IN_FLIGHT or self._glm_gate is not None:
                raise RuntimeError("Unexpected GLM Loop Mori dispatch callback")
            self._glm_gate, _ = self._glm_shared.gate_up_proj(self._glm_input)
        except BaseException as exc:
            if self._glm_shared is None:
                raise
            self._glm_error = exc

    def _glm_down(self):
        if self._glm_error is not None:
            return
        try:
            if self.handle is not _IN_FLIGHT or self._glm_gate is None or self._glm_output is not None:
                raise RuntimeError("Unpaired GLM Loop Mori combine callback")
            shared = self._glm_shared
            self._glm_output, _ = shared.down_proj(shared.act_fn(self._glm_gate))
        except BaseException as exc:
            if self._glm_shared is None:
                raise
            self._glm_error = exc

    def glm_shared_overlap(self, moe, hidden_states, topk_output, *, graph_mode=None):
        if self.handle is not None or self.after_dispatch_send is not None or self.after_combine_send is not None:
            raise RuntimeError("GLM Loop Mori overlap before the previous combine")
        shared = moe.shared_experts
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (graph_mode is None or not self.glm_graph_split):
            raise RuntimeError("GLM Mori overlap capture requires explicit split LL")
        if graph_mode is not None:
            key = (
                id(self.engine), graph_mode, hidden_states.device, hidden_states.dtype,
                hidden_states.shape, hidden_states.stride(), topk_output.topk_ids.shape,
                shared.gate_up_proj.weight.data_ptr(), shared.down_proj.weight.data_ptr(),
            )
            if capturing and key not in self._glm_warmed:
                raise RuntimeError("Warm up GLM Mori split callbacks for this shape before graph capture")
            if not capturing:
                self._glm_warmed.discard(key)
        self._glm_shared, self._glm_input = shared, hidden_states
        self.after_dispatch_send, self.after_combine_send = self._glm_callbacks
        try:
            routed = self.run_ll(moe.experts, hidden_states=hidden_states, topk_output=topk_output)
            if self._glm_error is not None:
                raise self._glm_error
            if self._glm_output is None or self.handle is not None:
                raise RuntimeError("GLM Loop Mori split did not complete both shared expert callbacks")
            if graph_mode is not None and not capturing:
                self._glm_warmed.add(key)
            return routed, self._glm_output
        finally:
            self._clear_glm_overlap()


def _create_glm_loop_dispatcher(original, moe_runner_config, quant_method):
    if get_moe_a2a_backend().is_mori() and getattr(quant_method, "hcu_glm_loop_w4a8_ep", False):
        return MiniMaxMoriDispatcher(moe_runner_config, glm_loop=True)
    return original(moe_runner_config, quant_method=quant_method)


def _create_dispatcher(original, moe_runner_config, quant_method):
    if not _selected(getattr(quant_method, "quant_config", None)):
        return original(moe_runner_config, quant_method=quant_method)
    if envs.SGLANG_MORI_EP_V2.get():
        raise ValueError("Set SGLANG_MORI_EP_V2=0 for the MiniMax HCU HIPC runner")
    if type(quant_method).__name__ != "SlimQuantW4A8Int8MarlinMoEMethod":
        raise ValueError("HCU Mori W4A8 requires SGLANG_W4A8_TPMOE_BACKEND=lightop")
    return MiniMaxMoriDispatcher(moe_runner_config)


def _init_mlp(original, layer, config, quant_config=None, prefix="", *args, **kwargs):
    if prefix.rsplit(".", 1)[-1] == "shared_experts" and _selected(quant_config):
        kwargs["parallel_group"] = "replicated"
    return original(layer, config, quant_config, prefix, *args, **kwargs)


def _prefill_streams(moe, engine, hidden_states, batch):
    if (
        not hidden_states.shape[0]
        or not hidden_states.is_cuda
        or not torch.version.hip
        or moe.shared_experts is None
        or moe.num_fused_shared_experts
        or not getattr(moe.experts, "_minimax_w4a8_hipc", False)
    ):
        return None

    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.runtime_context import get_forward, get_stream

    if (
        batch.forward_mode
        not in (ForwardMode.EXTEND, getattr(ForwardMode, "SPLIT_PREFILL", ForwardMode.EXTEND))
        or is_sbo_enabled()
        or is_tbo_enabled()
        or get_forward().sp_active
        or is_symmetric_memory_enabled()
        or get_is_capture_mode()
        or is_in_breakable_cuda_graph()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    gate = moe.shared_experts.gate_up_proj
    down = moe.shared_experts.down_proj
    if (
        gate.parallel_group != "replicated"
        or gate.tp_group is not None
        or gate.gather_output
        or down.parallel_group != "replicated"
        or down.tp_group is not None
        or not down.input_is_parallel
        or down.reduce_results
        or down.use_dp_attention_reduce
        or down.use_decode_attn_tp
    ):
        return None
    main = torch.cuda.current_stream(hidden_states.device)
    side = get_stream(f"minimax_m31_mori_prefill_shared_{hidden_states.device.index}")
    if main == side:
        return None
    if not getattr(engine, "logged_shared_overlap", False):
        _LOG.info("HCU Mori prefill shared expert overlap active (replicated TP1)")
        engine.logged_shared_overlap = True
    return main, side


def _shared_quantizer(moe, hidden_states, batch):
    dispatcher = moe.experts.dispatcher
    if not dispatcher.shared_oai_int8 or hidden_states.shape[0] < dispatcher.shared_min_rows:
        return None
    shared = moe.shared_experts
    if (
        not torch.version.hip
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or moe.num_fused_shared_experts
        or not getattr(moe.experts, "_minimax_w4a8_hipc", False)
        or shared.gate_up_proj.parallel_group != "replicated"
        or shared.gate_up_proj.tp_group is not None
        or shared.gate_up_proj.gather_output
        or shared.down_proj.tp_group is not None
        or type(shared.down_proj.quant_method).__name__ != "SlimQuantW4A8Int8LinearMethod"
    ):
        return None
    if dispatcher.decode and (
        batch is None or not (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify())
    ):
        return None
    from sglang.srt.runtime_context import get_forward

    if get_forward().sp_active:
        return None
    return _shared_int8_kernel(shared)


def _prefill_slice(moe, hidden_states, batch, streams):
    if streams is None or not hidden_states.shape[0]:
        return moe.forward_deepep(hidden_states, batch)
    quantize = _shared_quantizer(moe, hidden_states, batch)
    main, side = streams
    side.wait_stream(main)
    try:
        hidden_states.record_stream(side)
        with torch.cuda.stream(side):
            if quantize is None:
                shared = moe._forward_shared_experts(hidden_states)
            else:
                gate_up, _ = moe.shared_experts.gate_up_proj(hidden_states)
                shared = _shared_down(moe.shared_experts, gate_up, quantize, context="HCU Mori Prefill")
                del gate_up
        routed = moe._forward_router_experts(hidden_states)
    finally:
        main.wait_stream(side)
    if shared is None:
        return routed
    shared.record_stream(main)
    return routed + shared


def _prefill(moe, engine, hidden_states, batch, streams=None):
    capacity = engine.shape.capacity
    previous, rounds = getattr(batch, "_hcu_mori_rounds", (-1, None))
    if rounds is None or previous >= moe.layer_id:
        group = get_parallel().moe_ep_group
        max_rows = torch.tensor(hidden_states.shape[0], dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(
            max_rows, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group,
        )
        peak = int(max_rows)
        rounds = max(1, (peak + capacity - 1) // capacity)
        if peak > getattr(engine, "prefill_peak", -1):
            engine.prefill_peak = peak
            _LOG.info("HCU Mori prefill max rows=%s capacity=%s rounds=%s", peak, capacity, rounds)
    batch._hcu_mori_rounds = moe.layer_id, rounds
    if rounds == 1:
        return _prefill_slice(moe, hidden_states, batch, streams)
    output = torch.empty_like(hidden_states)
    for i in range(rounds):
        rows = slice(i * capacity, (i + 1) * capacity)
        output[rows].copy_(_prefill_slice(moe, hidden_states[rows], batch, streams))
    return output


def _forward(original, moe, hidden_states, forward_batch):
    dispatcher = getattr(moe.experts, "dispatcher", None)
    if not isinstance(dispatcher, MiniMaxMoriDispatcher):
        return original(moe, hidden_states, forward_batch)
    if dispatcher.chunk_prefill or dispatcher.prefill_shared_overlap:
        streams = None
        if dispatcher.prefill_shared_overlap:
            streams = _prefill_streams(moe, dispatcher.engine, hidden_states, forward_batch)
        if dispatcher.chunk_prefill:
            return _prefill(moe, dispatcher.engine, hidden_states, forward_batch, streams)
        return _prefill_slice(moe, hidden_states, forward_batch, streams)
    if not (
        dispatcher.engine.split
        and hidden_states.shape[0]
        and moe.shared_experts is not None
        and os.getenv("SGLANG_MINIMAX_DECODE_SHARED_OVERLAP", "1") == "1"
    ):
        if dispatcher.engine.normal:
            return moe.forward_deepep(hidden_states, forward_batch)
        return dispatcher.run_ll(moe.forward_deepep, hidden_states, forward_batch)

    shared = moe.shared_experts
    quantize = _shared_quantizer(moe, hidden_states, forward_batch)
    gate_up = shared_output = None

    def project_gate_up():
        nonlocal gate_up
        gate_up, _ = shared.gate_up_proj(hidden_states)

    def project_down():
        nonlocal shared_output
        shared_output = _shared_down(shared, gate_up, quantize, context="HCU Mori Decode")

    topk = moe.topk(hidden_states, moe._compute_router_logits(hidden_states))
    dispatcher.after_dispatch_send = project_gate_up
    dispatcher.after_combine_send = project_down
    try:
        routed = dispatcher.run_ll(moe.experts, hidden_states, topk)
        return routed + shared_output
    finally:
        dispatcher.after_dispatch_send = None
        dispatcher.after_combine_send = None


def register_glm_loop_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
        _create_glm_loop_dispatcher, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
        _destroy_group, HookType.AROUND,
    )


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if is_hcu():
        HookRegistry.register(
            "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
            _create_dispatcher, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.models.minimax_m3.MiniMaxM3MLP.__init__",
            _init_mlp, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.models.minimax_m3.MiniMaxM3MoE.forward",
            _forward, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
            _destroy_group, HookType.AROUND,
        )
