# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GLM Loop CT W4A8 EP prefill. One IPC arena per EP group."""

from __future__ import annotations

import logging
import os
import threading
from contextvars import ContextVar
from dataclasses import replace
from functools import cache
from itertools import count

import torch

from hcu_sglang.eplb import glm54

from .compressed_w4a8_int8_moe import GlmLoopW4A8Int8EPMoE

logger = logging.getLogger(__name__)
_TRACE_SKEW = os.environ.get("SGLANG_HCU_MEGAMOE_TRACE_SKEW") == "1"
_step_ids = count()
_step = ContextVar("glm54_skew_step", default=None)


def _unpack_ct(packed):
    # Exact inverse of pack_w4a8_n32 for the aligned 64 KiB macro-panel.
    if packed.ndim == 7:
        e, kb, nb, a, b, c, d = packed.shape
        if (a, b, c, d) != (4, 16, 64, 4):
            raise ValueError("Expected the aligned N32 macro-panel")
        packed = packed.transpose(2, 3).reshape(e, kb * 4, nb * 16, 64, 4)
    e, kt, nt, _, _ = packed.shape
    words = (
        packed.reshape(e, kt, nt, 4, 4, 4, 2, 2)
        .permute(0, 2, 5, 4, 6, 1, 3, 7)
        .reshape(e, nt * 32, kt * 8)
    )
    signed = torch.zeros_like(words)
    for lane in range(4):
        signed |= ((words >> (8 * lane + 4)) & 15) << (4 * lane)
        signed |= ((words >> (8 * lane)) & 15) << (16 + 4 * lane)
    return (signed ^ -2004318072).transpose(1, 2).contiguous()


def _convert(layer, plan, pack):
    if (
        getattr(layer, "quantized_parameters_are_shared", False)
        or layer._hcu_w4a8_converted
    ):
        return
    spec = plan.spec
    pairs = []
    for name, n, k, shape in (
        ("w13", 2 * spec.inter, spec.hidden, spec.w13_n32_shape),
        ("w2", spec.hidden, spec.inter, spec.w2_n32_shape),
    ):
        param = getattr(layer, name + "_weight_packed")
        scale = getattr(layer, name + "_weight_scale")
        if (
            param.device != plan.device
            or param.dtype != torch.int32
            or param.shape != (spec.local_experts, k // 8, n)
            or not param.is_contiguous()
            or scale.device != plan.device
            or scale.dtype != torch.float32
            or scale.shape != (spec.local_experts, 1, n)
            or not scale.is_contiguous()
        ):
            raise ValueError(f"Invalid CT channel INT4 weight or FP32 scale for {name}")
        packed = pack(param.data.transpose(1, 2).contiguous())
        if (
            packed.shape != shape
            or packed.dtype != torch.int32
            or not packed.is_contiguous()
        ):
            raise ValueError(f"Unexpected N32 layout for {name}")
        pairs.append((param, packed))
    # Keep Parameter identity, registration, storage and unmodified FP32 scales.
    for param, packed in pairs:
        param.data = param.data.view_as(packed).copy_(packed)
    layer._hcu_humming_plan = plan
    layer._hcu_w4a8_converted = True


def _restore(layer):
    if (
        getattr(layer, "quantized_parameters_are_shared", False)
        or not layer._hcu_w4a8_converted
    ):
        return
    params = (layer.w13_weight_packed, layer.w2_weight_packed)
    restored = [_unpack_ct(param.data) for param in params]
    for param, ct in zip(params, restored):
        param.data = param.data.view_as(ct).copy_(ct)
    layer._hcu_w4a8_converted = False


def _fit_prefill_spec(spec, budget):
    from humming.ops.hip_megamoe import prefill_bf16_arena_bytes

    while True:
        ipc, local = prefill_bf16_arena_bytes(spec)
        if ipc + local <= budget:
            return spec, ipc, local
        if spec.capacity == 1:
            raise RuntimeError(
                f"Insufficient pre-KV budget for the IPC arena: {budget} B"
            )
        # Try the next smaller power of two. Longer forwards stay legal and chunk.
        spec = replace(spec, capacity=1 << ((spec.capacity - 1).bit_length() - 1))


def _prefill_budget(group, device, layer_split, schedule):
    from humming.ops.hip_megamoe import MAX_CAPACITY

    chunk = schedule.chunked_prefill_size or 0
    tokens = chunk if chunk > 0 else schedule.max_prefill_tokens
    rows = (tokens + group.world_size - 1) // group.world_size
    # Cold reservation only. Do not spend most of the pre-KV free reading when
    # weight finalization is incomplete. LayerSplit shards the resident cache.
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
    # Opt in only with the compensated IFB KV budget. Still sample each
    # device before KV sizing and vote MIN before selecting the protocol.
    wide = layer_split or os.environ.get("SGLANG_HCU_IFB_WIDE_ARENA", "0") == "1"
    budget = min(free, total // 4) // (5 if wide else 10)
    if group.cpu_group is None:
        raise RuntimeError("Need an EP control group before IPC arena reservation")
    limits = torch.tensor([rows, budget], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(
        limits, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    rows, budget = limits.tolist()
    # This is the v3 JobHeader token field width, not a batch-size restriction.
    return min(MAX_CAPACITY, max(1, rows)), budget


def _prefill_split(forward):
    ratio = os.environ.get("HUMMING_PREFILL_SPLIT_RATIO", "50")
    if (
        not ratio.isascii()
        or not ratio.isdecimal()
        or ratio.startswith("0")
        or len(ratio) > 2
    ):
        raise ValueError(
            "HUMMING_PREFILL_SPLIT_RATIO expects an integer percentage from 1 to 99"
        )
    overlap = os.environ.get("SGLANG_HCU_W2_OVERLAP", "0") == "1"
    if not overlap and ratio != "50":
        raise ValueError("A non-default split requires SGLANG_HCU_W2_OVERLAP=1")
    if ratio == "50":
        return overlap, {}
    from inspect import Parameter, signature

    params = signature(forward).parameters
    if "split_pct" in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
        return overlap, {"split_pct": int(ratio)}
    logger.warning(
        "Humming forward lacks split_pct. HUMMING_PREFILL_SPLIT_RATIO=%s requires native support.",
        ratio,
    )
    return overlap, {}


def _reserve(layer):
    from humming.ops.hip_megamoe import HummingMegaMoEPrefillWorkspace, MoESpec
    from sglang.srt.batch_overlap.single_batch_overlap import SboFlags
    from sglang.srt.layers.moe.utils import get_deepep_mode, get_moe_a2a_backend
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_parallel,
        get_schedule,
        get_spec,
    )
    from sglang.srt.utils.aiter import use_aiter

    parallel = get_parallel()
    group = parallel.moe_ep_group
    spec_cfg = get_spec()
    role = get_disagg().disaggregation_mode
    decode = role == "decode"
    if decode:
        from humming.ops.hip_megamoe import HummingMegaMoEDecodeWorkspace

        if (
            not get_deepep_mode().is_low_latency()
            or parallel.enable_prefill_cp
            or parallel.attn_dp_size != group.world_size
            or (layer.hidden_size, layer.intermediate_size_per_partition, layer.top_k)
            != (6144, 2048, 8)
            or not get_schedule().max_running_requests
            or os.environ.get("SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO") == "1"
        ):
            raise ValueError("Native GLM-5.4 Decode requires DP=EP, LL, explicit request capacity and separate shared experts")
    elif (
        role not in ("null", "prefill")
        or not parallel.enable_prefill_cp
        or parallel.cp_strategy != "interleave"
        or parallel.attn_cp_size != group.world_size
        or not get_deepep_mode().is_normal()
    ):
        raise ValueError("Humming MegaMoE requires normal interleave CP prefill")
    if (
        parallel.nnodes != 1
        or parallel.tp_size != group.world_size
        or parallel.pp_size != 1
        or layer.moe_tp_size != 1
        or layer.reduce_results
        # Bundled linear NextN uses the same EP group and eager IPC plan.
        or (
            spec_cfg.speculative_algorithm is not None
            and not (
                spec_cfg.speculative_algorithm in ("EAGLE", "NEXTN")
                and spec_cfg.speculative_eagle_topk == 1
                and spec_cfg.speculative_num_draft_tokens
                == spec_cfg.speculative_num_steps + 1
            )
        )
        or get_exec().overlap.enable_two_batch_overlap
        or get_exec().overlap.enable_single_batch_overlap
        or SboFlags.fuse_shared_experts_inside_sbo()
        or get_exec().moe.enable_eplb
        or get_exec().moe.ep_num_redundant_experts
        or use_aiter()
        or not get_moe_a2a_backend().is_deepep()
        or layer.moe_runner_config.swiglu_limit is not None
        or layer.should_fuse_routed_scaling_factor_in_topk
    ):
        raise ValueError(
            "Humming MegaMoE requires single-node TP=EP, separate shared and external scaling"
        )
    device = layer.w13_weight_packed.device
    if (
        not torch.version.hip
        or device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "Reserve the Humming IPC arena on HIP before capture and KV sizing"
        )
    plan = getattr(group, "_hcu_glm_humming_plan", None)
    if decode:
        requests = max(1, get_schedule().max_running_requests // parallel.attn_dp_size)
        capacity = requests * (spec_cfg.speculative_num_draft_tokens or 1)
    elif plan is None:
        capacity, budget = _prefill_budget(
            group, device, parallel.enable_dsa_cache_layer_split, get_schedule()
        )
    else:
        capacity = plan.spec.capacity
    spec = MoESpec(
        ep_size=group.world_size,
        num_experts=layer.num_experts,
        topk=layer.top_k,
        hidden=layer.hidden_size,
        inter=layer.intermediate_size_per_partition,
        capacity=capacity,
    )
    spec.validate()
    if decode:
        if plan is None:
            plan = HummingMegaMoEDecodeWorkspace(
                group.device_group,
                device,
                control_group=group.cpu_group,
                num_experts=spec.num_experts,
                topk=spec.topk,
                hidden=spec.hidden,
                inter=spec.inter,
                capacity=spec.capacity,
            )
            group._hcu_glm_humming_plan = plan
            logger.info("Reserved Humming Decode rank=%s spec=%s", group.rank_in_group, spec)
        if plan.spec != spec or plan.device != device or plan.arena.role != role:
            raise RuntimeError("Incompatible Humming Decode IPC plan")
        return plan
    if plan is None:
        overlap, split_options = _prefill_split(HummingMegaMoEPrefillWorkspace.forward)
        spec, ipc, local = _fit_prefill_spec(spec, budget)
        plan = HummingMegaMoEPrefillWorkspace(
            group.device_group,
            device,
            control_group=group.cpu_group,
            num_experts=spec.num_experts,
            topk=spec.topk,
            hidden=spec.hidden,
            inter=spec.inter,
            capacity=spec.capacity,
            return_mode="bf16",
        )
        # Keep the same EP ownership, reduction and epoch protocol. Only
        # vary the local GEMM work per CTA and the W2/send stream policy.
        plan.prefill_options = dict(
            w13_ctas=plan.arena.cu_count
            * int(os.environ.get("SGLANG_HCU_W13_GRID", "2")),
            w2_ctas=plan.arena.cu_count
            * int(os.environ.get("SGLANG_HCU_W2_GRID", "2")),
            w13_mode="tail"
            if os.environ.get("SGLANG_HCU_W13_TAIL", "1") == "1"
            else "fixed",
            w2_mode="tail"
            if os.environ.get("SGLANG_HCU_W2_TAIL", "1") == "1"
            else "fixed",
            two_phase_overlap=overlap,
            **split_options,
        )
        plan._hcu_eplb_dump = glm54.dump_directory()
        if _TRACE_SKEW or plan._hcu_eplb_dump:
            if not hasattr(plan, "skew_sink"):
                raise RuntimeError("MegaMoE skew tracing requires Humming skew_sink support")
            plan.skew_sink = _SkewSink()
        logger.info("Humming prefill scheduling %s", plan.prefill_options)
        plan.launch_lock = threading.Lock()
        plan.finished = torch.cuda.Event()
        # Scratch creation zeroes the route counters asynchronously. The first
        # forward may run on a different stream from weight finalization.
        plan.finished.record(torch.cuda.current_stream(device))
        group._hcu_glm_humming_plan = plan
        logger.info(
            "Reserved Humming N32 prefill IPC rank=%s spec=%s "
            "ipc_bytes=%s local_bytes=%s budget_bytes=%s",
            group.rank_in_group,
            spec,
            ipc,
            local,
            budget,
        )
    if plan.spec != spec or plan.device != device:
        raise RuntimeError("Humming IPC plan does not match this EP group or layer")
    return plan


class GlmLoopHummingMega(GlmLoopW4A8Int8EPMoE):
    def get_moe_runner_backend(self, layer):
        from sglang.srt.layers.moe import MoeRunnerBackend

        return MoeRunnerBackend.HUMMING

    def process_weights_after_loading(self, layer):
        if (
            getattr(layer, "quantized_parameters_are_shared", False)
            or layer._hcu_w4a8_converted
        ):
            return
        from humming.ops.hip_w4a8 import pack_w4a8_n32

        from .compressed_w4a8_int8_moe import _configure_glm_humming

        _configure_glm_humming(layer.w13_weight_packed.device)
        _convert(layer, _reserve(layer), pack_w4a8_n32)

    def restore_weights_before_loading(self, layer):
        _restore(layer)

    def apply_weights(self, layer, dispatch_output):
        raise RuntimeError("Humming N32 must run before DeepEP dispatch")


def _forward(original, layer, hidden_states, topk_output):
    if not isinstance(getattr(layer, "scheme", None), GlmLoopHummingMega):
        return original(layer, hidden_states, topk_output)
    plan = getattr(layer, "_hcu_humming_plan", None)
    if layer._hcu_w4a8_converted and getattr(getattr(plan, "arena", None), "role", None) == "decode":
        return plan.forward(
            hidden_states,
            topk_output.topk_ids,
            topk_output.topk_weights,
            (layer.w13_weight_packed, layer.w13_weight_scale[:, 0]),
            (layer.w2_weight_packed, layer.w2_weight_scale[:, 0]),
            routed_scale=1.0,
        )
    if not layer._hcu_w4a8_converted or torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Humming prefill requires finalized weights and eager execution"
        )
    if not getattr(layer, "_hcu_mega_seen", False):
        logger.info(
            "Humming N32 forward rank=%s layer=%s local_tokens=%s",
            plan.rank,
            layer.layer_id,
            hidden_states.shape[0],
        )
        layer._hcu_mega_seen = True
    # Empty ranks participate. Eager forward collectively obtains the maximum
    # source length and chunks in lockstep. Never substitute this rank's M.
    with plan.launch_lock:
        if getattr(plan, "_hcu_launch_failed", False):
            raise RuntimeError("Cannot reuse Humming IPC scratch after a failed forward")
        stream = torch.cuda.current_stream(plan.device)
        stream.wait_event(plan.finished)
        try:
            if getattr(plan, "_hcu_eplb_dump", None) and (step := _step.get()) is not None:
                step.begin_routes(layer, topk_output.topk_ids)
            # The caller adds the shared branch and applies routed_scale once.
            result = plan.forward(
                None,
                None,
                topk_output.topk_ids,
                topk_output.topk_weights,
                (layer.w13_weight_packed, layer.w13_weight_scale[:, 0]),
                (layer.w2_weight_packed, layer.w2_weight_scale[:, 0]),
                x_bf16=hidden_states,
                routed_scale=1.0,
                persistent=True,
                **plan.prefill_options,
            )
            plan.finished.record(stream)
        except BaseException:
            plan._hcu_launch_failed = True
            raise
        return result


class _SkewStep:
    """One scheduler batch, including any synchronous NextN forwards."""

    def __init__(self):
        self.layout = None
        self.blocks = []
        self.records = []
        self.streams = {}
        self.plan = None
        self.number = next(_step_ids)
        self.marker = f"glm54_skew/{os.getpid()}/{self.number}"
        self.directory = glm54.dump_directory()
        self.samples = {}

    def begin_routes(self, layer, ids):
        self.layer = None
        if layer.is_draft:
            return
        slot = layer.layer_id
        if slot in self.samples or ids.ndim != 2 or ids.shape[1] != glm54.TOP_K:
            raise RuntimeError("Expected one GLM-5.4 Top8 call per logical MoE layer")
        self.layer = {"layer": slot, "physical": glm54.SLOTS[slot]}
        self.chunk = 0
        self.samples[slot] = ids[:: glm54.SAMPLE_STRIDE].to(torch.int32, copy=True)

    def flush(self):
        if not self.records:
            return

        import json
        from pathlib import Path

        plan = self.plan
        stream = next(iter(self.streams.values()))
        with torch.cuda.stream(stream):
            for other in self.streams.values():
                if other != stream:
                    stream.wait_stream(other)
            used = len(self.records) - (len(self.blocks) - 1) * self.block_rows
            blocks = [*self.blocks[:-1], self.blocks[-1][:used]]
            data = blocks[0] if len(blocks) == 1 else torch.cat(blocks)
            if self.directory:
                pieces = [data.flatten(), *(v.flatten() for v in self.samples.values())]
                host, *routes = torch.cat(pieces).cpu().split([t.numel() for t in pieces])
                samples = {
                    slot: ids.view(-1, glm54.TOP_K).tolist()
                    for slot, ids in zip(self.samples, routes, strict=True)
                }
                glm54.write_dump(
                    self.directory, self.number, plan.rank, self.records,
                    host.view_as(data).tolist(), samples,
                )
                return
            host = data.cpu()  # Exactly one D2H per nonempty step and rank.

        n = plan.spec.local_experts
        for record, row in zip(self.records, host.tolist(), strict=True):
            tiles = row[6]
            counts = row[14 : 14 + n]
            if (
                sum(counts) != row[2]
                or not 0 <= row[5] <= tiles <= plan.arena.p_max_tiles
            ):
                raise RuntimeError("Inconsistent BF16-return MegaMoE counters")
            # TileDesc = local expert | valid rows << 16 | pair mode << 30, CSR start.
            words = row[14 + n : 14 + n + 2 * tiles]
            valid = [(word >> 16) & 0x3FFF for word in words[::2]]
            buckets = {size: 0 for size in (16, 32, 48, 64, 96, 128)}
            for rows in valid:
                buckets[next(size for size in buckets if rows <= size)] += 1
            record.update(
                counts=counts,
                total_rows=sum(counts),
                tile_buckets=buckets,
                tile_words=words,
                early_jobs=row[0],
                late_jobs=row[1],
                split_row=row[4],
                split_tile=row[5],
                total_tiles=tiles,
                split_pct=row[13],
            )

        directory = Path(os.environ.get("SGLANG_HCU_MEGAMOE_TRACE_DIR", "megamoe_skew"))
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "marker": self.marker,
            "rank": plan.rank,
            "ep_size": plan.spec.ep_size,
            "capacity": plan.spec.capacity,
            "alignment": plan.alignment,
            "local_experts": n,
            "cu_count": plan.arena.cu_count,
            "policy": plan.prefill_options,
            "library": _prefill_binary(plan.device),
            "records": self.records,
        }
        with (directory / f"rank{plan.rank}-pid{os.getpid()}.jsonl").open(
            "a"
        ) as output:
            output.write(json.dumps(payload, separators=(",", ":")) + "\n")


@cache
def _prefill_binary(device):
    import hashlib
    from pathlib import Path

    from humming.jit.hip import _unit_descriptor, device_arch

    loaded = _unit_descriptor("megamoe_prefill_n32", device_arch(device))
    path = Path(loaded.resolved_path)
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class _SkewSink:
    @staticmethod
    def begin_layer(moe, *args, **kwargs):
        step = _step.get()
        if step is None or getattr(moe.experts, "_hcu_humming_plan", None) is None:
            return
        if step.layout is None and not moe.is_nextn:
            from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

            # Bind this rank's JSONL record to the exact profiled batch.
            with torch.profiler.record_function(step.marker):
                step.layout = resolve_glm_loop_layout(moe.config)
        layer = moe.layer_id
        layout = None if moe.is_nextn else step.layout
        step.layer = {
            "layer": layer,
            "draft": moe.is_nextn,
            "physical": layout.effective_to_physical[layer] if layout else layer,
            "cycle": layout.cycle_index(layer)
            if layout and layout.is_loop_slot(layer)
            else None,
        }
        step.chunk = 0

    @staticmethod
    def snapshot(plan, tokens, launch_cap):
        step = _step.get()
        if step is None or (step.directory and step.layer is None):
            return
        ar = plan.arena
        n = plan.spec.local_experts
        if step.plan is None:
            step.plan = plan
            step.block_rows = (
                len(glm54.SLOTS) if step.directory
                else (step.layout.effective_layers if step.layout else 1) + 1
            )
        stream = torch.cuda.current_stream(plan.device)
        step.streams[stream.cuda_stream] = stream
        index = len(step.records) % step.block_rows
        if index == 0:
            # Reserve a slab per pass, growing for capacity chunks without
            # ever reading a live tile count on the host.
            step.blocks.append(
                torch.empty(
                    (step.block_rows, 14 + n + (0 if step.directory else 2 * ar.p_max_tiles)),
                    device=plan.device,
                    dtype=torch.int32,
                )
            )
        row = step.blocks[-1][index]
        row.record_stream(stream)
        row[:14].copy_(ar.p_multi_counter[:14], non_blocking=True)
        row[14 : 14 + n].copy_(ar.p_real_counts[:n], non_blocking=True)
        if not step.directory:
            row[14 + n :].copy_(ar.p_tile_plan.view(-1), non_blocking=True)
        step.records.append(
            dict(
                **step.layer,
                epoch=ar._epoch,
                chunk=step.chunk,
                tokens=tokens,
                launch_cap=launch_cap,
            )
        )
        step.chunk += 1


def _trace_batch(original, scheduler, batch, *args, **kwargs):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    if batch.forward_mode != ForwardMode.EXTEND or _step.get() is not None:
        return original(scheduler, batch, *args, **kwargs)
    step = _SkewStep()
    token = _step.set(step)
    try:
        result = original(scheduler, batch, *args, **kwargs)
    finally:
        _step.reset(token)
    step.flush()
    return result


def _destroy(original, group):
    plan = getattr(group, "_hcu_glm_humming_plan", None)
    if plan is not None:
        plan.close()
        del group._hcu_glm_humming_plan
    return original(group)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    dump = glm54.dump_directory()
    if _TRACE_SKEW and dump:
        raise ValueError("Select either MegaMoE skew tracing or GLM-5.4 EPLB dump")
    if (_TRACE_SKEW or dump) and os.environ.get("SGLANG_HCU_PREFILL_COUNTS") == "1":
        raise ValueError("Disable synchronous SGLANG_HCU_PREFILL_COUNTS for skew tracing")
    if _TRACE_SKEW:
        HookRegistry.register(
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_deepep",
            _SkewSink.begin_layer,
            HookType.BEFORE,
        )
    if _TRACE_SKEW or dump:
        HookRegistry.register(
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            _trace_batch,
            HookType.AROUND,
        )
    HookRegistry.register(
        "sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.forward_impl",
        _forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
        _destroy,
        HookType.AROUND,
    )
