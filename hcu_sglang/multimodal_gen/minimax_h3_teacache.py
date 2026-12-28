# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real

import torch

from sglang.multimodal_gen.runtime.cache.teacache import TeaCacheMixin

logger = logging.getLogger(__name__)


def _resolve_params(value):
    from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams

    if value is None:
        value = {}
    if isinstance(value, dict):
        try:
            value = TeaCacheParams(
                **{
                    "teacache_thresh": 0.10,
                    "start_skipping": 5,
                    "end_skipping": -1,
                    **value,
                }
            )
        except TypeError as exc:
            raise ValueError(f"Invalid MiniMax H3 TeaCache parameters: {exc}") from exc
    if not isinstance(value, TeaCacheParams):
        raise ValueError("MiniMax H3 teacache_params must be a TeaCacheParams object or a mapping")
    threshold = value.teacache_thresh
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise ValueError("MiniMax H3 TeaCache threshold must be a finite nonnegative number")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("MiniMax H3 TeaCache threshold must be a finite nonnegative number")
    for boundary in (value.start_skipping, value.end_skipping):
        if type(boundary) is int:
            continue
        if type(boundary) is not float or not 0 <= boundary <= 1:
            raise ValueError("MiniMax H3 TeaCache step boundaries must be integers or fractions in [0, 1]")
    if value.coefficients_callback is not None:
        raise ValueError("MiniMax H3 TeaCache accepts coefficients as a numeric list")
    coefficients = value.get_coefficients()
    if not isinstance(coefficients, (list, tuple)) or not all(
        isinstance(coefficient, Real) and not isinstance(coefficient, bool)
        and math.isfinite(coefficient)
        for coefficient in coefficients
    ):
        raise ValueError("MiniMax H3 TeaCache coefficients must be finite numbers")
    return value, coefficients or [1.0, 0.0]


def around_validate(original, params):
    if not params.enable_teacache:
        return original(params)

    from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams

    if type(params) is not MiniMaxH3SamplingParams:
        raise ValueError("TeaCache is supported only by the base MiniMax H3 sampler")
    if params.enable_spectrum or params.enable_cache_dit or params.rollout:
        raise ValueError("MiniMax H3 TeaCache requires Spectrum, Cache-DiT and rollout to be disabled")
    _resolve_params(params.teacache_params)
    params.enable_teacache = False
    try:
        original(params)
    finally:
        params.enable_teacache = True
    if params.quality != "lossless":
        raise ValueError('MiniMax H3 TeaCache requires quality="lossless" with explicit TeaCache opt-in')
    params.enable_cache_dit = False


class _RequestState(TeaCacheMixin):
    prefix = "minimax_h3"

    def __init__(
        self, batch, params, coefficients, num_steps, dense_steps, *, sp_group=None, tp_group=None,
    ):
        self._init_teacache_state()
        self.batch = batch
        self.params = params
        self.coefficients = coefficients
        self.num_steps = num_steps
        self.skip_start, self.skip_end = params.get_skip_step_range(num_steps)
        self.dense_steps = dense_steps
        self.sp_group = sp_group
        self.tp_group = tp_group
        self.target_rows = None
        self.probe_rows = None
        self.video_probe_count = 0
        self.global_probe_counts = None
        self.combined_indices = None
        self.step = 0
        self.embed = None
        self.snapshot = None
        self.residual = None
        self.completed_steps = []
        self.skipped_steps = []

    def set_target_rows(self, video_rows, audio_rows, row_slice=None):
        targets = torch.cat((video_rows, audio_rows))
        probe_rows = []
        for rows in (video_rows, audio_rows):
            offsets = torch.linspace(
                0, rows.numel() - 1, min(rows.numel(), 32),
                device=rows.device, dtype=torch.long,
            )
            probe_rows.append(rows.index_select(0, offsets))
        self.global_probe_counts = tuple(rows.numel() for rows in probe_rows)
        if row_slice is not None:
            start, stop = row_slice.start, row_slice.stop
            targets = targets[(targets >= start) & (targets < stop)] - start
            probe_rows = [rows[(rows >= start) & (rows < stop)] - start for rows in probe_rows]
        self.target_rows = targets
        self.video_probe_count = probe_rows[0].numel()
        self.probe_rows = torch.cat(probe_rows)

    def _compute_l1_and_decide(self, modulated_inp, coefficients, teacache_thresh):
        previous = self.previous_modulated_input
        if previous is None or previous.shape != modulated_inp.shape:
            return 0.0, True
        diff = (modulated_inp - previous).abs()
        previous = previous.abs()
        parts = (slice(0, self.video_probe_count), slice(self.video_probe_count, None))
        if self.sp_group is None:
            distances = torch.stack([
                diff[part].mean() / previous[part].mean().clamp_min(1e-6)
                for part in parts
            ])
        else:
            stats = torch.stack([value[part].sum() for value in (diff, previous) for part in parts])
            stats = self.sp_group.all_reduce(stats).view(2, 2)
            counts = stats.new_tensor(self.global_probe_counts) * modulated_inp.shape[-1]
            means = stats / counts
            distances = means[0] / means[1].clamp_min(1e-6)
        rel_l1 = distances.amax()
        if self.tp_group is not None:
            rel_l1 = self.tp_group.broadcast(rel_l1)
        rel_l1 = rel_l1.item()
        if not math.isfinite(rel_l1):
            return 0.0, True
        rescaled = 0.0
        for coefficient in coefficients:
            rescaled = rescaled * rel_l1 + coefficient
        if not math.isfinite(rescaled):
            return 0.0, True
        accumulated = self.accumulated_rel_l1_distance + max(0.0, rescaled)
        if accumulated >= teacache_thresh:
            return 0.0, True
        return accumulated, False

    def begin_step(self, hidden, probe, *, force=False):
        boundary = (
            force or self.residual is None or self.step in (0, self.num_steps - 1)
            or not self.skip_start <= self.step < self.skip_end
        )
        compute = self._compute_teacache_decision(
            probe, boundary, self.coefficients, self.params.teacache_thresh,
        )
        if compute:
            self.snapshot = hidden.index_select(0, self.target_rows)
            self.completed_steps.append(self.step)
        else:
            self.skipped_steps.append(self.step)
        return compute

    def record(self, hidden):
        self.snapshot.neg_().add_(hidden.index_select(0, self.target_rows))
        self.residual = self.snapshot
        self.snapshot = None

    def restore(self, hidden):
        targets = hidden.index_select(0, self.target_rows).add_(self.residual)
        return hidden.index_copy_(0, self.target_rows, targets)


_REQUEST = ContextVar("hcu_minimax_h3_teacache_request", default=None)


@contextmanager
def request_scope(batch, server_args):
    if not getattr(batch, "enable_teacache", False):
        yield
        return
    params, coefficients = _resolve_params(batch.teacache_params)
    if params.teacache_thresh == 0:
        yield
        return
    if (
        server_args.enable_breakable_cuda_graph
        or server_args.enable_torch_compile
        or server_args.use_fsdp_inference
    ):
        raise ValueError("MiniMax H3 TeaCache requires eager DiT execution without FSDP")
    if server_args.minimax_h3_adaln_online or server_args.minimax_h3_adaln_cache_path:
        raise ValueError("MiniMax H3 TeaCache requires resident AdaLN projections")

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_SIGMAS_EXTRA_KEY,
    )

    num_steps = len(batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]["video"]) - 1
    attention_config = server_args.attention_backend_config or {}
    sp_group = tp_group = None
    if server_args.num_gpus > 1:
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
            get_sp_world_size,
            get_tp_group,
            get_tp_world_size,
        )

        if get_sp_world_size() > 1:
            sp_group = get_sp_group()
        if get_tp_world_size() > 1:
            tp_group = get_tp_group()
    state = _RequestState(
        batch, params, coefficients, num_steps, int(attention_config.get("dense_steps", 10)),
        sp_group=sp_group, tp_group=tp_group,
    )
    token = _REQUEST.set(state)
    try:
        yield
        logger.info(
            "MiniMax H3 TeaCache request=%s full=%d skipped=%d/%d skipped_steps=%s",
            batch.request_id, len(state.completed_steps), len(state.skipped_steps),
            num_steps, state.skipped_steps,
        )
    finally:
        _REQUEST.reset(token)


def after_forward_kwargs(result, branch, **kwargs):
    state = _REQUEST.get()
    if state is not None:
        if state.target_rows is None:
            row_slice = branch.local_row_slice if state.sp_group is not None else None
            state.set_target_rows(branch.img_target_seq_idx, branch.audio_target_seq_idx, row_slice)
        state.combined_indices = result["block_combined_indices"]


def after_embed(result, model, **kwargs):
    state = _REQUEST.get()
    if state is not None:
        state.embed = result


def around_spectrum_requested(original, model, *, sp_ws):
    state = _REQUEST.get()
    if state is None:
        return original(model, sp_ws=sp_ws)

    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context

    context = get_forward_context()
    if context.forward_batch is not state.batch:
        return original(model, sp_ws=sp_ws)
    if getattr(model.final_layer, "_pdd_heads", None) is not None:
        raise ValueError("MiniMax H3 TeaCache is incompatible with PDD heads")
    backend = model._resolved_attention_backend
    if backend.name not in {"AITER", "FA", "SOL_ATTN", "TORCH_SDPA"}:
        raise ValueError(f"MiniMax H3 TeaCache does not support the {backend.name} attention backend")
    state.step = context.current_timestep
    return True


def around_begin_step(original, model):
    state = _REQUEST.get()
    if state is None or state.embed is None:
        return original(model)

    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _modulate_rmsnorm_scale_shift,
    )

    hidden, t_emb = state.embed
    state.embed = None
    for manager in getattr(model, "layerwise_offload_managers", None) or ():
        if manager.enabled and manager.layers_attr_str == "blocks":
            manager.prefetch_layer(0, non_blocking=False)
            event = manager._prefetch_events.get(0)
            if event is not None:
                torch.get_device_module().current_stream().wait_event(event)
            break
    block = model.blocks[0]
    adaln_input = t_emb
    if model.adaln_t_table is None:
        adaln_input = torch.nn.functional.silu(t_emb).to(torch.bfloat16)
    shift, scale, *_ = block.adaln_proj(adaln_input)
    if state.probe_rows.numel() == 0:
        probe = hidden.new_empty((0, hidden.shape[-1]), dtype=torch.float32)
    else:
        indices = state.combined_indices.index_select(0, state.probe_rows)
        probe = _modulate_rmsnorm_scale_shift(
            hidden.index_select(0, state.probe_rows),
            block.norm1, shift, scale, indices, dtype=hidden.dtype,
        ).float()
    backend = model._resolved_attention_backend.name
    force = backend == "SOL_ATTN" and state.step == state.dense_steps
    return state.begin_step(hidden, probe, force=force)


def around_record(original, model, hidden, *args, **kwargs):
    state = _REQUEST.get()
    if state is None or state.snapshot is None:
        return original(model, hidden, *args, **kwargs)
    state.record(hidden)


def around_predict(original, model, hidden, *args, **kwargs):
    state = _REQUEST.get()
    if state is None or state.residual is None:
        return original(model, hidden, *args, **kwargs)
    return state.restore(hidden)


def register_hooks(registry, hook_type):
    for target, hook, kind in (
        (
            "configs.sample.minimax_h3.MiniMaxH3SamplingParams._validate",
            around_validate, hook_type.AROUND,
        ),
        (
            "runtime.pipelines_core.stages.model_specific_stages.minimax_h3."
            "denoise_loop.MiniMaxH3DenoiseBranch.forward_kwargs",
            after_forward_kwargs, hook_type.AFTER,
        ),
        ("runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._embed", after_embed, hook_type.AFTER),
        (
            "runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_requested",
            around_spectrum_requested, hook_type.AROUND,
        ),
        (
            "runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.begin_spectrum_step",
            around_begin_step, hook_type.AROUND,
        ),
        (
            "runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_record_targets",
            around_record, hook_type.AROUND,
        ),
        (
            "runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_predict_targets",
            around_predict, hook_type.AROUND,
        ),
    ):
        registry.register(f"sglang.multimodal_gen.{target}", hook, kind)
