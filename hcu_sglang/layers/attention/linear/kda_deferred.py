from __future__ import annotations

import torch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_spec


def initialize_pool(
    pool,
    *,
    speculative_num_draft_tokens=None,
    speculative_eagle_topk=None,
):
    if not (
        pool.use_hcu_kda_replayssm
        and envs.SGLANG_KDA_REPLAYSSM_DEFER_COMMIT.get()
        and envs.SGLANG_KDA_USE_TILELANG_VERIFY.get()
        and not get_spec().speculative_adaptive
        and speculative_eagle_topk in (None, 1)
        and speculative_num_draft_tokens is not None
        and 2 <= speculative_num_draft_tokens <= 8
    ):
        return
    from hcu_sglang.layers.attention.linear.kda_kernels.kda_tilelang_verify import (
        _HAS_TILELANG,
    )

    if not _HAS_TILELANG:
        return
    state = pool.mamba_cache
    slots = state.temporal.shape[1]
    if (
        state.replayssm_rawv.shape[1] != slots
        or state.replayssm_rawv.shape[-2] != speculative_num_draft_tokens
    ):
        return
    pool.replayssm_pending = torch.zeros(
        (slots,), dtype=torch.int32, device=state.temporal.device
    )
    pool._replayssm_pending_resets = []


def reset_pending(pool):
    resets = pool._replayssm_pending_resets
    if not resets:
        return
    stream = torch.cuda.current_stream()
    for slots in resets:
        slots.record_stream(stream)
    pool.replayssm_pending[torch.cat(resets)] = 0
    resets.clear()


def flush_pending(pool, slots):
    from hcu_sglang.layers.attention.linear.kda_kernels.kda_replayssm_spec_decode import (
        commit_kda_replayssm_spec_all_layers,
    )

    state = pool.mamba_cache
    safe_slots = slots.clamp_min(0)
    commit_kda_replayssm_spec_all_layers(
        checkpoint_state=state.temporal,
        rawv_cache=state.replayssm_rawv,
        rawk_cache=state.replayssm_rawk,
        g_cache=state.replayssm_g,
        beta_cache=state.replayssm_beta,
        ssm_state_indices=slots,
        accept_lens=pool.replayssm_pending[safe_slots],
    )
    pool.replayssm_pending[safe_slots] = 0


def after_init_mamba_pool(result, req_pool, *args, **kwargs):
    pool = req_pool.mamba_pool
    if (
        not getattr(pool, "use_hcu_kda_replayssm", False)
        or getattr(req_pool, "enable_mamba_extra_buffer", False)
        or getattr(req_pool, "enable_mamba_extra_buffer_lazy", False)
        or kwargs.get("enable_mamba_extra_buffer")
        or pool.replayssm_request_ring
    ):
        return result
    initialize_pool(
        pool,
        speculative_num_draft_tokens=kwargs.get("speculative_num_draft_tokens"),
        speculative_eagle_topk=kwargs.get("speculative_eagle_topk"),
    )
    if getattr(pool, "replayssm_pending", None) is not None:
        req_pool.mamba_allocator._hcu_pending_resets = pool._replayssm_pending_resets
    return result


def after_alloc(slots, allocator, need_size):
    resets = getattr(allocator, "_hcu_pending_resets", None)
    if slots is not None and resets is not None:
        resets.append(slots)
    return slots


def around_forward_raw(original, runner, forward_batch, *args, **kwargs):
    req_pool = runner.req_to_token_pool
    pool = getattr(req_pool, "mamba_pool", None)
    if (
        not runner.is_draft_worker
        and getattr(pool, "replayssm_pending", None) is not None
    ):
        reset_pending(pool)
        mode = forward_batch.forward_mode
        req_indices = forward_batch.req_pool_indices
        if (not mode.is_target_verify() and not mode.is_idle()) and req_indices.numel():
            slots = runner.runner_ids.state_ids(req_pool.state_sub_pool).ids(
                req_pool.get_mamba_indices(req_indices)
            )
            flush_pending(pool, slots)
    return original(runner, forward_batch, *args, **kwargs)


def around_copy(original, pool, src_indices, dst_indices):
    pending = getattr(pool, "replayssm_pending", None)
    if pending is not None:
        reset_pending(pool)
        flush_pending(pool, src_indices)
        pending[dst_indices] = 0
    return original(pool, src_indices, dst_indices)


def around_get_cpu_copy(original, pool, indices):
    if getattr(pool, "replayssm_pending", None) is not None:
        torch.cuda.synchronize(pool.replayssm_pending.device)
        reset_pending(pool)
        flush_pending(pool, indices)
    return original(pool, indices)


def around_load_cpu_copy(original, pool, mamba_cache_cpu, indices):
    pending = getattr(pool, "replayssm_pending", None)
    if pending is not None:
        reset_pending(pool)
        pending[indices] = 0
    return original(pool, mamba_cache_cpu, indices)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool._init_mamba_pool",
        after_init_mamba_pool,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.allocator.mamba.MambaSlotAllocator._do_alloc",
        after_alloc,
        HookType.AFTER,
    )
    for target, hook in (
        ("sglang.srt.mem_cache.memory_pool.MambaPool.copy_from", around_copy),
        (
            "sglang.srt.mem_cache.memory_pool.MambaPool.get_cpu_copy",
            around_get_cpu_copy,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MambaPool.load_cpu_copy",
            around_load_cpu_copy,
        ),
        (
            "sglang.srt.model_executor.model_runner.ModelRunner._forward_raw",
            around_forward_raw,
        ),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
