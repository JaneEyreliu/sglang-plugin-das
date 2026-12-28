from __future__ import annotations

from sglang.srt.runtime_context import get_disagg, get_memory, get_schedule, get_spec
from hcu_sglang.hisparse.config import is_v41


def coordinator_of(runner):
    coordinator = getattr(runner, "hisparse_coordinator", None)
    return coordinator if getattr(coordinator, "is_dsv41", False) else None


def around_build_allocator(original, configurator, **kwargs):
    if not get_memory().enable_hisparse or not is_v41(configurator.model_config):
        return original(configurator, **kwargs)
    pool = kwargs["token_to_kv_pool"]
    low_ratio = any(r in (1, 2) for r in getattr(pool, "sources_by_ratio", {}))
    draft = configurator.is_draft_worker and configurator.spec_algorithm.is_dspark()
    if not (low_ratio or draft):
        return original(configurator, **kwargs)
    if kwargs["token_to_kv_pool_allocator"] is not None:
        return original(configurator, **kwargs)
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from hcu_sglang.hisparse.allocator import DeepSeekV41HiSparseTokenToKVPoolAllocator

    sizes = kwargs["sizes"]
    common = dict(
        page_size=get_schedule().page_size, dtype=configurator.kv_cache_dtype,
        device=configurator.device, kvcache=pool,
        need_sort=get_disagg().disaggregation_mode in ("decode", "prefill"),
    )
    if pool.needs_paged_swa_allocator:
        logical = SWATokenToKVPoolAllocator(
            sizes.full_max_total_num_tokens, sizes.swa_max_total_num_tokens,
            req_to_token_pool=kwargs["req_to_token_pool"], **common,
        )
    else:
        logical = PagedTokenToKVPoolAllocator(sizes.full_max_total_num_tokens, **common)
    return logical if draft else DeepSeekV41HiSparseTokenToKVPoolAllocator(logical)


def around_init_coordinator(original, runner):
    if not get_memory().enable_hisparse:
        return original(runner)
    if not is_v41(runner.model_config):
        return original(runner)
    if runner.is_draft_worker and runner.spec_algorithm.is_dspark():
        runner.enable_hisparse = False
        runner.hisparse_coordinator = None
        return
    from sglang.srt.layers.dp_attention import get_dp_tp_group
    from sglang.srt.mem_cache.sparsity import parse_hisparse_config
    from hcu_sglang.hisparse.coordinator import DeepSeekV41HiSparseCoordinator

    cfg = parse_hisparse_config()
    runner.hisparse_coordinator = DeepSeekV41HiSparseCoordinator(
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        top_k=runner.model_config.hf_text_config.index_topk,
        device_buffer_size=cfg.device_buffer_size,
        device=runner.device,
        tp_group=get_dp_tp_group().cpu_group,
        host_to_device_ratio=cfg.host_to_device_ratio,
        swap_in_block_size=cfg.swap_in_block_size,
        num_draft_tokens=get_spec().speculative_num_draft_tokens if runner.spec_algorithm.is_dspark() else 0,
    )


def around_prepare_eager(original, runner, forward_batch):
    real_bs = forward_batch.batch_size
    result = original(runner, forward_batch)
    coordinator = coordinator_of(runner)
    if coordinator is not None:
        coordinator.num_real_reqs.fill_(real_bs)
    return result


def around_forward_raw(original, runner, forward_batch, *args, **kwargs):
    coordinator = coordinator_of(runner)
    if coordinator is None:
        return original(runner, forward_batch, *args, **kwargs)
    mode = forward_batch.forward_mode
    if mode.is_decode() or mode.is_target_verify() or mode.is_idle():
        forward_batch.hisparse_coordinator = coordinator
        coordinator.wait_for_pending_backup()
        coordinator.num_real_reqs.fill_(forward_batch.batch_size)
    return original(runner, forward_batch, *args, **kwargs)


def around_capture_prepare(original, graph_runner, *args, **kwargs):
    result = original(graph_runner, *args, **kwargs)
    coordinator = coordinator_of(graph_runner.model_runner)
    if coordinator is not None:
        coordinator.num_real_reqs.zero_()
    return result
