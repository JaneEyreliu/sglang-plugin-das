from contextlib import nullcontext
from contextvars import ContextVar
import logging

import torch

from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)
_ring_scope = ContextVar("qwen4_qsa_ring_size", default=0)


def pending_ring_size(compress_ratio, rows):
    return 1 << (int(compress_ratio) + max(int(rows or 1), 1) - 2).bit_length()


def after_pool_init(result, pool, **kwargs):
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.mem_cache.memory_pool import GB
    from sglang.srt.runtime_context import get_disagg, max_speculative_num_draft_tokens

    ratio = pool.qsa_compress_ratio
    if get_disagg().disaggregation_mode != "null":
        return
    rows = max_speculative_num_draft_tokens()
    if not rows or rows <= 1:
        return
    ring = pending_ring_size(ratio, rows)
    if ring <= ratio:
        return
    slots = pool.qsa_num_request_slots * ring
    allocation_pool = pool.full_kv_pool
    with (
        allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
        (
            torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
            if allocation_pool.enable_custom_mem_pool
            else nullcontext()
        ),
    ):
        pool.qsa_key_state_buffer_pool = [
            buf.new_zeros((slots, *buf.shape[1:]))
            for buf in pool.qsa_key_state_buffer_pool
        ]
        pool.qsa_rope_position_buffer = pool.qsa_rope_position_buffer.new_zeros((slots, 3))
    pool.qsa_ring_size = ring
    pool.mem_usage = sum(pool.get_kv_size_bytes()) / GB
    logger.info("Qwen4 QSA MTP pending ring: ratio=%s rows=%s ring=%s", ratio, rows, ring)


def after_pending_buf_infos(result, pool):
    ring = getattr(pool, "qsa_ring_size", 0)
    if ring and pool.full_attention_layer_id_mapping:
        return pool._get_paged_state_buf_infos(
            [*pool.qsa_key_state_buffer_pool, pool.qsa_rope_position_buffer], ring
        )
    return result


def _scoped(original, receiver, argument, pool, *args, **kwargs):
    ring = getattr(pool, "qsa_ring_size", 0)
    if not ring:
        return original(receiver, argument, *args, **kwargs)
    token = _ring_scope.set(ring)
    try:
        return original(receiver, argument, *args, **kwargs)
    finally:
        _ring_scope.reset(token)


def around_metadata(original, backend, forward_batch):
    return _scoped(original, backend, forward_batch, backend.token_to_kv_pool)


def around_replay_metadata(original, backend, metadata, req_pool_indices):
    return _scoped(
        original, backend, metadata, metadata.token_to_kv_pool, req_pool_indices
    )


def around_indexer_ring(original, indexer, metadata, *args, **kwargs):
    return _scoped(
        original, indexer, metadata, getattr(metadata, "token_to_kv_pool", None),
        *args, **kwargs,
    )


def pending_slots_provider(original, *, token_to_batch_idx, req_pool_indices,
                           sequence_lengths, logical_positions, compress_ratio, is_extend):
    ring = _ring_scope.get()
    if not ring:
        return original(
            token_to_batch_idx=token_to_batch_idx, req_pool_indices=req_pool_indices,
            sequence_lengths=sequence_lengths, logical_positions=logical_positions,
            compress_ratio=compress_ratio, is_extend=is_extend,
        )
    rows = token_to_batch_idx.long()[: logical_positions.numel()]
    requests = req_pool_indices.long()[rows]
    positions = logical_positions.long()
    slots = requests * ring + positions % ring
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        slots = torch.where(pending, slots, positions % ring)
    return slots


def around_group_slots(original, *, req_pool_indices, group_end_positions,
                       sequence_ids, compress_ratio):
    ring = _ring_scope.get()
    if not ring:
        return original(
            req_pool_indices=req_pool_indices, group_end_positions=group_end_positions,
            sequence_ids=sequence_ids, compress_ratio=compress_ratio,
        )
    requests = req_pool_indices.long()[sequence_ids]
    offsets = torch.arange(
        compress_ratio - 1, -1, -1, device=group_end_positions.device, dtype=torch.long
    )
    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)
    return requests[:, None] * ring + positions % ring


def around_require_chain(original, backend, forward_mode, spec_info):
    pool = backend.token_to_kv_pool
    if pool is None:
        pool = getattr(backend.runner, "token_to_kv_pool", None)
    ring = getattr(pool, "qsa_ring_size", 0)
    if not ring or forward_mode is None:
        return original(backend, forward_mode, spec_info)
    if forward_mode.is_target_verify():
        if int(getattr(spec_info, "topk", 1) or 1) != 1:
            raise NotImplementedError(
                "Qwen QSA target verification supports only speculative_eagle_topk=1"
            )
        rows = int(getattr(spec_info, "draft_token_num", 0) or 0)
    elif forward_mode.is_draft_extend_v2():
        rows = int(getattr(spec_info, "num_tokens_per_req", 0) or 0)
    else:
        return original(backend, forward_mode, spec_info)
    if backend.compress_ratio + rows - 1 > ring:
        raise NotImplementedError(
            f"Qwen QSA {forward_mode.name} of {rows} rows per request exceeds its "
            f"pending index-key ring of {ring} slots"
        )


def around_launch_graph(original, *, pool, **kwargs):
    if getattr(pool, "qsa_ring_size", 0):
        from hcu_sglang.models.qwen import qsa_mtp_graph

        return qsa_mtp_graph.launch_graph_metadata(pool=pool, **kwargs)
    return original(pool=pool, **kwargs)


def around_prepare_draft_graph(original, metadata, req_to_token, pool):
    if getattr(pool, "qsa_ring_size", 0):
        from hcu_sglang.models.qwen import qsa_mtp_graph

        return qsa_mtp_graph.prepare_draft_graph_metadata(metadata, req_to_token, pool)
    return original(metadata, req_to_token, pool)


def around_launch_draft_graph(original, args, *rest, **kwargs):
    if len(args) == 7:
        from hcu_sglang.models.qwen import qsa_mtp_graph

        return qsa_mtp_graph.launch_draft_graph_metadata(args, *rest, **kwargs)
    return original(args, *rest, **kwargs)


def register_hooks():
    from sglang.srt.mem_cache import qsa_kv_pool
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not is_hcu() or hasattr(qsa_kv_pool, "qsa_pending_ring_size"):
        return
    root = "sglang.srt.layers.attention."
    pool = "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool"
    backend = root + "qwen_sparse_attn_backend.QwenSparseAttnBackend"
    indexer = root + "qsa.qsa_indexer.QSAIndexer"
    graph = root + "qsa.graph_metadata"
    for target, hook, kind in (
        (pool + ".__init__", after_pool_init, HookType.AFTER),
        (pool + ".get_qsa_pending_state_buf_infos", after_pending_buf_infos, HookType.AFTER),
        (backend + "._metadata_from_forward_batch", around_metadata, HookType.AROUND),
        (backend + "._update_qsa_cuda_graph_metadata", around_replay_metadata, HookType.AROUND),
        (backend + "._require_chain_speculation", around_require_chain, HookType.AROUND),
        (indexer + "._pending_ring_slots", around_indexer_ring, HookType.AROUND),
        (indexer + "._group_ring_slots", around_indexer_ring, HookType.AROUND),
        (root + "qsa.metadata.build_group_ring_slots", around_group_slots, HookType.AROUND),
        (graph + ".launch_graph_metadata", around_launch_graph, HookType.AROUND),
        (graph + ".prepare_draft_graph_metadata", around_prepare_draft_graph, HookType.AROUND),
        (graph + ".launch_draft_graph_metadata", around_launch_draft_graph, HookType.AROUND),
    ):
        HookRegistry.register(target, hook, kind)
