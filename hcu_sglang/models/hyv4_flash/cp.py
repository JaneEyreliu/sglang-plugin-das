from types import SimpleNamespace


def validate_profile(cfg):
    if not (
        cfg.cp_strategy == "interleave"
        and cfg.tp_size == cfg.attn_cp_size == cfg.ep_size == 8
        and cfg.moe_a2a_backend == "deepep"
        and cfg.moe_dense_tp_size in (1, 8)
        and cfg.deepep_mode == "normal"
        and cfg.attn_dp_size == cfg.dp_size == cfg.pp_size == cfg.dcp_size == 1
        and cfg.speculative_algorithm is None
        and cfg.disaggregation_mode in ("null", "prefill")
        and cfg.language_model_only
        and not cfg.enable_dsa_cache_layer_split
    ):
        raise ValueError("HY4-Flash CP requires text-only interleave TP8/CP8/EP8, DeepEP normal, dense TP1 or TP8, without MTP, DP, PP, DCP or cache sharding; PD is supported as prefill only")


def active(batch):
    if batch is None:
        return False
    from sglang.srt.layers.cp.utils import is_cp_active
    return is_cp_active(batch)


def gather(x, batch):
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
    return cp_materialize_global_token_order(x, batch)


def shard(x, batch):
    from sglang.srt.layers.cp.utils import cp_shard_hidden_states
    return cp_shard_hidden_states(x, batch)


def full_indexer_metadata(batch, metadata):
    from dataclasses import replace
    import torch
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.cp.utils import get_cp_strategy
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool
    table = get_req_to_token_pool().req_to_token[batch.req_pool_indices]
    attn_metadata = metadata.attn_metadata
    if metadata.topk_transform_method == TopkTransformMethod.RAGGED:
        row_to_batch = torch.repeat_interleave(
            torch.arange(batch.batch_size, device=batch.extend_seq_lens.device),
            batch.extend_seq_lens.to(torch.int64),
        )
        local_rows = get_cp_strategy().shard_local_tokens(row_to_batch)
        attn_metadata = replace(
            attn_metadata,
            topk_indices_offset=expand_ragged_offsets(
                attn_metadata.topk_indices_offset,
                row_to_batch, local_rows, batch.batch_size,
            ),
        )
    return SimpleNamespace(
        attn_metadata=attn_metadata,
        topk_transform_method=metadata.topk_transform_method,
        get_page_table_1=lambda:table,
        get_page_table_64=lambda:table[:,::64] // 64,
        get_seqlens_expanded=lambda:batch.positions + 1,
    )


def expand_ragged_offsets(offsets, full_rows, local_rows, batch_size):
    if offsets.numel() != local_rows.numel():
        raise ValueError("HY4-Flash CP ragged offsets do not match local query rows")
    per_request = offsets.new_zeros(batch_size)
    per_request.scatter_(0, local_rows, offsets)
    return per_request[full_rows]


def run_indexer(fn, x, q_lora, positions, batch, layer_id, return_indices):
    full_x = gather(x, batch)
    full_q = gather(q_lora, batch)
    previous = getattr(batch, "hy4f_cp_full_indexer", False)
    batch.hy4f_cp_full_indexer = True
    try:
        indices = fn(full_x, full_q, batch.positions, batch, layer_id, return_indices)
    finally:
        batch.hy4f_cp_full_indexer = previous
    return shard(indices, batch)


def cp_local_enabled(batch) -> bool:
    import os
    if os.environ.get("HCU_HY4_FLASH_CP_LOCAL_INDEXER", "1") == "0":
        return False
    if not active(batch):
        return False
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    cp_meta = getattr(batch, "attn_cp_metadata", None)
    return isinstance(cp_meta, InterleaveContextParallelMetadata)


def local_indexer_context(batch, metadata, local_padded: int):
    """Build and cache per-step local CP indexer metadata (zero AllGather).

    Returns a SimpleNamespace with:
      - local_logical: int valid local token count on this CP rank
      - local_padded: int padded local tensor length (matching x.shape[0])
      - total_tokens: int global token count
      - pages_64: [B, NP] int32 64-token page table
      - positions_local: [local_logical] int64 logical token positions
      - row_to_batch_local: [local_logical] int64 owning batch index
      - offsets_local: Optional[[local_logical] int64] ragged offsets
      - ext_local_cpu: List[int] per-request local row counts (aligned with seq_lens_cpu)
      - seq_lens_cpu: Optional[Tensor/List] per-request total sequence lengths
    """
    cache = getattr(batch, "hy4f_layouts", None)
    key = ("cp_local_ctx", id(metadata.attn_metadata), local_padded)
    if cache is not None and key in cache:
        return cache[key]

    import torch
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.cp.utils import get_cp_strategy
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool

    strategy = get_cp_strategy()
    cp_meta = batch.attn_cp_metadata
    cp_size = int(strategy.cp_size)
    cp_rank = int(strategy.cp_rank)
    total_tokens = int(cp_meta.total_seq_lens)
    logical_lens = cp_meta.per_rank_logical_token or cp_meta.per_rank_actual_token
    local_logical = int(logical_lens[cp_rank])

    table = get_req_to_token_pool().req_to_token[batch.req_pool_indices]
    pages_64 = table[:, ::64] // 64
    device = batch.seq_lens.device

    # Extract local logical positions
    raw_pos = batch.positions
    if raw_pos.shape[0] == total_tokens:
        positions_local = strategy.shard_local_tokens(raw_pos).to(torch.int64).contiguous()
    else:
        positions_local = raw_pos[:local_logical].to(torch.int64).contiguous()

    # Compute exact per-request local row counts via prefix-sum modular arithmetic:
    # count of t in [start, end) with t % cp_size == cp_rank
    ext_cpu_raw = getattr(batch, "extend_seq_lens_cpu", None)
    if ext_cpu_raw is not None:
        ext_global = [int(v) for v in ext_cpu_raw]
    else:
        ext_global = [int(v) for v in batch.extend_seq_lens.tolist()]
    if ext_global and sum(ext_global) < total_tokens:
        ext_global[-1] += total_tokens - sum(ext_global)

    ext_local_cpu = []
    start = 0
    for n in ext_global:
        end = start + n
        cnt = ((end - 1 - cp_rank) // cp_size) - ((start - 1 - cp_rank) // cp_size)
        ext_local_cpu.append(max(cnt, 0))
        start = end

    # Build row_to_batch_local matching ext_local_cpu (exact same result as shard_local_tokens(full_row_to_batch))
    ext_local_t = torch.tensor(ext_local_cpu, dtype=torch.int64, device=device)
    row_to_batch_local = torch.repeat_interleave(
        torch.arange(len(ext_local_cpu), dtype=torch.int64, device=device),
        ext_local_t,
        output_size=local_logical,
    ).contiguous()

    # Local ragged offsets (already sharded on attn_metadata.topk_indices_offset!)
    offsets_local = None
    if metadata.topk_transform_method == TopkTransformMethod.RAGGED:
        raw_off = metadata.attn_metadata.topk_indices_offset
        if raw_off is not None:
            offsets_local = raw_off[:local_logical].to(torch.int64).contiguous()

    ctx = SimpleNamespace(
        local_logical=local_logical,
        local_padded=local_padded,
        total_tokens=total_tokens,
        pages_64=pages_64,
        positions_local=positions_local,
        row_to_batch_local=row_to_batch_local,
        offsets_local=offsets_local,
        ext_local_cpu=ext_local_cpu,
        seq_lens_cpu=batch.seq_lens_cpu,
    )
    if cache is not None:
        cache[key] = ctx
    return ctx
