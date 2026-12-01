from functools import partial

import torch

from hcu_sglang.utils.detection import is_hcu
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel


def prepare_layer_split_forward(forward_batch, first_layer_id):
    if not is_hcu() or not get_parallel().enable_dsa_cache_layer_split:
        return None

    from hcu_sglang.mem_cache.dsa_cache_layer_split import (
        LayerSplitDSATokenToKVPool,
        build_main_kv_page_plan,
    )
    from sglang.srt.layers.attention.dsa.utils import (
        dsa_use_prefill_cp,
        is_in_breakable_cuda_graph,
        is_in_tc_piecewise_cuda_graph,
    )

    pool = get_token_to_kv_pool()
    pool = getattr(pool, "full_kv_pool", pool)
    if not isinstance(pool, LayerSplitDSATokenToKVPool):
        return None

    page_plan = None
    if (
        not pool.shares_layer_split_scratch
        and dsa_use_prefill_cp(forward_batch)
        and forward_batch.forward_mode.is_extend_without_speculative()
        and forward_batch.spec_info is None
        and not forward_batch.can_run_tbo
        and forward_batch.tbo_parent_token_range is None
        and forward_batch.extend_prefix_lens_cpu is not None
        and forward_batch.req_pool_indices is not None
        and forward_batch.out_cache_loc is not None
        and not is_in_breakable_cuda_graph()
        and not is_in_tc_piecewise_cuda_graph()
        and not torch.cuda.is_current_stream_capturing()
    ):
        page_plan = build_main_kv_page_plan(
            req_to_token=get_req_to_token_pool().req_to_token,
            req_pool_indices=forward_batch.req_pool_indices,
            prefix_lens=forward_batch.extend_prefix_lens_cpu,
            current_locs=forward_batch.out_cache_loc,
            page_size=pool.page_size,
        )
    pool.configure_main_kv_page_plan(page_plan, forward_batch)
    if page_plan is None:
        return None

    prefetch = partial(
        pool.prefetch_layer_buffers,
        has_history=page_plan.history_page_ids.numel() > 0,
        default_sync=False,
    )
    prefetch(first_layer_id)
    return prefetch
