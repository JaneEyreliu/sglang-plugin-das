# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ActiveRanksOutput,
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_serving


def route_decode_requests(manager, obj):
    parallel = get_parallel()
    if (
        get_disagg().disaggregation_mode != "decode"
        or parallel.load_balance_method != "total_requests"
        or parallel.num_dp_ranks < 2
        or get_serving().tokenizer_worker_num != 1
        or get_exec().moe.elastic_ep_backend is not None
        or not envs.SGLANG_HCU_PD_BALANCE.get()
    ):
        return

    if isinstance(obj, ActiveRanksOutput):
        manager.hcu_pd_rank_status = tuple(obj.status)
        return
    if isinstance(obj, TokenizedGenerateReqInput):
        requests = (obj,)
    elif isinstance(obj, BatchTokenizedGenerateReqInput):
        requests = obj
    else:
        return

    n = parallel.num_dp_ranks
    status = getattr(manager, "hcu_pd_rank_status", None)
    ranks = [i for i in range(n) if status is None or (i < len(status) and status[i])]
    if not ranks:
        return

    counts = [0] * n
    for state in manager.rid_to_state.values():
        if state.dispatched and not state.finished:
            rank = getattr(state, "hcu_dispatched_rank", None)
            if rank is not None:
                counts[rank] += 1

    cursor = getattr(manager, "hcu_pd_rank_cursor", 0)
    for request in requests:
        if is_health_check_generate_req(request):
            continue
        state = manager.rid_to_state.get(request.rid)
        if state is None:
            continue
        rank = request.routed_dp_rank
        if rank is None:
            rank = min(ranks, key=lambda i: (counts[i], (i - cursor) % n))
            request.routed_dp_rank = rank
            cursor = (rank + 1) % n
        if 0 <= rank < n:
            state.hcu_dispatched_rank = rank
            counts[rank] += 1
    manager.hcu_pd_rank_cursor = cursor


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.managers.tokenizer_manager.TokenizerManager._dispatch_to_scheduler",
        route_decode_requests,
        HookType.BEFORE,
    )
