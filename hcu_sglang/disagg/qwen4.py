# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import logging
import time

import torch
from sglang.srt.disaggregation import decode
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_parallel

from .common import prefill_bootstrap_timeout
from .prefill_drain import drain_mode


logger = logging.getLogger(__name__)


def _cancel_bootstrap_tasks(server):
    for task in tuple(server._background_tasks):
        task.cancel()


async def around_sigterm_watchdog(original, manager):
    try:
        return await original(manager)
    finally:
        server = getattr(manager, "bootstrap_server", None)
        if server is not None and manager.gracefully_exit:
            from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer

            if isinstance(server, CommonKVBootstrapServer) and server.thread.is_alive():
                loop = server._loop
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(_cancel_bootstrap_tasks, server)
                server.close()
                if server.thread.is_alive():
                    logger.error("PD bootstrap thread still alive after close")
                else:
                    logger.info("PD bootstrap thread joined on SIGTERM")


def after_manager_init(result, manager, *args, **kwargs):
    if hasattr(manager, "bootstrap_timeout"):
        manager.bootstrap_timeout = prefill_bootstrap_timeout()
    return result


def after_receiver_created(entry, queue, *args, **kwargs):
    entry.rank_query_start_time = time.monotonic()
    return entry


def around_prefetch(original, queue):
    if envs.SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT.get() <= 0:
        return original(queue)
    now = time.monotonic()
    retry = getattr(queue, "_prefill_rank_query_retry_after", {})
    if not any(deadline > now for deadline in retry.values()):
        return original(queue)


def resolve_pending(original, queue):
    if envs.SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT.get() <= 0:
        return original(queue)
    from .decode import consume_prefill_rank_query

    now = time.monotonic()
    timeout = prefill_bootstrap_timeout()
    groups = {}
    for entry in queue._reqs_awaiting_prefill_dp_rank():
        receiver = entry.kv_receiver
        req = entry.req
        if receiver is None or receiver.conclude_state == KVPoll.Failed:
            entry.awaiting_prefill_dp_rank = False
        elif now - entry.rank_query_start_time >= timeout:
            entry.awaiting_prefill_dp_rank = False
            message = (
                f"Timed out resolving prefill DP rank after {timeout}s: "
                f"rid={req.rid}, bootstrap_room={req.bootstrap_room}, "
                f"bootstrap_addr={decode._bootstrap_addr(req)}"
            )
            receiver.kv_mgr.record_failure(req.bootstrap_room, message)
            receiver.kv_mgr.update_status(req.bootstrap_room, KVPoll.Failed)
            receiver.conclude_state = KVPoll.Failed
            receiver.ensure_abort_notified()
        else:
            groups.setdefault(decode._bootstrap_addr(req), []).append(entry)

    if not hasattr(queue, "_prefill_rank_query_retry_after"):
        queue._prefill_rank_query_retry_after = {}
    retry = queue._prefill_rank_query_retry_after
    for addr in retry.keys() - groups.keys():
        del retry[addr]
    queries = queue._prefill_dp_rank_queries
    for addr in queries.keys() - groups.keys():
        queries.pop(addr)[1].cancel()

    for addr, entries in queue._ensure_prefill_info(groups).items():
        unresolved = []
        for entry in entries:
            rank = queue._resolve_prefill_dp_rank(entry.req)
            if rank is None:
                unresolved.append(entry)
            else:
                queue._init_receiver(entry, rank)
        if not unresolved:
            if addr in queries:
                queries.pop(addr)[1].cancel()
            continue
        rooms = [entry.req.bootstrap_room for entry in unresolved]
        mapping = consume_prefill_rank_query(queue, addr, rooms, now)
        for entry, room in zip(unresolved, rooms):
            rank = mapping.get(str(room))
            if rank is not None:
                queue._init_receiver(entry, int(rank))


def before_prefill_admission(scheduler, *args, **kwargs):
    if (get_disagg().disaggregation_mode != "prefill" or not scheduler.enable_overlap
            or not scheduler.last_batch or not getattr(scheduler, "result_queue", None)):
        return
    mode = drain_mode()
    if mode == "off":
        return
    poll = (mode == "wait" and scheduler.disagg_prefill_transfer_queue
            and scheduler._is_transfer_wait_polling_enabled())
    if mode == "ready" or poll:
        if not hasattr(scheduler, "_hcu_completion_status"):
            scheduler._hcu_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        result = scheduler.result_queue[0][1]
        if mode == "ready":
            if not scheduler.is_disagg_prefill_batch_result_ready(
                result, scheduler._hcu_completion_status
            ):
                return
        else:
            while (scheduler.disagg_prefill_transfer_queue and not scheduler.gracefully_exit
                   and not scheduler.is_disagg_prefill_batch_result_ready(
                       result, scheduler._hcu_completion_status
                   )):
                scheduler.process_disagg_prefill_transfer_queue()
                scheduler._yield_gil_if_needed()
    scheduler.process_batch_result(*scheduler.result_queue.popleft())
    scheduler.process_disagg_prefill_transfer_queue()
    scheduler.last_batch = None


def before_prefill_forward(scheduler, *args, **kwargs):
    if (get_disagg().disaggregation_mode != "prefill"
            or not scheduler.disagg_prefill_transfer_queue
            or scheduler.dp_tp_group.world_size != 1
            or get_parallel().attn_cp_size != 1 or get_parallel().pp_size != 1
            or drain_mode() != "wait"):
        return
    timeout_ms = envs.SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS.get()
    if timeout_ms <= 0:
        return
    queue = scheduler.disagg_prefill_transfer_queue
    rooms = {req.bootstrap_room for req in queue if not req.pending_bootstrap}
    new_rooms = rooms - getattr(scheduler, "_hcu_polled_rooms", set())
    scheduler._hcu_polled_rooms = rooms
    if not new_rooms:
        return
    start = time.monotonic()
    deadline = start + timeout_ms / 1000
    pending = len(queue)
    while not scheduler.gracefully_exit and time.monotonic() < deadline:
        scheduler.process_disagg_prefill_transfer_queue()
        if not any(req.bootstrap_room in new_rooms for req in queue):
            break
        scheduler._yield_gil_if_needed()
    if not getattr(scheduler, "_hcu_final_poll_logged", False):
        scheduler._hcu_final_poll_logged = True
        logger.info("Prefill KV poll before forward: pending=%d remaining=%d elapsed_ms=%.2f",
                    pending, len(scheduler.disagg_prefill_transfer_queue),
                    (time.monotonic() - start) * 1000)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from .decode import around_init_receiver
    from .prefill_pairing import around_negotiate
    from .transport_common import CommonKVSenderMethods

    register = HookRegistry.register
    conn = "sglang.srt.disaggregation.common.conn."
    queue = "sglang.srt.disaggregation.decode.DecodePreallocQueue."
    register("sglang.srt.managers.tokenizer_manager.TokenizerManager.sigterm_watchdog",
             around_sigterm_watchdog, HookType.AROUND)
    register(conn + "CommonKVManager.__init__", after_manager_init, HookType.AFTER)
    register(conn + "CommonKVSender._register_prefill_dp_rank",
             CommonKVSenderMethods._register_prefill_dp_rank, HookType.REPLACE)
    register(queue + "_create_receiver_and_enqueue", after_receiver_created, HookType.AFTER)
    register(queue + "_init_receiver", around_init_receiver, HookType.AROUND)
    register(queue + "prefetch_prefill_dp_rank_queries", around_prefetch, HookType.AROUND)
    register(queue + "_resolve_pending_reqs", resolve_pending, HookType.AROUND)
    register("sglang.srt.managers.prefill_delayer.PrefillDelayer._negotiate_should_allow_prefill_pure",
             around_negotiate, HookType.AROUND)
    if envs.SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS.get() > 0:
        register("sglang.srt.managers.scheduler.Scheduler.run_batch",
                 before_prefill_forward, HookType.BEFORE)
    register("sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill", before_prefill_admission, HookType.BEFORE)
