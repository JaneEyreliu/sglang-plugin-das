# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial

logger = logging.getLogger(__name__)
_allocation = ContextVar("hcu_pd_allocation", default=None)
_PP_COMMIT = -1


def _groups(scheduler):
    return scheduler.attn_tp_cpu_group, scheduler.attn_cp_cpu_group


def _active(groups):
    return [g for g in groups if g is not None and g.size() > 1]


def all_reduce_cpu_flags(flags, groups, *, maximum=False):
    active = _active(groups)
    if not flags or not active:
        return flags
    from sglang.srt.disaggregation.utils import all_reduce_flags
    from torch.distributed import ReduceOp

    op = ReduceOp.MAX if maximum else ReduceOp.MIN
    for group in active:
        flags = all_reduce_flags(flags, group, op)
    return flags


def _key(item):
    req = getattr(item, "req", item)
    return req.rid, req.bootstrap_room


def consensus_align_queue_items(items, groups):
    items = list(items)
    active = _active(groups)
    if not active:
        return items
    import torch
    import torch.distributed as dist

    keys = [_key(item) for item in items]
    digest = hashlib.blake2b(repr(keys).encode(), digest_size=8).digest()
    sig = int.from_bytes(digest, "little") >> 1
    header = torch.tensor(
        [len(keys), -len(keys), sig, -sig], dtype=torch.int64, device="cpu"
    )
    for group in active:
        dist.all_reduce(header, op=dist.ReduceOp.MAX, group=group)
    high, low, hi_sig, lo_sig = header.tolist()
    if high == -low and hi_sig == -lo_sig:
        return items
    common = keys
    for group in active:
        gathered = [None] * group.size()
        dist.all_gather_object(gathered, common, group=group)
        shared = set(gathered[0]).intersection(*gathered[1:])
        common = [key for key in gathered[0] if key in shared]
    by_key = dict(zip(keys, items))
    return [by_key[key] for key in common]


def _align(queue, groups):
    ordered = consensus_align_queue_items(queue.items(), groups)
    complete = all_reduce_cpu_flags([int(len(ordered) == len(queue))], groups)[0]
    if complete and ordered:
        queue.reorder(ordered)
    return complete


def _reserve(queue, req):
    from sglang.srt.disaggregation.prefill import maybe_release_metadata_buffer

    new = req.metadata_buffer_index < 0
    try:
        reserved = queue.ensure_metadata_buffer(req)
    except Exception:
        logger.exception("PD metadata reservation failed for %s", req.rid)
        reserved = False
    if all_reduce_cpu_flags([int(reserved)], _groups(queue.scheduler))[0]:
        return True
    if new and req.metadata_buffer_index >= 0:
        maybe_release_metadata_buffer(req, queue.req_to_metadata_buffer_idx_allocator)
    return False


def _prefix(queue, req):
    manager = queue.kv_manager
    prefixes = getattr(manager, "req_to_decode_prefix_len", None)
    if prefixes is None:
        return
    prefix = prefixes.get(req.bootstrap_room, 0)
    peers = getattr(manager, "transfer_infos", {}).get(req.bootstrap_room, {})
    dummy = getattr(manager, "is_dummy_cp_rank", False) or (
        peers and all(peer.is_dummy for peer in peers.values())
    )
    high, low = all_reduce_cpu_flags(
        [-1 if dummy else prefix, -(2**31 - 1) if dummy else -prefix],
        _groups(queue.scheduler),
        maximum=True,
    )
    if high == -1:
        high = low = 0
    if high != -low or not 0 <= high <= len(req.origin_input_ids):
        raise ValueError(f"Inconsistent decode prefix for {req.rid}")
    if dummy:
        manager.req_to_decode_prefix_len[req.bootstrap_room] = high
    return high


def finalize_bootstrap(original, queue, req):
    if not req.pending_bootstrap:
        raise AssertionError("finalize_bootstrap is not idempotent")
    store = _pp_store(queue) if queue.pp_size > 1 else None
    if store is not None:
        if _vote_key(req) in store:
            return False
        if hasattr(queue.scheduler, "move_bootstrapped_and_resolve_parked_pp"):
            req.disagg_kv_sender._hcu_bootstrap_vote = (store, _vote_key(req))
    if not _reserve(queue, req):
        return False
    try:
        expected = _prefix(queue, req)
        ok = original(queue, req)
        if ok and expected is not None and req.disagg_decode_prefix_len != expected:
            raise ValueError(f"Decode prefix changed during bootstrap for {req.rid}")
    except Exception:
        logger.exception("PD bootstrap failed for %s", req.rid)
        ok = False
    ok = all_reduce_cpu_flags([int(ok)], _groups(queue.scheduler))[0]
    if store is not None:
        req.pending_bootstrap = True
        store[_vote_key(req)] = req.disagg_decode_prefix_len if ok else -1
        return False
    if ok:
        return True
    _abort_bootstrap(queue, req)
    return False


def _abort_bootstrap(queue, req):
    try:
        req.disagg_kv_sender.abort()
    except Exception:
        logger.exception("Could not notify PD peer of failure for %s", req.rid)
    queue.scheduler.handle_bootstrap_failure(req)


def pending_bootstrap(original, scheduler, req, poll):
    from sglang.srt.disaggregation import prefill as p

    if poll == _PP_COMMIT:
        _finish_pp_vote(scheduler.disagg_prefill_bootstrap_queue, req, True)
        scheduler.checkpoint_disagg_prefill(req)
        return True
    if poll == p.KVPoll.Failed and _has_vote(req.disagg_kv_sender):
        _finish_pp_vote(scheduler.disagg_prefill_bootstrap_queue, req, False)
        return False
    if poll != p.KVPoll.WaitingForInput:
        return original(scheduler, req, poll)
    if all_reduce_cpu_flags(
        [int(p.should_force_retry(req))], _groups(scheduler), maximum=True
    )[0]:
        return False
    if not scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap(req):
        return False
    scheduler.checkpoint_disagg_prefill(req)
    return True


def waiting_bootstrap(original, scheduler):
    from sglang.srt.disaggregation import prefill as p

    groups = _groups(scheduler)
    if not _active(groups):
        return original(scheduler)
    candidates = consensus_align_queue_items(
        (r for r in scheduler.waiting_queue if not p.is_aborted(r)), groups
    )
    if not candidates:
        return
    polls = p.poll_and_all_reduce_attn_cp_tp_group(
        [r.disagg_kv_sender for r in candidates],
        scheduler.attn_cp_cpu_group,
        scheduler.attn_tp_cpu_group,
    )
    for req, poll in zip(candidates, polls, strict=True):
        if poll == p.KVPoll.Failed:
            scheduler.handle_bootstrap_failure(req)
        elif poll == p.KVPoll.WaitingForInput:
            pending = req.pending_bootstrap and not p.should_force_retry(req)
            if all_reduce_cpu_flags([int(pending)], groups)[0]:
                scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)


def _pp_store(queue):
    store = getattr(queue.kv_manager, "request_status", None)
    return store if hasattr(store, "collect") else None


def _has_vote(sender):
    return isinstance(getattr(sender, "_hcu_bootstrap_vote", None), tuple)


def poll_prefill_pp0(original, pollers, attn_cp_cpu_group, attn_tp_cpu_group):
    from sglang.srt.disaggregation.base.conn import KVPoll

    polls = original(pollers, attn_cp_cpu_group, attn_tp_cpu_group)
    voting = [
        i for i, poll in enumerate(polls) if poll == KVPoll.WaitingForInput
    ]
    if not voting:
        return polls
    decisions = []
    for i in voting:
        if not _has_vote(pollers[i]):
            decisions.append(1)
            continue
        store, key = pollers[i]._hcu_bootstrap_vote
        votes = store.collect(key)
        ready = {value for value in votes if value is not None}
        failed = -1 in ready or len(ready) > 1
        decisions.append(2 if failed else int(None in votes))
    decisions = all_reduce_cpu_flags(
        decisions, (attn_tp_cpu_group, attn_cp_cpu_group), maximum=True
    )
    result = list(polls)
    for i, decision in zip(voting, decisions, strict=True):
        if decision == 2:
            result[i] = KVPoll.Failed
        elif not decision:
            result[i] = _PP_COMMIT
    return result


def _finish_pp_vote(queue, req, success):
    store = _pp_store(queue)
    vote = store.pop(_vote_key(req), None)
    req.disagg_kv_sender._hcu_bootstrap_vote = None
    if not success:
        _abort_bootstrap(queue, req)
    elif vote is None or vote < 0 or vote != req.disagg_decode_prefix_len:
        raise RuntimeError(f"Missing PP bootstrap vote for {_key(req)}")
    else:
        req.pending_bootstrap = False


def _synced_pp_bootstrap(queue, polls):
    from sglang.srt.disaggregation import prefill as p

    if polls is None:
        queue.admit_room_waiters()
        if not queue.queue:
            return
        polls = p.poll_and_all_reduce_prefill_pp(
            [req.disagg_kv_sender for req in queue.queue],
            queue.scheduler.attn_cp_cpu_group, queue.scheduler.attn_tp_cpu_group,
            queue.scheduler.pp_group, queue.pp_rank, queue.pp_size,
            queue.pp_poll_send_window, p.P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
        )
    for req, poll in zip(list(queue.queue), polls, strict=True):
        if poll == _PP_COMMIT:
            _finish_pp_vote(queue, req, True)
            yield req, p.KVPoll.WaitingForInput
        elif poll == p.KVPoll.WaitingForInput and not p.should_force_retry(req):
            queue.finalize_bootstrap(req)
        elif _has_vote(req.disagg_kv_sender):
            if poll != p.KVPoll.Bootstrapping:
                _finish_pp_vote(queue, req, False)
        elif poll == p.KVPoll.WaitingForInput:
            if _reserve(queue, req):
                req.prefill_attempt_count += 1
                yield req, poll
        elif poll == p.KVPoll.Bootstrapping:
            yield req, poll
        else:
            yield req, p.KVPoll.Failed


def _pp_bootstrap(queue, reqs):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.utils import (
        _poll_with_failure_injection_pp,
        pp_sync_polls,
    )

    groups = _groups(queue.scheduler)
    store = queue.kv_manager.request_status
    frame = []
    if queue.pp_rank == 0:
        polls = _poll_with_failure_injection_pp([r.disagg_kv_sender for r in reqs])
        polls = all_reduce_cpu_flags(polls, groups)
        for req, poll in zip(reqs, polls, strict=True):
            if poll == KVPoll.WaitingForInput:
                votes = store.collect(_vote_key(req))
                ready = [v for v in votes if v is not None]
                failed = any(v < 0 for v in ready) or len(set(ready)) > 1
                failed, missing = all_reduce_cpu_flags(
                    [int(failed), int(None in votes)], groups, maximum=True
                )
                if failed:
                    poll = KVPoll.Failed
                elif missing:
                    poll = KVPoll.Bootstrapping
                frame.append((_key(req), poll))
            elif poll == KVPoll.Failed:
                frame.append((_key(req), poll))
    frame = pp_sync_polls(
        frame,
        queue.scheduler.pp_group,
        queue.pp_rank,
        queue.pp_size,
        queue.pp_poll_send_window,
    )
    by_key = {_key(r): r for r in reqs}
    for key, poll in frame:
        req = by_key.get(key)
        if req is None:
            if poll == KVPoll.WaitingForInput:
                raise RuntimeError(f"Lost a prepared PP request {key}")
            continue
        marker = _vote_key(req)
        if poll == KVPoll.Bootstrapping:
            if marker not in store:
                queue.finalize_bootstrap(req)
            continue
        vote = store.pop(marker, None)
        if poll == KVPoll.WaitingForInput:
            if vote is None or vote != req.disagg_decode_prefix_len:
                raise RuntimeError(f"Missing PP bootstrap vote for {key}")
            req.pending_bootstrap = False
        elif vote is not None:
            _abort_bootstrap(queue, req)
            continue
        yield req, poll


def _vote_key(req):
    return f"hcu-bootstrap:{req.bootstrap_room}:{req.rid}"


def move_bootstrapped(original, queue, dst, polls=None):
    from sglang.srt.disaggregation import prefill as p

    synced = (
        queue.pp_size > 1 and _pp_store(queue) is not None
        and hasattr(queue.scheduler, "move_bootstrapped_and_resolve_parked_pp")
    )
    if polls is not None and not synced:
        return original(queue, dst, polls=polls)
    groups = _groups(queue.scheduler)
    if (queue.pp_size == 1 and not _active(groups)) or (
        queue.pp_size > 1 and _pp_store(queue) is None
    ):
        return original(queue, dst)
    if synced:
        decisions = _synced_pp_bootstrap(queue, polls)
    elif queue.pp_size > 1:
        decisions = _pp_bootstrap(queue, consensus_align_queue_items(queue.queue, groups))
    else:
        reqs = consensus_align_queue_items(queue.queue, groups)
        polls = (
            p.poll_and_all_reduce_attn_cp_tp_group(
                [r.disagg_kv_sender for r in reqs],
                queue.scheduler.attn_cp_cpu_group,
                queue.scheduler.attn_tp_cpu_group,
            )
            if reqs
            else []
        )
        decisions = zip(reqs, polls, strict=True)
    ready = []
    for req, poll in decisions:
        if poll == p.KVPoll.Failed:
            queue.scheduler.handle_bootstrap_failure(req)
            continue
        if poll == p.KVPoll.Bootstrapping:
            eligible = not req.is_retracted and queue.can_prefill_before_bootstrap(req)
            if not all_reduce_cpu_flags([int(eligible)], groups)[0]:
                continue
        elif poll != p.KVPoll.WaitingForInput:
            raise RuntimeError(f"Unexpected bootstrap state {poll}")
        elif queue.pp_size > 1:
            ready.append(req)
            continue
        elif not all_reduce_cpu_flags(
            [int(p.should_force_retry(req))], groups, maximum=True
        )[0]:
            if queue.finalize_bootstrap(req):
                ready.append(req)
            continue
        if _reserve(queue, req):
            req.prefill_attempt_count += 1
            ready.append(req)
    for req in ready:
        req.time_stats.set_wait_queue_entry_time()
        req.arrival_processed_tokens = queue.scheduler.processed_tokens_counter
    p.move(ready, dst)
    return ready


def move_transferred(original, queue, dst):
    transferred = original(queue, dst)
    if any(req.owner_list is not dst for req in transferred):
        raise RuntimeError("PD transfer did not move request ownership")
    return transferred


def move_transferred_with_outcomes(original, queue, dst, rids_to_check=None):
    if not _align(queue.queue, (queue.gloo_group,)):
        return [], {}
    return original(queue, dst, rids_to_check)


def publish_pending_destinations(original, queue):
    groups = (queue.gloo_group,)
    if not _active(groups):
        return original(queue)
    entries = queue._pending_publish
    ordered = consensus_align_queue_items([e.decode_req for e in entries], groups)
    if not all_reduce_cpu_flags([int(len(ordered) == len(entries))], groups)[0]:
        raise RuntimeError("Pending PD destinations differ across ranks")
    by_key = {_key(e.decode_req): e for e in entries}
    queue._pending_publish = [by_key[_key(dr)] for dr in ordered]
    return original(queue)


def publish_pending_metadata(original, queue, polls=None):
    groups = (queue.gloo_group,)
    if not _active(groups):
        return original(queue, polls)
    pending = [dr for dr in queue.queue.items() if dr.pending_metadata is not None]
    ordered = consensus_align_queue_items(pending, groups)
    same = [_key(dr) for dr in ordered] == [_key(dr) for dr in pending]
    if all_reduce_cpu_flags([int(same)], groups)[0]:
        return original(queue, polls)


def metadata_gate(original, polls, decode_reqs, metadata_buffers):
    from sglang.srt.disaggregation.utils import KVPoll, _is_fake_transfer

    original(polls, decode_reqs, metadata_buffers)
    for i, entry in enumerate(decode_reqs):
        if polls[i] == KVPoll.Success and not _is_fake_transfer(entry.req):
            room = metadata_buffers.bootstrap_room[
                entry.metadata_buffer_index, 0
            ].item()
            if room != entry.req.bootstrap_room:
                polls[i] = KVPoll.Failed


def pp_get_rids(original, scheduler, req_queue, is_send, *poll_statuses_group):
    from sglang.srt.disaggregation.utils import KVPoll, poll_and_all_reduce

    items = consensus_align_queue_items(req_queue, _groups(scheduler))
    if is_send or [KVPoll.Success] not in poll_statuses_group:
        return original(scheduler, items, is_send, *poll_statuses_group)
    queue = scheduler.disagg_decode_transfer_queue
    polls = poll_and_all_reduce(
        [dr.kv_receiver for dr in items],
        queue.gloo_group,
        decode_reqs=items,
        metadata_buffers=queue.metadata_buffers,
    )
    rids = [
        [dr.req.rid for dr, poll in zip(items, polls) if poll in states]
        for states in poll_statuses_group
    ]
    return tuple(rids) if len(rids) > 1 else rids[0]


def prefill_transfers(original, scheduler, rids_to_check=None):
    if rids_to_check is None and hasattr(scheduler, "move_bootstrapped_and_resolve_parked_pp"):
        return original(scheduler)
    if not _align(scheduler.disagg_prefill_transfer_queue, _groups(scheduler)):
        return []
    return original(scheduler, rids_to_check)


@dataclass
class _Preallocation:
    req: object
    locations: list = field(default_factory=list)
    handoff: Callable[[], None] | None = None


def maybe_hand_to_session(original, cache, req):
    transaction = _allocation.get()
    if transaction is None or transaction.req is not req:
        return original(cache, req)
    transaction.handoff = partial(original, cache, req)


def _record_allocated(loc):
    transaction = _allocation.get()
    if transaction is not None:
        transaction.locations.append(loc)
    return loc


def alloc_for_decode_prealloc(
    original,
    storage,
    allocator,
    *,
    req,
    fill_len,
    delta_len,
    prefix_len,
    total_prefix_len,
    prefix_indices,
    uses_swa_tail,
    window_tails,
    req_to_token_pool=None,
    tree_cache=None,
):
    if (
        not 0 <= prefix_len <= total_prefix_len <= fill_len
        or delta_len != fill_len - total_prefix_len
    ):
        raise ValueError("Invalid decode prefix or delta")
    if uses_swa_tail and any(
        not 0 <= tail <= fill_len or (fill_len - tail) % allocator.page_size
        for tail in window_tails.values()
    ):
        raise ValueError("Unaligned decode window tail")
    previous = req.kv.kv_allocated_len
    try:
        loc = original(
            storage,
            allocator,
            req=req,
            fill_len=fill_len,
            delta_len=delta_len,
            prefix_len=prefix_len,
            total_prefix_len=total_prefix_len,
            prefix_indices=prefix_indices,
            uses_swa_tail=uses_swa_tail,
            window_tails=window_tails,
            req_to_token_pool=req_to_token_pool,
            tree_cache=tree_cache,
        )
    except Exception:
        req.kv.allocate_prealloc(previous)
        raise
    if loc is None:
        req.kv.allocate_prealloc(previous)
    return _record_allocated(loc)


def after_hisparse_alloc(loc, allocator, **kwargs):
    return _record_allocated(loc)


def pre_alloc(
    original, queue, req, prefix_indices=None, prefix_len=None, total_prefix_len=None
):
    groups = (queue.gloo_group,)
    local = prefix_len or 0
    total = local if total_prefix_len is None else total_prefix_len
    high, low, end, start = all_reduce_cpu_flags(
        [local, -local, total, -total], groups, maximum=True
    )
    if high != -low or end != -start:
        if req.lock is not None:
            queue.tree_cache.unlock(req.lock)
            req.lock = None
        raise PreallocError(f"PD decode prefix differs across ranks for {req.rid}")
    transaction = _Preallocation(req)
    fresh = not req.kv.holds_kv
    if not fresh:
        previous_allocated = req.kv.kv_allocated_len
        previous_committed = req.kv.kv_committed_len
        previous_evicted = req.kv.window_evicted_seqlens.copy()
    token = _allocation.set(transaction)
    error = None
    try:
        result = original(queue, req, prefix_indices, prefix_len, total_prefix_len)
        if result is None:
            raise RuntimeError("No decode destination")
    except Exception as exc:
        logger.exception("PD preallocation failed for %s", req.rid)
        error = exc
    finally:
        _allocation.reset(token)
    if all_reduce_cpu_flags([int(error is None)], groups)[0]:
        if transaction.handoff is not None:
            transaction.handoff()
        return result
    storage = queue._storage()
    if not fresh:
        for loc in transaction.locations:
            if loc is not None:
                skip = -total % queue.tree_cache.logical_page_size
                if skip < len(loc):
                    storage.free_tokens(loc[skip:])
        req.kv.allocate_prealloc(previous_allocated)
        req.kv.commit_prealloc(previous_committed)
        req.kv.window_evicted_seqlens = previous_evicted
    elif req.kv.holds_kv:
        if queue.scheduler.enable_hisparse:
            queue.scheduler.hisparse_coordinator.release_request(req)
        for loc in transaction.locations:
            if loc is not None:
                storage.free_tokens(loc)
        if req.kv.holds_mamba:
            storage.release_state(storage.tree_sub_pool("MAMBA"), req)
        storage.release_row(req)
        req.kv.mark_kv_released()
        req.kv.commit_prealloc(0)
    if req.lock is not None:
        queue.tree_cache.unlock(req.lock)
        req.lock = None
    raise PreallocError(f"PD preallocation failed for {req.rid}") from error


class PreallocError(RuntimeError):
    pass


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from sglang.srt.disaggregation import utils

    from . import admission

    if hasattr(utils, "_poll_prefill_pp0"):
        HookRegistry.register(
            "sglang.srt.disaggregation.utils._poll_prefill_pp0", poll_prefill_pp0, HookType.AROUND
        )
    decode = "sglang.srt.disaggregation.decode."
    prealloc = decode + "DecodePreallocQueue."
    transfer = decode + "DecodeTransferQueue."
    prefill = "sglang.srt.disaggregation.prefill."
    bootstrap = prefill + "PrefillBootstrapQueue."
    for target, hook in (
        (prealloc + "move_preallocated", admission.move_preallocated),
        (prealloc + "move_resumed", admission.move_resumed),
        (prealloc + "publish_pending_destinations", publish_pending_destinations),
        (prealloc + "_pre_alloc_host", admission.host_admission),
        (prealloc + "allocate_host_staged", admission.host_admission),
        (prealloc + "_pre_alloc", pre_alloc),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.maybe_hand_to_session",
            maybe_hand_to_session,
        ),
        (decode + "alloc_for_decode_prealloc", alloc_for_decode_prealloc),
        (transfer + "move_transferred", move_transferred),
        (transfer + "publish_pending_metadata", publish_pending_metadata),
        (transfer + "move_transferred_with_outcomes", move_transferred_with_outcomes),
        ("sglang.srt.disaggregation.utils._apply_metadata_gate", metadata_gate),
        (bootstrap + "move_bootstrapped", move_bootstrapped),
        (bootstrap + "finalize_bootstrap", finalize_bootstrap),
        (
            prefill
            + "SchedulerDisaggregationPrefillMixin.resolve_waiting_queue_bootstrap",
            waiting_bootstrap,
        ),
        (
            prefill + "SchedulerDisaggregationPrefillMixin.handle_pending_bootstrap",
            pending_bootstrap,
        ),
        (
            prefill
            + "SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue",
            prefill_transfers,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin.get_rids",
            pp_get_rids,
        ),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry.register(
        decode + "alloc_for_decode_prealloc_hisparse",
        after_hisparse_alloc,
        HookType.AFTER,
    )
