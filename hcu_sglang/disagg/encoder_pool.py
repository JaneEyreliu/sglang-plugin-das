from __future__ import annotations

import time
import weakref


class EmbeddingSlotLease:
    __slots__ = ("_events", "_finalizer", "__weakref__")

    def __init__(self, pool, slot_id):
        self._events = {}
        self._finalizer = weakref.finalize(self, _release_slot, pool, slot_id, self._events)

    def mark_used(self, event, stream_key=None):
        if event is not None:
            self._events[stream_key] = event

    def release(self, event=None, stream_key=None):
        self.mark_used(event, stream_key)
        self._finalizer()


class EventGroup:
    def __init__(self, events):
        self.events = tuple(events)

    def query(self):
        return all(event.query() for event in self.events)

    def synchronize(self):
        for event in self.events:
            event.synchronize()


def _release_slot(pool, slot_id, events):
    pool.release(slot_id, ready_event=EventGroup(events.values()) if events else None)


def after_pool_init(result, pool, *args, **kwargs):
    pool._hcu_deferred_free = {}
    return result


def _drain_locked(pool):
    for slot_id, event in tuple(pool._hcu_deferred_free.items()):
        if event.query():
            pool._hcu_deferred_free.pop(slot_id)
            segment = pool._inflight.pop(slot_id, None)
            if segment is not None:
                offset, size = segment
                pool._total_inflight -= size
                pool._coalesce_free_locked(offset, size)
                pool._cond.notify_all()


def around_try_alloc_locked(original, pool, nbytes, aligned):
    _drain_locked(pool)
    return original(pool, nbytes, aligned)


def around_pool_release(original, pool, slot_id, ready_event=None):
    with pool._cond:
        if ready_event is None:
            if slot_id in pool._hcu_deferred_free:
                _drain_locked(pool)
                return
            segment = pool._inflight.pop(slot_id, None)
            if segment is not None:
                offset, size = segment
                pool._total_inflight -= size
                pool._coalesce_free_locked(offset, size)
                pool._cond.notify_all()
            return
        if slot_id not in pool._inflight:
            return
        previous = pool._hcu_deferred_free.get(slot_id)
        pool._hcu_deferred_free[slot_id] = EventGroup((previous, ready_event)) if previous is not None else ready_event
        _drain_locked(pool)
        pool._cond.notify_all()


def around_pool_alloc(original, pool, nbytes, timeout=60.0):
    if nbytes > pool.size_bytes:
        return None
    aligned = (nbytes + pool._ALIGN - 1) & ~(pool._ALIGN - 1)
    deadline = time.monotonic() + timeout
    with pool._cond:
        while True:
            slot = pool._try_alloc_locked(nbytes, aligned)
            if slot is not None:
                return slot
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            pool._cond.wait(timeout=min(remaining, 0.05))


def around_bind_slot(original, waiting, mm_inputs):
    if getattr(waiting.mm_processor.hf_config, "model_type", None) != "deepseek_v41":
        return original(waiting, mm_inputs)
    if mm_inputs is None or waiting._pool_slot_id is None or waiting.embedding_pool is None:
        return False
    if not mm_inputs.mm_items:
        return original(waiting, mm_inputs)
    lease = EmbeddingSlotLease(waiting.embedding_pool, waiting._pool_slot_id)
    import torch

    for item in mm_inputs.mm_items:
        embedding = item.precomputed_embeddings
        if isinstance(embedding, torch.Tensor) and embedding.is_cuda:
            stream = torch.cuda.current_stream(embedding.device)
            event = torch.cuda.Event()
            event.record(stream)
            lease.mark_used(event, (embedding.device, stream.cuda_stream))
    for item in mm_inputs.mm_items:
        item.__dict__["_hcu_pool_slot_leases"] = (lease,)
        item.keep_device_embedding = True
    waiting._mm_finalizer = lease._finalizer
    waiting._pool_slot_id = None
    waiting.embeddings_buffer = None
    return True


def release_consumed_pool_slots(mm_inputs_list, prefix_lens, seq_lens, *, allow_release=True):
    import torch
    from sglang.srt.managers import mm_schedule

    if not (len(mm_inputs_list) == len(prefix_lens) == len(seq_lens)):
        raise ValueError("EPD embedding ownership requires aligned batch lengths")
    for mm_inputs, prefix, length in zip(mm_inputs_list, prefix_lens, seq_lens):
        items = [item for item in mm_inputs.mm_items if item is not None and item.__dict__.get("_hcu_pool_slot_leases")]
        if not items:
            continue
        consumed = allow_release and all(
            isinstance(item.precomputed_embeddings, torch.Tensor)
            and item.offsets and all(end < prefix + length for _, end in item.offsets)
            for item in items
        )
        streams = {}
        for item in items:
            embedding = item.precomputed_embeddings
            if isinstance(embedding, torch.Tensor) and embedding.is_cuda:
                stream = torch.cuda.current_stream(embedding.device)
                streams[(embedding.device, stream.cuda_stream)] = stream
                if consumed:
                    item.precomputed_embeddings = embedding.to("cpu", non_blocking=True)
        leases = {id(lease): lease for item in items for lease in item.__dict__["_hcu_pool_slot_leases"]}
        offload_events = []
        for key, stream in streams.items():
            event = torch.cuda.Event()
            event.record(stream)
            for lease in leases.values():
                lease.mark_used(event, key)
            if consumed:
                offload_events.append(event)
        if offload_events:
            previous = mm_schedule.host_offload_event
            if previous is not None:
                stream.wait_event(previous)
            for event in offload_events:
                stream.wait_event(event)
            combined = torch.cuda.Event()
            combined.record(stream)
            mm_schedule.host_offload_event = combined
        if consumed:
            for lease in leases.values():
                lease.release()


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.disaggregation.encoder.receiver.EmbeddingPool"
    for name, function, kind in (
        ("__init__", after_pool_init, HookType.AFTER),
        ("release", around_pool_release, HookType.AROUND),
        ("alloc", around_pool_alloc, HookType.AROUND),
        ("_try_alloc_locked", around_try_alloc_locked, HookType.AROUND),
    ):
        HookRegistry.register(f"{target}.{name}", function, kind)
    HookRegistry.register(
        "sglang.srt.disaggregation.encoder.receiver.WaitingMMRequestBase._bind_pool_slot_to_mm_inputs",
        around_bind_slot, HookType.AROUND,
    )
