"""Batch-global, history-first layouts for eager GLM Loop G128 prefill."""

import os
from dataclasses import dataclass

import torch

COMPACT_PREFILL = True
DRAFT_COMPACT_UNPACK = os.environ.get("SGLANG_HCU_DRAFT_COMPACT_UNPACK", "0") == "1"


@dataclass(frozen=True)
class ActivePages:
    # Slot zero is always reserved. Unused payload positions point at dummy
    # page zero, never at an unallocated physical page.
    ids: torch.Tensor
    inverse: torch.Tensor
    history_page_ids: torch.Tensor
    page_size: int

    @property
    def all_page_ids(self):
        return self.ids[1:]

    def rows(self, encoded, split):
        page = self.page_size
        if encoded.shape != (self.inverse.numel() * page, 656):
            raise ValueError("G128 pool extent differs from the active page table")
        if split:
            return encoded[: self.ids.numel() * page]
        return encoded.view(-1, page, 656).index_select(0, self.ids).view(-1, 656)

    def remap(self, slots):
        slots = slots.int().contiguous()
        if slots.is_cuda and slots.numel():
            from .ops import launch

            out = torch.empty_like(slots)
            launch(
                "loop",
                "run_remap",
                (slots, self.inverse, out),
                slots.numel(),
                self.inverse.numel(),
                self.page_size,
            )
            return out
        page = slots // self.page_size
        valid = (page > 0) & (page < self.inverse.numel())
        mapped = self.inverse[page.clamp(0, self.inverse.numel() - 1).long()]
        return torch.where(
            valid & (mapped > 0), mapped * self.page_size + slots % self.page_size, -1
        )


def draft_rows(full, batch, encoded):
    """Limit NextN unpack to its already translated, batch-owned scratch."""
    if not DRAFT_COMPACT_UNPACK:
        return encoded
    view = full.view
    if not getattr(view, "shares_layer_split_scratch", False):
        return encoded
    plan = getattr(batch, "dsa_layer_split_main_kv_page_plan", None)
    marker = getattr(view, "_active_main_kv_batch_marker", None)
    # A scratch handoff invalidates the marker but can leave the plan object.
    # Only trust the view returned by key() after its waits and broadcast.
    if (
        plan is None
        or getattr(view, "_active_main_kv_page_plan", None) is not plan
        or marker is None
        or marker() is not batch
        or view.layer_num != 1
        or view.remote_kv_layer_id != full.view_layer_id
        or view.layer_transfer_counter is not None
        or getattr(batch, "can_run_tbo", False)
        or getattr(batch, "tbo_parent_token_range", None) is not None
        or getattr(batch, "tbo_children", None)
        or torch.cuda.is_current_stream_capturing()
    ):
        return encoded
    # The installed table includes history and current-only pages. Keep all
    # of page zero, including the sink read by R1 for out-of-range indices.
    ids = getattr(view, "_active_main_kv_compact_page_ids", None)
    if ids is None:
        return encoded
    count = ids.numel()
    rows = (1 + count) * view.page_size
    if (
        count != plan.all_page_ids.numel()
        or not 0 < rows < encoded.size(0)
        or encoded.size(0) != view.num_pool_pages * view.page_size
        or encoded.device != view.remote_kv_buffer.device
        or encoded.data_ptr() != view.remote_kv_buffer.data_ptr()
    ):
        return encoded
    return encoded[:rows]


def _layout(history, current, capacity, page, bound):
    """Mark, scan and invert using fixed tensor sizes. No device scalar reads."""
    n = capacity // page + 1
    if capacity % page or n < 2 or capacity + page > torch.iinfo(torch.int32).max:
        raise ValueError("Invalid paged G128 pool capacity")
    bound = min(bound, n - 1)
    marks = torch.zeros(n, device=current.device, dtype=torch.int32)
    for slots, priority in ((current, 1), (history, 2)):
        ids = slots.long() // page
        # Zero and negative padding never participate. Reject corrupt high ids.
        torch._assert_async((ids < n).all(), "G128 physical page outside pool")
        marks.scatter_(0, ids.clamp(0, n - 1), priority)
    marks[:1].zero_()
    # The two scans are disjoint. Every page (including unused ones) has
    # a unique destination, avoiding even races between dummy writes.
    old = (marks == 2).cumsum(0, dtype=torch.int32)
    new = (marks == 1).cumsum(0, dtype=torch.int32)
    total = old[-1:] + new[-1:]
    torch._assert_async((total <= bound).all(), "G128 active page bound too small")
    order = torch.where(marks == 2, old, new + old[-1:])
    unused = (marks == 0).cumsum(0, dtype=torch.int32)
    dst = torch.where(marks != 0, order, total + unused).long()
    ids = torch.zeros(n + 1, dtype=torch.long, device=current.device)
    ids.scatter_(
        0, dst, torch.arange(n, device=current.device).masked_fill(marks == 0, 0)
    )
    inverse = order.masked_fill(marks == 0, -1)
    inverse[:1].zero_()
    return ids, inverse, old[-1:], total


def _history(table, requests, starts, ends, page):
    """Sample the last live token of each historical page, including short tails."""
    counts = [(end + page - 1) // page - first for first, end in zip(starts, ends)]
    total = sum(counts)
    if not total:
        return requests.new_empty(0)
    # Prefix and chunk lengths already reside on the host. CP must not filter
    # out requests whose local query shard is empty.
    host = torch.tensor(
        [counts, starts, ends], dtype=torch.long, device="cpu", pin_memory=table.is_cuda
    )
    count, first, end = host.to(table.device, non_blocking=True).unbind()
    owner = torch.repeat_interleave(count, output_size=total)
    local = torch.arange(total, device=table.device) - (count.cumsum(0) - count)[owner]
    cols = torch.minimum((first[owner] + local + 1) * page, end[owner]) - 1
    return table[requests[owner].long(), cols]


def build(pool, table, requests, prefix, extend, loc, window, *, banks=("full", "swa")):
    page = pool.page_size
    if (
        page <= 0
        or window <= 0
        or len(prefix) != len(extend)
        or requests.numel() < len(prefix)
    ):
        raise ValueError("Incomplete GLM Loop page metadata")
    if any(p < 0 or q < 0 or p + q > table.size(1) for p, q in zip(prefix, extend)):
        raise ValueError("GLM Loop request length outside the token table")
    if sum(extend) > loc.numel():
        raise ValueError("Missing current GLM Loop KV writes")
    current = loc.reshape(-1)[: sum(extend)]
    layouts = {}
    counts = []
    for name, bank in (("full", pool.full_kv_pool), ("swa", pool.swa_kv_pool)):
        if name not in banks:
            continue
        sliding = name == "swa"
        starts = [max(0, p - window) // page if sliding else 0 for p in prefix]
        bound = sum(
            (p + q + page - 1) // page - start
            for p, q, start in zip(prefix, extend, starts)
        )
        history = _history(table, requests, starts, prefix, page)
        writes = current
        if sliding:
            # Only the still-live prefix and current writes may be translated.
            # Older Full pages may already refer to recycled SWA storage.
            def translate(ids):
                safe = ids.clamp(0, pool.size + page - 1)
                return pool.translate_loc_from_full_to_swa(safe).masked_fill(
                    ids <= 0, -1
                )

            history, writes = translate(history), translate(current)
        ids, inverse, old, total = _layout(history, writes, bank.size, page, bound)
        layouts[name] = ids, inverse
        counts.extend((old, total))
    if not layouts:
        return None, None
    plans = {}
    for (name, (ids, inverse)), (old, total) in zip(
        layouts.items(), torch.cat(counts).view(-1, 2).tolist(), strict=True
    ):
        plans[name] = ActivePages(ids[: total + 1], inverse, ids[1 : old + 1], page)
    return plans.get("full"), plans.get("swa")


def configure(backend, batch, ordinary):
    """Rebuild even if a scheduler reuses the same ForwardBatch object."""
    pool = backend.token_to_kv_pool
    backend._glm_pages = None
    backend._glm_next = {}
    if not hasattr(pool, "swa_kv_pool"):
        return
    full, swa = pool.full_kv_pool, pool.swa_kv_pool
    slots = getattr(pool, "layer_split_slots", None)
    split = any(getattr(bank, "layer_owners", None) is not None for bank in (full, swa))
    banks = {slot.bank for slot in slots} if slots is not None else {"full", "swa"}
    if split:
        for bank in (full, swa):
            if getattr(bank, "layer_owners", None) is not None:
                bank.configure_main_kv_page_plan(None, batch)
        if not slots:
            return
        if "swa" in banks and "full" not in banks:
            raise ValueError("GLM Loop SWA stage requires its paired Full layers")
        if any(
            name in banks and getattr(bank, "layer_owners", None) is None
            for name, bank in (("full", full), ("swa", swa))
        ):
            return
    prefix = batch.extend_prefix_lens_cpu
    extend = batch.extend_seq_lens_cpu
    if not (
        ordinary
        and COMPACT_PREFILL
        and backend._glm_window
        and batch.batch_size
        and prefix is not None
        and extend is not None
        and batch.out_cache_loc is not None
        and banks
        and ("swa" not in banks or pool.full_to_swa_index_mapping is not None)
        and not getattr(batch, "can_run_tbo", False)
        and getattr(batch, "tbo_parent_token_range", None) is None
        and not getattr(batch, "tbo_children", None)
        and getattr(pool, "layer_transfer_counter", None) is None
    ):
        return
    plans = build(
        pool,
        backend.req_to_token,
        batch.req_pool_indices,
        prefix,
        extend,
        batch.out_cache_loc,
        backend._glm_window,
        banks=banks,
    )
    backend._glm_pages = plans
    if split:
        full.configure_main_kv_page_plan(plans[0], batch, compact_index_k=True)
        if "swa" in banks:
            swa.configure_main_kv_page_plan(plans[1], batch)
        backend._glm_next = {s.logical_layer_id: t for s, t in zip(slots, slots[1:])}
        prefetch(pool, slots[0])


def prefetch(pool, slot):
    if slot is None:
        return
    full = pool.full_kv_pool
    if slot.bank == "swa":
        # A later cycle rereads *all* of its paired Full pages, including
        # current K written during cycle zero. Only SWA has new local writes.
        source, is_window = pool.layers_mapping[slot.paired_full_layer_id]
        if is_window:
            raise ValueError("GLM Loop prefix must be a Full layer")
        full.prefetch_kv_buffer(source, include_current=True)
        pool.swa_kv_pool.prefetch_kv_buffer(slot.pool_local_layer_id)
    else:
        layer = slot.pool_local_layer_id
        if slot.has_index_k and full._compact_index_k_enabled:
            full.prefetch_index_buffer(layer)
        full.prefetch_kv_buffer(layer)
