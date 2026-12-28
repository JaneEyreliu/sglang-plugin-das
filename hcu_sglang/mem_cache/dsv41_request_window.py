from __future__ import annotations

from dataclasses import dataclass

import msgspec
import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import is_hcu

_IS_HCU = is_hcu()


@triton.jit
def _copy_packed_rows(
    src,
    dst,
    src_loc,
    dst_loc,
    valid,
    VALID_STRIDE: tl.constexpr,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    SRC_LOC_STRIDE: tl.constexpr,
    DST_LOC_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if valid is not None:
        if not tl.load(valid + row * VALID_STRIDE):
            return
    source = tl.load(src_loc + row * SRC_LOC_STRIDE).to(tl.int64)
    target = tl.load(dst_loc + row * DST_LOC_STRIDE).to(tl.int64)
    col = tl.arange(0, BLOCK)
    source_offset = tl.where(
        col < DATA,
        (source % PAGE) * DATA + col,
        PAGE * DATA + (source % PAGE) * SCALE + col - DATA,
    )
    target_offset = tl.where(
        col < DATA,
        (target % PAGE) * DATA + col,
        PAGE * DATA + (target % PAGE) * SCALE + col - DATA,
    )
    value = tl.load(
        src + source // PAGE * SRC_STRIDE + source_offset,
        mask=col < DATA + SCALE,
        other=0,
    )
    tl.store(
        dst + target // PAGE * DST_STRIDE + target_offset,
        value,
        mask=col < DATA + SCALE,
    )


def copy_packed_rows(src, dst, src_loc, dst_loc, *, page_size, layout, valid=None):
    _copy_packed_rows[(src_loc.numel(),)](
        src,
        dst,
        src_loc,
        dst_loc,
        valid,
        valid.stride(0) if valid is not None else 0,
        src.stride(0),
        dst.stride(0),
        src_loc.stride(0),
        dst_loc.stride(0),
        page_size,
        layout.data_bytes,
        layout.scale_bytes,
        triton.next_power_of_2(layout.bytes_per_token),
        num_warps=4,
    )


@triton.jit
def _commit_packed_rows(
    src,
    dst,
    tags,
    src_loc,
    req,
    pos,
    keep,
    n_rows,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * ROWS_PER_BLOCK
    col = tl.arange(0, BLOCK)
    for r in range(ROWS_PER_BLOCK):
        row = base + r
        if row < n_rows:
            if tl.load(keep + row):
                source = tl.load(src_loc + row).to(tl.int64)
                position = tl.load(pos + row).to(tl.int64)
                target = tl.load(req + row).to(tl.int64) * CAPACITY + position % CAPACITY
                source_offset = tl.where(
                    col < DATA,
                    (source % PAGE) * DATA + col,
                    PAGE * DATA + (source % PAGE) * SCALE + col - DATA,
                )
                target_offset = tl.where(
                    col < DATA,
                    (target % PAGE) * DATA + col,
                    PAGE * DATA + (target % PAGE) * SCALE + col - DATA,
                )
                value = tl.load(
                    src + source // PAGE * SRC_STRIDE + source_offset,
                    mask=col < DATA + SCALE,
                    other=0,
                )
                tl.store(
                    dst + target // PAGE * DST_STRIDE + target_offset,
                    value,
                    mask=col < DATA + SCALE,
                )
                tl.store(tags + target, position)


def commit_packed_rows(src, dst, tags, window, *, page_size, capacity, layout):
    n_rows = window.write_loc.numel()
    if n_rows == 0:
        return
    rows_per_block = 32
    _commit_packed_rows[(triton.cdiv(n_rows, rows_per_block),)](
        src,
        dst,
        tags,
        window.write_loc,
        window.req,
        window.pos,
        window.commit_mask,
        n_rows,
        src.stride(0),
        dst.stride(0),
        page_size,
        capacity,
        layout.data_bytes,
        layout.scale_bytes,
        triton.next_power_of_2(layout.bytes_per_token),
        rows_per_block,
        num_warps=4,
    )


def _leading_rows(self, num_rows: int):
    if num_rows == self.pos.numel():
        return self
    return msgspec.structs.replace(
        self,
        req=self.req[:num_rows],
        pos=self.pos[:num_rows],
        write_loc=self.write_loc[:num_rows],
        indices=self.indices[:num_rows],
        lengths=self.lengths[:num_rows],
        commit_mask=self.commit_mask[:num_rows],
    )


def around_window_layout(
    original,
    req,
    pos,
    *,
    window: int = 128,
    capacity: int = 256,
    floor=None,
    num_groups=None,
    padded_rows=None,
    history_free=False,
    **kwargs,
):
    if kwargs:
        # sglang v1.0.0 (zero_row) pads inside window_layout itself; the
        # wrapper's own padding below is for the releases that do not.
        return original(
            req,
            pos,
            window=window,
            capacity=capacity,
            floor=floor,
            num_groups=num_groups,
            padded_rows=padded_rows,
            **kwargs,
        )
    if _IS_HCU and history_free and pos.numel():
        from sglang.srt.mem_cache.dsv41_request_window import WindowLayout, _first_row_offsets

        req, pos = req.long(), pos.long()
        n = pos.numel()
        _, first, last = _first_row_offsets(req)
        rows = torch.arange(n, device=pos.device)
        back = torch.arange(window, device=pos.device)
        locations = rows[:, None] - back
        valid = locations >= first[:, None]
        if floor is not None:
            valid &= pos[:, None] - back >= floor[:, None]
        empty = pos[:0]
        layout = WindowLayout(
            req, pos, rows.int(), locations.masked_fill(~valid, -1).int(),
            valid.sum(-1, dtype=torch.int32), empty, empty, empty,
            empty.bool(), last - rows < capacity, n,
        )
    else:
        layout = original(
            req,
            pos,
            window=window,
            capacity=capacity,
            floor=floor,
            num_groups=num_groups,
        )
    if not _IS_HCU:
        return layout
    n = pos.numel()
    if padded_rows is not None and padded_rows > n:
        padding = padded_rows - n
        zeros = layout.req.new_zeros(padding)
        history_rows = layout.history_loc.numel()
        layout = msgspec.structs.replace(
            layout,
            req=torch.cat([layout.req, zeros]),
            pos=torch.cat([layout.pos, zeros]),
            write_loc=torch.cat(
                [
                    layout.write_loc,
                    torch.arange(
                        history_rows + n,
                        history_rows + padded_rows,
                        dtype=torch.int32,
                        device=layout.write_loc.device,
                    ),
                ]
            ),
            indices=torch.cat(
                [layout.indices, layout.indices.new_full((padding, window), -1)]
            ),
            lengths=torch.cat([layout.lengths, layout.lengths.new_zeros(padding)]),
            commit_mask=torch.cat(
                [layout.commit_mask, layout.commit_mask.new_zeros(padding)]
            ),
            size=history_rows + padded_rows,
        )
    return layout


def around_copy_packed_tokens(original, src, dst, src_loc, dst_loc, *, page_size, layout=None):
    if not _IS_HCU:
        return original(src, dst, src_loc, dst_loc, page_size=page_size, layout=layout)
    if not src_loc.numel():
        return None
    if layout is None:
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        layout = KVLayout.V4
    copy_packed_rows(src, dst, src_loc, dst_loc, page_size=page_size, layout=layout)
    return None


@dataclass
class PendingHistory:
    src: torch.Tensor
    matches: torch.Tensor
    ready: torch.cuda.Event | None
    unread: set[int]

    def check(self, layer):
        if self.ready is not None:
            self.ready.synchronize()
            self.ready = None
        if not self.matches[layer].item():
            raise RuntimeError("SWA history is missing: replay or window ownership is invalid")
        self.unread.remove(layer)


def prepare_prefill_history(window):
    from sglang.srt.mem_cache import dsv41_request_window as R

    layout = window.layout
    window._pending_history = None
    if (layout is None or not layout.history_loc.numel()
            or R.get_is_capture_mode() or R._capturing()):
        return
    src = window._history_src(layout)
    tags = window.tags.index_select(1, src)
    match = ((tags == layout.history_pos) | ~layout.history_valid).all(dim=1)
    host = torch.empty_like(match, device="cpu", pin_memory=True)
    host.copy_(match, non_blocking=True)
    ready = torch.cuda.Event()
    ready.record()
    window._pending_history = PendingHistory(src, host, ready, set(range(host.numel())))


def _clear_history_src_cache(self) -> None:
    self._pending_history = None
    self._history_src_cache = None
    self._valid_history_rows = None
    self._history_src_last_layer = None
    self._history_src_capturing = None


def around_init(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    _clear_history_src_cache(self)


def around_reset(original, self, slots):
    if not _IS_HCU:
        return original(self, slots)
    loc = slots.to(torch.int64)[:, None] * self.capacity + torch.arange(
        self.capacity, device=slots.device
    )
    self.tags.index_fill_(1, loc.flatten(), -1)
    self.prepared = None
    _clear_history_src_cache(self)
    return None


def around_activate(original, self, layout):
    changed = self.layout is not layout
    original(self, layout)
    if changed:
        _clear_history_src_cache(self)


def around_initialize_dummy_history(original, self):
    original(self)
    _clear_history_src_cache(self)


def around_buffer(original, self, layer):
    if not _IS_HCU:
        return original(self, layer)
    from sglang.srt.mem_cache import dsv41_request_window as R

    capturing = R._capturing()
    in_capture = R.get_is_capture_mode() or capturing
    if in_capture:
        self._pending_history = None
    prepared_key = (layer, in_capture)
    if self.prepared != prepared_key:
        layout = self.layout
        if layout is None:
            raise RuntimeError("request-window metadata was not activated")
        if layout.history_loc.numel() == 0:
            self.prepared = prepared_key
            return self.workspace.kv_buffer[0]
        pending = getattr(self, "_pending_history", None)
        if not in_capture and pending is not None and layer in pending.unread:
            pending.check(layer)
            copy_packed_rows(
                self.state.kv_buffer[layer], self.workspace.kv_buffer[0],
                pending.src, layout.history_loc, valid=layout.history_valid,
                page_size=self.page_size, layout=self.state.kv_layout,
            )
            self.prepared = prepared_key
            return self.workspace.kv_buffer[0]
        src = getattr(self, "_history_src_cache", None)
        last_layer = getattr(self, "_history_src_last_layer", None)
        cache_capturing = getattr(self, "_history_src_capturing", None)
        if (
            src is None
            or last_layer is None
            or layer <= last_layer
            or cache_capturing != capturing
        ):
            src = self._history_src(layout)
            self._history_src_cache = src
            self._valid_history_rows = None
            self._history_src_capturing = capturing
        self._history_src_last_layer = layer
        dst = layout.history_loc
        if not in_capture:
            rows = self._valid_history_rows
            if rows is None:
                valid = layout.history_valid.nonzero().flatten()
                rows = (src.index_select(0, valid), dst.index_select(0, valid),
                        layout.history_pos.index_select(0, valid))
                self._valid_history_rows = rows
            src, dst, expected = rows
            if src.numel() and not torch.equal(self.tags[layer].index_select(0, src), expected):
                raise RuntimeError(
                    "SWA history is missing: replay or window ownership is invalid"
                )
        if src.numel():
            R.copy_packed_tokens(
                self.state.kv_buffer[layer],
                self.workspace.kv_buffer[0],
                src,
                dst,
                page_size=self.page_size,
                layout=self.state.kv_layout,
            )
        self.prepared = prepared_key
    return self.workspace.kv_buffer[0]


def around_commit(original, self, layer):
    if not _IS_HCU:
        return original(self, layer)
    buffer = self.buffer(layer)
    pending = getattr(self, "_pending_history", None)
    if pending is not None:
        pending.unread.discard(layer)
    commit_packed_rows(
        buffer,
        self.state.kv_buffer[layer],
        self.tags[layer],
        self.layout,
        page_size=self.page_size,
        capacity=self.capacity,
        layout=self.state.kv_layout,
    )
    return None


def register_hooks() -> None:
    if not _IS_HCU:
        return
    from sglang.srt.mem_cache import dsv41_request_window as R
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not hasattr(R.WindowLayout, "leading_rows"):
        R.WindowLayout.leading_rows = _leading_rows

    HookRegistry.register(
        "sglang.srt.mem_cache.dsv41_request_window.window_layout",
        around_window_layout,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.dsv41_request_window.copy_packed_tokens",
        around_copy_packed_tokens,
        HookType.AROUND,
    )
    prefix = "sglang.srt.mem_cache.dsv41_request_window.RequestWindow."
    for method, fn in (
        ("__init__", around_init),
        ("reset", around_reset),
        ("activate", around_activate),
        ("initialize_dummy_history", around_initialize_dummy_history),
        ("buffer", around_buffer),
        ("commit", around_commit),
    ):
        HookRegistry.register(prefix + method, fn, HookType.AROUND)
