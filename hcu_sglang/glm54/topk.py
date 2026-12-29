# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GLM TopK-2048 v3. The GLM plugin caller owns per-graph workspace lifetime."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock
from weakref import WeakSet, WeakValueDictionary

import torch

K = 2048
CAP = 6144
_ALIGNMENT = 128
_DIAG = os.environ.get("SGLANG_HCU_PREFILL_COUNTS", "0") == "1"
_TRACE = os.environ.get("RSI_TRACE_TOPK") == "1"
_SAMPLE_MODE = int(os.environ.get("SGLANG_HCU_TOPK_SAMPLE_MODE", "0"))
if _SAMPLE_MODE not in (0, 1, 2):
    raise ValueError("SGLANG_HCU_TOPK_SAMPLE_MODE must be 0, 1 or 2")
_FILTER_PIVOT = os.environ.get("SGLANG_HCU_TOPK_FILTER_PIVOT", "0") == "1"


def _align(n):
    return (n + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


@dataclass(frozen=True)
class TopKPlan:
    nbytes: int
    native_bytes: int
    selector: int = 0


def plan_top2048(rows: int, width: int) -> TopKPlan:
    if not 0 <= rows <= 0x7FFFFFFF or not 0 <= width <= 0x7FFFFFFF:
        raise ValueError("Wave3 TopK requires signed int32 dimensions")
    # Mirrors topk_bytes. Counts are a mandatory, distinct output, even for short rows.
    words = (width + 63) // 64
    native = rows * max(CAP, words) * 8
    selector = int(_FILTER_PIVOT)
    if width >= 262144 or (width >= 131072 and rows <= 128):
        host = sys.modules.get("sglang.srt.environ")
        envs = getattr(host, "envs", None)
        if hasattr(envs, "SGLANG_HCU_TOPK_SEGMENTED") and envs.SGLANG_HCU_TOPK_SEGMENTED.get():
            selector = 2
    if selector and width > CAP:
        max_split = 1 << (width // 32768).bit_length()
        native += rows * (2 * words + max_split) * 8
    return TopKPlan(_align(native + rows * 4), native, selector)


@lru_cache(maxsize=1)
def _entry():
    lib = ctypes.CDLL(str(Path(__file__).parent / "lib/indexer_topk_v3.so"))
    fn = getattr(lib, "topk_v3", None)
    extended = fn is not None
    if not extended:
        if _FILTER_PIVOT or _SAMPLE_MODE:
            raise RuntimeError("Rebuild indexer_topk_v3.so for pivot or stratified sampling")
        fn = lib.topk
    fn.restype = ctypes.c_int
    fn.extended = extended
    p, i, stride = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    args = [p] * 10 + [ctypes.c_size_t, i, i, stride, i, i, stride, i, i, p]
    fn.argtypes = args + [i, i, i] if extended else args
    return fn


@lru_cache(maxsize=1)
def _map_exact():
    fn = ctypes.CDLL(str(Path(__file__).parent / "lib/indexer_topk_v3.so")).map_exact_topk
    p, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [p, p, p, i, i, i, ctypes.c_int64, i, p]
    fn.restype = i
    return fn


def _diagnostic_lib():
    if not (_DIAG or _TRACE) or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Enable TopK diagnostics and access counters outside capture")
    torch.cuda.synchronize()
    return ctypes.CDLL(str(Path(__file__).parent / "lib/indexer_topk_v3.so"))


def reset_slow_counts():
    if _diagnostic_lib().topk_reset_slow_counts():
        raise RuntimeError("Cannot reset TopK histogram counters")


def read_slow_counts():
    counts = (ctypes.c_ulonglong * 2)()
    if _diagnostic_lib().topk_slow_counts(counts):
        raise RuntimeError("Cannot read TopK histogram counters")
    return tuple(counts)


def _trace_counts():
    lib = _diagnostic_lib()
    if not hasattr(lib, "topk_slow_counts"):
        rows = ctypes.c_ulonglong()
        if lib.topk_histogram_rows(ctypes.byref(rows)):
            raise RuntimeError("Cannot read TopK histogram counter")
        return {"histogram_rows": rows.value}
    slow = (ctypes.c_ulonglong * 2)()
    pivot = ctypes.c_ulonglong()
    shortlist = ctypes.c_ulonglong()
    if (
        lib.topk_slow_counts(slow)
        or lib.topk_pivot_rows(ctypes.byref(pivot))
        or lib.topk_shortlist_rows(ctypes.byref(shortlist))
    ):
        raise RuntimeError("Cannot read TopK counters")
    return dict(
        histogram_rows=sum(slow), under=slow[0], over=slow[1],
        pivot_rows=pivot.value, shortlist_rows=shortlist.value,
    )


def start_trace(original, manager, *args, **kwargs):
    result = original(manager, *args, **kwargs)
    if getattr(manager, "torch_profiler", None) is not None:
        manager._topk_start_rows = _trace_counts()
    return result


def stop_trace(original, manager, *args, **kwargs):
    profiler = getattr(manager, "torch_profiler", None)
    if profiler is not None and hasattr(manager, "_topk_start_rows"):
        for key, count in _trace_counts().items():
            profiler.add_metadata_json("w3_topk_" + key, str(count - manager._topk_start_rows[key]))
        del manager._topk_start_rows
    return original(manager, *args, **kwargs)


def _span(t):
    start = t.data_ptr()
    end = start + t.element_size() * (
        1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    )
    return start, end


def _check_disjoint(buffer, *others):
    lo, hi = _span(buffer)
    for other in others:
        if other is not None and other.numel() and other.device == buffer.device:
            start, end = _span(other)
            if start < hi and lo < end:
                raise ValueError("Overlapping GLM TopK buffers")


_live = WeakSet()
_lock = Lock()


@dataclass(frozen=True, eq=False)
class GlmTopKWorkspace:
    storage: torch.Tensor
    scratch_bytes: int
    gather_rows: int = 0
    tp: int = 1
    output_rows: int = 0
    output_slots: int = 0
    _outputs: WeakValueDictionary = field(default_factory=WeakValueDictionary, init=False, repr=False)

    def __post_init__(self):
        buf = self.storage
        if (
            buf.dtype != torch.uint8
            or buf.ndim != 1
            or not buf.is_contiguous()
            or buf.data_ptr() % _ALIGNMENT
            or self.scratch_bytes % _ALIGNMENT
            or self.scratch_bytes < 0
            or self.gather_rows < 0
            or self.tp < 1
            or self.output_rows < 0
            or self.output_slots < 0
        ):
            raise ValueError(
                "Expected 128-byte aligned contiguous GLM TopK uint8 workspace"
            )
        if buf.numel() < self._output_start + self.output_slots * self.output_rows * K * 4:
            raise ValueError("Insufficient GLM TopK workspace capacity")
        with _lock:
            if buf.numel():
                _check_disjoint(buf, *(ws.storage for ws in _live))
                _live.add(self)

    @property
    def _output_start(self):
        return self.scratch_bytes + (self.tp + 1) * self.gather_rows * K * 4

    @classmethod
    def reserve(cls, device, rows, width, tp=1, *, output_slots=2):
        if tp < 1:
            raise ValueError("Invalid GLM attention TP size")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Reserve GLM TopK workspace before HIP Graph capture")
        per_rank = (rows + tp - 1) // tp if 1 < tp <= rows else 0
        sizes = {rows, per_rank, rows // tp}
        if rows > 128 and 131072 <= width < 262144:
            sizes.add(128)
        scratch = max(plan_top2048(n, width).nbytes for n in sizes)
        if output_slots < 0:
            raise ValueError("Invalid GLM TopK output slot count")
        size = scratch + ((tp + 1) * per_rank + output_slots * rows) * K * 4
        _entry()
        storage = torch.empty(size + _ALIGNMENT - 1, device=device, dtype=torch.uint8)
        storage = storage.narrow(0, -storage.data_ptr() % _ALIGNMENT, size)
        return cls(storage, scratch, per_rank, tp, rows, output_slots)

    def capture_output(self, rows):
        if rows > self.output_rows:
            raise RuntimeError("Insufficient static GLM TopK output capacity")
        with _lock:
            for slot in range(self.output_slots):
                if slot in self._outputs:
                    continue
                start = self.storage.storage_offset() + self._output_start + slot * self.output_rows * K * 4
                buf = self.storage.untyped_storage()[start : start + rows * K * 4]
                out = self.storage.view(torch.int32).detach().set_(buf, 0, (rows, K))
                self._outputs[slot] = buf
                return out
        raise RuntimeError("Reserve more GLM TopK output slots or provide a disjoint out tensor")

    def scratch(self, plan, scores, *tensors):
        if self.storage.device != scores.device or self.scratch_bytes < plan.nbytes:
            raise RuntimeError("Insufficient Wave3 TopK workspace on this device")
        if self.storage.numel():
            _check_disjoint(self.storage, scores, *tensors)
        return self.storage[: plan.nbytes] if plan.nbytes else None

    def gather_buffers(self, rows, tp, output):
        if (
            self.tp != tp
            or self.gather_rows < rows
            or self.storage.device != output.device
        ):
            raise RuntimeError("Insufficient static GLM TopK gather capacity")
        _check_disjoint(self.storage, output)
        used = (tp + 1) * rows * K * 4
        buf = (
            self.storage.narrow(0, self.scratch_bytes, used)
            .view(torch.int32)
            .view(-1, K)
        )
        return buf[:rows], buf[rows : (tp + 1) * rows]


def glm_top2048(
    scores,
    lengths,
    *,
    starts=None,
    requests=None,
    pages=None,
    page_size=1,
    offsets=None,
    raw=None,
    workspace=None,
    record=None,
    out=None,
    sample_mode=_SAMPLE_MODE,
    trace=None,
):
    """Select local IDs in ascending order, then apply PAGED or RAGGED mapping.

    starts only shifts the score reads. record holds exact candidate counts
    before fallback, or the valid length for rows no longer than K.
    """
    if sample_mode not in (0, 1, 2):
        raise ValueError("Expected TopK sample mode 0, 1 or 2")
    if trace is None:
        trace = _DIAG or _TRACE
    rows, width = scores.shape
    if (
        scores.dtype != torch.float32
        or scores.stride(1) != 1
        or scores.stride(0) < width
        or (pages is not None and offsets is not None)
        or (requests is not None and pages is None)
        or lengths is None
    ):
        raise ValueError("Invalid GLM TopK score layout or mapping")
    if pages is not None and (
        pages.ndim != 2
        or pages.dtype != torch.int32
        or pages.device != scores.device
        or pages.stride(1) != 1
        or (rows and not len(pages))
        or (requests is None and len(pages) != rows)
        or not 1 <= page_size <= 1 << 30
        or page_size & (page_size - 1)
    ):
        raise ValueError("Invalid GLM TopK page table or page size")
    inputs = (scores, lengths, starts, requests, pages, offsets)
    for vector in (lengths, starts, requests, offsets, record):
        if vector is not None and (
            vector.shape != (rows,)
            or vector.dtype != torch.int32
            or (vector is record and not vector.is_contiguous())
            or vector.device != scores.device
        ):
            raise ValueError(
                "GLM TopK requires one int32 value per row and a contiguous record"
            )
    for dest in (raw, out):
        if dest is not None and (
            dest.shape != (rows, K)
            or dest.dtype != torch.int32
            or not dest.is_contiguous()
            or dest.device != scores.device
        ):
            raise ValueError("Invalid GLM TopK output")
    for dest in (raw, record, out):
        if dest is not None and dest.numel():
            _check_disjoint(dest, *inputs)
            inputs += (dest,)
    if not rows:
        return out if out is not None else lengths.view(0, 1).expand(0, K)
    with torch.cuda.device(scores.device):
        plan = plan_top2048(rows, width)
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            os.environ.get("SGLANG_HCU_GLM54_PREFILL_REPAIR") == "1"
            and not capturing and not trace and starts is not None
            and raw is None and record is None and out is None
            and width >= 4096 and scores.stride(0) % 4 == 0 and scores.data_ptr() % 16 == 0
            and (pages is not None or offsets is not None)
        ):
            from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_hcu

            ids = topk_transform_ragged_hcu(
                scores, lengths.contiguous(), row_starts=starts.contiguous(),
                out_offsets=offsets.contiguous() if offsets is not None else torch.zeros_like(lengths.contiguous()),
            )
            if pages is not None:
                requests = requests.contiguous() if requests is not None else None
                fn = _map_exact()
                status = fn(
                    ids.data_ptr(), requests.data_ptr() if requests is not None else None,
                    pages.data_ptr(), rows, *pages.shape, pages.stride(0), page_size,
                    torch.cuda.current_stream().cuda_stream,
                )
                if status:
                    raise RuntimeError(f"GLM exact TopK page mapping failed with code {status}")
            return ids
        if capturing and (
            workspace is None or not _entry.cache_info().currsize
        ):
            raise RuntimeError("Reserve GLM TopK v3 workspace before HIP Graph capture")
        if workspace is None:
            workspace = GlmTopKWorkspace.reserve(scores.device, rows, width, output_slots=0)
        scratch = workspace.scratch(plan, *inputs)
        if capturing and any(
            t is not None and not t.is_contiguous() for t in (lengths, starts, offsets, requests)
        ):
            raise RuntimeError("Prepare contiguous GLM TopK vectors before HIP Graph capture")
        if pages is not None and pages.shape[1] * page_size < width:
            checks = scratch[: rows + 1].view(torch.bool)
            torch.le(lengths, pages.shape[1] * page_size, out=checks[:rows])
            torch.all(checks[:rows], dim=0, out=checks[rows])
            torch._assert_async(checks[rows], "Insufficient GLM page columns")
        if out is None:
            out = workspace.capture_output(rows) if capturing else scores.new_empty(
                (rows, K), dtype=torch.int32
            )
        if record is None:
            record = scratch[plan.native_bytes : plan.native_bytes + rows * 4].view(
                torch.int32
            )
        lengths, starts, offsets, requests = (
            t.contiguous() if t is not None else None
            for t in (lengths, starts, offsets, requests)
        )
        tensors = (
            scores,
            lengths,
            starts,
            offsets,
            requests,
            pages,
            out,
            raw,
            record,
            scratch,
        )
        # PAGED consumes physical token slots (mode 1), never page numbers (mode 2).
        page_dims = (
            (*pages.shape, pages.stride(0), page_size, 1)
            if pages is not None
            else (0, 0, 0, 1, 0)
        )
        fn = _entry()
        if not fn.extended and (sample_mode or plan.selector):
            raise RuntimeError("Rebuild indexer_topk_v3.so for extended selection")
        options = (plan.selector, sample_mode, int(trace)) if fn.extended else ()
        status = fn(
            *(v.data_ptr() if v is not None else None for v in tensors),
            plan.native_bytes,
            rows,
            width,
            scores.stride(0),
            *page_dims,
            torch.cuda.current_stream().cuda_stream,
            *options,
        )
        if status:
            raise RuntimeError(f"GLM TopK v3 HIP launch failed with code {status}")
        if trace and _DIAG and width > CAP and not torch.cuda.is_current_stream_capturing():
            # Diagnostic runs only. This host read must never enter performance runs.
            n, counts = torch.stack((lengths, record)).cpu()
            live = n > CAP
            logging.getLogger(__name__).info(
                "V3 device=%s rows=%d width=%d sampled=%d under=%d over=%d peak=%d",
                scores.device,
                rows,
                width,
                live.sum(),
                (live & (counts < K)).sum(),
                (live & (counts > CAP)).sum(),
                counts.max(),
            )
        return out
