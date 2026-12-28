# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from weakref import WeakSet

import torch

K = 2048
_ALIGNMENT = 128


@dataclass(frozen=True)
class TopKPlan:
    split: int
    nbytes: int


def plan_top2048(rows: int, width: int, cus: int) -> TopKPlan:
    if rows < 0 or width < 0 or cus <= 0:
        raise ValueError("Invalid GLM TopK dimensions or CU count")
    budget = min(32, cus // max(rows, 1), width // 8192)
    if not rows or budget < 4:
        return TopKPlan(1, 0)
    split = 1 << (budget.bit_length() - 1)
    return TopKPlan(split, rows * (4096 * split + 2 * 4096 + 32) * 4)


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
        ):
            raise ValueError(
                "Expected 128-byte aligned contiguous GLM TopK uint8 workspace"
            )
        if buf.numel() < self.scratch_bytes + (self.tp + 1) * self.gather_rows * K * 4:
            raise ValueError("Insufficient GLM TopK workspace capacity")
        with _lock:
            if buf.numel():
                _check_disjoint(buf, *(ws.storage for ws in _live))
                _live.add(self)

    @classmethod
    def reserve(cls, device, rows, width, tp=1):
        if tp < 1:
            raise ValueError("Invalid GLM attention TP size")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Reserve GLM TopK workspace before HIP Graph capture")
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        per_rank = (rows + tp - 1) // tp if 1 < tp <= rows else 0
        sizes = {rows, per_rank, rows // tp}
        scratch = max(plan_top2048(n, width, cus).nbytes for n in sizes)
        size = scratch + (tp + 1) * per_rank * K * 4
        _jit_glm_top2048()
        storage = torch.empty(size + _ALIGNMENT - 1, device=device, dtype=torch.uint8)
        storage = storage.narrow(0, -storage.data_ptr() % _ALIGNMENT, size)
        return cls(storage, scratch, per_rank, tp)

    def scratch(self, plan, scores, *tensors):
        if self.storage.device != scores.device or self.scratch_bytes < plan.nbytes:
            raise RuntimeError("Missing capacity on this device for GLM TopK split")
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


@lru_cache(maxsize=1)
def _jit_glm_top2048():
    from sglang.kernels.jit.utils import load_jit
    from hcu_sglang.jit_overlay_loader import around_load_jit

    return around_load_jit(
        load_jit,
        "glm_top2048_v2",
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=[("transform_glm2048", "TopKKernel<false>::transform_glm2048")],
        extra_cuda_cflags=["-DSGL_GLM_TOP2048"],
    )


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
):
    rows, width = scores.shape
    if (
        scores.dtype != torch.float32
        or scores.stride(1) != 1
        or scores.stride(0) < width
        or (pages is not None and offsets is not None)
        or (requests is not None and pages is None)
    ):
        raise ValueError("Invalid GLM TopK score layout or mapping")
    if pages is not None and (
        pages.ndim != 2
        or pages.dtype != torch.int32
        or pages.device != scores.device
        or pages.stride(1) != 1
        or (requests is None and len(pages) != rows)
        or page_size < 1
        or page_size & (page_size - 1)
    ):
        raise ValueError("Invalid GLM TopK page table or page size")
    for vector in (lengths, starts, requests, offsets):
        if vector is not None and (
            vector.shape != (rows,)
            or vector.dtype != torch.int32
            or not vector.is_contiguous()
            or vector.device != scores.device
        ):
            raise ValueError("GLM TopK requires one contiguous int32 value per row")
    if pages is not None:
        capacity = pages.shape[1] * page_size
        if not capacity or capacity < width:
            torch._assert_async(
                (lengths <= capacity).all(), "Insufficient GLM page columns"
            )
    if raw is not None:
        if (
            raw.shape != (rows, K)
            or raw.dtype != torch.int32
            or not raw.is_contiguous()
            or raw.device != scores.device
        ):
            raise ValueError("Invalid GLM TopK raw output")
        _check_disjoint(raw, scores, lengths, starts, requests, pages, offsets)
    if not rows:
        return scores.new_empty((0, K), dtype=torch.int32)
    plan = plan_top2048(
        rows,
        width,
        torch.cuda.get_device_properties(scores.device).multi_processor_count,
    )
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Missing preallocated GLM TopK workspace during HIP Graph capture"
            )
        scratch = (
            scores.new_empty(plan.nbytes, dtype=torch.uint8) if plan.nbytes else None
        )
    else:
        scratch = workspace.scratch(
            plan, scores, lengths, starts, requests, pages, offsets, raw
        )
    out = scores.new_empty((rows, K), dtype=torch.int32)
    _jit_glm_top2048().transform_glm2048(
        scores,
        lengths,
        out,
        starts,
        requests,
        pages,
        offsets,
        raw,
        scratch,
        page_size,
        plan.split,
    )
    return out
