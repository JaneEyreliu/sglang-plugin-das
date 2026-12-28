from __future__ import annotations

import weakref

import torch

from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.platforms import current_platform


class RatioAllocator(DeepSeekV4HiSparseTokenToKVPoolAllocator):
    def __init__(self, logical_attn_allocator, compress_ratio):
        self.logical_attn_allocator = logical_attn_allocator
        self._kvcache = logical_attn_allocator.get_kvcache()
        self.compress_ratio = compress_ratio
        self.hisparse_kvcache = self._kvcache.kv_pools[compress_ratio]
        if self.hisparse_kvcache.compress_ratio != compress_ratio:
            raise ValueError("V4.1 HiSparse pool compression ratio mismatch")
        self._size_full = logical_attn_allocator.size_full
        self._size_hisparse = self.hisparse_kvcache.size
        self.dtype = logical_attn_allocator.dtype
        self.device = logical_attn_allocator.device
        self.page_size = logical_attn_allocator.page_size
        self.hisparse_page_size = self.hisparse_kvcache.page_size
        allocator_cls = current_platform.get_paged_allocator_cls() or PagedTokenToKVPoolAllocator
        self.hisparse_attn_allocator = allocator_cls(
            self._size_hisparse, self.hisparse_page_size, self.dtype, self.device,
            self.hisparse_kvcache, logical_attn_allocator.need_sort,
        )
        self.full_to_hisparse_device_index_mapping = torch.cat([
            torch.zeros(
                self._size_full // compress_ratio + self.hisparse_page_size,
                dtype=torch.int64, device=self.device,
            ),
            torch.tensor([-1], dtype=torch.int64, device=self.device),
        ])
        self.need_sort = logical_attn_allocator.need_sort
        self.free_pages = self.release_pages = None
        self.free_group = None
        self.full_free_group = []
        self.hisparse_attn_allocator.clear()
        self.hisparse_kvcache.register_mapping(
            weakref.proxy(self.full_to_hisparse_device_index_mapping)
        )


class DeepSeekV41HiSparseTokenToKVPoolAllocator(DeepSeekV4HiSparseTokenToKVPoolAllocator):
    def __init__(self, logical_attn_allocator):
        self.logical_attn_allocator = logical_attn_allocator
        self._kvcache = logical_attn_allocator.get_kvcache()
        self._size_full = logical_attn_allocator.size_full
        self.page_size = logical_attn_allocator.page_size
        self.hisparse_page_size = self.page_size
        self.dtype = logical_attn_allocator.dtype
        self.device = logical_attn_allocator.device
        self.need_sort = logical_attn_allocator.need_sort
        self.ratio_allocators = {
            ratio: RatioAllocator(logical_attn_allocator, ratio)
            for ratio, sources in self._kvcache.sources_by_ratio.items()
            if ratio in (1, 2) and sources
        }
        if not self.ratio_allocators:
            raise ValueError("V4.1 HiSparse requires at least one C1/C2 KV source")
        self.free_pages = self.release_pages = None
        self.clear()

    def clear(self):
        self.logical_attn_allocator.clear()
        for allocator in self.ratio_allocators.values():
            allocator.hisparse_attn_allocator.clear()
            allocator.full_to_hisparse_device_index_mapping[:-1].zero_()
        self.free_group = None
        self.full_free_group = []

    def full_available_size(self):
        return self.logical_attn_allocator.full_available_size()

    def available_size(self):
        return self.logical_attn_allocator.available_size()

    def available_request_buffers(self, device_buffer_size):
        return min(
            allocator.hisparse_attn_allocator.available_size()
            // (device_buffer_size + allocator.hisparse_page_size + getattr(self, "spec_scratch_size", 0))
            for allocator in self.ratio_allocators.values()
        )

    def alloc_extend(self, *args, **kwargs):
        return self.logical_attn_allocator.alloc_extend(*args, **kwargs)

    def free(self, free_index):
        if free_index.numel() == 0:
            return
        if self.free_group is None:
            self.logical_attn_allocator.free(free_index)
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

    def free_hisparse(self, free_indices):
        raise RuntimeError("V4.1 HiSparse hot buffers are owned by the coordinator")

    def debug_print(self):
        return self.logical_attn_allocator.debug_print() + ", ".join(
            f"C{ratio} hot available: {allocator.hisparse_attn_allocator.available_size()}"
            for ratio, allocator in self.ratio_allocators.items()
        )
