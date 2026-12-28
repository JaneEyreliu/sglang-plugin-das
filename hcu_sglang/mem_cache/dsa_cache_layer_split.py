# Copyright 2023-2026 SGLang Team
# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Layer-sharded DSA KV cache pool for context-parallel prefill.

``LayerSplitDSATokenToKVPool`` splits the DSA (DeepSeek Sparse Attention) GPU
KV/indexer cache layers across context-parallel (CP) ranks so that each rank
only materializes the layers it owns, reducing per-rank KV memory. When a rank
needs to read a layer it does not own, the owning rank broadcasts that layer's
buffer into a small per-rank remote scratch buffer.

This subclass keeps the core ``KVCache`` / ``MLATokenToKVPool`` /
``DSATokenToKVPool`` pools untouched: all sharding, broadcast, and remote-scratch
bookkeeping lives here. Layer split is only ever enabled for DSA MLA models on
PD prefill workers under prefill-CP (see
``sglang.srt.layers.cp.utils.is_glm_dsa_cache_layer_split_enabled``).
"""

from __future__ import annotations

import logging
import os
import weakref
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from hcu_sglang.glm54.pages import ActivePages
from hcu_sglang.mem_cache.dsa_index_cache_mode import (
    IndexKCacheMode,
    quantize_and_store_index_k_int8,
)
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from hcu_sglang.mem_cache.dsa_index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    GPU_MEMORY_TYPE_KV_CACHE,
    DSATokenToKVPool,
    MLATokenToKVPool,
    RadixAttention,
    get_tensor_size_bytes,
    maybe_detect_oob,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import LayerDoneCounter

logger = logging.getLogger(__name__)


@dataclass(eq=False, frozen=True)
class MainKVPagePlan:
    """Physical pages needed by one ordinary prefill ForwardBatch.

    ``history_page_ids`` is the unique payload copied from the layer owner.
    ``all_page_ids`` additionally contains pages receiving this step's newly
    computed KV.  Object identity deliberately serves as the batch identity.
    """

    history_page_ids: torch.Tensor
    all_page_ids: torch.Tensor


def _build_unique_physical_pages(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sequence_lens: Sequence[int],
    page_size: int,
) -> torch.Tensor:
    """Collect one physical page ID per logical page and remove duplicates."""

    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if req_to_token.ndim != 2:
        raise ValueError(
            f"req_to_token must be 2-D, got shape={tuple(req_to_token.shape)}"
        )

    batch_size = len(sequence_lens)
    if batch_size == 0:
        return torch.empty(0, dtype=torch.long, device=req_to_token.device)
    if req_pool_indices.numel() < batch_size:
        raise ValueError(
            "req_pool_indices is shorter than sequence_lens: "
            f"{req_pool_indices.numel()} < {batch_size}"
        )

    page_counts = []
    for sequence_len in sequence_lens:
        sequence_len = int(sequence_len)
        if sequence_len < 0:
            raise ValueError(
                f"sequence length must be non-negative, got {sequence_len}"
            )
        page_counts.append((sequence_len + page_size - 1) // page_size)

    total_pages = sum(page_counts)
    if total_pages == 0:
        return torch.empty(0, dtype=torch.long, device=req_to_token.device)

    max_pages = max(page_counts)
    if (max_pages - 1) * page_size >= req_to_token.shape[1]:
        raise ValueError(
            "sequence length exceeds req_to_token capacity: "
            f"max_pages={max_pages}, page_size={page_size}, "
            f"capacity={req_to_token.shape[1]}"
        )

    device = req_to_token.device
    page_counts_tensor = torch.tensor(page_counts, dtype=torch.long, device=device)
    request_rows = torch.repeat_interleave(
        req_pool_indices[:batch_size].to(device=device, dtype=torch.long),
        page_counts_tensor,
        output_size=total_pages,
    )
    request_page_starts = torch.cumsum(page_counts_tensor, dim=0) - page_counts_tensor
    repeated_page_starts = torch.repeat_interleave(
        request_page_starts,
        page_counts_tensor,
        output_size=total_pages,
    )
    logical_pages = (
        torch.arange(total_pages, dtype=torch.long, device=device)
        - repeated_page_starts
    )
    physical_page_starts = req_to_token[request_rows, logical_pages * page_size]
    physical_pages = torch.div(
        physical_page_starts, page_size, rounding_mode="floor"
    ).to(torch.long)
    # Physical page 0 is the pool's padded/dummy page, never request history.
    return torch.unique(physical_pages[physical_pages > 0], sorted=True).contiguous()


def build_main_kv_page_plan(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: Sequence[int],
    current_locs: torch.Tensor,
    page_size: int,
) -> MainKVPagePlan:
    """Build the deterministic, CP-global compact layout for one batch.

    The ForwardBatch request metadata remains global when NSA prefill CP splits
    query tokens, so every rank independently obtains the same two sorted page
    sets without a metadata collective.
    """

    history_page_ids = _build_unique_physical_pages(
        req_to_token,
        req_pool_indices,
        prefix_lens,
        page_size,
    )
    current_locs = current_locs.reshape(-1)
    valid_current_locs = current_locs[current_locs >= 0]
    current_page_ids = torch.unique(
        torch.div(valid_current_locs, page_size, rounding_mode="floor").to(torch.long),
        sorted=True,
    )
    current_page_ids = current_page_ids[current_page_ids > 0]
    all_page_ids = torch.unique(
        torch.cat((history_page_ids, current_page_ids)), sorted=True
    ).contiguous()
    return MainKVPagePlan(
        history_page_ids=history_page_ids,
        all_page_ids=all_page_ids,
    )


class LayerSplitIndexKeyCache(IndexKeyCache):
    def _supports_linear_pages(self, pool):
        # GLM Loop's LightOp writer stores 64 x 128 K bytes followed by
        # 64 fp32 scales. A page broadcast never preshuffles those bytes.
        return (
            pool.layer_owners is not None
            and pool.kv_cache_dim == 656
            and pool.page_size == pool.index_page_size
        )

    def __init__(self, pool: LayerSplitDSATokenToKVPool, index_buf_size: int):
        num_pages = (index_buf_size + pool.page_size + 1) // pool.page_size
        if pool.index_k_cache_mode is IndexKCacheMode.BF16:
            self.pool = pool
            with (
                torch.cuda.use_mem_pool(pool.custom_mem_pool)
                if pool.custom_mem_pool
                else nullcontext()
            ):
                self.buffer = [
                    torch.zeros(
                        self._buffer_shape(self._layer_num_pages(i, num_pages)),
                        dtype=self._buffer_dtype(),
                        device=pool.device,
                    )
                    for i in range(pool.indexer_layer_num)
                ]
        else:
            super().__init__(pool, index_buf_size)

        with (
            torch.cuda.use_mem_pool(pool.custom_mem_pool)
            if pool.custom_mem_pool
            else nullcontext()
        ):
            self.remote_buffer = torch.zeros(
                self._buffer_shape(num_pages),
                dtype=self._buffer_dtype(),
                device=pool.device,
            )
        self.remote_layer_id: Optional[int] = None
        self.pending_event = pool.device_module.Event()
        self.pending_layer_id: Optional[int] = None
        self.pending_broadcast = False

    def _buffer_shape(self, num_pages: int) -> tuple[int, ...]:
        if self.pool.index_k_cache_mode is IndexKCacheMode.BF16:
            return (
                num_pages,
                self.pool.page_size,
                1,
                self.pool.index_head_dim,
            )
        return super()._buffer_shape(num_pages)

    def _buffer_dtype(self) -> torch.dtype:
        if self.pool.index_k_cache_mode is IndexKCacheMode.BF16:
            return self.pool.index_k_buffer_dtype
        return self.pool.index_k_with_scale_buffer_dtype

    def _layer_num_pages(self, layer_idx: int, num_pages: int) -> int:
        layer_id = self.pool.indexer_layer_ids[layer_idx]
        return (
            super()._layer_num_pages(layer_idx, num_pages)
            if self.pool._is_layer_owned(layer_id)
            else 0
        )

    def clear(self) -> None:
        super().clear()
        del self.remote_buffer

    def move(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        if tgt_loc.numel() == 0:
            return
        # The owner buffers are about to change outside the regular mirrored
        # write path, so no cached remote layer remains valid.
        self.finalize_pending(set_remote_layer_id=False)
        self.remote_layer_id = None
        if self.pool.index_k_cache_mode is IndexKCacheMode.BF16:
            tgt_loc_flat = tgt_loc.view(-1).long()
            src_loc_flat = src_loc.view(-1).long()
            for index_k in self.buffer:
                if index_k.shape[0] == 0:
                    continue
                flat_index_k = index_k.view(-1, 1, self.pool.index_head_dim)
                flat_index_k[tgt_loc_flat] = flat_index_k[src_loc_flat]
            return

        super().move(tgt_loc, src_loc)

    def get_buffer(self, layer_id: int) -> torch.Tensor:
        if self.pool.layer_transfer_counter is not None:
            self.pool.layer_transfer_counter.wait_until(
                layer_id - self.pool.start_layer
            )
        remote_buffer = self.get_broadcastable_buffer(layer_id)
        if self.pool._compact_index_k_enabled and self.pool._is_layer_owned(layer_id):
            # Still participate in the collective before reading persistent
            # physical pages. The owner need not mirror current K into scratch.
            return self.buffer[self.pool._get_indexer_cache_index(layer_id)]
        return remote_buffer

    def get_write_buffer(self, layer_id: int) -> torch.Tensor:
        if not self.prepare_remote_write(layer_id):
            # Correctness fallback for a missed prefetch. Broadcast history
            # before any rank writes this step's new Index-K into scratch.
            self.get_broadcastable_buffer(layer_id)

        if self.pool._is_layer_owned(layer_id):
            return super().get_write_buffer(layer_id)

        # Non-owner local buffers have zero rows. HCU still needs to run the
        # fused Q/K quant kernel to produce Q, so write this step's Index-K
        # directly into the already-prefetched remote scratch.
        return self.remote_buffer

    def commit_write_buffer(self, layer_id: int, loc: torch.Tensor) -> None:
        """Mirror an owner's fused Index-K writes into prefetched scratch."""

        if not self.pool._is_layer_owned(layer_id) or not self.prepare_remote_write(
            layer_id
        ):
            return
        if self.pool._compact_index_k_enabled:
            # Compact consumers on the owner read its persistent buffer directly.
            return

        loc = loc.reshape(-1)
        if getattr(self, "_hcu_linear_fp8_index_cache", False):
            # The G128 allocator reserves physical page zero. Mirror its own
            # bytes for padded positions, keeping even the fallback shape fixed.
            loc = loc.clamp_min(0).long()
        else:
            loc = loc[loc >= 0].to(torch.long)
        if loc.numel() == 0:
            return

        local_buffer = self.buffer[self.pool._get_indexer_cache_index(layer_id)]
        index_page_size = self.pool.index_page_size
        page_indices = torch.div(loc, index_page_size, rounding_mode="floor")
        token_offsets = loc % index_page_size
        k_bytes_per_page = index_page_size * self.pool.index_head_dim
        scale_bytes_per_token = (
            self.pool.index_head_dim
            // self.pool.quant_block_size
            * torch.float32.itemsize
        )

        local_k = local_buffer[:, :k_bytes_per_page].view(
            -1, index_page_size, self.pool.index_head_dim
        )
        remote_k = self.remote_buffer[:, :k_bytes_per_page].view(
            -1, index_page_size, self.pool.index_head_dim
        )
        remote_k[page_indices, token_offsets] = local_k[page_indices, token_offsets]

        local_scale = local_buffer[:, k_bytes_per_page:].view(
            -1, index_page_size, scale_bytes_per_token
        )
        remote_scale = self.remote_buffer[:, k_bytes_per_page:].view(
            -1, index_page_size, scale_bytes_per_token
        )
        remote_scale[page_indices, token_offsets] = local_scale[
            page_indices, token_offsets
        ]

    def get_k_and_scale(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        buf = self.get_buffer(layer_id)
        self.pool.prefetch_kv_buffer(layer_id)
        if getattr(self, "_hcu_linear_fp8_index_cache", False):
            if (
                page_indices.ndim != 2
                or page_indices.size(0) != seq_len_tensor.numel()
                or max_seq_len > page_indices.size(1) * self.pool.index_page_size
            ):
                raise ValueError("Invalid linear Index-K page table")
            columns = torch.arange(page_indices.size(1), device=buf.device)
            live = columns * self.pool.index_page_size < seq_len_tensor.reshape(-1, 1)
            valid = (page_indices > 0) & (page_indices < buf.size(0))
            torch._assert_async((valid | ~live).all(), "Unmapped live Index-K page")
            page_indices = page_indices.masked_fill(~valid, 0).contiguous()
        return self._k_and_scale_reader()(
            self.pool,
            buf,
            page_indices=page_indices,
            seq_len_tensor=seq_len_tensor,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )

    def store_quantized(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        if not self.prepare_remote_write(layer_id):
            self.get_broadcastable_buffer(layer_id)
        if not (
            self.pool._compact_index_k_enabled and self.pool._is_layer_owned(layer_id)
        ):
            self._store_quantized_buffer(
                buf=self.remote_buffer,
                loc=self.pool.translate_index_k_write_loc(layer_id, loc),
                index_k=index_k,
                index_k_scale=index_k_scale,
            )
        if self.pool._is_layer_owned(layer_id):
            super().store_quantized(layer_id, loc, index_k, index_k_scale)

    def store_bf16(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Store BF16 Index-K into the read buffer and the owner's shard."""

        if not self.prepare_remote_write(layer_id):
            self.get_broadcastable_buffer(layer_id)
        if index_k.dtype != self.pool.index_k_buffer_dtype:
            index_k = index_k.to(self.pool.index_k_buffer_dtype)

        page_indices = loc // self.pool.page_size
        token_offsets = loc % self.pool.page_size
        if not (
            self.pool._compact_index_k_enabled and self.pool._is_layer_owned(layer_id)
        ):
            remote_loc = self.pool.translate_index_k_write_loc(layer_id, loc)
            self.remote_buffer[remote_loc // self.pool.page_size, token_offsets] = (
                index_k
            )
        if self.pool._is_layer_owned(layer_id):
            cache_idx = self.pool._get_indexer_cache_index(layer_id)
            self.buffer[cache_idx][page_indices, token_offsets] = index_k

    def store_int8(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Store INT8 Index-K, quantizing once on the compact owner."""

        if not self.prepare_remote_write(layer_id):
            self.get_broadcastable_buffer(layer_id)
        if not (
            self.pool._compact_index_k_enabled and self.pool._is_layer_owned(layer_id)
        ):
            assert self.pool.index_k_int8_remote_aliases is not None
            remote_int8_k, remote_fp32_scales = self.pool.index_k_int8_remote_aliases
            quantize_and_store_index_k_int8(
                index_k,
                self.remote_buffer,
                self.pool.translate_index_k_write_loc(layer_id, loc),
                page_size=self.pool.index_page_size,
                int8_k=remote_int8_k,
                fp32_scales=remote_fp32_scales,
            )
        if not self.pool._is_layer_owned(layer_id):
            return

        cache_idx = self.pool._get_indexer_cache_index(layer_id)
        local_int8_k, local_fp32_scales = self.pool.index_k_int8_aliases[cache_idx]
        quantize_and_store_index_k_int8(
            index_k,
            self.buffer[cache_idx],
            loc,
            page_size=self.pool.index_page_size,
            int8_k=local_int8_k,
            fp32_scales=local_fp32_scales,
        )

    def finalize_pending(self, *, set_remote_layer_id: bool = True) -> None:
        if not self.pending_broadcast:
            return
        self.pool.device_module.current_stream().wait_event(self.pending_event)
        self.pending_broadcast = False
        if set_remote_layer_id and self.pending_layer_id is not None:
            self.remote_layer_id = self.pending_layer_id
        elif not set_remote_layer_id:
            self.remote_layer_id = None
        self.pending_layer_id = None

    def _broadcast(
        self,
        layer_id: int,
        src_tensor: Optional[torch.Tensor],
        *,
        include_current: bool = False,
    ) -> None:
        if not self.pool._compact_index_k_enabled:
            self.pool._broadcast_tensor_from_owner(
                self.remote_buffer,
                layer_id,
                src_tensor=src_tensor,
                use_layer_broadcast_comm=True,
            )
            return

        page_plan = self.pool._active_main_kv_page_plan
        assert page_plan is not None
        page_ids = (
            self.pool._active_main_kv_compact_page_ids
            if include_current
            else page_plan.history_page_ids
        )
        num_pages = page_ids.numel()
        if num_pages == 0:
            return

        # Reuse Main-KV's history-first page mapping. Broadcast straight into
        # the final read buffer, leaving compact page zero for dummy entries.
        payload = self.remote_buffer[1 : num_pages + 1]
        is_owner = self.pool._is_layer_owned(layer_id)
        if is_owner:
            assert src_tensor is not None
            torch.index_select(src_tensor, 0, page_ids, out=payload)
        if not getattr(self, "compact_history_logged", False):
            logger.info(
                "Compact Index-K direct broadcast: rank=%s layer=%s "
                "pages=%s/%s payload_bytes=%s full_bytes=%s",
                self.pool.layer_shard_rank,
                layer_id,
                num_pages,
                self.remote_buffer.shape[0],
                payload.nbytes,
                self.remote_buffer.nbytes,
            )
            self.compact_history_logged = True
        with torch.profiler.record_function(
            "layersplit_compact_index_broadcast "
            f"layer={layer_id} pages={num_pages} bytes={payload.nbytes}"
        ):
            self.pool._broadcast_tensor_from_owner(
                payload,
                layer_id,
                src_tensor=(payload if is_owner else None),
                use_layer_broadcast_comm=True,
            )

    def prefetch(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
        has_history: bool = True,
    ) -> None:
        """Broadcast Index-K history ahead of its indexer layer."""

        # GLM-5.2 only allocates caches for layers that really run the
        # indexer. skip-topk layers reuse prior results and need no collective.
        if layer_id not in self.pool.indexer_prefetch_layer_ids:
            return
        if self.remote_layer_id == layer_id:
            return
        if self.pending_broadcast:
            if self.pending_layer_id == layer_id:
                return
            self.finalize_pending(set_remote_layer_id=False)

        if not has_history:
            # This step's Index-K writes will populate every location read by
            # the indexer. Page zero was initialized when scratch was created.
            self.remote_layer_id = layer_id
            return

        cache_idx = self.pool._get_indexer_cache_index(layer_id)
        src_tensor = (
            self.buffer[cache_idx] if self.pool._is_layer_owned(layer_id) else None
        )
        transfer_counter = layer_transfer_counter or self.pool.layer_transfer_counter
        transfer_idx = (
            layer_transfer_idx
            if layer_transfer_idx is not None
            else layer_id - self.pool.start_layer
        )

        if self.pool.layer_broadcast_comm is None:
            if transfer_counter is not None:
                transfer_counter.wait_until(transfer_idx)
            self._broadcast(layer_id, src_tensor)
            self.remote_layer_id = layer_id
            return

        self.remote_layer_id = None
        with self.pool._ordered_broadcast(self.pending_event):
            if transfer_counter is not None:
                transfer_counter.wait_until(transfer_idx)
            with torch.profiler.record_function(
                "layersplit_index_k_broadcast "
                f"layer={layer_id} bytes={self.remote_buffer.nbytes}"
            ):
                self._broadcast(layer_id, src_tensor)
        self.pending_layer_id = layer_id
        self.pending_broadcast = True

    def prepare_remote_write(self, layer_id: int) -> bool:
        if self.pending_broadcast:
            self.finalize_pending(set_remote_layer_id=self.pending_layer_id == layer_id)
        return self.remote_layer_id == layer_id

    def invalidate(self, layer_id: int) -> None:
        if self.pending_broadcast and self.pending_layer_id == layer_id:
            self.finalize_pending(set_remote_layer_id=False)
        if self.remote_layer_id == layer_id:
            self.remote_layer_id = None

    def get_broadcastable_buffer(self, layer_id: int) -> torch.Tensor:
        if self.pending_broadcast:
            self.finalize_pending(set_remote_layer_id=self.pending_layer_id == layer_id)
        if self.remote_layer_id != layer_id:
            # Index-K and Main-KV share the dedicated communicator. A fallback
            # on the current stream must follow all side-stream collectives.
            self.pool._drain_pending_layer_broadcasts(discard_index=True)
            # Stores can reach this fallback without going through get_buffer.
            # Order the owner pack after HiCache reload on this stream too.
            if self.pool.layer_transfer_counter is not None:
                self.pool.layer_transfer_counter.wait_until(
                    layer_id - self.pool.start_layer
                )
            cache_idx = self.pool._get_indexer_cache_index(layer_id)
            src_tensor = (
                self.buffer[cache_idx] if self.pool._is_layer_owned(layer_id) else None
            )
            # A read fallback can run after current K was written. Bootstrap
            # all compact pages, as the Main-KV fallback does, then mirror any
            # subsequent non-owner writes into these same compact slots.
            self._broadcast(layer_id, src_tensor, include_current=True)
            self.remote_layer_id = layer_id
        return self.remote_buffer

    def state_buf_infos(self):
        owned_cache_indices = [
            cache_idx
            for cache_idx, layer_id in enumerate(self.pool.indexer_layer_ids)
            if self.pool._is_layer_owned(layer_id)
        ]
        data_ptrs = [self.buffer[i].data_ptr() for i in owned_cache_indices]
        data_lens = [self.buffer[i].nbytes for i in owned_cache_indices]
        item_lens = [self._item_len(i) for i in owned_cache_indices]
        return data_ptrs, data_lens, item_lens

    def cpu_copy(self, indices):
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        index_k_cpu = []
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for layer_id in range(self.pool.indexer_layer_num):
            index_k_cpu.append([])
            if self.buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = self.buffer[layer_id][chunk_page_indices].to(
                    "cpu", non_blocking=True
                )
                index_k_cpu[-1].append(idx_cpu)
        torch.cuda.synchronize()
        return index_k_cpu

    def load_cpu_copy(self, index_k_cpu, indices) -> None:
        page_indices = indices[:: self.pool.page_size] // self.pool.page_size
        torch.cuda.synchronize()
        chunk_size = self.pool.cpu_offloading_chunk_size
        page_chunk_size = max(1, chunk_size // self.pool.page_size)
        for layer_id in range(self.pool.indexer_layer_num):
            if self.buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(page_indices), page_chunk_size):
                chunk_page_indices = page_indices[i : i + page_chunk_size]
                idx_cpu = index_k_cpu[layer_id][i // page_chunk_size]
                assert idx_cpu.shape[0] == len(chunk_page_indices)
                idx_chunk = idx_cpu.to(self.buffer[layer_id].device, non_blocking=True)
                self.buffer[layer_id][chunk_page_indices] = idx_chunk
        torch.cuda.synchronize()


class _LayerSplitMLA:
    index_key_cache = None

    def __init__(
        self,
        *args,
        layer_shard_rank: int,
        layer_shard_size: int,
        layer_shard_rank_offset: int = 0,
        layer_split_scratch_source: Optional[LayerSplitDSATokenToKVPool] = None,
        layer_owners: Optional[Sequence[int]] = None,
        **kwargs,
    ):
        if (
            layer_shard_rank is None
            or layer_shard_size <= 1
            or not 0 <= layer_shard_rank < layer_shard_size
        ):
            raise ValueError("LayerSplit requires a valid CP rank and shard size > 1")
        self.layer_owners = None if layer_owners is None else tuple(layer_owners)
        if self.layer_owners is not None and (
            layer_shard_rank_offset or layer_split_scratch_source is not None
        ):
            raise ValueError("Explicit CP owners require independent bank scratch and no rank offset")
        self.layer_shard_rank = layer_shard_rank
        self.layer_shard_size = layer_shard_size
        if not 0 <= layer_shard_rank_offset < layer_shard_size:
            raise ValueError("LayerSplit rank offset must be inside the CP group")
        self.layer_shard_rank_offset = layer_shard_rank_offset
        self.layer_split_scratch_source = layer_split_scratch_source
        self.shares_layer_split_scratch = layer_split_scratch_source is not None
        # Only Main-KV storage is shared. Each pool keeps its own page mapping,
        # indexer scratch, communicator, stream and validity state.
        self._main_kv_scratch_user = None
        self._main_kv_scratch_stream = None
        self._compact_index_k_enabled = False
        self.layer_shard_enabled = True
        self.layer_broadcast_comm = None
        super().__init__(*args, **kwargs)
        if self.layer_owners is not None:
            return
        # First global layer index owned by this rank (used by PD transfer to
        # label the contiguous owned-buffer range).
        my_start, _ = self._owned_local_layer_range()
        self.layer_shard_start = self.start_layer + my_start

    # ---- layer ownership helpers ------------------------------------------

    def _local_layer_idx(self, layer_id: int) -> int:
        return layer_id - self.start_layer

    def _owned_local_layer_range(self) -> tuple[int, int]:
        if self.layer_owners is not None:
            raise ValueError("Explicit CP owners have no contiguous layer range")
        return get_layer_shard_range(
            (self.layer_shard_rank - self.layer_shard_rank_offset)
            % self.layer_shard_size,
            self.layer_shard_size,
            self.layer_num,
        )

    def _is_layer_owned(self, layer_id: int) -> bool:
        if self.layer_owners is not None:
            return self._get_layer_owner_rank(layer_id) == self.layer_shard_rank
        local_idx = self._local_layer_idx(layer_id)
        owned_start, owned_end = self._owned_local_layer_range()
        return owned_start <= local_idx < owned_end

    def _get_layer_owner_rank(self, layer_id: int) -> int:
        if self.layer_owners is not None:
            local_idx = self._local_layer_idx(layer_id)
            if not 0 <= local_idx < self.layer_num:
                raise ValueError(f"Invalid pool layer {layer_id}")
            return self.layer_owners[local_idx]
        logical_owner = get_layer_owner(
            self._local_layer_idx(layer_id), self.layer_shard_size, self.layer_num
        )
        return (logical_owner + self.layer_shard_rank_offset) % self.layer_shard_size

    def _log_layer_shard_plan(self) -> None:
        if self.layer_owners is not None:
            logger.debug("Layer shard owners: %s", self.layer_owners)
            return
        partitions = []
        for rank in range(self.layer_shard_size):
            logical_rank = (rank - self.layer_shard_rank_offset) % self.layer_shard_size
            st, ed = get_layer_shard_range(
                logical_rank, self.layer_shard_size, self.layer_num
            )
            partitions.append(f"r{rank}:[{st},{ed})")
        my_start, my_end = self._owned_local_layer_range()
        logger.info(
            "Layer shard plan (continuous): "
            f"layer_num={self.layer_num}, shard_size={self.layer_shard_size}, "
            f"rank={self.layer_shard_rank}, local=[{my_start},{my_end}), "
            f"global=[{self.start_layer + my_start},{self.start_layer + my_end}), "
            f"partitions={'; '.join(partitions)}"
        )

    # ---- broadcast plumbing -----------------------------------------------

    def _init_layer_broadcast_comm(self) -> None:
        # With explicit GLM owners the synchronous path already orders both
        # banks on the forward stream and uses the available CP communicator.
        if self.layer_owners is not None and self.kv_cache_dim == 656 and self._sync_prefetch:
            return
        if self.layer_owners is not None and self.kv_cache_dim != 656:
            return
        cp_group = get_parallel().attn_cp_group
        if cp_group.world_size <= 1 or cp_group.pynccl_comm is None:
            return
        if self.layer_owners is not None and cp_group.get_available_pynccl_comm() is None:
            return

        from sglang.srt.distributed.device_communicators.pynccl import (
            PyNcclCommunicator,
        )

        self.layer_broadcast_comm = PyNcclCommunicator(
            group=cp_group.cpu_group,
            device=cp_group.device,
        )
        if not self.layer_broadcast_comm.available:
            self.layer_broadcast_comm = None
            return
        logger.info(
            "Initialized dedicated layer-shard broadcast NCCL communicator: "
            f"rank={cp_group.rank_in_group}, world_size={cp_group.world_size}"
        )

    def _broadcast_tensor_from_owner(
        self,
        tensor: torch.Tensor,
        layer_id: int,
        src_tensor: Optional[torch.Tensor] = None,
        use_layer_broadcast_comm: bool = False,
    ) -> torch.Tensor:
        # Broadcast encoded history pages only; retain physical cache indexing.
        index_cache = getattr(self, "index_key_cache", None)
        page_plan = getattr(self, "_active_main_kv_page_plan", None)
        if (
            self.layer_owners is None
            and os.environ.get("SGLANG_HCU_COMPACT_INDEX_BROADCAST", "1") == "1"
            and index_cache is not None
            and tensor is index_cache.remote_buffer
            and page_plan is not None
        ):
            page_ids = page_plan.history_page_ids
            num_pages = page_ids.numel()
            if num_pages == 0:
                return tensor
            payload_shape = (num_pages, *tensor.shape[1:])
            payload = getattr(index_cache, "compact_history_payload", None)
            if payload is None or tuple(payload.shape) != payload_shape:
                payload = torch.empty(
                    payload_shape, dtype=tensor.dtype, device=tensor.device
                )
                index_cache.compact_history_payload = payload
            # A fallback can reuse the payload on the forward stream after
            # allocation/prefetch on the side stream. Track its last users so
            # resizing for the next batch cannot recycle storage prematurely.
            if payload.is_cuda:
                payload.record_stream(torch.cuda.current_stream(payload.device))
                if not getattr(index_cache, "compact_history_logged", False):
                    logger.info(
                        "Compact Index-K history broadcast: rank=%s layer=%s "
                        "pages=%s/%s payload_bytes=%s full_bytes=%s",
                        self.layer_shard_rank, layer_id, num_pages,
                        tensor.shape[0], payload.nbytes, tensor.nbytes,
                    )
                    index_cache.compact_history_logged = True
            owner_rank = self._get_layer_owner_rank(layer_id)
            is_owner = self.layer_shard_rank == owner_rank
            if is_owner:
                assert src_tensor is not None
                torch.index_select(src_tensor, 0, page_ids, out=payload)
            with torch.profiler.record_function(
                "layersplit_compact_index_broadcast "
                f"layer={layer_id} pages={num_pages} bytes={payload.nbytes}"
            ):
                self._broadcast_tensor_from_owner(
                    payload,
                    layer_id,
                    src_tensor=(payload if is_owner else None),
                    use_layer_broadcast_comm=use_layer_broadcast_comm,
                )
                tensor.index_copy_(0, page_ids, payload)
            return tensor

        owner_rank = self._get_layer_owner_rank(layer_id)
        if self.layer_shard_rank == owner_rank:
            assert src_tensor is not None
            if tensor.data_ptr() != src_tensor.data_ptr():
                tensor.copy_(src_tensor)

        cp_group = get_parallel().attn_cp_group
        if use_layer_broadcast_comm and self.layer_broadcast_comm is not None:
            comm = self.layer_broadcast_comm
        elif self.layer_owners is not None:
            comm = cp_group.get_available_pynccl_comm()
        else:
            comm = cp_group.pynccl_comm
        if comm is not None:
            # PyNcclCommunicator defaults to disabled=True (it is only enabled
            # inside CUDA-graph capture via change_state). Without re-enabling it
            # here, comm.broadcast() is a silent no-op and non-owner CP ranks read
            # stale remote buffers, corrupting layer-split attention. Mirror the
            # standard usage in parallel_state.py.
            with comm.change_state(enable=True):
                comm.broadcast(tensor, src=owner_rank)
        else:
            torch.distributed.broadcast(
                tensor,
                src=cp_group.ranks[owner_rank],
                group=cp_group.device_group,
            )
        return tensor

    # ---- buffer allocation (owned-only + remote scratch) ------------------

    def _get_shared_main_kv_scratch(self) -> Optional[torch.Tensor]:
        source = self.layer_split_scratch_source
        if source is None:
            return None
        if source is self or not isinstance(source, LayerSplitDSATokenToKVPool):
            raise ValueError(
                "Draft LayerSplit requires a distinct target LayerSplit pool"
            )
        if source.layer_owners is not None and not hasattr(source, "hcu_loop_transfer"):
            raise ValueError("Only the GLM Loop Full bank can supply draft scratch")
        if self.layer_num != 1 or source.shares_layer_split_scratch:
            raise ValueError(
                "Only a single draft layer may share target Main-KV scratch"
            )
        for name in (
            "size",
            "page_size",
            "kv_cache_dim",
            "store_dtype",
            "dtype",
            "device",
            "layer_shard_rank",
            "layer_shard_size",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "dsa_kv_cache_store_fp8",
        ):
            if getattr(self, name) != getattr(source, name):
                raise ValueError(
                    f"Incompatible draft LayerSplit scratch {name}: "
                    f"draft={getattr(self, name)!r}, target={getattr(source, name)!r}"
                )
        buffer = source.remote_kv_buffer
        if (
            tuple(buffer.shape) != (self.size + self.page_size, 1, self.kv_cache_dim)
            or buffer.dtype != self.store_dtype
            or not buffer.is_contiguous()
        ):
            raise ValueError("Incompatible target Main-KV scratch tensor geometry")
        source._has_draft_scratch_user = True
        return buffer

    def _acquire_main_kv_scratch(self) -> None:
        """Order target/draft scratch reuse and invalidate the previous contents."""
        if self.layer_owners is not None and not getattr(self, "_has_draft_scratch_user", False):
            return
        root = self.layer_split_scratch_source or self
        current_stream = self.device_module.current_stream()
        previous = (
            root._main_kv_scratch_user()
            if root._main_kv_scratch_user is not None
            else None
        )
        if root._main_kv_scratch_stream is not None:
            if root._main_kv_scratch_stream != current_stream:
                current_stream.wait_stream(root._main_kv_scratch_stream)
        if previous is not self:
            if previous is not None:
                previous._finalize_pending_kv_broadcast(set_remote_layer_id=False)
                previous.remote_kv_layer_id = None
                # Reusing the same ForwardBatch must not preserve a plan whose
                # scratch has since been overwritten by the other model.
                previous._active_main_kv_batch_marker = None
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
            self.remote_kv_layer_id = None
            self._active_main_kv_batch_marker = None
            root._main_kv_scratch_user = weakref.ref(self)
        root._main_kv_scratch_stream = current_stream

    def layer_buffer_rows(self, layer_index: int) -> int:
        if not self._is_layer_owned(self.start_layer + layer_index):
            return 0
        return super().layer_buffer_rows(layer_index)

    def _create_buffers(self):
        if self.layer_owners is not None and (
            len(self.layer_owners) != self.layer_num
            or any(not 0 <= owner < self.layer_shard_size for owner in self.layer_owners)
        ):
            raise ValueError("Invalid CP owner table for local KV pool")
        self._log_layer_shard_plan()
        shared_main_kv = self._get_shared_main_kv_scratch()
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                # Owned layers get the full buffer; non-owned layers allocate a
                # 0-row placeholder so ``kv_buffer`` stays index-aligned by layer.
                self.kv_buffer = [
                    torch.zeros(
                        (
                            self.layer_buffer_rows(i),
                            1,
                            self.kv_cache_dim,
                        ),
                        dtype=self.store_dtype,
                        device=self.device,
                    )
                    for i in range(self.layer_num)
                ]
                self.remote_kv_buffer = (
                    shared_main_kv
                    if shared_main_kv is not None
                    else torch.empty(
                        (self.size + self.page_size, 1, self.kv_cache_dim),
                        dtype=self.store_dtype,
                        device=self.device,
                    )
                )
                # Fixed-shape G128 unpack also visits the unfilled tail of
                # a partially written page. Initialize scratch once, never
                # clear the whole pool on each layer or batch.
                if self.layer_owners is not None and self.kv_cache_dim == 656:
                    self.remote_kv_buffer.zero_()
                else:
                    self.remote_kv_buffer[: self.page_size].zero_()
                if (self.size + self.page_size) % self.page_size != 0:
                    raise ValueError(
                        "LayerSplit MLA KV buffer must contain whole pages: "
                        f"size={self.size}, page_size={self.page_size}"
                    )
                self.num_pool_pages = (self.size + self.page_size) // self.page_size
                self.physical_to_compact_main_kv_page = torch.full(
                    (self.num_pool_pages,),
                    -1,
                    dtype=torch.int32,
                    device=self.device,
                )
                # Keep this device-side to avoid a synchronous scalar H2D.
                self.physical_to_compact_main_kv_page[0:1].zero_()
                self._active_main_kv_page_plan: Optional[MainKVPagePlan] = None
                self._compact_index_k_enabled = False
                self._active_main_kv_batch_marker: Optional[
                    weakref.ReferenceType[Any]
                ] = None
                self._active_main_kv_compact_page_ids = torch.empty(
                    0, dtype=torch.long, device=self.device
                )
                self.remote_kv_layer_id: Optional[int] = None
                self.device_module = torch.get_device_module(self.device)
                self._sync_prefetch = self.shares_layer_split_scratch or (
                    os.environ.get("SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH", "0") == "1"
                )
                self.kv_broadcast_stream = (
                    None if self._sync_prefetch else self.device_module.Stream()
                )
                self.pending_remote_kv_event = self.device_module.Event()
                self.pending_remote_kv_layer_id: Optional[int] = None
                self.pending_remote_kv_broadcast = False
        self._init_layer_broadcast_comm()
        if shared_main_kv is not None:
            logger.info(
                "Draft LayerSplit: CP%d owns persistent KV; reused %d bytes of "
                "target Main-KV scratch on CP%d",
                self._get_layer_owner_rank(self.start_layer),
                shared_main_kv.nbytes,
                self.layer_shard_rank,
            )

    def _clear_buffers(self):
        del self.kv_buffer
        del self.remote_kv_buffer
        del self.physical_to_compact_main_kv_page
        del self._active_main_kv_compact_page_ids
        self._active_main_kv_page_plan = None
        self._active_main_kv_batch_marker = None
        self._compact_index_k_enabled = False

    # ---- MLA latent KV: owned-only writes, owner-broadcast reads ----------

    def get_kv_size_bytes(self):
        kv_size_bytes = 0
        for kv_cache in self.kv_buffer:
            kv_size_bytes += get_tensor_size_bytes(kv_cache)
        if self.layer_owners is not None:
            kv_size_bytes += self.remote_kv_buffer.nbytes + self.data_ptrs.nbytes
            kv_size_bytes += self.physical_to_compact_main_kv_page.nbytes
        return kv_size_bytes

    def get_contiguous_buf_infos(self):
        # Only report buffers owned by the current CP rank; non-owned layers
        # are empty and are pulled from their owner via PD transfer.
        owned_layer_ids = [
            i
            for i in range(self.layer_num)
            if self.kv_buffer[i].shape[0]
        ]
        kv_data_ptrs = [self.kv_buffer[i].data_ptr() for i in owned_layer_ids]
        kv_data_lens = [self.kv_buffer[i].nbytes for i in owned_layer_ids]
        kv_item_lens = [
            self.kv_buffer[i][0].nbytes * self.page_size for i in owned_layer_ids
        ]
        return kv_data_ptrs, kv_data_lens, kv_item_lens

    def get_kv_layer_ids(self):
        """Global layer ids aligned with the owned-only KV transfer buffers."""
        return [
            self.model_layer_ids[i]
            for i in range(self.layer_num)
            if self.kv_buffer[i].shape[0]
        ]

    def get_key_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

        kv_buffer = self._get_broadcastable_kv_buffer(layer_id)
        if self.store_dtype != self.dtype:
            return kv_buffer.view(self.dtype)
        return kv_buffer

    def get_value_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

        kv_buffer = self._get_broadcastable_kv_buffer(layer_id)
        if self.store_dtype != self.dtype:
            return kv_buffer[..., : self.kv_lora_rank].view(self.dtype)
        return kv_buffer[..., : self.kv_lora_rank]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (MLA)")
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        assert not self.dsa_kv_cache_store_fp8
        # A write invalidates any cached remote copy for this layer.
        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
        if self.remote_kv_layer_id == layer_id:
            self.remote_kv_layer_id = None
        if not self._is_layer_owned(layer_id):
            return
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
        if self.store_dtype != self.dtype:
            self.kv_buffer[layer_id - self.start_layer][loc] = cache_k.view(
                self.store_dtype
            )
        else:
            self.kv_buffer[layer_id - self.start_layer][loc] = cache_k

    def _write_mla_kv_buffer(self, dst_buffer, loc, cache_k_nope, cache_k_rope):
        if not getattr(self, "_glm54_g128", False):
            return super()._write_mla_kv_buffer(dst_buffer, loc, cache_k_nope, cache_k_rope)
        from hcu_sglang.glm54.ops import rope

        if (
            self.dtype != torch.float8_e4m3fn
            or dst_buffer.shape[-1] != 656
            or not dst_buffer.is_contiguous()
        ):
            raise ValueError("GLM54 split requires OCP E4M3FN 656B")
        if loc.numel():
            if cache_k_rope is None:
                cache_k_nope, cache_k_rope = cache_k_nope.split((512, 64), dim=-1)
            # Compact slot zero can be a real token. Mask reserved physical
            # zero before translation in set_mla_kv_buffer.
            rope(
                loc, cache_k_nope, cache_k_rope,
                dst_buffer.view(torch.uint8).view(-1, 656), 128,
                strided=isinstance(self._active_main_kv_page_plan, ActivePages),
            )

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        self._acquire_main_kv_scratch()
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_mla_kv_buffer (MLA)")
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=True)
        if self.layer_owners is not None and self._active_main_kv_page_plan is None:
            self.invalidate_remote_kv_buffer_for_layer(layer_id)
        if getattr(self, "_glm54_g128", False):
            loc = loc.masked_fill(loc <= 0, -1)
        remote_kv_updatable = self.remote_kv_layer_id == layer_id
        if remote_kv_updatable:
            remote_loc = self.translate_main_kv_loc_to_compact(loc)
            self._write_mla_kv_buffer(
                self.remote_kv_buffer, remote_loc, cache_k_nope, cache_k_rope
            )
        if not self._is_layer_owned(layer_id):
            return
        self._write_mla_kv_buffer(
            self.kv_buffer[layer_id - self.start_layer],
            loc,
            cache_k_nope,
            cache_k_rope,
        )
        if not remote_kv_updatable and self.remote_kv_layer_id == layer_id:
            self.remote_kv_layer_id = None

    def configure_main_kv_page_plan(
        self,
        page_plan: Optional[MainKVPagePlan | ActivePages],
        batch_marker: Any,
        *,
        compact_index_k: bool = False,
    ) -> None:
        """Install one batch's physical-to-compact Main-KV mapping.

        History pages occupy compact slots ``[1, 1 + N_history)`` so the
        transmitted payload is a single contiguous view. Pages used only by
        this step follow them and are populated locally after CP AllGather.
        """

        self._acquire_main_kv_scratch()
        # Default to direct compact Index-K reads for eligible prefill batches;
        # set SGLANG_HCU_COMPACT_INDEX_BROADCAST=0 to retain physical scratch.
        compact_index_k_enabled = (
            compact_index_k
            and page_plan is not None
            and self.index_key_cache is not None
            and self.index_page_size == self.page_size
            and self.index_kpool == 1
            and os.environ.get("SGLANG_HCU_COMPACT_INDEX_BROADCAST", "1") == "1"
        )
        if (
            self._active_main_kv_batch_marker is not None
            and self._active_main_kv_batch_marker() is batch_marker
            and self._active_main_kv_page_plan is page_plan
            and self._compact_index_k_enabled == compact_index_k_enabled
        ):
            return

        # A late side-stream broadcast must not write through state owned by
        # the next ForwardBatch. Index scratch also depends on pool contents
        # that may have changed through allocation, movement, or HiCache load.
        self._drain_pending_layer_broadcasts(
            discard_index=True,
            discard_main=True,
        )
        if self.index_key_cache is not None:
            self.index_key_cache.remote_layer_id = None
        self.remote_kv_layer_id = None
        self.physical_to_compact_main_kv_page.fill_(-1)
        # Keep this device-side to avoid a synchronous scalar H2D.
        self.physical_to_compact_main_kv_page[0:1].zero_()
        self._active_main_kv_batch_marker = None
        self._active_main_kv_page_plan = None
        self._compact_index_k_enabled = False
        self._active_main_kv_compact_page_ids = torch.empty(
            0, dtype=torch.long, device=self.device
        )
        if page_plan is None:
            self._active_main_kv_batch_marker = weakref.ref(batch_marker)
            return

        if isinstance(page_plan, ActivePages):
            if (
                page_plan.inverse.shape != (self.num_pool_pages,)
                or page_plan.page_size != self.page_size
                or page_plan.ids.numel() > self.num_pool_pages
            ):
                raise ValueError("Mismatched GLM Loop page geometry")
            self.physical_to_compact_main_kv_page.copy_(page_plan.inverse)
            self._active_main_kv_compact_page_ids = page_plan.all_page_ids
            self._active_main_kv_page_plan = page_plan
            self._compact_index_k_enabled = compact_index_k_enabled
            self._active_main_kv_batch_marker = weakref.ref(batch_marker)
            return

        history_page_ids = page_plan.history_page_ids.to(
            device=self.device, dtype=torch.long
        ).contiguous()
        all_page_ids = page_plan.all_page_ids.to(
            device=self.device, dtype=torch.long
        ).contiguous()
        for name, page_ids in (
            ("history_page_ids", history_page_ids),
            ("all_page_ids", all_page_ids),
        ):
            if page_ids.numel() == 0:
                continue
            invalid_page_ids = page_ids[
                (page_ids <= 0) | (page_ids >= self.num_pool_pages)
            ]
            if invalid_page_ids.numel() != 0:
                raise RuntimeError(
                    "LayerSplit compact Main-KV page plan contains an out-of-range "
                    f"{name} entry: page_id={int(invalid_page_ids[0].item())}, "
                    f"valid_range=[1, {self.num_pool_pages})"
                )
        if all_page_ids.numel() > self.num_pool_pages - 1:
            raise RuntimeError(
                "LayerSplit compact Main-KV layout exceeds the remote buffer: "
                f"pages={all_page_ids.numel()}, "
                f"capacity_pages={self.num_pool_pages - 1}"
            )

        history_compact_ids = torch.arange(
            1,
            history_page_ids.numel() + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.physical_to_compact_main_kv_page.index_copy_(
            0, history_page_ids, history_compact_ids
        )

        current_only_mask = (
            self.physical_to_compact_main_kv_page.index_select(0, all_page_ids) < 0
        )
        current_only_page_ids = all_page_ids[current_only_mask]
        current_compact_ids = torch.arange(
            history_page_ids.numel() + 1,
            history_page_ids.numel() + current_only_page_ids.numel() + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.physical_to_compact_main_kv_page.index_copy_(
            0, current_only_page_ids, current_compact_ids
        )
        self._active_main_kv_compact_page_ids = torch.cat(
            (history_page_ids, current_only_page_ids)
        ).contiguous()
        self._active_main_kv_page_plan = page_plan
        self._compact_index_k_enabled = compact_index_k_enabled
        self._active_main_kv_batch_marker = weakref.ref(batch_marker)

    def translate_main_kv_loc_to_compact(self, loc: torch.Tensor) -> torch.Tensor:
        """Translate physical token locations for the active compact buffer."""

        if self._active_main_kv_page_plan is None:
            return loc

        valid = (loc >= 0) & (loc < self.num_pool_pages * self.page_size)
        safe_loc = loc.masked_fill(~valid, 0)
        physical_page = torch.div(safe_loc, self.page_size, rounding_mode="floor").to(
            torch.long
        )
        page_offset = safe_loc % self.page_size
        compact_page = self.physical_to_compact_main_kv_page.index_select(
            0, physical_page.reshape(-1)
        ).reshape(physical_page.shape)
        compact_loc = compact_page.to(loc.dtype) * self.page_size + page_offset
        return torch.where(
            valid & (compact_page >= 0),
            compact_loc,
            torch.full_like(compact_loc, -1),
        )

    def _broadcast_compact_main_kv_pages(
        self,
        layer_id: int,
        src_tensor: Optional[torch.Tensor],
        *,
        include_current: bool = False,
    ) -> None:
        page_plan = self._active_main_kv_page_plan
        assert page_plan is not None
        page_ids = self._active_main_kv_compact_page_ids
        if not include_current:
            if isinstance(page_plan, ActivePages):
                page_ids = page_plan.history_page_ids
            else:
                page_ids = page_ids[: page_plan.history_page_ids.numel()]
        num_pages = page_ids.numel()
        if num_pages == 0:
            return
        remote_pages = self.remote_kv_buffer.view(
            self.num_pool_pages,
            self.page_size,
            1,
            self.kv_cache_dim,
        )
        payload = remote_pages[1 : num_pages + 1]
        bytes_to_broadcast = payload.numel() * payload.element_size()

        if self._is_layer_owned(layer_id):
            assert src_tensor is not None
            local_pages = src_tensor.view(
                self.num_pool_pages,
                self.page_size,
                1,
                self.kv_cache_dim,
            )
            with torch.profiler.record_function(
                "layersplit_main_kv_pack "
                f"layer={layer_id} pages={num_pages} "
                f"bytes={bytes_to_broadcast}"
            ):
                torch.index_select(local_pages, 0, page_ids, out=payload)

        with torch.profiler.record_function(
            "layersplit_main_kv_broadcast "
            f"layer={layer_id} pages={num_pages} "
            f"bytes={bytes_to_broadcast}"
        ):
            self._broadcast_tensor_from_owner(
                payload,
                layer_id,
                src_tensor=(payload if self._is_layer_owned(layer_id) else None),
                use_layer_broadcast_comm=True,
            )

    def _finalize_pending_kv_broadcast(
        self, *, set_remote_layer_id: bool = True
    ) -> None:
        if not self.pending_remote_kv_broadcast:
            return
        self.device_module.current_stream().wait_event(self.pending_remote_kv_event)
        self.pending_remote_kv_broadcast = False
        if set_remote_layer_id and self.pending_remote_kv_layer_id is not None:
            self.remote_kv_layer_id = self.pending_remote_kv_layer_id
        elif not set_remote_layer_id:
            self.remote_kv_layer_id = None
        self.pending_remote_kv_layer_id = None

    def _drain_pending_layer_broadcasts(
        self,
        *,
        discard_index: bool = False,
        discard_main: bool = False,
    ) -> None:
        """Order synchronous fallbacks after side-stream collectives."""

        if self.index_key_cache is not None:
            self.index_key_cache.finalize_pending(set_remote_layer_id=not discard_index)
        self._finalize_pending_kv_broadcast(set_remote_layer_id=not discard_main)

    @contextmanager
    def _ordered_broadcast(self, event):
        current = self.device_module.current_stream()
        side = self._get_layer_prefetch_stream()
        if side != current:
            side.wait_stream(current)
        try:
            with self.device_module.stream(side):
                yield
                event.record()
        except BaseException:
            # A failed pack/launch may still leave writes queued on side.
            # Fence their lifetime before allowing reuse or unwinding.
            if side != current:
                current.wait_stream(side)
            raise

    def _get_layer_prefetch_stream(self):
        # HCU draft broadcasts use a separate communicator and can stall on
        # a side stream after HiCache reload. Match the GLM5-Next path: keep
        # both draft Main-KV and Index-K on the forward stream, while target
        # layers use the configured prefetch stream.
        if self._sync_prefetch:
            return self.device_module.current_stream()
        return self.kv_broadcast_stream

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
        has_history: bool = True,
        *,
        include_current: bool = False,
    ) -> None:
        """Kick off an async owner-broadcast of ``layer_id``'s latent KV.

        Called ahead of the layer's attention so the remote scratch buffer is
        ready by the time a non-owner rank reads it (see the prefetch wiring in
        ``DeepseekV2DecoderLayer``).
        """
        if self.layer_owners is not None and self._active_main_kv_page_plan is None:
            return
        self._acquire_main_kv_scratch()
        if self.remote_kv_layer_id == layer_id:
            return
        if self.pending_remote_kv_broadcast:
            if self.pending_remote_kv_layer_id == layer_id:
                return
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)

        compact_history_is_empty = (
            self._active_main_kv_page_plan is not None
            and self._active_main_kv_page_plan.history_page_ids.numel() == 0
        )
        if (compact_history_is_empty and not include_current) or (
            self._active_main_kv_page_plan is None and not has_history
        ):
            # The gathered K will populate this scratch directly. Broadcasting
            # an empty history would only duplicate data movement.
            self.remote_kv_layer_id = layer_id
            return

        local_idx = self._local_layer_idx(layer_id)
        src_tensor = (
            self.kv_buffer[local_idx] if self._is_layer_owned(layer_id) else None
        )
        transfer_counter = layer_transfer_counter or self.layer_transfer_counter
        transfer_idx = (
            layer_transfer_idx if layer_transfer_idx is not None else local_idx
        )
        if self.layer_broadcast_comm is None:
            if transfer_counter is not None:
                transfer_counter.wait_until(transfer_idx)
            if self._active_main_kv_page_plan is not None:
                self._broadcast_compact_main_kv_pages(
                    layer_id, src_tensor, include_current=include_current
                )
            else:
                self._broadcast_tensor_from_owner(
                    self.remote_kv_buffer,
                    layer_id,
                    src_tensor=src_tensor,
                    use_layer_broadcast_comm=True,
                )
            self.remote_kv_layer_id = layer_id
            return

        self.remote_kv_layer_id = None
        with self._ordered_broadcast(self.pending_remote_kv_event):
            if transfer_counter is not None:
                transfer_counter.wait_until(transfer_idx)
            if self._active_main_kv_page_plan is not None:
                self._broadcast_compact_main_kv_pages(
                    layer_id, src_tensor, include_current=include_current
                )
            else:
                self._broadcast_tensor_from_owner(
                    self.remote_kv_buffer,
                    layer_id,
                    src_tensor=src_tensor,
                    use_layer_broadcast_comm=True,
                )
        self.pending_remote_kv_layer_id = layer_id
        self.pending_remote_kv_broadcast = True

    def _get_broadcastable_kv_buffer(self, layer_id: int) -> torch.Tensor:
        self._acquire_main_kv_scratch()
        if self.pending_remote_kv_broadcast:
            self._finalize_pending_kv_broadcast(
                set_remote_layer_id=self.pending_remote_kv_layer_id == layer_id
            )
        if self.remote_kv_layer_id != layer_id:
            self._drain_pending_layer_broadcasts(discard_main=True)
            local_idx = self._local_layer_idx(layer_id)
            src_tensor = (
                self.kv_buffer[local_idx] if self._is_layer_owned(layer_id) else None
            )
            if self._active_main_kv_page_plan is not None:
                # A missed prefetch reaches this fallback after current KV may
                # already have been produced, so bootstrap every compact page.
                self._broadcast_compact_main_kv_pages(
                    layer_id,
                    src_tensor,
                    include_current=True,
                )
            else:
                self._broadcast_tensor_from_owner(
                    self.remote_kv_buffer,
                    layer_id,
                    src_tensor=src_tensor,
                    use_layer_broadcast_comm=True,
                )
            self.remote_kv_layer_id = layer_id
        return self.remote_kv_buffer

    def invalidate_remote_kv_buffer_for_layer(self, layer_id: int) -> None:
        """Invalidate a broadcast copy before HiCache restores its owner layer."""

        if self.pending_remote_kv_layer_id == layer_id:
            self._finalize_pending_kv_broadcast(set_remote_layer_id=False)
        if self.remote_kv_layer_id == layer_id:
            self.remote_kv_layer_id = None

    def get_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
        layer_id_override: Optional[int] = None,
    ):
        return super().get_mla_kv_buffer(
            layer,
            self.translate_main_kv_loc_to_compact(loc),
            dst_dtype,
            layer_id_override=layer_id_override,
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        size_limit = self.size + self.page_size
        maybe_detect_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
        maybe_detect_oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
        if tgt_loc.numel() == 0:
            return
        # Compaction mutates owner storage. Finish any side-stream reads before
        # moving it, and do not retain scratch identities across the mutation.
        self._drain_pending_layer_broadcasts(
            discard_index=True,
            discard_main=True,
        )
        if self.index_key_cache is not None:
            self.index_key_cache.remote_layer_id = None
        self.remote_kv_layer_id = None
        tgt_loc_flat = tgt_loc.view(-1).long()
        src_loc_flat = src_loc.view(-1).long()
        for kv_cache in self.kv_buffer:
            if kv_cache.shape[0] == 0:
                continue
            kv_cache[tgt_loc_flat] = kv_cache[src_loc_flat]
        if self.index_key_cache is not None:
            self.index_key_cache.move(tgt_loc, src_loc)


class LayerSplitMLATokenToKVPool(_LayerSplitMLA, MLATokenToKVPool):
    pass


class LayerSplitDSATokenToKVPool(_LayerSplitMLA, DSATokenToKVPool):
    """DSA KV pool that shards layers across CP ranks with owner-broadcast reads."""

    def __init__(
        self, *args, indexer_prefetch_layer_ids: Optional[Sequence[int]] = None, **kwargs
    ):
        self.indexer_prefetch_layer_ids = (
            frozenset(indexer_prefetch_layer_ids)
            if indexer_prefetch_layer_ids is not None
            else None
        )
        super().__init__(*args, **kwargs)
        if self.indexer_prefetch_layer_ids is None:
            self.indexer_prefetch_layer_ids = frozenset(self.indexer_layer_ids)

    def _should_allocate_index_layer(self, local_layer_idx: int) -> bool:
        return super()._should_allocate_index_layer(local_layer_idx) and (
            self.layer_owners is None or self._is_layer_owned(self.start_layer + local_layer_idx)
        )

    def _create_index_key_cache(self) -> IndexKeyCache:
        cache = LayerSplitIndexKeyCache(self, self.index_buf_size)
        self.index_k_buffer = (
            cache.buffer if self.index_k_cache_mode is IndexKCacheMode.BF16 else None
        )
        return cache

    @property
    def index_k_with_scale_buffer(self):
        if not self.use_scaled_index_k_cache:
            return None
        return self.index_key_cache.buffer

    def _clear_buffers(self):
        super()._clear_buffers()
        self._clear_index_k_buffers()

    def get_kv_size_bytes(self):
        kv_size_bytes = super().get_kv_size_bytes()
        if self.layer_owners is not None:
            kv_size_bytes += self.index_key_cache.remote_buffer.nbytes
        for index_k_cache in self.index_key_cache.buffer:
            kv_size_bytes += get_tensor_size_bytes(index_k_cache)
        if self.use_int8_index_k_cache:
            kv_size_bytes += get_tensor_size_bytes(self.index_k_dequant_workspace)
            kv_size_bytes += get_tensor_size_bytes(self.index_k_page_claims)
        return kv_size_bytes

    def get_state_layer_ids(self):
        """Global layer ids aligned with the owned-only Index-K buffers."""
        return [
            self.model_layer_ids[self._local_layer_idx(layer_id)]
            for layer_id in self.indexer_layer_ids
            if self._is_layer_owned(layer_id)
        ]

    def get_device_pool_infos(self):
        if self.layer_owners is None:
            return super().get_device_pool_infos()

        from sglang.srt.mem_cache.device_pool_info import (
            DevicePoolInfo, IndexKeyBufferInfo, IndexKeyLayout,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        kv = MLATokenToKVPool.get_device_pool_infos(self)
        ids = tuple(self.get_state_layer_ids())
        if not ids:
            return kv
        buffers = tuple(b for b in self.index_key_cache.buffer if b.shape[0])
        ratio = self.index_kpool
        if self.use_fp8_index_k_cache:
            layout = IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES
        else:
            layout = IndexKeyLayout.KEY_ROWS
            if self.use_int8_index_k_cache:
                ratio = self.page_size
                buffers = tuple(b.unsqueeze(1) for b in buffers)
            else:
                buffers = tuple(b.flatten(0, 1) for b in buffers)
        info = IndexKeyBufferInfo(
            page_size=self.page_size,
            compress_ratio=ratio,
            kernel_page_size=self.index_page_size if self.use_fp8_index_k_cache else None,
            buffers=buffers,
            key_layout=layout,
        )
        index = DevicePoolInfo(
            pool_name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            layer_ids=ids,
            buffer_info=info,
        )
        return (*kv, index)

    def translate_index_k_read_page_table(
        self, layer_id: int, page_table: torch.Tensor
    ) -> torch.Tensor:
        """Map only non-owner Index-K reads; TopK metadata stays physical."""
        if not self._compact_index_k_enabled or self._is_layer_owned(layer_id):
            return page_table

        valid = (page_table >= 0) & (page_table < self.num_pool_pages)
        safe_pages = page_table.clamp(0, self.num_pool_pages - 1).to(torch.long)
        compact_pages = self.physical_to_compact_main_kv_page.index_select(
            0, safe_pages.reshape(-1)
        ).reshape(page_table.shape)
        return torch.where(
            valid,
            compact_pages.to(page_table.dtype),
            torch.full_like(page_table, -1),
        )

    def translate_index_k_write_loc(
        self, layer_id: int, loc: torch.Tensor
    ) -> torch.Tensor:
        """Keep owner stores physical and write non-owner K into compact slots."""
        if not self._compact_index_k_enabled or self._is_layer_owned(layer_id):
            return loc
        return self.translate_main_kv_loc_to_compact(loc)

    def prefetch_index_buffer(
        self,
        layer_id: int,
        layer_transfer_counter: Optional[LayerDoneCounter] = None,
        layer_transfer_idx: Optional[int] = None,
        has_history: bool = True,
    ) -> None:
        if self.layer_owners is not None and not self._compact_index_k_enabled:
            return
        self.index_key_cache.prefetch(
            layer_id,
            layer_transfer_counter=layer_transfer_counter,
            layer_transfer_idx=layer_transfer_idx,
            has_history=has_history,
        )

    # ---- DSA indexer buffer: owned-only writes, owner-broadcast reads -----

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        assert self.index_k_buffer is not None, "BF16 index K cache is not enabled"
        return self.index_key_cache.get_buffer(layer_id)

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        assert self.index_k_buffer is not None, "BF16 index K cache is not enabled"
        self.index_key_cache.store_bf16(layer_id, loc, index_k)

    def get_broadcastable_index_k_with_scale_buffer(
        self, layer_id: int
    ) -> torch.Tensor:
        return self.index_key_cache.get_buffer(layer_id)

    def commit_index_k_with_scale_write_buffer(
        self, layer_id: int, loc: torch.Tensor
    ) -> None:
        self.index_key_cache.commit_write_buffer(layer_id, loc)

    def set_index_k_int8_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        assert self.use_int8_index_k_cache, "INT8 index K cache is not enabled"
        self.index_key_cache.store_int8(layer_id, loc, index_k)

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        self.index_key_cache.invalidate(layer_id)

    def _get_broadcastable_index_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_key_cache.get_broadcastable_buffer(layer_id)

    # ---- HiCache CPU offload: skip empty (non-owned) layers ---------------

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        from sglang.srt.utils import current_platform

        current_platform.synchronize()
        kv_cache_cpu = []
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            kv_cache_cpu.append([])
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = self.kv_buffer[layer_id][chunk_indices].to(
                    "cpu", non_blocking=True
                )
                kv_cache_cpu[-1].append(kv_cpu)
        current_platform.synchronize()

        return {
            "kv": kv_cache_cpu,
            "index_k": self.index_key_cache.cpu_copy(indices),
        }

    def load_cpu_copy(
        self,
        kv_cache_cpu_dict,
        indices,
        mamba_indices=None,
        req_pool_index=None,
    ):
        from sglang.srt.utils import current_platform

        # A resume overwrites owner storage outside the mirrored write path.
        # Drain broadcasts first so their completion cannot later make a stale
        # scratch layer appear valid.
        self._drain_pending_layer_broadcasts(
            discard_index=True,
            discard_main=True,
        )
        self.index_key_cache.remote_layer_id = None
        self.remote_kv_layer_id = None
        kv_cache_cpu = kv_cache_cpu_dict["kv"]
        current_platform.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = kv_cache_cpu[layer_id][i // chunk_size]
                assert kv_cpu.shape[0] == len(chunk_indices)
                kv_chunk = kv_cpu.to(self.kv_buffer[layer_id].device, non_blocking=True)
                self.kv_buffer[layer_id][chunk_indices] = kv_chunk
        current_platform.synchronize()

        self.index_key_cache.load_cpu_copy(kv_cache_cpu_dict["index_k"], indices)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return
    from sglang.srt.mem_cache import dsa_cache_layer_split as native
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    native.MainKVPagePlan = MainKVPagePlan
    native.build_main_kv_page_plan = build_main_kv_page_plan
    native._build_unique_physical_pages = _build_unique_physical_pages
    HookRegistry.register('sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitIndexKeyCache', LayerSplitIndexKeyCache, HookType.REPLACE)
    if hasattr(native, "LayerSplitMLATokenToKVPool"):
        HookRegistry.register(
            "sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitMLATokenToKVPool",
            LayerSplitMLATokenToKVPool,
            HookType.REPLACE,
        )
    HookRegistry.register('sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitDSATokenToKVPool', LayerSplitDSATokenToKVPool, HookType.REPLACE)
