from __future__ import annotations

import torch

from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator, HiSparseSpecSwapManager
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_module

from hcu_sglang.hisparse.ops import load_cache_to_device_buffer_dsv4_mla


class V41PoolCoordinator(HiSparseCoordinator):
    def __init__(
        self, req_to_token_pool, token_to_kv_pool_allocator, top_k,
        device_buffer_size, device, tp_group, host_to_device_ratio=2,
        swap_in_block_size=960, shared_index_layers=None, *, host_pool,
    ):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.top_k = top_k
        self.device_buffer_size = device_buffer_size
        self.device = device
        self.swap_in_block_size = swap_in_block_size
        self.skip_io = envs.SGLANG_DEBUG_HISPARSE_SKIP_IO.get()
        self.compress_ratio = token_to_kv_pool_allocator.compress_ratio
        self.is_dsv4_hisparse = True
        self.is_m3_hisparse = False
        self.mem_pool_device = token_to_kv_pool_allocator.hisparse_kvcache
        self.mem_pool_host = host_pool
        self.item_size_bytes = (
            self.mem_pool_device.kv_layout.data_bytes
            + self.mem_pool_device.kv_layout.scale_bytes
        )
        self.page_size = self.mem_pool_device.page_size
        max_num_req_slots = req_to_token_pool.req_to_token.shape[0]
        max_compressed_context_len = (
            req_to_token_pool.max_context_len + self.compress_ratio - 1
        ) // self.compress_ratio
        self.padded_buffer_size = device_buffer_size + self.page_size
        self.req_to_device_buffer = torch.zeros(
            (max_num_req_slots, self.padded_buffer_size), dtype=torch.int64, device=device,
        )
        self.req_device_buffer_size = torch.zeros(max_num_req_slots, dtype=torch.int64, device="cpu")
        self.req_to_host_pool = torch.full(
            (max_num_req_slots, max_compressed_context_len + self.page_size),
            -1, dtype=torch.int64, device=device,
        )
        self.req_to_host_pool_allocated_len = torch.zeros(max_num_req_slots, dtype=torch.int64, device="cpu")
        device_module = get_device_module()
        self.write_staging_stream = device_module.Stream()
        self.decode_backup_stream = device_module.Stream()
        self.ack_staging_queue = []
        self.decode_producer_stream = None
        self._backup_done_event = device_module.Event()
        self._has_pending_backup = False
        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=tp_group)
        layer_num = self.mem_pool_device.layer_num
        self.req_device_buffer_tokens = torch.full(
            (layer_num, max_num_req_slots, self.padded_buffer_size), -1,
            dtype=torch.int32, device=device,
        )
        self.req_device_buffer_token_locs = torch.full_like(self.req_device_buffer_tokens, -1)
        self._lru_init = torch.arange(device_buffer_size, dtype=torch.int16, device=device)
        self.lru_slots = self._lru_init.view(1, 1, -1).repeat(layer_num, max_num_req_slots, 1).contiguous()
        self.spec_swap = HiSparseSpecSwapManager(self, num_draft_tokens=0)
        self._device_buffer_arange_i32 = torch.arange(device_buffer_size, dtype=torch.int32, device=device)
        self.top_k_device_locs_buffer = torch.full(
            (max_num_req_slots, top_k), -1, dtype=torch.int32, device=device,
        )
        self.raw_indices_buffer = torch.full_like(self.top_k_device_locs_buffer, -1)
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)
        self._skip_first_backup = [False] * max_num_req_slots
        self._init_shared_index_prefetch(
            shared_index_layers=None, layer_num=layer_num, max_num_req_slots=max_num_req_slots,
        )

    def request_finished(self, req):
        if self.decode_producer_stream is not None:
            get_device_module().current_stream().wait_stream(self.decode_producer_stream)
        self.wait_for_pending_backup()
        rid = req.kv.req_pool_idx
        capacity = int(self.req_device_buffer_size[rid])
        if capacity:
            self.req_device_buffer_token_locs[:, rid, :capacity] = self.req_to_device_buffer[rid, :capacity]
        return super().request_finished(req)

    def _run_swap_in_kernel(self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id, *, record_plan=False):
        if record_plan or top_k_result.ndim != 2:
            raise ValueError("V4.1 pool swap requires a two-dimensional logical Top-K table")
        num_reqs = req_pool_indices.size(0)
        output = self.top_k_device_locs_buffer[:num_reqs]
        load_cache_to_device_buffer_dsv4_mla(
            top_k_tokens=top_k_result,
            device_buffer_tokens=self.req_device_buffer_tokens[layer_id],
            host_cache_locs=self.req_to_host_pool,
            device_buffer_locs=self.req_device_buffer_token_locs[layer_id],
            host_cache=self.mem_pool_host.kv_buffer[layer_id],
            device_buffer=self.mem_pool_device.kv_buffer[layer_id],
            top_k_device_locs=output,
            req_pool_indices=req_pool_indices,
            seq_lens=compressed_seq_lens,
            lru_slots=self.lru_slots[layer_id],
            item_size_bytes=self.item_size_bytes,
            num_top_k=self.top_k,
            hot_buffer_size=self.device_buffer_size,
            page_size=1,
            block_size=self.swap_in_block_size,
            num_real_reqs=self.num_real_reqs,
            skip_io=self.skip_io,
            paged_layout=self.mem_pool_host.hisparse_layout,
        )
        return output
