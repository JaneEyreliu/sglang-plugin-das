"""HiCache DSA host-pool fix for the HCU indexer-local buffer list."""

from __future__ import annotations


class _IndexKPoolView:
    def __init__(self, pool):
        self._pool = pool
        raw = pool.index_k_with_scale_buffer
        if raw is None:
            import torch

            raw = tuple(buffer.view(torch.uint8).flatten(1)
                        for buffer in pool.index_k_buffer)
        if not isinstance(raw, (list, tuple)):
            raise TypeError("DSA HiCache requires per-layer device index buffers")
        indexer = tuple(pool.indexer_layer_ids)
        if len(raw) == len(indexer):
            buffers = [None] * pool.layer_num
            for layer_id, buffer in zip(indexer, raw, strict=True):
                local_layer = layer_id - pool.start_layer
                if not 0 <= local_layer < pool.layer_num:
                    raise ValueError("DSA indexer layer is outside the device pool")
                buffers[local_layer] = buffer
        elif len(raw) == pool.layer_num:
            buffers = list(raw)
        else:
            raise ValueError("DSA indexer layer IDs and device buffer count differ")
        self.index_k_with_scale_buffer = tuple(buffers)

    def __getattr__(self, name):
        return getattr(self._pool, name)


def _pool_view(host_pool, device_pool):
    if isinstance(device_pool, _IndexKPoolView):
        return device_pool
    if not hasattr(device_pool, "indexer_layer_ids"):
        return device_pool
    views = getattr(host_pool, "_hcu_indexer_pool_views", None)
    if views is None:
        views = host_pool._hcu_indexer_pool_views = {}
    key = id(device_pool)
    if key not in views:
        views[key] = _IndexKPoolView(device_pool)
    return views[key]


def _transfer_buffer(device_pool, layer_id):
    if not 0 <= layer_id < device_pool.layer_num:
        raise ValueError(f"DSA HiCache device layer {layer_id} is out of range")
    if getattr(device_pool, "layer_shard_enabled", False) and not (
        device_pool._is_layer_owned(device_pool.start_layer + layer_id)
    ):
        return None
    buffer = device_pool.index_k_with_scale_buffer[layer_id]
    if buffer is None or not buffer.numel() or not buffer.data_ptr():
        raise ValueError(f"DSA HiCache device layer {layer_id} has no index storage")
    return buffer


def _around_init_kv_buffer(original, self):
    device_pool = self.device_pool
    drafts = self.mtp_draft_device_pools
    view = _pool_view(self, device_pool)
    for layer_id in self._live_target_layers:
        if _transfer_buffer(view, layer_id) is None:
            raise ValueError("DSA HiCache declared an index layer owned by another rank")
    draft_views = tuple(_pool_view(self, pool) for pool in drafts)
    self.device_pool = view
    self.mtp_draft_device_pools = draft_views
    try:
        return original(self)
    finally:
        self.device_pool = device_pool
        self.mtp_draft_device_pools = drafts


def _around_transfer_layer(
    original, self, device_pool, host_indices, device_indices, layer_id,
    io_backend, *, is_draft=False,
):
    if not is_draft and not self._is_device_layer_owned(device_pool, layer_id):
        return None
    view = _pool_view(self, device_pool)
    device_layer_id = 0 if is_draft else layer_id
    if _transfer_buffer(view, device_layer_id) is None:
        return None
    return original(
        self, view, host_indices, device_indices, layer_id, io_backend,
        is_draft=is_draft,
    )


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    prefix = "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost."
    HookRegistry.register(
        prefix + "init_kv_buffer", _around_init_kv_buffer, HookType.AROUND,
    )
    for name in ("load_to_device_per_layer", "_backup_from_device_per_layer"):
        HookRegistry.register(
            prefix + name, _around_transfer_layer, HookType.AROUND,
        )
