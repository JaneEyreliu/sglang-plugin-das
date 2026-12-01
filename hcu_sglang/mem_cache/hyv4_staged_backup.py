import os

from hcu_sglang.utils.detection import is_hcu


def around_host_init(original, pool, *args, **kwargs):
    result = original(pool, *args, **kwargs)
    pool._layer_split_staged_src_ptrs = None
    if getattr(pool, "_is_dummy", False):
        return result
    from sglang.srt.environ import envs

    if not is_hcu():
        return result
    if not envs.SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP.get():
        if (
            "SGLANG_OPT_HICACHE_STAGED_LAYER_SPLIT_BACKUP" in os.environ
            or pool.layout != "page_first"
            or pool.can_use_jit
        ):
            return result
    if not pool._is_device_layer_sharded(pool.device_pool):
        return result
    if not pool.can_use_write_back_jit:
        return result
    import torch

    layers = [
        (pool._host_layer_index(layer), pool.device_pool.kv_buffer[layer])
        for layer in pool._owned_device_layer_ids(pool.device_pool)
    ]
    layers += [(pool.target_layer_num + depth, draft.kv_buffer[0])
               for depth, draft in enumerate(pool.mtp_draft_device_pools)]
    if not layers:
        return result
    buffers = [layers[0][1]] * pool.layer_num
    for host_layer, buffer in layers:
        if not 0 <= host_layer < pool.layer_num:
            raise ValueError("Layer-split staged backup host layer is out of range")
        buffers[host_layer] = buffer
    pool._layer_split_staged_src_ptrs = torch.tensor(
        [buffer.data_ptr() for buffer in buffers],
        dtype=torch.uint64,
        device=pool.device_pool.device,
    )
    return result


def around_backup(original, pool, device_pool, host_indices, device_indices, io_backend):
    ptrs = getattr(pool, "_layer_split_staged_src_ptrs", None)
    if ptrs is None or io_backend != "kernel":
        return original(pool, device_pool, host_indices, device_indices, io_backend)
    if device_pool is not pool.device_pool:
        raise ValueError("Staged backup pointer table belongs to a different device pool")
    assert not getattr(pool, "_is_dummy", False), "backup on a dummy host pool"
    from sglang.srt.mem_cache.pool_host.mla import (
        jit_transfer_hicache_all_layer_mla_staged_lf_pf,
        maybe_dcp_kernel_indices,
    )

    host_indices = maybe_dcp_kernel_indices(host_indices, pool.dcp_size, pool.dcp_rank)
    device_indices = maybe_dcp_kernel_indices(device_indices, pool.dcp_size, pool.dcp_rank)
    return jit_transfer_hicache_all_layer_mla_staged_lf_pf(
        ptr_src=ptrs,
        src_indices=device_indices.to(pool.device_pool.device),
        dst_indices=host_indices.cpu(),
        staging=pool.staging_buffer,
        dst=pool.kv_buffer,
        page_size=pool.page_size,
    )


def around_indexer_backup(original, pool, device_pool, host_indices, device_indices, io_backend):
    if (
        not is_hcu()
        or io_backend != "kernel"
        or pool.layout != "page_first"
        or not pool._is_device_layer_sharded(device_pool)
    ):
        return original(pool, device_pool, host_indices, device_indices, io_backend)
    assert not getattr(pool, "_is_dummy", False), "backup on a dummy host pool"
    if device_pool is not pool.device_pool:
        raise ValueError("Indexer backup pointer table belongs to a different device pool")
    host_pages, device_pages = pool._get_indexer_page_indices(host_indices, device_indices)
    if pool.layer_num == 0 or host_pages.numel() == 0:
        return
    from sglang.srt.mem_cache.pool_host.dsa import transfer_kv_all_layer_mla_lf_pf

    return transfer_kv_all_layer_mla_lf_pf(
        src_layers=pool.index_k_device_ptrs,
        dst=pool.index_k_with_scale_buffer,
        src_indices=device_pages.to(device_pool.device),
        dst_indices=host_pages.to(device_pool.device),
        item_size=pool.indexer_page_stride_size,
        dst_layout_dim=pool.indexer_layout_dim,
        num_layers=pool.layer_num,
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    prefix = "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost."
    HookRegistry.register(prefix + "__init__", around_host_init, HookType.AROUND)
    HookRegistry.register(prefix + "backup_from_device_all_layer", around_backup, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.mem_cache.pool_host.dsa.DSAIndexerPoolHost.backup_from_device_all_layer",
        around_indexer_backup,
        HookType.AROUND,
    )
