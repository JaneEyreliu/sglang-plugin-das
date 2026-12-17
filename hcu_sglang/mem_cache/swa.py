"""HCU sliding-window allocator safety hooks and hybrid MLA/DSA SWA pool support."""

from __future__ import annotations

from typing import Any, Callable

import torch

from hcu_sglang.utils.detection import is_hcu


def around_free_swa(
    original: Callable[..., Any],
    allocator: Any,
    free_index: torch.Tensor,
) -> Any:
    return original(allocator, free_index)


def _swa_pool_index_page_size(self) -> int:
    return self.full_kv_pool.index_page_size


def _swa_pool_index_buf_size(self) -> int:
    return getattr(self.full_kv_pool, "index_buf_size", self.size)


def around_build_hybrid_mla_swa_kv_pool(
    original: Callable[..., Any],
    configurator: Any,
    *,
    full_max_total_num_tokens: int,
    swa_max_total_num_tokens: int,
    is_dsa_model: bool,
    mla_pool_class: type,
    dsa_pool_class: type,
):
    """_HCU_HY4_FLASH_HYBRID_SWA: ensure SWA MLA sub-pool uses the same
    tile-scaled FP8 layout (kv_cache_dim=656) as the DSA full sub-pool
    when running a DSA+SWA FP8 MLA model on HCU."""
    if not (
        is_hcu()
        and is_dsa_model
        and configurator.kv_cache_dtype == torch.float8_e4m3fn
    ):
        return original(
            configurator,
            full_max_total_num_tokens=full_max_total_num_tokens,
            swa_max_total_num_tokens=swa_max_total_num_tokens,
            is_dsa_model=is_dsa_model,
            mla_pool_class=mla_pool_class,
            dsa_pool_class=dsa_pool_class,
        )

    from sglang.srt.configs.model_config import get_dsa_index_head_dim
    from sglang.srt.mem_cache.kv_cache_configurator import calculate_mla_kv_cache_dim
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.runtime_context import get_exec, get_schedule

    kv_cache_dim = calculate_mla_kv_cache_dim(
        model_config=configurator.model_config,
        kv_cache_dtype=configurator.kv_cache_dtype,
    )
    swa_raw_dim = (
        configurator.model_config.swa_kv_lora_rank
        + configurator.model_config.swa_qk_rope_head_dim
    )
    if kv_cache_dim == swa_raw_dim:
        return original(
            configurator,
            full_max_total_num_tokens=full_max_total_num_tokens,
            swa_max_total_num_tokens=swa_max_total_num_tokens,
            is_dsa_model=is_dsa_model,
            mla_pool_class=mla_pool_class,
            dsa_pool_class=dsa_pool_class,
        )

    common = {
        "page_size": get_schedule().page_size,
        "device": configurator.device,
        "enable_memory_saver": get_exec().features.enable_memory_saver,
    }
    full_pool_kwargs = {
        **common,
        "kv_lora_rank": configurator.model_config.kv_lora_rank,
        "qk_rope_head_dim": configurator.model_config.qk_rope_head_dim,
        "index_head_dim": get_dsa_index_head_dim(configurator.model_config.hf_config),
        "kv_cache_dim": kv_cache_dim,
    }
    swa_pool_kwargs = {
        **common,
        "kv_lora_rank": configurator.model_config.swa_kv_lora_rank,
        "qk_rope_head_dim": configurator.model_config.swa_qk_rope_head_dim,
        "use_dsa": True,
        "override_kv_cache_dim": kv_cache_dim,
    }
    return SWAKVPool(
        size=full_max_total_num_tokens,
        size_swa=swa_max_total_num_tokens,
        page_size=get_schedule().page_size,
        dtype=configurator.kv_cache_dtype,
        head_num=0,
        head_dim=0,
        swa_attention_layer_ids=configurator.layer_info.swa_attention_layer_ids,
        full_attention_layer_ids=configurator.layer_info.full_attention_layer_ids,
        device=configurator.device,
        full_kv_pool_class=dsa_pool_class,
        swa_kv_pool_class=mla_pool_class,
        full_kv_pool_kwargs=full_pool_kwargs,
        swa_kv_pool_kwargs=swa_pool_kwargs,
    )


def register_hooks() -> None:
    if is_hcu():
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        if not hasattr(BaseSWAKVPool, "request_window"):
            BaseSWAKVPool.request_window = None
        if not hasattr(SWAKVPool, "index_page_size"):
            SWAKVPool.index_page_size = property(_swa_pool_index_page_size)
        if not hasattr(SWAKVPool, "index_buf_size"):
            SWAKVPool.index_buf_size = property(_swa_pool_index_buf_size)

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.allocator.swa.SWATokenToKVPoolAllocator.free_swa",
        around_free_swa,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_mla_swa_kv_pool",
        around_build_hybrid_mla_swa_kv_pool,
        HookType.AROUND,
    )
