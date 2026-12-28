from contextvars import ContextVar

from hcu_sglang.layers.attention.hisparse import enabled

_chunk_limit_bytes: ContextVar[int | None] = ContextVar(
    "hisparse_host_register_chunk_limit_bytes", default=None
)


def around_mla_host_init_kv_buffer(original, self):
    from sglang.srt.environ import envs

    chunk_mib = envs.SGLANG_HISPARSE_HOST_REGISTER_CHUNK_MIB.get()
    if chunk_mib is None or self.layout != "layer_first" or not enabled():
        return original(self)

    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool

    if not isinstance(self.device_pool, HiSparseDSATokenToKVPool):
        return original(self)
    if chunk_mib < 0:
        raise ValueError("SGLANG_HISPARSE_HOST_REGISTER_CHUNK_MIB must be >= 0")

    token = _chunk_limit_bytes.set(chunk_mib * 1024**2)
    try:
        return original(self)
    finally:
        _chunk_limit_bytes.reset(token)


def around_cuda_host_register(original, buffer, registration_granularity_bytes=None):
    chunk_limit_bytes = _chunk_limit_bytes.get()
    if chunk_limit_bytes is None or registration_granularity_bytes is not None:
        return original(buffer, registration_granularity_bytes)

    import torch
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.pool_host.common import (
        _CUDA_HOST_REGISTERED_RANGES_ATTR,
        _cuda_host_unregister_ranges,
    )

    from hcu_sglang.utils.adapter_modules import adapter_module

    register_mapped_host_chunks = adapter_module(
        "hcu_adapter.infra.mapped_host_dtk", "hcu_adapter.mapped_host_dtk"
    ).register_mapped_host_chunks

    cudart = torch.cuda.cudart()
    registered_ranges: list[tuple[int, int]] = []
    try:
        register_mapped_host_chunks(
            cudart,
            buffer,
            chunk_limit_bytes,
            envs.SGLANG_HUGEPAGE_SIZE.get(),
            registered_ranges,
        )
    except BaseException:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
