from contextvars import ContextVar

from hcu_sglang.utils.detection import is_hcu

_pack_limit_bytes: ContextVar[int | None] = ContextVar(
    "mooncake_dcp_pack_limit_bytes", default=None
)


def _bounded_packing_enabled(manager):
    from sglang.srt.environ import envs

    return (
        is_hcu()
        and envs.SGLANG_DCP_PACKED_TRANSFER.get()
        and not manager.enable_custom_mem_pool
    )


def around_init_dcp_pack_buffers(original, self, dcp_size, *, include_draft=False):
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
    from sglang.srt.environ import envs

    if not isinstance(self, MooncakeKVManager) or not _bounded_packing_enabled(self):
        return original(self, dcp_size, include_draft=include_draft)

    limit_mib = envs.SGLANG_DCP_PACK_BUFFER_MB.get()
    if not 1 <= limit_mib <= 512:
        raise ValueError("SGLANG_DCP_PACK_BUFFER_MB must be between 1 and 512")
    token = _pack_limit_bytes.set(limit_mib * 1024**2)
    try:
        return original(self, dcp_size, include_draft=include_draft)
    finally:
        _pack_limit_bytes.reset(token)


def around_dcp_pack_buffer_bytes(original, *args, **kwargs):
    default_size = original(*args, **kwargs)
    limit_bytes = _pack_limit_bytes.get()
    return min(default_size, limit_bytes) if limit_bytes is not None else default_size


def around_send_kvcache_dcp(
    original,
    self,
    mooncake_session_id,
    prefill_kv_indices,
    dst_kv_ptrs,
    dst_kv_indices,
    **kwargs,
):
    send_args = (self, mooncake_session_id, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices)
    pack_buffer = kwargs.get("pack_buffer")
    if pack_buffer is None or not _bounded_packing_enabled(self):
        return original(*send_args, **kwargs)

    page_size = self.kv_args.page_size
    num_tokens = kwargs["num_kv_tokens"]
    dcp_size = kwargs["dst_dcp_size"]
    if (
        num_tokens is None
        or not 0 < num_tokens <= len(prefill_kv_indices) * page_size
        or dcp_size <= 0
    ):
        return original(*send_args, **kwargs)

    item_lens = kwargs["dcp_token_item_lens"]
    target_entries = len(item_lens) - self.kv_args.num_draft_entries
    target_rows_per_page = (page_size + dcp_size - 1) // dcp_size
    bytes_per_page = (
        target_rows_per_page * sum(item_lens[:target_entries])
        + page_size * sum(item_lens[target_entries:])
    )
    if bytes_per_page <= 0:
        return original(*send_args, **kwargs)
    pages_per_batch = pack_buffer.get_size() // bytes_per_page
    if pages_per_batch == 0:
        return original(*send_args, **{**kwargs, "pack_buffer": None})

    tokens_per_batch = pages_per_batch * page_size
    if num_tokens <= tokens_per_batch:
        return original(*send_args, **kwargs)

    src_page_offset = kwargs["src_page_offset"]
    for first_token in range(0, num_tokens, tokens_per_batch):
        first_page = first_token // page_size
        batch_kwargs = {
            **kwargs,
            "src_page_offset": src_page_offset + first_page,
            "num_kv_tokens": min(tokens_per_batch, num_tokens - first_token),
        }
        status = original(
            self,
            mooncake_session_id,
            prefill_kv_indices[first_page : first_page + pages_per_batch],
            dst_kv_ptrs,
            dst_kv_indices,
            **batch_kwargs,
        )
        if status != 0:
            return status
    return 0


def register_hooks():
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not is_hcu() or not envs.SGLANG_DCP_PACKED_TRANSFER.get():
        return

    for target, hook in (
        (
            "sglang.srt.disaggregation.common.conn.CommonKVManager._init_dcp_pack_buffers_once",
            around_init_dcp_pack_buffers,
        ),
        (
            "sglang.srt.disaggregation.common.dcp_pack.dcp_pack_buffer_bytes",
            around_dcp_pack_buffer_bytes,
        ),
        (
            "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.send_kvcache_dcp",
            around_send_kvcache_dcp,
        ),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
