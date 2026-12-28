"""HCU attention backend handler additions."""

from __future__ import annotations

from sglang.srt.models.deepseek_common.attention_backend_handler import (
    AttnForwardMethod,
    _handle_attention_backend,
    is_cp_active,
    is_in_breakable_cuda_graph,
)


def handle_attention_hcu_mla(attn, forward_batch):
    if (is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not is_cp_active(forward_batch)):
        return AttnForwardMethod.MHA_CHUNKED_KV
    return _handle_attention_backend(attn, forward_batch, "hcu_mla")
