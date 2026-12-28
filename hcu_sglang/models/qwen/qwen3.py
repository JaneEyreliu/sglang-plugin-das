"""Qwen3 model hooks for HCU fused RMSNorm + RoPE KV-store."""

import logging

from sglang.srt.plugins.hook_registry import HookRegistry, HookType

logger = logging.getLogger(__name__)

_INIT = "sglang.srt.models.qwen3.Qwen3Attention.__init__"
# The copy constructor is the SGLang v1.0.0 host's plus the three members the HCU fused branch reads
# (page_size, layer_id, kv_cache_dtype). Beside it the plugin carries forward_prepare_native only (the
# HCU fused RMSNorm + RoPE + KV-store branch in front of the host's body). The host's forward, its
# fused and NPU prepare methods and its lazy KV scales serve as they are: v1.0.0 dispatches the fused
# decode path itself and reads the KV buffers through its layer router.
_PREPARES = ("forward_prepare_native",)


def register() -> None:
    logger.info("[hcu_sglang] register AROUND hook: %s", _INIT)
    HookRegistry.register(_INIT, around_init, HookType.AROUND)


def around_init(original, attention, *args, **kwargs):
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return original(attention, *args, **kwargs)
    import types
    from hcu_sglang.models.qwen.qwen3_source import Qwen3Attention
    Qwen3Attention.__init__(attention, *args, **kwargs)
    for name in _PREPARES:
        setattr(attention, name, types.MethodType(getattr(Qwen3Attention, name), attention))
