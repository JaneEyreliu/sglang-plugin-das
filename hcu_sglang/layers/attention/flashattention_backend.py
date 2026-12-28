"""FlashAttention hooks for HCU fused RMSNorm + RoPE KV-store paths."""

from __future__ import annotations

import logging
import sys
import types

import torch


from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from hcu_sglang.models.fused_rotary import has_fused_kv_store
from hcu_sglang.utils.detection import is_hcu

# Largest head dim the fa3 fp8 path builds a descale tile for.
FA3_MAX_DESCALE_HEAD_DIM = 256

logger = logging.getLogger(__name__)

_FORWARD_EXTEND_TARGET = (
    "sglang.srt.layers.attention.flashattention_backend."
    "FlashAttentionBackend.forward_extend"
)
_FORWARD_DECODE_TARGET = (
    "sglang.srt.layers.attention.flashattention_backend."
    "FlashAttentionBackend.forward_decode"
)
_INIT_TARGET = (
    "sglang.srt.layers.attention.flashattention_backend."
    "FlashAttentionBackend.__init__"
)
_PREPARE_TARGET = (
    "sglang.srt.layers.attention.flashattention_backend."
    "FlashAttentionBackend.prepare_paged_mha_query"
)


def register() -> None:
    hooks = (
        (_INIT_TARGET, around_init),
        ("sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.prepare_paged_mha_query", around_prepare_paged_mha_query),
        ("sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.get_paged_mha_kv_cache", around_get_paged_mha_kv_cache),
        (_FORWARD_EXTEND_TARGET, around_forward_extend),
        (_FORWARD_DECODE_TARGET, around_forward_decode),
        (_PREPARE_TARGET, prepare_paged_mha_query),
    )
    for target, hook in hooks:
        logger.info("[hcu_sglang] register AROUND hook: %s", target)
        HookRegistry.register(target, hook, HookType.AROUND)
    from hcu_sglang.layers.attention import flashattention_interface

    HookRegistry.register(
        "sglang.kernels.ops.attention.flash_attention.flash_attn_with_kvcache",
        flashattention_interface.around_flash_attn_with_kvcache,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.flash_attention.flash_attn_varlen_func",
        flashattention_interface.around_flash_attn_varlen_func,
        HookType.AROUND,
    )


def _constructor_stand_ins(flash_attn_varlen_func, flash_attn_with_kvcache):
    """Modules under the names the host constructor binds its FlashAttention functions from. SGLang v0.5.22
    takes all three names from sgl_kernel.flash_attn; v1.0.0 takes the scheduler metadata from sgl_fa3 and the
    two kernels from sglang.kernels.ops.attention.flash_attention_v3 -- CUDA builds the HCU image does not carry,
    so those imports fail there before anything else. For the length of the constructor each name answers with
    HCU's: the no-op metadata, and the two kernels of the interface that _fa_kernels[3] is bound to below."""
    stand_ins = {}
    stand_in = types.ModuleType("sgl_kernel.flash_attn")
    stand_in.flash_attn_varlen_func = flash_attn_varlen_func
    stand_in.flash_attn_with_kvcache = flash_attn_with_kvcache
    stand_in.get_scheduler_metadata = lambda *args, **kwargs: None
    stand_ins["sgl_kernel.flash_attn"] = stand_in
    stand_in = types.ModuleType("sgl_fa3")
    stand_in.get_scheduler_metadata = lambda *args, **kwargs: None
    stand_ins["sgl_fa3"] = stand_in
    stand_in = types.ModuleType("sglang.kernels.ops.attention.flash_attention_v3")
    stand_in.flash_attn_varlen_func = flash_attn_varlen_func
    stand_in.flash_attn_with_kvcache = flash_attn_with_kvcache
    stand_ins["sglang.kernels.ops.attention.flash_attention_v3"] = stand_in
    return stand_ins


def around_init(original_fn, backend, *args, **kwargs):
    if not is_hcu():
        return original_fn(backend, *args, **kwargs)

    from hcu_sglang.layers.attention.flashattention_interface import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )

    stand_ins = _constructor_stand_ins(flash_attn_varlen_func, flash_attn_with_kvcache)
    previous = {name: sys.modules.get(name) for name in stand_ins}
    sys.modules.update(stand_ins)
    try:
        result = original_fn(backend, *args, **kwargs)
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    if hasattr(backend, "_fa_kernels"):
        # 1.0 dispatches through per-version entries, not module globals.
        # The HCU interface handles both standard BSHD and opt-in BHSD pages.
        if 3 in backend._fa_kernels:
            backend._fa_kernels[3] = (flash_attn_varlen_func, flash_attn_with_kvcache)
    else:
        # 0.5.22 binds both names at module import and the forward methods call
        # those module globals. Assign the module's current values, not the raw
        # plugin functions: the registry's wrapper chain (BEFORE/AFTER hooks) must
        # stay in front of the plugin AROUND hook.
        fb_module = sys.modules.get("sglang.srt.layers.attention.flashattention_backend")
        if fb_module is not None:
            backend.flash_attn_varlen_func = fb_module.flash_attn_varlen_func
            backend.flash_attn_with_kvcache = fb_module.flash_attn_with_kvcache
        else:
            backend.flash_attn_varlen_func = flash_attn_varlen_func
            backend.flash_attn_with_kvcache = flash_attn_with_kvcache
    backend._get_scheduler_metadata = None
    backend._get_fa_runtime_policy = None
    from hcu_sglang.utils.detection import get_gcn_arch
    from hcu_sglang.mem_cache.hcu_mha_pool import _layout_enabled
    model_runner = args[0] if args else kwargs.get("model_runner")
    model_config = getattr(model_runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    backend._hcu_bf16_fp8_kv_query = (
        get_gcn_arch().split(":", 1)[0] == "gfx936"
        and _layout_enabled()
        and getattr(backend, "page_size", None) == 64
        and len(architectures) == 1
        and architectures[0] in (
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForCausalLM",
            "Qwen3_5ForCausalLMMTP",
        )
        and getattr(backend, "fa_impl_ver", None) == 3
        and getattr(backend, "kv_cache_dtype_str", None) == "fp8_e5m2"
        and not getattr(backend, "use_mla", False)
    )
    return result


def around_prepare_paged_mha_query(
    original, backend, q, q_rope, k_rope, layer, *,
    logical_batch_size, kv_head_num, is_prefill, ver,
):
    import torch

    if (not is_hcu() or not getattr(backend, "_hcu_bf16_fp8_kv_query", False)
            or q.dtype != torch.bfloat16 or layer.head_dim > 256
            or q_rope is not None or k_rope is not None):
        return original(backend, q, q_rope, k_rope, layer,
            logical_batch_size=logical_batch_size, kv_head_num=kv_head_num,
            is_prefill=is_prefill, ver=ver)
    if layer.k_scale is not None or layer.v_scale is not None:
        raise RuntimeError(
            "HCU BF16 query with FP8 E5M2 KV requires unscaled KV cache; "
            "the DTK paged attention kernel ignores K/V descales"
        )
    return q, q_rope, k_rope, None, None


def _should_skip_kv_store(args, kwargs) -> bool:
    if not is_hcu():
        return False

    # Method args:
    #   self, q, k, v, layer, forward_batch, save_kv_cache=True,
    #   q_rope=None, k_rope=None, sinks=None
    k = args[2] if len(args) > 2 else kwargs.get("k")
    if k is None:
        return False

    k_rope = args[8] if len(args) > 8 else kwargs.get("k_rope")
    if k_rope is not None:
        return False

    layer = args[4] if len(args) > 4 else kwargs.get("layer")
    forward_batch = args[5] if len(args) > 5 else kwargs.get("forward_batch")
    if layer is None or forward_batch is None:
        return False

    layer_id = getattr(layer, "layer_id", None)
    return layer_id is not None and has_fused_kv_store(forward_batch, layer_id)


def _call_without_kv_store(original_fn, *args, **kwargs):
    if not _should_skip_kv_store(args, kwargs):
        return original_fn(*args, **kwargs)

    if len(args) > 6:
        args = list(args)
        args[6] = False
        return original_fn(*args, **kwargs)

    kwargs = dict(kwargs)
    kwargs["save_kv_cache"] = False
    return original_fn(*args, **kwargs)


def _forward_with_activation_dtype(original_fn, backend, *args, **kwargs):
    # FA3 quantizes Q internally for FP8 KV. The HCU wheel returns BF16
    # without an output buffer, but the next projection expects the input dtype.
    q = args[0] if args else kwargs.get("q")
    result = _call_without_kv_store(original_fn, backend, *args, **kwargs)
    if (
        getattr(q, "dtype", None) != torch.float16
        or getattr(backend, "fa_impl_ver", None) != 3
        or getattr(backend, "kv_cache_dtype", None) not in (
            torch.float8_e4m3fn, torch.float8_e5m2
        )
    ):
        return result
    output = result[0] if isinstance(result, tuple) else result
    if getattr(output, "dtype", None) != torch.bfloat16:
        return result
    output = output.to(q.dtype)
    return (output, *result[1:]) if isinstance(result, tuple) else output


def around_forward_extend(original_fn, *args, **kwargs):
    if not is_hcu():
        return _call_without_kv_store(original_fn, *args, **kwargs)
    from hcu_sglang.layers.attention import flashattention_interface

    metadata = getattr(args[0], "forward_metadata", None) if args else None
    max_seq_len_k = getattr(metadata, "max_seq_len_k", None)
    previous = flashattention_interface._set_current_max_seq_len_k(max_seq_len_k)
    try:
        return _forward_with_activation_dtype(original_fn, *args, **kwargs)
    finally:
        flashattention_interface._set_current_max_seq_len_k(previous)


def around_forward_decode(original_fn, *args, **kwargs):
    if not is_hcu():
        return original_fn(*args, **kwargs)
    return _forward_with_activation_dtype(original_fn, *args, **kwargs)


def around_get_paged_mha_kv_cache(original_fn, backend, layer, *, head_group_num=1):
    from hcu_sglang.mem_cache.hcu_mha_pool import HCUMHATokenToKVPool
    pool = backend.token_to_kv_pool
    hcu_pool = None
    if is_hcu():
        if isinstance(pool, HCUMHATokenToKVPool):
            hcu_pool = pool
        else:
            inner = getattr(pool, "full_kv_pool", None)
            if isinstance(inner, HCUMHATokenToKVPool):
                hcu_pool = inner
    if hcu_pool is None:
        return original_fn(backend, layer, head_group_num=head_group_num)
    key, value = pool.get_kv_buffer(layer.layer_id)
    page = backend.page_size
    assert tuple(key.shape[1:]) == (layer.tp_k_head_num, page, layer.head_dim)
    assert tuple(value.shape[1:]) == (layer.tp_v_head_num, page, layer.v_head_dim)
    if (head_group_num < 1 or layer.tp_k_head_num % head_group_num or
            layer.tp_v_head_num % head_group_num):
        raise ValueError('head_group_num must divide the K/V head counts')
    # These contiguous NHD-shaped carriers preserve HCU physical byte order.
    # The plugin FA interface restores K and V as [pages, heads, page, dim]
    # immediately before the native HCU call; a permute here would corrupt it.
    return (key.view(-1, page, layer.tp_k_head_num // head_group_num, layer.head_dim),
            value.view(-1, page, layer.tp_v_head_num // head_group_num, layer.v_head_dim))


def _descale_tile(scale, shape, device):
    """Per-row descale tile, 1.0 when the model carries no scale."""
    if scale is None:
        return torch.ones(shape, dtype=torch.float32, device=device)
    try:
        return scale.expand(shape)
    except RuntimeError:  # stored as [1]
        return scale.reshape(-1)[:1].expand(shape)


def prepare_paged_mha_query(
    wrapped,
    self,
    q,
    q_rope,
    k_rope,
    layer,
    *,
    logical_batch_size,
    kv_head_num,
    is_prefill,
    ver,
):
    """Fill fp8 KV descales when the upstream path leaves them unset.

    0.5.18 fell back to the backend-level k_scale/v_scale; 0.5.22 only uses
    ``layer.k_scale``. The fa3 varlen entry requires q/k/v descales for an
    fp8 prefix decode, so fill the missing ones (1.0 when no scale is set).
    """
    out = wrapped(
        self,
        q,
        q_rope,
        k_rope,
        layer,
        logical_batch_size=logical_batch_size,
        kv_head_num=kv_head_num,
        is_prefill=is_prefill,
        ver=ver,
    )
    if out[3] is not None or self.kv_cache_dtype_str == "auto":
        return out
    if (
        layer.head_dim > FA3_MAX_DESCALE_HEAD_DIM
        or logical_batch_size <= 0
        or kv_head_num <= 0
    ):
        return out
    shape = (int(logical_batch_size), int(kv_head_num))
    return (
        out[0],
        out[1],
        out[2],
        _descale_tile(layer.k_scale, shape, q.device),
        _descale_tile(layer.v_scale, shape, q.device),
    )
