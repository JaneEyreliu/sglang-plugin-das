# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

def after_prepare_qkv_gate(result, layer, *args, **kwargs):
    if getattr(layer.config, "source_model_type", None) not in ("qwen4", "qwen4_moe"):
        return result
    if hasattr(layer, "qwen4_main_kv_fp4_round_trip") or hasattr(layer, "kv_fp4_quant"):
        return result

    # SGLang 1.0 moved the helper out of the attention package; 0.5.22 keeps it there.
    try:
        from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
    except ImportError:
        from sglang.kernels.ops.attention.dsv4.torch_quant import fake_quant_compressed_kv

    q, k, v, gate = result
    return q, fake_quant_compressed_kv(k), fake_quant_compressed_kv(v), gate


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate",
        after_prepare_qkv_gate,
        HookType.AFTER,
    )
