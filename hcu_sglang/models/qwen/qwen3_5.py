"""Qwen3.5 model hooks for HCU fused RMSNorm + RoPE KV-store."""

import logging

import torch

from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.utils import get_bool_env_var
from hcu_sglang.models.qwen import attention_int8
from hcu_sglang.models.fused_rotary import (
    fused_rms_rotary_kv_store,
    use_fused_rms_rotary,
)
from hcu_sglang.layers import qwen_rms_fp8, qwen_rms_int8
from hcu_sglang.models.qwen import gdn_int8, gdn_lora, qwen3_5_mtp
from hcu_sglang.utils.detection import is_hcu
from hcu_sglang.utils.module_patch import get_original_attr

logger = logging.getLogger(__name__)

_TARGET = "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention"
_MODULE = "sglang.srt.models.qwen3_5"
_GDN_INIT_TARGET = _MODULE + ".Qwen3_5GatedDeltaNet.__init__"


def register() -> None:
    gdn_lora.register_hooks()
    HookRegistry.register(
        "sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP.__init__",
        qwen3_5_mtp.around_init,
        HookType.AROUND,
    )
    gdn_fp8_enabled = get_bool_env_var("SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION")
    if gdn_fp8_enabled:
        from hcu_sglang.models.qwen import gdn_fp8

        HookRegistry.register(
            _MODULE + ".Qwen3_5GatedDeltaNet.forward",
            gdn_fp8.around_forward,
            HookType.AROUND,
        )
    logger.info("[hcu_sglang] register AROUND hook: %s", _TARGET)
    attention_hook = replacement_self_attention
    if get_bool_env_var("SGLANG_HCU_QWEN_ATTN_SIGMOID_FP8_FUSION"):
        from hcu_sglang.models.qwen import attention_fp8

        attention_hook = attention_fp8.around_self_attention
    HookRegistry.register(_TARGET, attention_hook, HookType.AROUND)
    HookRegistry.register(_GDN_INIT_TARGET, around_gdn_init, HookType.AROUND)
    HookRegistry.register(
        _MODULE + ".Qwen3_5AttentionDecoderLayer.forward_prepare_cuda_fused",
        around_prepare_cuda_fused,
        HookType.AROUND,
    )
    if gdn_int8.enabled:
        HookRegistry.register(
            _MODULE + ".Qwen3_5GatedDeltaNet.forward",
            gdn_int8.around_forward,
            HookType.AROUND,
        )
    elif not gdn_fp8_enabled:
        from hcu_sglang.layers.attention.linear.gdn_ssm_replay import integration

        HookRegistry.register(
            _MODULE + ".Qwen3_5GatedDeltaNet.forward", integration.around_forward, HookType.AROUND
        )
    for fusion in (qwen_rms_int8, qwen_rms_fp8):
        if fusion.enabled:
            for target in (
                _MODULE + ".Qwen3_5AttentionDecoderLayer.forward",
                _MODULE + ".Qwen3_5LinearDecoderLayer.forward",
            ):
                HookRegistry.register(target, fusion.around_decoder_forward, HookType.AROUND)


def replacement_self_attention(original, self, positions, hidden_states, forward_batch):
    if attention_int8.enabled:
        return attention_int8.around_self_attention(
            original, self, positions, hidden_states, forward_batch
        )
    return original(self, positions, hidden_states, forward_batch)


def around_gdn_init(original, self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    if is_hcu():
        self.alt_stream = None
    return result


def around_prepare_cuda_fused(original, self, positions, hidden_states):
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.shape[0] == 0
        and is_hcu()
    ):
        return original(self, positions, hidden_states)
    from sglang.srt.models import qwen3_5 as native

    qkv, _ = self.qkv_proj(hidden_states)
    if self.attn_output_gate:
        q_gate, k, v = qkv.split(
            [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
        )
    else:
        q_gate, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q_out, k_out, gate_out = native.fused_qk_gemma_rmsnorm_rope_gate(
        q_gate,
        k,
        self.q_norm.weight.data,
        self.k_norm.weight.data,
        self.rotary_emb.cos_sin_cache,
        positions,
        self.q_norm.variance_epsilon,
        self.num_heads,
        self.num_kv_heads,
        self.head_dim,
        self.rotary_emb.rotary_dim,
        has_gate=self.attn_output_gate,
        mrope_axis_map=(self.rotary_emb.axis_map if positions.dim() == 2 else None),
    )
    return (
        q_out.new_empty((0, self.q_size)),
        k_out.new_empty((0, self.kv_size)),
        v,
        gate_out.new_empty((0, self.q_size)) if gate_out is not None else None,
    )
