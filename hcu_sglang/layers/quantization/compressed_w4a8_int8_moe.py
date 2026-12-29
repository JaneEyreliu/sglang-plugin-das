# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from functools import wraps

import torch
from hcu_sglang.utils.detection import is_hcu
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
    CompressedTensorsWNA16TritonMoE,
)
from torch.nn import Parameter

logger = logging.getLogger(__name__)

def _configure_glm_humming(device):
    from hcu_sglang.glm54 import gfx936, gfx938, selected_humming_config

    if torch.device(device).type != "cuda":
        return
    if gfx938(device):
        arch = "gfx938"
    elif gfx936(device):
        arch = "gfx936"
    else:
        return
    from humming.jit.hip import device_cu_count

    config = selected_humming_config(arch, device_cu_count(device))
    if config:
        os.environ["HUMMING_TUNE_CONFIG"] = config


def _packed_moe_scheme(config, layer, prefix):
    if config.quant_format != "pack-quantized" or prefix is None:
        return None
    config._add_fused_moe_to_target_scheme_map()
    schemes = [
        config.get_scheme_dict(layer, prefix + projection)
        for projection in (".0.gate_proj", ".0.up_proj", ".0.down_proj")
    ]
    scheme = schemes[0]
    if scheme is None or any(item != scheme for item in schemes[1:]):
        return None
    return scheme


def _channel_int4_token_int8(weight, activation):
    if weight is None or activation is None:
        return None
    if not (
        weight.num_bits == 4 and weight.type == "int"
        and weight.strategy == "channel" and weight.symmetric
        and not weight.dynamic and weight.group_size in (-1, None)
        and not weight.actorder
        and activation.num_bits == 8 and activation.type == "int"
        and activation.strategy == "token" and activation.symmetric
        and activation.dynamic
    ):
        return None
    return weight


def around_get_moe_scheme(original, config, layer, layer_name=None):
    scheme = _packed_moe_scheme(config, layer, layer_name) if is_hcu() else None
    if scheme is None:
        return original(config, layer, layer_name)
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    from sglang.srt.layers.moe import get_moe_runner_backend

    if (
        weight is not None and activation is None and not weight.dynamic
        and config._is_wna16_triton_moe_supported(weight)
        and get_moe_runner_backend().is_auto()
    ):
        logger.info("Using CompressedTensorsWNA16TritonMoE for %s (HCU auto)", layer_name)
        return CompressedTensorsWNA16TritonMoE(config, weight_quant=weight)
    if (
        (scheme.get("format") or config.quant_format) != "pack-quantized"
        or _channel_int4_token_int8(weight, activation) is None
    ):
        return original(config, layer, layer_name)
    return _channel_moe(config, weight)


def around_get_moe_scheme_from_dict(original, config, scheme_dict, runner_config=None):
    if (
        is_hcu()
        and scheme_dict is not None
        and (scheme_dict.get("format") or config.quant_format) == "pack-quantized"
    ):
        weight = _channel_int4_token_int8(
            scheme_dict.get("weights"), scheme_dict.get("input_activations")
        )
        if weight is not None:
            return _channel_moe(config, weight)
    return original(config, scheme_dict, runner_config)


def _glm_loop_ep(config):
    from hcu_sglang.layers.quantization.compressed_w4a8 import _is_glm_loop
    from sglang.srt.runtime_context import get_parallel, process_model_config

    return get_parallel().moe_ep_size > 1 and (
        getattr(config, "_loop_rules", False) or _is_glm_loop(process_model_config().hf_config)
    )


def is_glm_loop_w4a8_ep(layer, config, prefix):
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(config, CompressedTensorsConfig) or config.quant_format != "pack-quantized":
        return False
    if not _glm_loop_ep(config):
        return False
    scheme = _packed_moe_scheme(config, layer, prefix)
    return (
        scheme is not None
        and (scheme.get("format") or config.quant_format) == "pack-quantized"
        and _channel_int4_token_int8(scheme.get("weights"), scheme.get("input_activations")) is not None
    )


def _channel_moe(config, weight):
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
    from sglang.srt.runtime_context import get_parallel

    backend = get_moe_runner_backend()
    dispatcher = get_moe_a2a_backend()
    if _glm_loop_ep(config):
        if not (dispatcher.is_deepep() or dispatcher.is_mori()):
            raise ValueError(
                "GLM Loop W4A8 requires DeepEP or MoRI for EP>1, standard dispatch requires EP=1"
            )
        if dispatcher.is_mori_epv2():
            raise ValueError("GLM Loop W4A8 MoRI requires SGLANG_MORI_EP_V2=0")
        from sglang.srt.runtime_context import get_server_args

        if dispatcher.is_deepep() and getattr(get_server_args(), "moe_a2a_backend", None) == "megamoe":
            if not backend.is_humming():
                raise ValueError("GLM Loop MegaMoE requires the Humming runner")
            from .glm_loop_humming_mega import GlmLoopHummingMega

            return GlmLoopHummingMega(config, weight)
        scheme = GlmLoopW4A8Int8EPMoE(config, weight)
        if backend.is_humming():
            from sglang.srt.layers.moe.utils import get_deepep_mode

            from sglang.srt.runtime_context import get_disagg

            # Integrated inference also dispatches masked INT8 rows in LL
            # mode. Keep normal prefill and MoRI selection unchanged.
            role = get_disagg().disaggregation_mode
            scheme.humming_ll = get_deepep_mode().is_low_latency() and (
                role == "decode" or (role == "null" and dispatcher.is_deepep())
            )
            if (
                scheme.humming_ll
                and dispatcher.is_deepep()
                and role == "decode"
                and os.environ.get("SGLANG_HCU_GLM54_NATIVE_DECODE") == "1"
            ):
                from .glm_loop_humming_mega import GlmLoopHummingMega

                return GlmLoopHummingMega(config, weight)
            # Cross-LSA decode packs BF16 transport into masked INT8 rows
            # on receipt. The expert math stays W4A8.
            if dispatcher.is_mori() and role == "decode" and get_deepep_mode().is_normal():
                scheme.humming_ll = True
            if not scheme.humming_ll and not (dispatcher.is_deepep() and get_deepep_mode().is_normal()):
                raise ValueError("GLM Loop W4A8 Humming requires DeepEP normal, integrated DeepEP LL or PD decode LL")
            try:
                from humming.ops.hip_w4a8 import hip_w4a8_gemm, pack_w4a8_n32
            except ImportError as exc:
                raise RuntimeError(
                    "GLM Loop W4A8 requires Humming with hip_w4a8_gemm and pack_w4a8_n32"
                ) from exc
            scheme.pack_n32 = pack_w4a8_n32
            scheme.humming_gemm = hip_w4a8_gemm
        elif not (backend.is_auto() or backend.is_deep_gemm()):
            raise ValueError("GLM Loop W4A8 EP requires auto, deep_gemm or DeepEP normal with humming")
        return scheme
    if not (backend.is_auto() or backend.is_triton()):
        raise ValueError("HCU channel W4A8 currently requires --moe-runner-backend triton")
    if dispatcher.value != "none" or get_parallel().moe_ep_size != 1:
        raise ValueError("HCU channel W4A8 currently requires standard dispatch and EP=1")
    logger.info("Using HCUCompressedTensorsW4A8Int8MoE (channel INT4/token INT8)")
    return HCUCompressedTensorsW4A8Int8MoE(config, weight)


def _transpose_loader(original):
    @wraps(original)
    def load(param, loaded_weight, *args, **kwargs):
        return original(param, loaded_weight.t().contiguous(), *args, **kwargs)

    return load


def _swap_nibbles(data):
    return ((data << 4) | (data >> 4))


def _parameter_like(old, data):
    new = Parameter(data, requires_grad=False)
    new.__dict__.update(old.__dict__)
    return new


class HCUCompressedTensorsW4A8Int8MoE(CompressedTensorsWNA16MoE):
    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        if hidden_size % 8 or intermediate_size_per_partition % 8:
            raise ValueError("HCU compressed W4A8 requires packed K dimensions divisible by 8")
        if attrs.get("with_bias", False):
            raise ValueError("HCU compressed W4A8 does not support expert bias")
        attrs["weight_loader"] = _transpose_loader(attrs["weight_loader"])
        super().create_weights(layer, num_experts, hidden_size,
                               intermediate_size_per_partition, torch.float32, **attrs)
        layer._hcu_w4a8_converted = False

    def create_moe_runner(self, layer, moe_runner_config):
        if not moe_runner_config.is_gated:
            raise ValueError("HCU compressed W4A8 requires gated expert projections")
        if moe_runner_config.activation not in ("silu", "gelu"):
            raise ValueError("HCU compressed W4A8 supports only SiLU or GELU")
        if moe_runner_config.swiglu_limit is not None and moe_runner_config.activation != "silu":
            raise ValueError("HCU compressed W4A8 swiglu_limit requires SiLU")
        from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as q

        q._ensure_lightop_w4a8_triton_available()
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def process_weights_after_loading(self, layer):
        if layer._hcu_w4a8_converted:
            return
        for name in ("w13_weight_packed", "w2_weight_packed"):
            old = getattr(layer, name)
            data = old.data.transpose(1, 2).contiguous().view(torch.uint8)
            data = (_swap_nibbles(data) ^ 0x88).view(torch.int8)
            setattr(layer, name, _parameter_like(old, data))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            old = getattr(layer, name)
            data = old.data.transpose(1, 2).squeeze(-1).contiguous().float().div(16).unsqueeze(-1)
            setattr(layer, name, _parameter_like(old, data))
        layer._hcu_w4a8_converted = True

    def restore_weights_before_loading(self, layer):
        if not layer._hcu_w4a8_converted:
            return
        for name in ("w13_weight_packed", "w2_weight_packed"):
            old = getattr(layer, name)
            data = _swap_nibbles(old.data.view(torch.uint8) ^ 0x88).contiguous()
            data = data.view(torch.int32).transpose(1, 2).contiguous()
            setattr(layer, name, _parameter_like(old, data))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            old = getattr(layer, name)
            setattr(layer, name, _parameter_like(old, old.data.mul(16).transpose(1, 2).contiguous()))
        layer._hcu_w4a8_converted = False

    def apply_weights(self, layer, dispatch_output):
        from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as q
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

        if not DispatchOutputChecker.format_is_standard(dispatch_output):
            raise ValueError("HCU compressed W4A8 Triton requires standard dispatch")
        x = dispatch_output.hidden_states
        if dispatch_output.hidden_states_scale is not None or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("HCU compressed W4A8 expects BF16/FP16 activations before INT8 quantization")
        if not layer._hcu_w4a8_converted:
            raise RuntimeError("HCU compressed W4A8 weights have not been finalized")
        config = self.moe_runner_config
        weights, ids, _ = dispatch_output.topk_output
        x, weights = apply_topk_weights_cpu(config.apply_router_weight_on_input, weights, x)
        w1, w2 = layer.w13_weight_packed, layer.w2_weight_packed
        cache = q.get_moe_cache(ids.shape[1], w1.shape[1], w2.shape[1], device=x.device, dtype=x.dtype)
        output = q.fused_experts_impl_w4a8_triton(
            x, w1, w2, weights, ids, cache, activation=config.activation,
            apply_router_weight_on_input=config.apply_router_weight_on_input,
            global_num_experts=config.num_experts, expert_map=None,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            routed_scaling_factor=1.0 if config.routed_scaling_factor is None else config.routed_scaling_factor,
            swiglu_limit=config.swiglu_limit,
        )
        return StandardCombineInput(hidden_states=output)


class GlmLoopW4A8Int8EPMoE(HCUCompressedTensorsW4A8Int8MoE):
    humming_gemm = None

    def create_moe_runner(self, layer, moe_runner_config):
        if not moe_runner_config.is_gated or moe_runner_config.activation != "silu":
            raise ValueError("GLM Loop W4A8 EP requires gated SiLU")
        if moe_runner_config.apply_router_weight_on_input or moe_runner_config.num_fused_shared_experts:
            raise ValueError("GLM Loop W4A8 EP requires output routing and separate shared experts")
        layer.quant_method.hcu_glm_loop_w4a8_ep = True

    def get_marlin_quant_info(self, layer):
        raise NotImplementedError("GLM Loop W4A8 EP cannot use W4A16 Marlin metadata")

    def get_moe_runner_backend(self, layer):
        from sglang.srt.layers.moe import MoeRunnerBackend

        return MoeRunnerBackend.HUMMING if self.humming_gemm is not None else MoeRunnerBackend.DEEP_GEMM

    def process_weights_after_loading(self, layer):
        if getattr(layer, "quantized_parameters_are_shared", False) or layer._hcu_w4a8_converted:
            return
        from hcu_sglang.layers.moe.deepep_w4a8 import configure_glm_loop_ep
        from hcu_sglang.layers.quantization.compressed_w4a8 import _HCUW4A8Int8MoEMethod

        humming = self.humming_gemm is not None
        if humming:
            _configure_glm_humming(layer.w13_weight_packed.device)
        pack = configure_glm_loop_ep(layer, humming=humming)
        packed = {}
        for prefix in ("w13", "w2"):
            param = getattr(layer, prefix + "_weight_packed")
            scale = getattr(layer, prefix + "_weight_scale")
            if humming:
                data = self.pack_n32(param.data.transpose(1, 2).contiguous())
                if (
                    data.dtype != torch.int32 or data.ndim not in (5, 7)
                    or not data.is_contiguous() or data.nbytes != param.nbytes
                ):
                    raise RuntimeError("GLM Loop W4A8 Humming requires a contiguous INT32 N32 expert pack")
                packed[prefix] = data, scale.data.squeeze(1).contiguous().float()
                continue
            weight = _HCUW4A8Int8MoEMethod._convert_packed_weight(param.data)
            data = pack(weight)
            if not data.is_contiguous() or data.nbytes != param.nbytes or data.dtype != torch.int8:
                raise RuntimeError("GLM Loop W4A8 HIPC requires a contiguous size-preserving INT8 pack")
            compact = not scale.is_cuda or tuple(scale.shape) in ((16, 1, 4096), (16, 1, 6144))
            packed[prefix] = data, _HCUW4A8Int8MoEMethod._channel_scale(scale.data.clone(), compact=compact)
        for prefix, (data, scale) in packed.items():
            name = prefix + "_weight_packed"
            param = getattr(layer, name)
            param._hcu_checkpoint_shape = param.shape
            param.data = param.data.view_as(data).copy_(data) if humming else data
            delattr(layer, name)
            layer.register_parameter(prefix + "_weight", param)
            getattr(layer, prefix + "_weight_scale").data = scale
        layer._hcu_w4a8_converted = True

    def restore_weights_before_loading(self, layer):
        if getattr(layer, "quantized_parameters_are_shared", False) or not layer._hcu_w4a8_converted:
            return
        for prefix in ("w13", "w2"):
            name = prefix + "_weight"
            param = getattr(layer, name)
            scale = getattr(layer, prefix + "_weight_scale")
            if self.humming_gemm is not None:
                from .glm_loop_humming_mega import _unpack_ct

                checkpoint = param.data.view(param._hcu_checkpoint_shape)
                param.data = checkpoint.copy_(_unpack_ct(param.data))
                scale.data = scale.data.unsqueeze(1)
            else:
                param.data = param.data.flatten().view(torch.int32).view(param._hcu_checkpoint_shape)
                scale.data = scale.data.transpose(1, 2).contiguous().mul_(16)
            delattr(layer, name)
            layer.register_parameter(name + "_packed", param)
        layer._hcu_w4a8_converted = False

    def apply_weights(self, layer, dispatch_output):
        from hcu_sglang.layers.moe.deepep_w4a8 import (
            run_contiguous_moe_core,
            run_masked_moe_core,
        )
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

        if not layer._hcu_w4a8_converted:
            raise RuntimeError("GLM Loop W4A8 EP weights have not been finalized")
        normal = DispatchOutputChecker.format_is_deepep_normal(dispatch_output)
        if not normal and not DispatchOutputChecker.format_is_deepep_ll(dispatch_output):
            raise ValueError("GLM Loop W4A8 EP requires normal or low-latency DeepEP or MoRI dispatch")
        x, scales = dispatch_output.hidden_states, dispatch_output.hidden_states_scale
        if x.dtype != torch.int8 or scales is None or scales.dtype != torch.float32:
            raise RuntimeError("GLM Loop W4A8 EP requires INT8 activations and FP32 scales")
        if x.ndim != (2 if normal else 3) or x.shape[-1] != layer.hidden_size:
            raise ValueError("Invalid GLM Loop W4A8 EP activation shape")
        if normal:
            if scales.shape != (x.shape[0], 1) or scales.device != x.device:
                raise ValueError("Invalid GLM Loop W4A8 EP normal scales")
            if len(dispatch_output.num_recv_tokens_per_expert) != layer.num_local_experts:
                raise ValueError("Invalid GLM Loop W4A8 EP normal expert counts")
            return run_contiguous_moe_core(layer, dispatch_output, humming_gemm=self.humming_gemm)
        if self.humming_gemm is not None and not self.humming_ll:
            raise ValueError("GLM Loop W4A8 Humming requires DeepEP normal")
        if x.shape[0] != layer.num_local_experts or getattr(dispatch_output, "per_token_scale", None) is not None:
            raise ValueError("Invalid GLM Loop W4A8 EP masked expert count or extra scales")
        if self.humming_gemm is not None:
            from hcu_sglang.layers.moe.deepep_w4a8 import run_glm_humming_ll

            return run_glm_humming_ll(layer, dispatch_output, self.humming_gemm)
        return run_masked_moe_core(layer, dispatch_output)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import glm_loop_humming_mega

    glm_loop_humming_mega.register_hooks()

    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
        "CompressedTensorsConfig.get_moe_scheme",
        around_get_moe_scheme, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
        "CompressedTensorsConfig._get_moe_scheme_from_dict",
        around_get_moe_scheme_from_dict,
        HookType.AROUND,
    )
