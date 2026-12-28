from __future__ import annotations

from functools import lru_cache
from importlib.util import find_spec
import logging

import torch
import torch.nn.functional as F

from hcu_sglang.config import diffusion_fp8_weight_scale, fp8_per_token_per_tensor_impl
from hcu_sglang.utils.detection import _supports_fp8


logger = logging.getLogger(__name__)


def _is_flux2_klein_9b() -> bool:
    from sglang.multimodal_gen.runtime.server_args.server_args import get_global_server_args

    try:
        config = get_global_server_args().pipeline_config
    except ValueError:
        return False
    return (
        type(config).__name__ == "Flux2KleinPipelineConfig"
        and config.dit_config.arch_config.hidden_size == 4096
    )


@lru_cache(maxsize=1)
def _log_flux2_equal_scales() -> None:
    logger.info("FLUX.2 Klein 9B equal-scale FP8 weights skip requantization")


def around_requantize(original, weight, weight_scale, logical_widths):
    if (
        weight_scale.ndim == 1
        and weight_scale.numel() > 0
        and _is_flux2_klein_9b()
        and torch.equal(weight_scale, weight_scale[:1].expand_as(weight_scale))
    ):
        _log_flux2_equal_scales()
        return weight_scale[0], weight
    return original(weight, weight_scale, logical_widths)


def _needs_w8a16(device: torch.device) -> bool:
    return bool(torch.version.hip) and device.type == "cuda" and not _supports_fp8(device)


def _quantize_fp8(x: torch.Tensor, per_row: bool) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.float8_e4m3fn
    lo, hi = torch.aminmax(x, dim=-1, keepdim=True) if per_row else torch.aminmax(x)
    amax = torch.maximum(lo.abs(), hi.abs()).float().clamp_min(1e-12)
    inverse_scale = torch.finfo(dtype).max / amax
    quantized = torch.empty(x.shape, dtype=dtype, device=x.device)
    torch.mul(x, inverse_scale.reshape(-1, 1), out=quantized)
    return quantized, inverse_scale.reciprocal()


def around_process_weights_after_loading(original, method, layer):
    if (
        method.use_marlin
        or method.block_quant
        or method.quant_config.is_checkpoint_fp8_serialized
    ):
        return original(method, layer)

    weight_scale_mode = diffusion_fp8_weight_scale()
    if weight_scale_mode == "stock":
        return original(method, layer)

    weight, scale = _quantize_fp8(layer.weight.detach(), per_row=weight_scale_mode == "per_channel")
    layer.weight = torch.nn.Parameter(weight.t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    layer.input_scale = None
    layer._hcu_fp8_weight_scale = weight_scale_mode


def _apply_w8a16(x, weight_nk, scale, bias):
    if (
        weight_nk.is_cuda
        and weight_nk.is_contiguous()
        and 0 < weight_nk.numel() <= 2**31
        and scale.ndim <= 2
        and scale.is_contiguous()
        and not (torch.is_grad_enabled() and (weight_nk.requires_grad or scale.requires_grad))
    ):
        from hcu_sglang.kernels.ops.quantization.fp8_dequant_triton import (
            dequantize_e4m3fn,
        )

        restored = dequantize_e4m3fn(weight_nk, scale, x.dtype)
    else:
        restored = (weight_nk.float() * scale.reshape(-1, 1)).to(x.dtype)
    return F.linear(x, restored, bias)


@lru_cache(maxsize=1)
def _lightop_channelwise_gemm():
    if find_spec("lightop") is None:
        return None
    from lightop import gemm_ops, op

    if not hasattr(op, "_lmslimquant_hipblaslt_gemm_channelwise"):
        return None
    return getattr(gemm_ops, "hipblaslt_w8a8_channelwise_gemm", None)


def _apply_online_fp8(layer, x, bias, weight_scale_mode):
    weight = layer.weight.t()
    n, k = weight.shape
    if x.shape[-1] != k:
        raise ValueError(f"Online FP8 GEMM expected input width {k}, got {x.shape[-1]}")
    output_shape = (*x.shape[:-1], n)
    if x.numel() == 0:
        return x.new_empty(output_shape)
    if not _supports_fp8(x.device):
        return _apply_w8a16(x, weight, layer.weight_scale, bias)

    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x_2d.shape[0]
    channelwise_gemm = _lightop_channelwise_gemm() if weight_scale_mode == "per_channel" else None
    if channelwise_gemm is not None and x.dtype in (torch.bfloat16, torch.float16):
        from lightop.quant.fp8 import per_token_quant_fp8

        qinput, x_scale = per_token_quant_fp8(x_2d)
        ok, output = channelwise_gemm(
            qinput, weight, x_scale, layer.weight_scale, m, n, k, "NT", x.dtype, bias
        )
        if not ok:
            raise RuntimeError("LightOp channelwise FP8 GEMM failed")
        return output.view(output_shape)

    if x.dtype is not torch.bfloat16 or k % 16 or n % 16:
        return _apply_w8a16(x, weight, layer.weight_scale, bias)

    qinput, x_scale = _quantize_fp8(x_2d, per_row=True)
    if weight_scale_mode == "per_tensor":
        from hcu_sglang.layers.quantization.fp8_fallback import _try_lightop_scaled_mm

        output = _try_lightop_scaled_mm(
            qinput, layer.weight, x_scale, layer.weight_scale, (m, k), output_shape, bias, x.dtype
        )
        if output is not None:
            return output

    weight_scale = layer.weight_scale.reshape(1, -1).expand(1, n).contiguous()
    output = torch._scaled_mm(
        qinput, layer.weight, scale_a=x_scale, scale_b=weight_scale, bias=bias, out_dtype=x.dtype
    )
    return output.view(output_shape)


def around_apply(original, method, layer, x, bias=None):
    weight_scale_mode = getattr(layer, "_hcu_fp8_weight_scale", None)
    if weight_scale_mode is not None:
        return _apply_online_fp8(layer, x, bias, weight_scale_mode)
    if method.use_marlin or method.block_quant:
        return original(method, layer, x, bias)
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.bfloat16
    ):
        return original(method, layer, x, bias)
    weight = layer.weight
    scale = layer.weight_scale
    if (
        weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
        or weight.device != x.device
        or scale.dtype != torch.float32
        or scale.numel() != 1
        or scale.device != weight.device
        or x.ndim == 0
        or x.shape[-1] != weight.shape[0]
        or not _needs_w8a16(x.device)
    ):
        return original(method, layer, x, bias)
    return _apply_w8a16(x, weight.t(), scale, bias)


def around_fallback_scaled_mm(original, qinput, weight, x_scale, weight_scale,
                              input_2d_shape, output_shape, bias, input_dtype):
    from hcu_sglang.layers.quantization.fp8_fallback import _try_lightop_scaled_mm

    output = _try_lightop_scaled_mm(
        qinput, weight, x_scale, weight_scale, input_2d_shape, output_shape, bias, input_dtype
    )
    if output is not None:
        return output
    return original(qinput, weight, x_scale, weight_scale,
                    input_2d_shape, output_shape, bias, input_dtype)


def register_hooks(registry=None):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization.fp8."
        "Fp8LinearMethod.apply",
        around_apply,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization.fp8.requantize_with_max_scale",
        around_requantize,
        HookType.AROUND,
    )
    if diffusion_fp8_weight_scale() != "stock":
        HookRegistry.register(
            "sglang.multimodal_gen.runtime.layers.quantization.fp8."
            "Fp8LinearMethod.process_weights_after_loading",
            around_process_weights_after_loading,
            HookType.AROUND,
        )

    if fp8_per_token_per_tensor_impl() != "stock":
        HookRegistry.register(
            "sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm",
            around_fallback_scaled_mm,
            HookType.AROUND,
        )
