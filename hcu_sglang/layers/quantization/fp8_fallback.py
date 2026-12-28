from __future__ import annotations

import logging
import math
from functools import lru_cache
from importlib.util import find_spec
import torch
from sglang.srt.layers.quantization import fp8_utils as N
from hcu_sglang.config import fp8_per_token_per_tensor_impl
from hcu_sglang.utils.detection import _supports_fp8, is_hcu
from hcu_sglang.layers.quantization.fp8_scaled_mm import triton_scaled_mm

logger = logging.getLogger(__name__)
_is_hcu = is_hcu()
TORCH_DEVICE_IDENTITY = None
_HIPBLASLT_UNSUPPORTED_FP8_SHAPES: set[tuple] = set()
_FP8_PER_TOKEN_PER_TENSOR_IMPL = fp8_per_token_per_tensor_impl()


def _lightop_supported(qinput, weight, x_scale, weight_scale, input_2d_shape,
                       output_shape, bias, input_dtype):
    if (
        input_dtype != torch.bfloat16
        or qinput.dtype != torch.float8_e4m3fn
        or weight.dtype != qinput.dtype
        or not (qinput.is_cuda and weight.is_cuda and x_scale.is_cuda and weight_scale.is_cuda)
        or not (qinput.device == weight.device == x_scale.device == weight_scale.device)
        or qinput.ndim != 2 or weight.ndim != 2
        or not qinput.is_contiguous()
        or len(input_2d_shape) != 2 or not output_shape
    ):
        return False
    m, k = input_2d_shape
    n = weight.shape[1]
    if (
        m <= 0 or k <= 0 or n <= 0 or k % 16 or n % 16
        or qinput.shape[0] < m or qinput.shape[1] != k
        or weight.shape[0] != k or weight.stride() != (1, k)
        or output_shape[-1] != n or math.prod(output_shape[:-1]) != m
        or x_scale.dtype != torch.float32 or not x_scale.is_contiguous()
        or x_scale.ndim != 2 or x_scale.shape[0] < m or x_scale.shape[1] != 1
        or weight_scale.dtype != torch.float32 or not weight_scale.is_contiguous()
        or weight_scale.numel() != 1 or weight_scale.ndim > 1
    ):
        return False
    if bias is not None and (
        bias.device != qinput.device or bias.dtype != torch.bfloat16
        or bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        return False
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (qinput, weight, x_scale, weight_scale, bias) if t is not None
    ):
        return False
    return _supports_fp8(qinput.device)


@lru_cache(maxsize=1)
def _lightop_gemm():
    if find_spec("lightop") is None:
        if _FP8_PER_TOKEN_PER_TENSOR_IMPL == "auto":
            return None
        raise RuntimeError("LightOp FP8 backend requires installing LightOp with hipblaslt_gemm_per_token_per_tensor")
    from lightop import op

    if not hasattr(op, "_lmslimquant_hipblaslt_gemm_per_token_per_tensor"):
        if _FP8_PER_TOKEN_PER_TENSOR_IMPL == "auto":
            return None
        raise RuntimeError("LightOp FP8 backend requires rebuilding LightOp with hipblaslt_gemm_per_token_per_tensor")
    from lightop import gemm_ops

    gemm = getattr(gemm_ops, "hipblaslt_gemm_per_token_per_tensor", None)
    if gemm is None and _FP8_PER_TOKEN_PER_TENSOR_IMPL != "auto":
        raise RuntimeError("LightOp FP8 backend requires the hipblaslt_gemm_per_token_per_tensor Python API")
    return gemm


def _try_lightop_scaled_mm(
    qinput,
    weight,
    x_scale,
    weight_scale,
    input_2d_shape,
    output_shape,
    bias,
    input_dtype,
):
    if _FP8_PER_TOKEN_PER_TENSOR_IMPL == "stock" or not _lightop_supported(
        qinput, weight, x_scale, weight_scale, input_2d_shape, output_shape, bias, input_dtype
    ):
        return None
    gemm = _lightop_gemm()
    if gemm is None:
        return None
    m = input_2d_shape[0]
    return gemm(qinput[:m], weight, x_scale[:m], weight_scale, bias).view(*output_shape)


def _apply_fallback_scaled_mm(
    qinput,
    weight,
    x_scale,
    weight_scale,
    input_2d_shape,
    output_shape,
    bias,
    input_dtype,
):
    output = _try_lightop_scaled_mm(
        qinput, weight, x_scale, weight_scale, input_2d_shape, output_shape, bias, input_dtype
    )
    if output is not None:
        return output

    global TORCH_DEVICE_IDENTITY
    if TORCH_DEVICE_IDENTITY is None:
        TORCH_DEVICE_IDENTITY = torch.ones(1, dtype=torch.float32, device=weight.device)

    # hipBLASLt does not provide solutions for every channel-FP8 matrix shape
    # on gfx938 (for example MiniMax-M3 TP8 decode: M=17, K=6144, N=768).
    # Probe each runtime shape once, then keep it on the numerically equivalent
    # Triton rowwise/channelwise scaled GEMM instead of crashing every rank.
    # The probe is for eager calls only: inside a graph capture the hipBLASLt
    # call behind torch._scaled_mm fails with hipErrorStreamCaptureUnsupported
    # and never returns, so a capture goes to the Triton GEMM directly.
    hip_shape_key = (
        qinput.device.type,
        qinput.device.index,
        qinput.shape[0],
        weight.shape[1],
        qinput.shape[1],
        qinput.dtype,
        input_dtype,
    )
    # The answer is False on a host without a visible device, which then never
    # reaches the capture query.
    use_triton_fallback = _is_hcu and (
        hip_shape_key in _HIPBLASLT_UNSUPPORTED_FP8_SHAPES
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    )
    if not use_triton_fallback:
        try:
            output = torch._scaled_mm(
                qinput,
                weight,
                scale_a=TORCH_DEVICE_IDENTITY,
                scale_b=TORCH_DEVICE_IDENTITY,
                out_dtype=torch.float32,
            )
        except RuntimeError as exc:
            message = str(exc).lower()
            if not _is_hcu or "blaslt" not in message:
                raise
            _HIPBLASLT_UNSUPPORTED_FP8_SHAPES.add(hip_shape_key)
            logger.warning(
                "hipBLASLt has no channel-FP8 solution for M=%s, N=%s, K=%s; "
                "using Triton scaled_mm for this shape.",
                qinput.shape[0],
                weight.shape[1],
                qinput.shape[1],
            )
            use_triton_fallback = True

    if use_triton_fallback:
        output = triton_scaled_mm(
            qinput,
            weight,
            x_scale,
            weight_scale,
            input_dtype,
            bias,
        )
        return N._process_scaled_mm_output(output, input_2d_shape, output_shape)

    output = N._process_scaled_mm_output(
        output, input_2d_shape, (input_2d_shape[0], output_shape[-1])
    )
    x_scale = torch.narrow(x_scale, 0, 0, input_2d_shape[0])

    output = output * x_scale * weight_scale.t()
    if bias is not None:
        output = output + bias
    return output.to(dtype=input_dtype).view(*output_shape)
