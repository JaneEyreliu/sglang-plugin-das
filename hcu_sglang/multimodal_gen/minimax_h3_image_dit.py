# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from contextvars import ContextVar
from functools import lru_cache

import torch

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

_options = ContextVar("hcu_minimax_h3_image_dit", default=(False, False))
_solutions = {
    28672: {4128: 21363, 4144: 21379, 9248: 21379, 9264: 21363, 9280: 21363},
    21504: {4128: 21379, 4144: 21363, 9248: 21363, 9264: 21363, 9280: 21379},
}
_log = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _log_path(path, rows):
    _log.info("MiniMax-H3-Image DiT %s rows=%d", path, rows)


def around_denoise(original, stage, batch, server_args):
    from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

    layout = get_bool_env_var("SGLANG_HCU_MINIMAX_H3_IMAGE_CONTIGUOUS_FFN", "false")
    gemm = get_bool_env_var("SGLANG_HCU_MINIMAX_H3_IMAGE_BF16_GEMM", "false")
    if not (
        (layout or gemm)
        and is_hcu()
        and type(server_args.pipeline_config).__name__ == "MiniMaxH3ImagePipelineConfig"
        and server_args.num_gpus == 1
        and (batch.width, batch.height, batch.num_inference_steps) == (2048, 2048, 6)
        and batch.num_outputs_per_prompt == 1
        and batch.quality == "exact"
        and torch.cuda.device_count() == 1
        and get_gcn_arch().partition(":")[0] == "gfx936"
        and not torch.compiler.is_compiling()
    ):
        return original(stage, batch, server_args)
    token = _options.set((layout, gemm))
    try:
        return original(stage, batch, server_args)
    finally:
        _options.reset(token)


def around_silu_mul(original, hidden, *, reuse_input):
    if (
        _options.get()[0]
        and reuse_input
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 2
        and hidden.shape[0] in _solutions[28672]
        and hidden.shape[1] == 28672
        and hidden.is_contiguous()
    ):
        reuse_input = False
        _log_path("contiguous FFN", hidden.shape[0])
    return original(hidden, reuse_input=reuse_input)


def around_unquantized_apply(original, method, layer, x, bias=None):
    if (
        not _options.get()[1]
        or bias is not None
        or getattr(layer, "tp_size", None) != 1
        or not layer.prefix.endswith((".fc1", ".qkv_proj"))
        or x.ndim != 2
        or x.shape[1] != 5376
    ):
        return original(method, layer, x, bias)
    cols = 28672 if layer.prefix.endswith(".fc1") else 21504
    solution = _solutions[cols].get(x.shape[0])
    if solution is None or layer.weight.shape != (cols, 5376):
        return original(method, layer, x, bias)
    try:
        from hcu_adapter.kernels.diffusion_bf16_gemm_dtk import try_linear
    except ModuleNotFoundError as exc:
        if exc.name not in ("hcu_adapter", "hcu_adapter.kernels.diffusion_bf16_gemm_dtk"):
            raise
        return original(method, layer, x, bias)
    result = try_linear(x, layer.weight, solution=solution)
    if result is None:
        return original(method, layer, x, bias)
    _log_path(layer.prefix.rsplit(".", 1)[-1], x.shape[0])
    return result


def register_hooks(registry=None):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    registry = HookRegistry if registry is None else registry
    registry.register(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
        "minimax_h3.stages.denoising.MiniMaxH3DenoisingStage.forward",
        around_denoise,
        HookType.AROUND,
    )
    registry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._silu_mul",
        around_silu_mul,
        HookType.AROUND,
    )
    registry.register(
        "sglang.multimodal_gen.runtime.layers.linear.UnquantizedLinearMethod.apply",
        around_unquantized_apply,
        HookType.AROUND,
    )
