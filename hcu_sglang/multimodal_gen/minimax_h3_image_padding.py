# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from contextvars import ContextVar
from functools import lru_cache

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

_active = ContextVar("hcu_minimax_h3_image_reference_padding", default=False)
_log = logging.getLogger(__name__)
_shapes = {(1, 128, 1, 256, 256), (1, 256, 1, 128, 128)}


@triton.jit
def _pad_kernel(src, dst, H: tl.constexpr, W: tl.constexpr,
                NUMEL: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane = offset // ((H + 2) * (W + 2))
    row = (offset // (W + 2)) % (H + 2) - 1
    col = offset % (W + 2) - 1
    row = tl.where(row < 0, -row, tl.where(row >= H, 2 * H - 2 - row, row))
    col = tl.where(col < 0, -col, tl.where(col >= W, 2 * W - 2 - col, col))
    source = ((plane // 3) * H + row) * W + col
    valid = offset < NUMEL
    value = tl.load(src + source, mask=valid & (plane % 3 == 2), other=0.0)
    tl.store(dst + offset, value, mask=valid)


def _pad(x):
    n, channels, _, height, width = x.shape
    out = x.new_empty((n, channels, 3, height + 2, width + 2))
    _pad_kernel[(triton.cdiv(out.numel(), 1024),)](
        x, out, height, width, out.numel(), 1024, num_warps=4,
    )
    return out


def around_encode_reference_image(original, stage, batch, plan, server_args):
    from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

    enabled = (
        get_bool_env_var("SGLANG_HCU_MINIMAX_H3_IMAGE_REFERENCE_PADDING", "false")
        and is_hcu()
        and type(server_args.pipeline_config).__name__ == "MiniMaxH3ImagePipelineConfig"
        and server_args.num_gpus == 1
        and (batch.width, batch.height, batch.num_inference_steps) == (2048, 2048, 6)
        and batch.num_outputs_per_prompt == 1
        and batch.quality == "exact"
        and bool(batch.image_path)
        and torch.cuda.device_count() == 1
        and get_gcn_arch().partition(":")[0] == "gfx936"
    )
    if not enabled:
        return original(stage, batch, plan, server_args)
    token = _active.set(True)
    try:
        return original(stage, batch, plan, server_args)
    finally:
        _active.reset(token)


@lru_cache(maxsize=2)
def _log_shape(shape):
    _log.info("MiniMax-H3-Image reference padding shape=%s", shape)


def around_apply_padding(original, conv, x):
    if not (
        _active.get()
        and tuple(x.shape) in _shapes
        and x.is_cuda
        and x.dtype == conv.weight.dtype == torch.float32
        and x.is_contiguous()
        and conv.causal
        and conv.padding == (1, 1, 1)
        and conv.kernel_size == (3, 3, 3)
        and conv.pad_mode == "reflect"
        and conv.pad_mode_t == "constant"
    ):
        return original(conv, x)
    _log_shape(tuple(x.shape))
    return _pad(x)


def register_hooks(registry=None):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    registry = HookRegistry if registry is None else registry
    registry.register(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
        "minimax_h3.stages.visual_encoding.MiniMaxH3VisualEncodingStage._encode_reference_image",
        around_encode_reference_image,
        HookType.AROUND,
    )
    registry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.conv.BaseConv3d._apply_padding",
        around_apply_padding,
        HookType.AROUND,
    )
