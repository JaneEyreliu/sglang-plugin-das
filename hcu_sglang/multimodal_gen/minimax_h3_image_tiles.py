# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from contextvars import ContextVar

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

_decode = ContextVar("hcu_minimax_h3_image_decode", default=None)
_log = logging.getLogger(__name__)
_flag = "SGLANG_HCU_MINIMAX_H3_IMAGE_VAE_TILE_BATCH_8"


def _enabled(latents):
    from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

    if not get_bool_env_var(_flag, "false") or not is_hcu():
        return False
    import torch

    return (
        latents.is_cuda
        and tuple(latents.shape) == (1, 24, 1, 128, 128)
        and torch.cuda.device_count() == 1
        and get_gcn_arch(latents.device.index or 0).partition(":")[0] == "gfx936"
    )


def around_decode_image_raw(original, vae, raw_latents):
    if not _enabled(raw_latents) or vae.decode_fast_path_gate.enabled:
        return original(vae, raw_latents)
    token = _decode.set(vae)
    try:
        return original(vae, raw_latents)
    finally:
        _decode.reset(token)


def around_run_tile_tasks(
    original, vae, tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch=1
):
    if (
        _decode.get() is vae
        and not vae.training
        and vae.decode_fast_path_gate.enabled is False
        and tile_indices
        and forward_fn == vae.decode
        and cls_agg is None
        and tile_batch == 1
    ):
        tile_batch = 8
        _log.info("MiniMax-H3-Image VAE decode tile batch=%d tiles=%d", tile_batch, len(tile_indices))
    return original(vae, tiles, tile_indices, forward_fn, cls_agg, tile_batch=tile_batch)


def register_hooks(registry=None):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    registry = HookRegistry if registry is None else registry
    target = "sglang.multimodal_gen.runtime.models.vaes.minimax_h3.MiniMaxH3ImageVAE"
    registry.register(f"{target}.decode_image_raw", around_decode_image_raw, HookType.AROUND)
    registry.register(f"{target}._run_tile_tasks", around_run_tile_tasks, HookType.AROUND)
