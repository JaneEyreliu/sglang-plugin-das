from copy import copy
from functools import lru_cache
import logging

from hcu_sglang.config import ltx_vae_tiles
from hcu_sglang.multimodal_gen.vae_tile_parallel import parallel_decode_tiles

logger = logging.getLogger(__name__)
_VAE = "sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae.AutoencoderKLLTX2Video."


def register_hooks(registry=None):
    options = ltx_vae_tiles()
    if options is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    registry = registry if registry is not None else HookRegistry
    registry.register(_VAE + "decode", around_decode, HookType.AROUND)
    registry.register(_VAE + "tiled_decode", around_tiled_decode, HookType.AROUND)
    logger.info("HCU LTX VAE tile parallelism enabled: tile=%d stride=%d", *options)


def _decode_group(z):
    import torch
    import torch.distributed as dist

    if (not z.is_cuda or torch.version.hip is None or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or not dist.is_initialized()):
        return None

    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.layers.parallel_conv import spatial_parallel_decode_disabled

    if not parallel_state.model_parallel_is_initialized() or spatial_parallel_decode_disabled():
        return None
    group = parallel_state.get_decode_parallel_group_coordinator()
    if group.world_size == 2 and group.ranks == parallel_state.get_tp_group().ranks:
        return group
    return None


def around_decode(original, model, z, *args, **kwargs):
    options = ltx_vae_tiles()
    arch = getattr(getattr(model, "config", None), "arch_config", None)
    if (options is None or getattr(arch, "video_decoder_variant", None) != "ltx_2_3"
            or not model.use_tiling or z.ndim != 5 or min(z.shape) <= 0):
        return original(model, z, *args, **kwargs)

    tile, stride = options
    scale = model.spatial_compression_ratio
    temb = args[0] if args else kwargs.get("temb")
    if (tile % scale or stride % scale or max(z.shape[-2:]) * scale <= tile
            or (z.shape[0] > 1 and temb is not None)):
        return original(model, z, *args, **kwargs)
    group = _decode_group(z)
    if group is None:
        return original(model, z, *args, **kwargs)

    view = copy(model)
    view.tile_sample_min_height = view.tile_sample_min_width = tile
    view.tile_sample_stride_height = view.tile_sample_stride_width = stride
    view.use_slicing = True
    view._hcu_ltx_tile_group = group
    return original(view, z, *args, **kwargs)


def around_tiled_decode(original, model, z, temb, causal=None, return_dict=True):
    group = getattr(model, "_hcu_ltx_tile_group", None)
    if group is None:
        return original(model, z, temb, causal=causal, return_dict=return_dict)

    from sglang.multimodal_gen.runtime.layers.parallel_conv import disable_spatial_parallel_decode

    decoded = _parallel_decode(model, z, temb, causal, group, disable_spatial_parallel_decode)
    if not return_dict:
        return (decoded,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return DecoderOutput(sample=decoded)


@lru_cache(maxsize=16)
def _log_tiles(rank, count, total, tile, stride):
    logger.info(
        "LTX VAE parallel decode rank=%d tiles=%d/%d tile=%d stride=%d",
        rank, count, total, tile, stride,
    )


def _parallel_decode(model, z, temb, causal, group, local_context):
    scale = model.spatial_compression_ratio
    tile = model.tile_sample_min_height // scale
    stride = model.tile_sample_stride_height // scale

    def decode_tile(chunk):
        return model.decoder(chunk, temb, causal=causal)

    def merge_tiles(rows):
        height, width = z.shape[-2:]
        overlap = (tile - stride) * scale
        return model._merge_spatial_tiles(
            rows, overlap, overlap, stride * scale, stride * scale
        )[..., :height * scale, :width * scale]

    decoded, count, total = parallel_decode_tiles(
        z, group,
        tile_size=(tile, tile),
        stride=(stride, stride),
        decode_tile=decode_tile,
        merge_tiles=merge_tiles,
        local_context=local_context,
        decode_options=(scale, causal),
    )
    _log_tiles(group.rank_in_group, count, total, tile * scale, stride * scale)
    return decoded
