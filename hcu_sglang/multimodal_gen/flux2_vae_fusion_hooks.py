from functools import lru_cache

import torch

from hcu_sglang.multimodal_gen.flux2_fusion_hooks import _active, _byte_equal, _logger, _verified_run


_SHAPES = {
    (512, 128, 128), (512, 256, 256), (512, 512, 512),
    (256, 512, 512), (256, 1024, 1024), (128, 1024, 1024),
}


@lru_cache(maxsize=1)
def _gate():
    from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate

    return BitExactFusionGate("FLUX.2 Klein 9B HCU VAE GroupNorm SiLU", per_signature=True)


def _supported_norm(norm, channels, x):
    return (
        type(norm) is torch.nn.GroupNorm
        and norm.num_groups == 32
        and norm.num_channels == channels
        and norm.eps == 1e-6
        and norm.affine
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.shape == (channels,)
        and norm.bias.shape == (channels,)
        and norm.weight.dtype == x.dtype
        and norm.bias.dtype == x.dtype
        and norm.weight.device == x.device
        and norm.bias.device == x.device
        and norm.weight.is_contiguous()
        and norm.bias.is_contiguous()
    )


def around_resnet_forward(original, block, input_tensor, temb, *args, **kwargs):
    from diffusers.models.resnet import ResnetBlock2D

    shape = tuple(input_tensor.shape)
    if (
        type(block) is not ResnetBlock2D
        or args or kwargs
        or temb is not None
        or block.training
        or block.time_emb_proj is not None
        or block.time_embedding_norm not in ("default", "group")
        or block.upsample is not None
        or block.downsample is not None
        or type(block.nonlinearity) is not torch.nn.SiLU
        or input_tensor.dtype != torch.bfloat16
        or input_tensor.ndim != 4
        or input_tensor.shape[0] != 1
        or shape[1:] not in _SHAPES
        or not input_tensor.is_contiguous()
        or (getattr(block.norm2, "num_channels", None), shape[2], shape[3]) not in _SHAPES
        or not _supported_norm(block.norm1, shape[1], input_tensor)
        or not _supported_norm(block.norm2, block.conv1.out_channels, input_tensor)
        or not _active(input_tensor)
    ):
        return original(block, input_tensor, temb, *args, **kwargs)

    from hcu_sglang.multimodal_gen.flux2_gn_silu import _library, group_norm_silu_hcu

    try:
        available = _library()
    except (OSError, RuntimeError) as error:
        _logger().warning("FLUX.2 VAE GroupNorm SiLU unavailable: %s", error)
        available = None
    if available is None:
        return original(block, input_tensor, temb, *args, **kwargs)

    def candidate():
        hidden = group_norm_silu_hcu(
            input_tensor, block.norm1.weight, block.norm1.bias, 32, 1e-6
        )
        hidden = block.conv1(hidden)
        if hidden.is_contiguous():
            hidden = group_norm_silu_hcu(
                hidden, block.norm2.weight, block.norm2.bias, 32, 1e-6
            )
        else:
            hidden = block.nonlinearity(block.norm2(hidden))
        hidden = block.dropout(hidden)
        hidden = block.conv2(hidden)
        residual = input_tensor
        if block.conv_shortcut is not None:
            residual = block.conv_shortcut(residual)
        return (residual + hidden) / block.output_scale_factor

    return _verified_run(
        _gate(), (id(block), input_tensor.device, shape), candidate,
        lambda: original(block, input_tensor, temb), equal=_byte_equal,
    )


def register_hooks(registry):
    from sglang.srt.plugins.hook_registry import HookType

    registry.register(
        "diffusers.models.resnet.ResnetBlock2D.forward",
        around_resnet_forward,
        HookType.AROUND,
    )
