from __future__ import annotations

from functools import lru_cache

import torch

from hcu_sglang.multimodal_gen.runtime.layers.quantization.fp8 import _is_flux2_klein_9b
from hcu_sglang.utils.detection import get_gcn_arch


@lru_cache(maxsize=None)
def _is_gfx938(device_index):
    return get_gcn_arch(device_index).split(":", 1)[0] == "gfx938"


def _active(tensor, *, inference=True):
    if (
        torch.version.hip is None
        or not tensor.is_cuda
        or not _is_gfx938(tensor.device.index)
        or torch.compiler.is_compiling()
        or (inference and torch.is_grad_enabled())
    ):
        return False
    from sglang.multimodal_gen.runtime.server_args.server_args import get_global_server_args

    return _is_flux2_klein_9b() and get_global_server_args().num_gpus == 1


def _matrix(x):
    return (
        x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[-1] == 4096
        and x.numel() > 0
        and x.is_contiguous()
    )


def _row(row, x):
    return (
        isinstance(row, torch.Tensor)
        and row.shape in ((4096,), (1, 4096), (1, 1, 4096))
        and row.is_contiguous()
        and row.device == x.device
        and row.dtype == x.dtype
    )


def _can_modulate(x, scale, shift):
    return _matrix(x) and _row(scale, x) and _row(shift, x) and _active(x)


def _byte_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.view(torch.uint8), b.view(torch.uint8)
    )


@lru_cache(maxsize=1)
def _gates():
    from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate

    return (
        BitExactFusionGate("FLUX.2 Klein 9B HCU residual gate", per_signature=True),
        BitExactFusionGate("FLUX.2 Klein 9B HCU modulation", per_signature=True),
        BitExactFusionGate("FLUX.2 Klein 9B HCU QK RMSNorm", per_signature=True),
        BitExactFusionGate("FLUX.2 Klein 9B HCU full LayerNorm", per_signature=True),
        BitExactFusionGate("FLUX.2 Klein 9B HCU packed LayerNorm modulation", per_signature=True),
    )


@lru_cache(maxsize=1)
def _logger():
    from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

    return init_logger(__name__)


def _verified_run(gate, sig, candidate, reference, equal=_byte_equal):
    was_verified = gate.is_verified(sig)
    out = gate.run(
        candidate, reference, sig=sig, equal=equal, logger=_logger()
    )
    if not was_verified and gate.is_verified(sig):
        _logger().info("%s verified for %s", gate.name, sig)
    return out


def _gate_add(residual, update, gate, fallback):
    if (
        not _matrix(residual)
        or update.shape != residual.shape
        or not update.is_contiguous()
        or update.dtype != residual.dtype
        or update.device != residual.device
        or not _row(gate, residual)
        or not _active(residual)
    ):
        return fallback()
    from hcu_sglang.multimodal_gen.flux2_fusions import residual_gate_add_hcu

    return _verified_run(
        _gates()[0],
        (residual.device, residual.shape),
        lambda: residual_gate_add_hcu(residual, update, gate),
        fallback,
    )


def around_defer_gated_residual(original, residual, update, gate):
    return _gate_add(residual, update, gate, lambda: original(residual, update, gate))


def around_gated_resnorm(original, norm, residual, update, gate, scale, shift):
    if not _can_modulate(residual, scale, shift):
        return original(norm, residual, update, gate, scale, shift)
    from sglang.multimodal_gen.runtime.models.dits import flux_2

    if (
        flux_2.is_plain_layer_norm(norm, residual.shape[-1])
        and norm.eps == 1e-6
        and _matrix(update)
        and update.shape == residual.shape
        and update.device == residual.device
        and _row(gate, residual)
        and all(t.data_ptr() % 8 == 0 for t in (residual, update, gate, scale, shift))
    ):
        from hcu_sglang.multimodal_gen.flux2_adaln import _library, gated_resnorm_hcu

        try:
            available = _library()
        except (OSError, RuntimeError) as error:
            _logger().warning("FLUX.2 full LayerNorm unavailable: %s", error)
            available = None
        if available is not None:
            return _verified_run(
                _gates()[3],
                (residual.device, residual.shape, norm.eps),
                lambda: gated_resnorm_hcu(residual, update, gate, scale, shift, norm.eps),
                lambda: original(norm, residual, update, gate, scale, shift),
                equal=lambda a, b: _byte_equal(a[0], b[0]) and _byte_equal(a[1], b[1]),
            )

    residual = _gate_add(
        residual, update, gate, lambda: flux_2.residual_gate_add(residual, update, gate)
    )
    return flux_2._flux2_norm_modulate(norm, residual, scale, shift), residual


def around_norm_modulate(original, norm, x, scale, shift):
    if not _can_modulate(x, scale, shift):
        return original(norm, x, scale, shift)
    from sglang.multimodal_gen.runtime.models.dits.flux_2 import is_plain_layer_norm

    if (
        is_plain_layer_norm(norm, x.shape[-1])
        and norm.eps == 1e-6
        and all(t.data_ptr() % 8 == 0 for t in (x, scale, shift))
    ):
        from hcu_sglang.multimodal_gen.flux2_adaln import layernorm_modulate_hcu

        return _verified_run(
            _gates()[4],
            (x.device, x.shape, norm.eps),
            lambda: layernorm_modulate_hcu(x, scale, shift, norm.eps),
            lambda: original(norm, x, scale, shift),
        )

    from hcu_sglang.multimodal_gen.flux2_fusions import norm_modulate_hcu

    normalized = norm(x)
    if not _matrix(normalized) or normalized.shape != x.shape:
        return original(norm, x, scale, shift)
    return _verified_run(
        _gates()[1],
        (x.device, x.shape),
        lambda: norm_modulate_hcu(normalized, scale, shift),
        lambda: normalized * (1 + scale) + shift,
    )


def around_single_qk_rope(original, q, k, q_norm, k_norm, head_dim, cache, complex_freqs):
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm

    if (
        not _active(q)
        or head_dim != 128
        or q.dtype != torch.bfloat16
        or q.shape != k.shape
        or q.ndim != 4
        or q.shape[0] != 1
        or q.shape[2:] != (32, 128)
        or q.stride(3) != 1
        or k.stride() != q.stride()
        or q.stride(2) != 128
        or q.stride(0) != q.shape[1] * q.stride(1)
        or q.is_contiguous()
        or k.is_contiguous()
        or q.device != k.device
        or type(q_norm) is not RMSNorm
        or type(k_norm) is not RMSNorm
        or q_norm.variance_epsilon != k_norm.variance_epsilon
        or q_norm.variance_size_override is not None
        or k_norm.variance_size_override is not None
        or q_norm._forward_method.__name__ != "forward_hip"
        or k_norm._forward_method.__name__ != "forward_hip"
        or q_norm.weight.shape != (128,)
        or k_norm.weight.shape != (128,)
        or q_norm.weight.dtype != q.dtype
        or k_norm.weight.dtype != q.dtype
        or q_norm.weight.device != q.device
        or k_norm.weight.device != q.device
        or not q_norm.weight.is_contiguous()
        or not k_norm.weight.is_contiguous()
        or not isinstance(complex_freqs, torch.Tensor)
        or complex_freqs.shape != (q.shape[1], 64)
        or complex_freqs.dtype != torch.complex64
        or complex_freqs.device != q.device
    ):
        return original(q, k, q_norm, k_norm, head_dim, cache, complex_freqs)

    from hcu_sglang.multimodal_gen.flux2_fusions import qk_rmsnorm_hcu
    from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import (
        _apply_rotary_emb_complex,
    )

    def candidate():
        q_out, k_out = qk_rmsnorm_hcu(
            q, k, q_norm.weight, k_norm.weight, q_norm.variance_epsilon
        )
        freqs = complex_freqs.unsqueeze(-2)
        return (
            _apply_rotary_emb_complex(q_out, freqs),
            _apply_rotary_emb_complex(k_out, freqs),
        )

    sig = (q.device, q.shape, q.stride(), k.stride(), q_norm.variance_epsilon)
    return _verified_run(
        _gates()[2], sig, candidate,
        lambda: original(q, k, q_norm, k_norm, head_dim, cache, complex_freqs),
        equal=lambda a, b: all(_byte_equal(x, y) for x, y in zip(a, b)),
    )


def register_hooks(registry):
    from sglang.srt.plugins.hook_registry import HookType

    model = "sglang.multimodal_gen.runtime.models.dits.flux_2"
    for target, hook in (
        ("_defer_gated_residual", around_defer_gated_residual),
        ("_flux2_gated_resnorm", around_gated_resnorm),
        ("_flux2_norm_modulate", around_norm_modulate),
        ("_flux2_single_qk_rope", around_single_qk_rope),
    ):
        registry.register(f"{model}.{target}", hook, HookType.AROUND)
