import functools
import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.residual.ihc import (
    IHCState,
    _AttnReadout,
    _FfnUpdate,
)
from sglang.srt.runtime_context import get_parallel


logger = logging.getLogger(__name__)


def fusion_mode():
    mode = envs.SGLANG_HY4_IHC_BOUNDARY_FUSION.get()
    if mode not in (0, 1, 2):
        raise ValueError("SGLANG_HY4_IHC_BOUNDARY_FUSION must be 0, 1, or 2")
    return mode


def cross_layer_enabled():
    if fusion_mode() != 2:
        return False
    parallel = get_parallel()
    return (
        parallel.pp_size == 1
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and not parallel.enable_prefill_cp
    )


@functools.lru_cache(maxsize=1)
def _boundary_op():
    from hcu_adapter.hy4_flash_ops.hy4_ihc import hy4_ihc_post_pre_norm

    logger.info("HY4 iHC HCU boundary fusion enabled (mode=%d)", fusion_mode())
    return hy4_ihc_post_pre_norm


def _medium_boundary_supported(num_tokens, device):
    from hcu_adapter.hy4_flash_ops import hy4_ihc

    supported = getattr(hy4_ihc, "ihc_boundary_fusion_supported", None)
    return supported is not None and supported(num_tokens, device)


def try_fused_boundary(output, residual, post, next_layer, norm):
    if (
        fusion_mode() == 0
        or norm is None
        or not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.ndim != 3
        or residual.shape[0] > 64
        or residual.shape[1:] != (4, 6144)
        or norm.weight.numel() != 6144
    ):
        return None
    if output is not None and (
        output.shape != (residual.shape[0], 6144)
        or output.dtype != residual.dtype
        or output.device != residual.device
        or post is None
        or post.shape != residual.shape[:2]
        or post.dtype != torch.float32
    ):
        return None
    if residual.shape[0] > 16 and not _medium_boundary_supported(residual.shape[0], residual.device):
        return None
    p = next_layer.hc_pre
    if p.hc_fn.weight.dtype != torch.float32:
        return None
    updated, reduced, next_post = _boundary_op()(
        output,
        residual,
        post,
        p.hc_fn.weight,
        p.hc_scale,
        p.hc_base,
        p.magnitude,
        p.rms_norm_eps,
        p.hc_eps,
        norm.weight,
        norm.variance_epsilon,
    )
    return reduced, next_post, updated


class BoundaryIHCState(IHCState):
    def __init__(self, *, attn_post_pre, defer_ffn_post, **kwargs):
        super().__init__(**kwargs)
        self.attn_post_pre = attn_post_pre
        self.defer_ffn_post = defer_ffn_post

    def residual_ops(self):
        return super().residual_ops()._replace(
            attn_readout=_BoundaryAttnReadout(self),
            ffn_update=_BoundaryFfnUpdate(self),
        )

    def update_and_read_attn_input(self, update, hidden_states, residual, norm):
        producer = update.state
        if producer.post_gate is None:
            raise RuntimeError("HY4 deferred iHC post has no producer gate")
        result = self.attn_post_pre(hidden_states, residual, producer.post_gate, norm)
        if result is None:
            residual = update.update(hidden_states, residual)
            result = self.attn_pre(residual, norm)
        hidden_states, self.post_gate, residual = result
        producer.clear_coefficients()
        return hidden_states, residual


class _BoundaryAttnReadout(_AttnReadout):
    def update_and_read(
        self, update, hidden_states, residual, norm,
        quant_format="", post_residual_addition=None,
    ):
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError("HY4 boundary fusion requires an unquantized residual read")
        if not isinstance(update, _BoundaryFfnUpdate) or update.applied_at_exit:
            raise NotImplementedError(f"HY4 attention cannot consume {update=}")
        return self.state.update_and_read_attn_input(update, hidden_states, residual, norm)


class _BoundaryFfnUpdate(_FfnUpdate):
    def __init__(self, state):
        super().__init__(state)
        self.applied_at_exit = not state.defer_ffn_post
        self.outlives_layer = state.defer_ffn_post
