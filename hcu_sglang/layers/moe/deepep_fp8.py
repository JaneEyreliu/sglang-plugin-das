# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from __future__ import annotations
import functools
from typing import Callable, Optional

import torch
from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
from sglang.srt.utils import get_bool_env_var
from hcu_sglang.layers.moe.deepep_current import (
    DeepEPLLDispatchOutput,
    DeepEPNormalDispatchOutput,
)
from hcu_sglang.utils.detection import is_hcu
from hcu_sglang.layers.moe import deepep_current as D
from sglang.srt.runtime_context import get_disagg
from hcu_sglang.layers.moe.deepep_ep_kernels import ep_scatter, ep_gather, build_m_indices_triton
try:
    from sglang.srt.layers.offloader import get_offloader
except ImportError:
    from sglang.srt.utils.offloader import get_offloader
from sglang.srt.layers.moe.moe_runner.deep_gemm import copy_list_to_gpu_no_ce
from lightop import moe as lightop_op
from lightop.activation import fuse_silu_mul_fp8_quant, fuse_silu_mul_fp8_quant_ep
try:
    from lightop.activation import fuse_situ_mul_fp8_quant, fuse_situ_mul_fp8_quant_ep
except ImportError:
    fuse_situ_mul_fp8_quant = None
    fuse_situ_mul_fp8_quant_ep = None
from deepgemm import m_grouped_fp8_gemm_nt_contiguous
from compressed_tensors.quantization import QuantizationStrategy

_is_hcu = is_hcu()
_use_deepgemm_moe = get_bool_env_var("SGLANG_USE_DEEPGEMM_MOE")
_use_fp8_w8a8_moe = get_bool_env_var("SGLANG_USE_FP8_W8A8_MOE")
_use_lightop_ep_moe_align = get_bool_env_var("SGLANG_USE_LIGHTOP_EP_MOE_ALIGN", "true")
_use_lightop_ep_scatter = get_bool_env_var("SGLANG_USE_LIGHTOP_EP_SCATTER", "true")
_use_lightop_ep_gather = get_bool_env_var("SGLANG_USE_LIGHTOP_EP_GATHER", "true")
def _get_deepgemm_shuffle_unique() -> tuple[int, str]:
    """Return the DeepGEMM INT8 unique-token policy for the PD topology."""

    try:
        mode = get_disagg().disaggregation_mode
        if mode in ("prefill", "decode"):
            return 0, mode
    except Exception:
        pass
    return 1, "ifb"


def get_deepgemm_marlin_weight_pack_fn(
    weight_dtype: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the DeepGEMM MoE weight packer for the P/D topology.

    Decode uses the masked layout; prefill and IFB use the contiguous layout.
    IFB shares one packed buffer between both GEMMs: INT8 uses
    ``shuffle_unique=1``, and FP8 packers produce the same layout per arch.
    """
    if not _is_hcu:
        raise RuntimeError("DeepGEMM marlin weight packing requires the HCU runtime")
    shuffle_unique, mode = _get_deepgemm_shuffle_unique()
    use_masked = mode == "decode"

    if weight_dtype == "fp8":
        from deepgemm import marlin_fp8_contiguous_weight, marlin_fp8_masked_weight

        return marlin_fp8_masked_weight if use_masked else marlin_fp8_contiguous_weight

    if weight_dtype == "int8":
        try:
            from deepgemm import (
                marlin_int8_contiguous_weight,
                marlin_int8_masked_weight,
            )
        except ImportError:
            # Older DeepGEMM builds expose only the marlin_i8_* names.
            from deepgemm import (
                marlin_i8_contiguous_weight as marlin_int8_contiguous_weight,
            )
            from deepgemm import marlin_i8_masked_weight as marlin_int8_masked_weight

        pack_fn = (
            marlin_int8_masked_weight if use_masked else marlin_int8_contiguous_weight
        )
        return functools.partial(pack_fn, shuffle_unique=shuffle_unique)

    raise ValueError(
        f"Unsupported DeepGEMM weight dtype {weight_dtype!r}; expected 'fp8' or 'int8'"
    )


def _use_hcu_legacy_channel_fp8_deepep(layer) -> bool:
    """Keep DSV4-style channel-FP8 experts on the DeepEPMoE HCU kernels.

    That path (LightOp ep_scatter/ep_gather, deepgemm grouped FP8 GEMMs and the
    fused SiLU(+swiglu_limit)/FP8 quant) is the validated DSV4.1 MoE path.
    MoeRunner(DEEP_GEMM) stays for what only it implements: the swiglu_oai
    activation (gemm1_alpha / gemm1_clamp_limit) and the local shared group.
    Kimi-K3 SiTU experts use the same kernels with the lightop SiTU+FP8 ops
    and require both SiTU betas on the runner config.
    """
    scheme = getattr(layer, "scheme", None)
    config = getattr(layer, "moe_runner_config", None)
    plain_silu = (
        config is not None
        and config.activation == "silu"
        and config.gemm1_alpha is None
        and config.gemm1_clamp_limit is None
    )
    k3_situ = (
        config is not None
        and config.activation == "situ"
        and config.gemm1_alpha is not None
        and config.gemm1_clamp_limit is not None
    )
    return (
        _is_hcu
        and _use_deepgemm_moe
        and _use_fp8_w8a8_moe
        and type(scheme).__name__ == "CompressedTensorsW8A8Fp8MoE"
        and getattr(getattr(scheme, "weight_quant", None), "strategy", None)
        == QuantizationStrategy.CHANNEL
        and (plain_silu or k3_situ)
        and not getattr(config, "local_shared_experts_without_dispatch", False)
    )


def _situ_beta_pair(layer):
    config = layer.moe_runner_config
    beta = getattr(config, "gemm1_alpha", None)
    linear_beta = getattr(config, "gemm1_clamp_limit", None)
    if beta is None or linear_beta is None:
        raise RuntimeError(
            "SiTU FP8 DeepGEMM requires gemm1_alpha and gemm1_clamp_limit "
            "on the MoE runner config"
        )
    return float(beta), float(linear_beta)


def _require_situ_fp8_ops():
    if fuse_situ_mul_fp8_quant is None or fuse_situ_mul_fp8_quant_ep is None:
        raise RuntimeError(
            "SiTU FP8 DeepGEMM requires lightop providing "
            "fuse_situ_mul_fp8_quant and fuse_situ_mul_fp8_quant_ep"
        )


def _has_lightop_ep_scatter():
    return _use_lightop_ep_scatter and callable(getattr(lightop_op, "ep_scatter", None))


def _has_lightop_ep_moe_align():
    return _use_lightop_ep_moe_align and callable(getattr(lightop_op, "ep_build_m_indices", None))


def _can_use_lightop_ep_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: Optional[torch.Tensor],
    recv_topk: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    *,
    counts_are_aligned: bool,
    scale_ue8m0: bool = False,
) -> bool:
    # lightop's ep_scatter is a byte scatter: int8 and FP8 activations share
    # the same copy path as long as scales are per-token fp32.
    return (
        _has_lightop_ep_scatter()
        and recv_x.element_size() == 1
        and output_tensor.element_size() == 1
        and recv_x_scale is not None
        and recv_x_scale.dtype == torch.float32
        and output_tensor_scale.dtype == torch.float32
        and (recv_x_scale.dim() == 1 or recv_x_scale.shape[-1] == 1)
        and (output_tensor_scale.dim() == 1 or output_tensor_scale.shape[-1] == 1)
        and recv_topk.dtype == torch.int64
        and counts_are_aligned
        and not scale_ue8m0
    )


def _can_use_lightop_ep_moe_align(
    topk_ids: torch.Tensor,
    device: torch.device,
    num_experts: int,
    total_elements: Optional[int],
    block_size: int,
    counts_are_aligned: bool,
) -> bool:
    return (
        _has_lightop_ep_moe_align()
        and counts_are_aligned
        and total_elements is not None
        and total_elements > 0
        and total_elements % block_size == 0
        and topk_ids.device == device
        and topk_ids.dtype == torch.int64
        and topk_ids.is_contiguous()
        and 0 < num_experts <= 1024
        and block_size > 0
    )


@torch.no_grad()
def _build_m_indices_with_optional_lightop(
    topk_ids: torch.Tensor,
    device: torch.device,
    num_experts: int,
    *,
    total_elements: Optional[int] = None,
    block_size: int = 256,
    counts_are_aligned: bool = False,
) -> torch.Tensor:
    if _can_use_lightop_ep_moe_align(
        topk_ids,
        device,
        num_experts,
        total_elements,
        block_size,
        counts_are_aligned,
    ):
        m_indices = torch.full((total_elements,), -1, device=device, dtype=torch.int32)
        lightop_op.ep_build_m_indices(topk_ids, m_indices, num_experts, block_size)
        return m_indices

    return build_m_indices_triton(topk_ids, device, num_experts)


def _can_use_lightop_ep_gather(
    input_tensor: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
) -> bool:
    return (
        _use_lightop_ep_gather
        and hasattr(lightop_op, "ep_gather")
        and input_tensor.dim() == 2
        and output_tensor.dim() == 2
        and input_tensor.shape[1] == output_tensor.shape[1]
        and input_tensor.dtype == output_tensor.dtype
        and input_tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and topk_ids.dtype == torch.int64
        and topk_weights.dtype == torch.float32
        and input_index.dtype == torch.int32
        and topk_ids.shape == topk_weights.shape
        and topk_ids.shape == input_index.shape
        and topk_ids.shape[1] <= 16
        and input_tensor.is_contiguous()
        and output_tensor.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and input_index.is_contiguous()
    )


@torch.no_grad()
def _ep_gather_with_optional_lightop(
    input_tensor: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
    *,
    glm53_fp8_layer=None,
) -> None:
    if _can_use_lightop_ep_gather(
        input_tensor, topk_ids, topk_weights, input_index, output_tensor
    ):
        if glm53_fp8_layer is not None:
            from sglang.srt.environ import envs

            if (
                envs.SGLANG_GLM_OPT_PREFILL.get()
                or envs.SGLANG_HCU_GLM53_FP8_EP_GATHER_K8.get()
            ):
                from hcu_sglang.layers.moe.glm53_fp8_prefill_ops import try_gather_k8

                if try_gather_k8(
                    glm53_fp8_layer, input_tensor, topk_ids, topk_weights,
                    input_index, output_tensor,
                ):
                    return
        lightop_op.ep_gather(
            input_tensor, topk_ids, topk_weights, input_index, None, output_tensor
        )
        return

    ep_gather(input_tensor, topk_ids, topk_weights, input_index, output_tensor)


@torch.no_grad()
def _ep_scatter_with_optional_lightop(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    all_tokens: int,
    *,
    counts_are_aligned: bool,
    scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_num_expert = num_recv_tokens_per_expert.shape[0]

    if _can_use_lightop_ep_scatter(
        recv_x,
        recv_x_scale,
        recv_topk,
        output_tensor,
        output_tensor_scale,
        counts_are_aligned=counts_are_aligned,
        scale_ue8m0=scale_ue8m0,
    ):
        output_index = torch.full(
            recv_topk.shape, -1, device=recv_topk.device, dtype=torch.int32
        )
        m_indices = torch.full(
            (all_tokens,), -1, device=recv_x.device, dtype=torch.int32
        )
        lightop_op.ep_scatter(
            recv_x,
            recv_x_scale,
            recv_topk,
            None,
            num_recv_tokens_per_expert,
            output_tensor,
            output_tensor_scale,
            m_indices,
            output_index,
            local_num_expert,
            256,
        )
        return m_indices, output_index

    output_index = torch.full(
        recv_topk.shape, -1, device=recv_topk.device, dtype=torch.int32
    )
    expert_start_loc = torch.zeros_like(num_recv_tokens_per_expert)
    m_indices = _build_m_indices_with_optional_lightop(
        recv_topk,
        recv_x.device,
        local_num_expert,
        total_elements=all_tokens if counts_are_aligned else None,
        block_size=256,
        counts_are_aligned=counts_are_aligned,
    )
    ep_scatter(
        recv_x,
        recv_x_scale,
        recv_topk,
        num_recv_tokens_per_expert,
        num_recv_tokens_per_expert,
        expert_start_loc,
        output_tensor,
        output_tensor_scale,
        m_indices,
        output_index,
        scale_ue8m0=scale_ue8m0,
    )
    return m_indices, output_index


@staticmethod
def _register_runtime_buffer(
    layer: torch.nn.Module, name: str, value: torch.Tensor
) -> None:
    if name in layer._buffers:
        layer._buffers[name] = value
        layer._non_persistent_buffers_set.add(name)
        return

    if hasattr(layer, name):
        delattr(layer, name)
    layer.register_buffer(name, value, persistent=False)


def _prepare_dsv4_channel_fp8_deepgemm_weights(
    self, layer: torch.nn.Module
) -> None:
    if getattr(layer, "_dsv4_channel_fp8_deepgemm_repacked", False):
        return

    w13 = layer.w13_weight
    w2 = layer.w2_weight

    pack_fn = get_deepgemm_marlin_weight_pack_fn("fp8")

    with torch.no_grad():
        w13_deepgemm = pack_fn(w13).detach()
        w2_deepgemm = pack_fn(w2).detach()

    self._register_runtime_buffer(layer, "w13_weight_deepgemm", w13_deepgemm)
    self._register_runtime_buffer(layer, "w2_weight_deepgemm", w2_deepgemm)
    layer._dsv4_channel_fp8_deepgemm_repacked = True

    # Save original weight shapes before deletion — needed by
    # DeepEPMoE.forward_groupgemm_w8a8_fp8_contiguous for N dimension
    layer._dsv4_w13_weight_shape = tuple(w13.shape)
    layer._dsv4_w2_weight_shape = tuple(w2.shape)

    # Clean up weights that won't be used
    del layer.w13_weight
    del layer.w2_weight
    torch.cuda.empty_cache()


def forward_groupgemm_w8a8_fp8_contiguous(
    self,
    dispatch_output: DeepEPNormalDispatchOutput,
):
    (
        hidden_states,
        hidden_states_scale,
        topk_ids,
        topk_weights,
        num_recv_tokens_per_expert,
    ) = dispatch_output
    assert self.quant_method is not None
    activation = self.moe_runner_config.activation
    assert activation in ("silu", "situ"), activation
    if num_recv_tokens_per_expert is None:
        return hidden_states.bfloat16()

    all_tokens = sum(num_recv_tokens_per_expert)
    if all_tokens <= 0:
        return hidden_states.bfloat16()

    M, K = hidden_states.size()
    w13_shape = getattr(self, "_dsv4_w13_weight_shape", None)
    if w13_shape is not None:
        N = w13_shape[1]
    else:
        N = self.w13_weight.size(1)
    w13_weight_fp8 = (
        self.w13_weight_deepgemm,
        # self.w13_weight,
        self.w13_weight_scale,
    )

    w2_weight_fp8 = (
        self.w2_weight_deepgemm,
        # self.w2_weight,
        self.w2_weight_scale,
    )

    hidden_states_shape = hidden_states.shape
    hidden_states_device = hidden_states.device
    from sglang.srt.environ import envs
    indirect_enabled = (
        envs.SGLANG_GLM_OPT_PREFILL.get()
        or envs.SGLANG_HCU_GLM53_FP8_K1_INDIRECT.get()
        or envs.SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD.get()
    )
    input_tensor = None
    if not indirect_enabled:
        input_tensor = [
            torch.empty((all_tokens, K), device=hidden_states.device, dtype=hidden_states.dtype),
            torch.empty(
                (all_tokens, hidden_states_scale.shape[-1]),
                device=hidden_states.device,
                dtype=torch.float32,
            ),
        ]
    if get_offloader().forbid_copy_engine_usage:
        num_recv_tokens_per_expert_gpu = copy_list_to_gpu_no_ce(
            num_recv_tokens_per_expert
        )
    else:
        num_recv_tokens_per_expert_gpu = torch.tensor(
            num_recv_tokens_per_expert,
            dtype=torch.int32,
            pin_memory=True,
            device="cpu",
        ).cuda(non_blocking=True)
    counts_are_aligned = all(
        count % 256 == 0 for count in num_recv_tokens_per_expert
    )
    indirect = None
    if indirect_enabled:
        from hcu_sglang.layers.moe.glm53_fp8_k1_indirect import try_indirect

        indirect = try_indirect(
            self,
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
            num_recv_tokens_per_expert_gpu,
            w13_weight_fp8,
            N,
        )
    if indirect is not None:
        gateup_output, m_indices, output_index = indirect
    else:
        if input_tensor is None:
            input_tensor = [
                torch.empty((all_tokens, K), device=hidden_states.device, dtype=hidden_states.dtype),
                torch.empty(
                    (all_tokens, hidden_states_scale.shape[-1]),
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
            ]
        m_indices, output_index = _ep_scatter_with_optional_lightop(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            num_recv_tokens_per_expert_gpu,
            input_tensor[0],
            input_tensor[1],
            all_tokens,
            counts_are_aligned=counts_are_aligned,
        )
        gateup_output_factory = torch.empty if counts_are_aligned else torch.zeros
        gateup_output = gateup_output_factory(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        m_grouped_fp8_gemm_nt_contiguous(
            (input_tensor[0], input_tensor[1].squeeze(-1)),
            (w13_weight_fp8[0], w13_weight_fp8[1].squeeze(-1)),
            gateup_output,
            m_indices,
        )
        del input_tensor

    swiglu_limit = self.moe_runner_config.swiglu_limit
    if activation == "situ":
        _require_situ_fp8_ops()
        situ_beta, situ_linear_beta = _situ_beta_pair(self)
        q_a2_all, q_a2_scale = fuse_situ_mul_fp8_quant(
            gateup_output,
            fp8type=0,
            limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
    elif swiglu_limit is None:
        inverse_result = None
        if envs.SGLANG_HCU_GLM53_FP8_EXPERT_INVERSE.get():
            from hcu_sglang.layers.moe.glm53_fp8_prefill_ops import try_expert_activation_inverse

            inverse_result = try_expert_activation_inverse(self, gateup_output)
        if inverse_result is None:
            q_a2_all, q_a2_scale = fuse_silu_mul_fp8_quant(
                gateup_output,
                fp8type=0,
            )
        else:
            q_a2_all, q_a2_scale = inverse_result
    else:
        q_a2_all, q_a2_scale = fuse_silu_mul_fp8_quant(
            gateup_output,
            fp8type=0,
            limit=swiglu_limit,
        )
    del gateup_output

    down_output = torch.empty(
        (all_tokens, K),
        device=hidden_states_device,
        dtype=torch.bfloat16,
    )

    m_grouped_fp8_gemm_nt_contiguous(
        (q_a2_all, q_a2_scale.squeeze(-1)),
        (w2_weight_fp8[0], w2_weight_fp8[1].squeeze(-1)),
        down_output,
        m_indices,
    )

    gather_out = torch.empty(
        hidden_states_shape,
        device=hidden_states_device,
        dtype=torch.bfloat16,
    )

    _ep_gather_with_optional_lightop(
        down_output, topk_ids, topk_weights, output_index, gather_out,
        glm53_fp8_layer=self,
    )
    del down_output

    return gather_out


def forward_groupgemm_w8a8_fp8_masked(
    self,
    dispatch_output: DeepEPLLDispatchOutput,
):

    hidden_states, hidden_states_scale, topk_ids, _, masked_m, expected_m = (
        dispatch_output
    )
    comm_groups, m, k = hidden_states.size()
    num_groups = getattr(self, "_dspark_local_experts", comm_groups)
    if num_groups != comm_groups:
        hidden_states = hidden_states[:num_groups]
        hidden_states_scale = hidden_states_scale[:num_groups]
        masked_m = masked_m[:num_groups]
    if hidden_states_scale is not None and not hidden_states_scale.is_contiguous():
        hidden_states_scale = hidden_states_scale.contiguous()
    # This HCU low-latency DeepGEMM path predates the MoeRunner refactor.
    # Its overlap state is therefore stored directly on DeepEPMoE by
    # FusedMoE.set_overlap_args(), and no ``self.runner`` is constructed.
    down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = getattr(
        self, "down_gemm_overlap_args", None
    )
    meta_overlap_args: Optional[dict] = getattr(self, "meta_overlap_args", None)
    activation = self.moe_runner_config.activation
    assert activation in ("silu", "situ"), activation
    expected_m = min(m, expected_m)

    # ---- weights & scales ----
    # w13_weight = self.w13_weight
    w13_weight = self.w13_weight_deepgemm
    w13_scales = self.w13_weight_scale
    # w2_weight = self.w2_weight
    w2_weight = self.w2_weight_deepgemm
    w2_scales = self.w2_weight_scale

    n1 = w13_scales.size(1)
    gateup_output = torch.empty(
        (num_groups, m, n1), device=hidden_states.device, dtype=torch.bfloat16
    )

    from deepgemm import m_grouped_fp8_gemm_nt_masked

    m_grouped_fp8_gemm_nt_masked(
        (hidden_states, hidden_states_scale.contiguous()),
        (w13_weight, w13_scales),
        gateup_output,
        masked_m,
        expected_m,
    )

    if activation == "situ":
        _require_situ_fp8_ops()
        situ_beta, situ_linear_beta = _situ_beta_pair(self)
        q_a2_all, q_a2_scale = fuse_situ_mul_fp8_quant_ep(
            input=gateup_output,
            fp8type=0,
            tokens_per_expert=masked_m,
            limit=self.moe_runner_config.swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            expect_m=expected_m,
        )
    else:
        q_a2_all, q_a2_scale = fuse_silu_mul_fp8_quant_ep(
            input=gateup_output, fp8type=0, tokens_per_expert=masked_m,
            limit=self.moe_runner_config.swiglu_limit,
        )
    # The first-stage BF16 activation is no longer needed after quantization.
    # Releasing it here lowers peak memory during low-latency graph capture.
    del gateup_output

    # ---- second GEMM ----
    n2 = w2_scales.size(1)
    down_output = torch.empty(
        (comm_groups, m, n2), device=q_a2_all.device, dtype=torch.bfloat16
    )

    enable_overlap = down_gemm_overlap_args is not None
    if enable_overlap:
        raise RuntimeError(
            "DeepGEMM FP8 does not support down-GEMM completion "
            "signals; disable single-batch combine/down-GEMM overlap"
        )

    m_grouped_fp8_gemm_nt_masked(
        (q_a2_all, q_a2_scale.contiguous()),
        (w2_weight, w2_scales),
        down_output[:num_groups] if num_groups != comm_groups else down_output,
        masked_m,
        expected_m,
        enable_overlap=enable_overlap,
        signal=down_gemm_overlap_args.signal if enable_overlap else None,
    )

    if meta_overlap_args is not None:
        meta_overlap_args["block_m"] = 64
        meta_overlap_args["threshold"] = 32

    return down_output


def _configure_glm_loop_fp8_ep(layer):
    from sglang.srt.layers.moe.utils import get_deepep_mode, get_moe_a2a_backend
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsW4AFP8MoE,
        CompressedTensorsW8A8Fp8MoE,
    )

    from hcu_sglang.layers.quantization.compressed_w4a8_int8_moe import _glm_loop_ep

    scheme = getattr(layer, "scheme", None)
    grouped = isinstance(scheme, CompressedTensorsW4AFP8MoE)
    channel = _use_hcu_legacy_channel_fp8_deepep(layer)
    if not grouped and not channel and not (
        isinstance(scheme, CompressedTensorsW8A8Fp8MoE)
        and scheme.block_quant
        and layer.runner_backend is not None
        and layer.runner_backend.is_triton()
    ):
        return
    if not get_moe_a2a_backend().is_deepep() or not _glm_loop_ep(layer.quant_config):
        return
    if grouped:
        raise ValueError("GLM Loop grouped W4AFP8 requires standard dispatch and cannot use DeepEP")
    layer._hcu_glm_loop_fp8 = True
    if channel:
        return
    if not get_deepep_mode().is_normal() or not D.use_groupgemm:
        raise ValueError("GLM Loop Block-FP8 Triton requires DeepEP normal with GroupGEMM")
    layer.dispatcher.set_quant_config({
        **(layer.dispatcher.quant_config or {}),
        "normal_dispatcher_output_dtype": "bf16",
        "preserve_input_dtype": True,
    })
    layer.moe_runner_config.routed_scaling_factor = None
    layer.deprecate_flag = True
    layer._hcu_glm_loop_block_fp8 = True


def around_ep_init(original, layer, *args, **kwargs):
    if _is_hcu:
        import inspect
        from hcu_sglang.layers.quantization.compressed_w4a8_int8_moe import is_glm_loop_w4a8_ep

        params = inspect.signature(original).bind(layer, *args, **kwargs).arguments
        if is_glm_loop_w4a8_ep(layer, params.get("quant_config"), params.get("prefix", "")):
            if getattr(original, "__globals__", {}).get("_is_hip") is False:
                from hcu_sglang.layers.moe.minimax_m31_moe import _hip_init

                original = _hip_init(original)
            result = original(layer, *args, **kwargs)
            layer.deprecate_flag = True
            return result
    # gate-landing: minimax-M3.1 DeepEP arm (proj line #82 wiring) — the
    # opt-in env routes EP init through the m31 dispatcher builder.
    if _is_hcu and get_bool_env_var("HCU_PLUGIN_MINIMAX_M31_DEEPEP"):
        from hcu_sglang.layers.moe import minimax_m31_moe

        return minimax_m31_moe.init_on_hip(original, layer, args, kwargs)
    result = original(layer, *args, **kwargs)
    if _is_hcu and _use_deepgemm_moe and _use_fp8_w8a8_moe:
        _configure_glm_loop_fp8_ep(layer)
    if _is_hcu and getattr(getattr(layer, "quant_method", None), "hcu_slimquant_deepep_hipc", False):
        from hcu_sglang.layers.quantization.slimquant_deepep import configure_layer

        configure_layer(layer)
    if _is_hcu:
        from hcu_sglang.layers.moe.deepep_int8 import configure_layer
        configure_layer(layer, params.get("quant_config"))
        if getattr(layer, "use_int8_w8a8_deepgemm", False):
            layer.dispatcher.set_quant_config({
                **(getattr(layer.dispatcher, "quant_config", None) or {}),
                "hcu_w8a8_int8_dispatch": True,
                "dispatcher_output_dtype": "int8",
                "normal_dispatcher_output_dtype": "int8",
                "normal_expert_alignment": 256,
                "low_latency_dispatcher_output_dtype": "int8",
            })
    if _is_hcu and getattr(getattr(layer, "quant_method", None), "hcu_w4a8_hipc", False):
        from sglang.srt.layers.moe.utils import get_deepep_mode
        layer.deprecate_flag = False
        layer.deepep_mode = get_deepep_mode()
    if _use_hcu_legacy_channel_fp8_deepep(layer):
        layer.deprecate_flag = False
        layer.use_fp8_w8a8 = True
        layer.use_block_quant = False
        layer.use_w4afp8 = False
        layer.use_w4a8_marlin = False
        layer.use_w8a8_marlin = False
        layer.use_bf16_marlin = False
        layer.dispatcher.set_quant_config({**(getattr(layer.dispatcher, "quant_config", None) or {}), "hcu_legacy_groupgemm": True})
    return result


def around_process_weights(original, scheme, layer):
    result = original(scheme, layer)
    if _use_hcu_legacy_channel_fp8_deepep(layer):
        _prepare_dsv4_channel_fp8_deepgemm_weights(scheme, layer)
    return result


def around_process_int8_weights(original, method, layer):
    if not getattr(layer, "use_int8_w8a8_deepgemm", False):
        return original(method, layer)

    from hcu_sglang.layers.quantization.hcu_deepgemm_w8a8_utils import (
        prepare_w8a8_int8_deepgemm_weights,
    )

    return prepare_w8a8_int8_deepgemm_weights(layer)


def around_run_moe_core(original, layer, dispatch_output, *args, **kwargs):
    if getattr(layer, "_hcu_glm_loop_block_fp8", False):
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        x, scale, ids, weights, _ = dispatch_output
        if scale is not None:
            raise ValueError("GLM Loop Block-FP8 Triton requires unquantized DeepEP input")
        if x.shape[0]:
            packet = StandardDispatchOutput(x, None, StandardTopKOutput(weights, ids, None))
            x = original(layer, packet, *args, **kwargs).hidden_states
        return D.DeepEPNormalCombineInput(hidden_states=x, topk_ids=ids, topk_weights=weights)
    if _is_hcu and getattr(getattr(layer, "quant_method", None), "hcu_ct_w4a8_hipc", False):
        from hcu_sglang.layers.moe.ct_w4a8 import run_moe_core
        return run_moe_core(layer, dispatch_output)
    if _is_hcu and getattr(layer, "_hcu_slimquant_w4a8_hipc", False):
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

        if DispatchOutputChecker.format_is_deepep_ll(dispatch_output):
            from hcu_sglang.layers.moe.deepep_w4a8 import run_masked_moe_core

            return run_masked_moe_core(layer, dispatch_output)
    if _is_hcu and getattr(layer, "_hcu_slimquant_w4a8_contiguous_hipc", False):
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

        if DispatchOutputChecker.format_is_deepep_normal(dispatch_output):
            from hcu_sglang.layers.moe.deepep_w4a8 import run_contiguous_moe_core

            return run_contiguous_moe_core(layer, dispatch_output)
    if _is_hcu and getattr(layer, "use_int8_w8a8_deepgemm", False):
        from hcu_sglang.layers.moe.deepep_int8 import run_moe_core
        return run_moe_core(layer, dispatch_output)
    if not _use_hcu_legacy_channel_fp8_deepep(layer):
        return original(layer, dispatch_output, *args, **kwargs)
    from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker
    if DispatchOutputChecker.format_is_deepep_normal(dispatch_output):
        output = forward_groupgemm_w8a8_fp8_contiguous(layer, dispatch_output)
        wrapper = D.DeepEPNormalCombineInput
    elif DispatchOutputChecker.format_is_deepep_ll(dispatch_output):
        output = forward_groupgemm_w8a8_fp8_masked(layer, dispatch_output)
        wrapper = D.DeepEPLLCombineInput
    else:
        raise ValueError("HCU channel FP8 requires DeepEP normal or low-latency dispatch")
    return wrapper(hidden_states=output, topk_ids=dispatch_output.topk_ids, topk_weights=dispatch_output.topk_weights)


def register_hooks():
    if not _is_hcu:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import CompressedTensorsW8A8Fp8MoE
    from hcu_sglang.layers.moe import minimax_m31_mori

    minimax_m31_mori.register_glm_loop_hooks()
    CompressedTensorsW8A8Fp8MoE._register_runtime_buffer = _register_runtime_buffer
    HookRegistry.register(
        "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.process_weights_after_loading",
        around_process_int8_weights,
        HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.__init__", around_ep_init, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.run_moe_core", around_run_moe_core, HookType.AROUND)
