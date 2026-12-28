from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from compressed_tensors.quantization import QuantizationStrategy

from hcu_sglang.compat.aiter import install_aiter_compat

install_aiter_compat()

from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.utils import get_bool_env_var

from hcu_sglang.layers.moe.backend_selection import will_use_aiter_moe

try:
    from sglang.srt.layers.utils import set_weight_attrs
except ImportError:
    from sglang.srt.utils import set_weight_attrs

from hcu_sglang.utils.detection import is_hcu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

_is_hcu = is_hcu()
_HCU_AITER_INT8_NOSHUFFLE_ATTR = "_sglang_hcu_aiter_int8_noshuffle"
_hcu_aiter_int8_noshuffle_logged: set[tuple[int, ...]] = set()
_use_aiter_moe = is_hcu() and get_bool_env_var(
    "SGLANG_ROCM_USE_AITER_MOE", default="true"
)

class CompressedTensorsW8A8Int8MoE(CompressedTensorsMoEScheme):
    """INT8 W8A8 MoE scheme for GPU/HCU (non-NPU).

    Supports channelwise dynamic per-token quantization for MoE layers.
    Uses aiter MoE when available (SGLANG_ROCM_USE_AITER_MOE=true),
    with a Triton fallback via MoeRunner.
    """

    def __init__(self, weight_quant, input_quant):
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self._qwen4_moe_c = False

        per_channel = (
            self.weight_quant.strategy == QuantizationStrategy.CHANNEL
            and self.input_quant.strategy == QuantizationStrategy.TOKEN
        )
        if not per_channel:
            raise ValueError(
                "For INT8 Fused MoE layers, we require channelwise, "
                "dynamic per token quantization. Found "
                f"{self.weight_quant}, {self.input_quant}"
            )

        self.static_input_scales = not self.input_quant.dynamic
        if self.static_input_scales:
            raise ValueError(
                "For INT8 Fused MoE layers, we require channelwise, "
                "dynamic per token quantization. Found static input scales."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        # ampere and up
        return 80

    @staticmethod
    def _shuffle_w8a8_gemm1(weight_data):
        from aiter.ops.shuffle import moe_layout_shuffle_gemm1

        w_i8 = weight_data.to(torch.int8)
        return moe_layout_shuffle_gemm1(w_i8)

    @staticmethod
    def _shuffle_w8a8_gemm2(weight_data):
        from aiter.ops.shuffle import moe_layout_shuffle_gemm2

        w_i8 = weight_data.to(torch.int8)
        return moe_layout_shuffle_gemm2(w_i8)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        params_dtype = torch.int8

        # WEIGHTS
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # WEIGHT_SCALES
        assert self.weight_quant.strategy == QuantizationStrategy.CHANNEL
        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        # Add PER-CHANNEL quantization for FusedMoE.weight_loader.
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        # INPUT_SCALES
        assert not self.static_input_scales
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    @staticmethod
    def _normalize_weight_scales(layer: torch.nn.Module) -> None:
        """Cast non-fp32 scales to fp32. Kernels require fp32; some INT8
        checkpoints (Qwen3.8-Flash-Next) store bf16. fp32 checkpoints are a no-op.
        """
        from sglang.srt.environ import envs

        keep_loader = envs.SGLANG_HCU_GLM54_EPLB_MAP.get()
        for name in ("w13_weight_scale", "w2_weight_scale"):
            scale = getattr(layer, name)
            if keep_loader:
                if scale.dtype != torch.float32:
                    scale.data = scale.data.float()
            elif scale.dtype != torch.float32:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(scale.to(torch.float32), requires_grad=False),
                )
            else:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(scale.data, requires_grad=False),
                )

    def _int8_moe_lookup_shape(
        self, layer: torch.nn.Module
    ) -> tuple[int, int, int, int, int] | None:
        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if w13 is None or w2 is None or w13.ndim != 3 or w2.ndim != 3:
            return None
        E, N1, K = (int(dim) for dim in w13.shape)
        E2, N2, n = (int(dim) for dim in w2.shape)
        if E != E2 or N2 != K or N1 != 2 * n:
            return None
        top_k = getattr(layer, "top_k", None)
        if top_k is None:
            cfg = getattr(layer, "moe_runner_config", None) or getattr(
                self, "moe_runner_config", None
            )
            top_k = getattr(cfg, "top_k", None) if cfg is not None else None
        if not top_k:
            return None
        return E, N1, N2, K, int(top_k)

    def _probe_hcu_aiter_int8_noshuffle(self, layer: torch.nn.Module) -> bool:
        """Return True only for HCU + AITER + a matching no-shuffle INT8 ASM table.

        This is the Qwen3.8-Flash-Next path. Other INT8 MoE shapes (for example
        GLM-5.2) keep the legacy shuffle + aiter_moe / Triton behavior.
        """
        if not _is_hcu:
            return False
        if not will_use_aiter_moe():
            return False
        if not get_moe_a2a_backend().supports_aiter():
            return False
        if self.weight_quant.strategy != QuantizationStrategy.CHANNEL:
            return False
        if self.input_quant.strategy != QuantizationStrategy.TOKEN:
            return False
        if getattr(self, "static_input_scales", False):
            return False

        shape = self._int8_moe_lookup_shape(layer)
        if shape is None:
            return False
        E, N1, N2, K, top_k = shape

        try:
            from aiter.moe import MoeQuantType, MoeSolutionType, get_aiter_moe_config

            kwargs = {
                "M": 1,
                "E": E,
                "N1": N1,
                "N2": N2,
                "K": K,
                "top_k": top_k,
                "block_size": 0,
                "dtype": torch.bfloat16,
                "quant_type": MoeQuantType.W8A8,
                "activation": "silu",
                "spec_sol_type": MoeSolutionType.ASM,
                "use_shuffle": 0,
            }
            try:
                status, config = get_aiter_moe_config(**kwargs)
            except TypeError:
                kwargs.pop("spec_sol_type", None)
                try:
                    status, config = get_aiter_moe_config(**kwargs)
                except TypeError:
                    kwargs.pop("use_shuffle", None)
                    kwargs.pop("activation", None)
                    status, config = get_aiter_moe_config(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "HCU AITER INT8 no-shuffle probe failed for "
                "E=%s N1=%s N2=%s K=%s topk=%s (%s); using legacy INT8 MoE path",
                E,
                N1,
                N2,
                K,
                top_k,
                exc,
            )
            return False

        matched = bool(status and config is not None)
        if matched:
            need_shuffle = bool(getattr(config, "need_shuffle", False))
            solution_type = getattr(config, "solution_type", None)
            if need_shuffle:
                matched = False
            elif solution_type is not None:
                from aiter.moe import MoeSolutionType

                if solution_type != MoeSolutionType.ASM:
                    matched = False

        if shape not in _hcu_aiter_int8_noshuffle_logged:
            _hcu_aiter_int8_noshuffle_logged.add(shape)
            if matched:
                logger.info(
                    "Using HCU AITER INT8 no-shuffle MoE: "
                    "E=%s N1=%s N2=%s K=%s topk=%s",
                    E,
                    N1,
                    N2,
                    K,
                    top_k,
                )
            else:
                logger.info(
                    "No matching HCU AITER INT8 no-shuffle ASM config for "
                    "E=%s N1=%s N2=%s K=%s topk=%s",
                    E,
                    N1,
                    N2,
                    K,
                    top_k,
                )
        return matched

    def _should_use_hcu_aiter_int8_noshuffle(self, layer: torch.nn.Module) -> bool:
        cached = getattr(layer, _HCU_AITER_INT8_NOSHUFFLE_ATTR, None)
        if cached is True:
            return True
        matched = self._probe_hcu_aiter_int8_noshuffle(layer)
        if matched:
            setattr(layer, _HCU_AITER_INT8_NOSHUFFLE_ATTR, True)
            return True
        # Only cache a negative result when the MoE shape is complete, so an
        # early call without top_k can still probe later.
        if self._int8_moe_lookup_shape(layer) is not None:
            setattr(layer, _HCU_AITER_INT8_NOSHUFFLE_ATTR, False)
        return False

    def _can_use_qwen4_moe_c(self, layer: torch.nn.Module) -> bool:
        shape = self._int8_moe_lookup_shape(layer)
        if (
            not _is_hcu
            or shape != (256, 512, 2048, 2048, 8)
            or not get_moe_a2a_backend().is_none()
            or getattr(layer, "use_int8_w8a8_deepgemm", False)
        ):
            return False
        from sglang.srt.runtime_context import (
            get_lora,
            get_parallel,
            process_model_config,
        )

        from hcu_sglang.utils.detection import get_gcn_arch

        parallel = get_parallel()
        cfg = self.moe_runner_config
        if (
            (parallel.tp_size, parallel.moe_tp_size, parallel.moe_ep_size) != (2, 2, 1)
            or parallel.dp_size != 1
            or get_lora().enable_lora
            or not cfg.is_gated
            or cfg.activation != "silu"
            or cfg.no_combine
            or cfg.apply_router_weight_on_input
            or get_gcn_arch().split(":", 1)[0] not in ("gfx936", "gfx938")
        ):
            return False
        model = process_model_config()
        text = getattr(model.hf_config, "text_config", model.hf_config)
        if (
            getattr(text, "source_model_type", None) != "qwen4_moe"
            or model.dtype != torch.bfloat16
        ):
            return False
        from aiter.moe import MoeQuantType, MoeSolutionType, get_aiter_moe_config

        experts, gate_up, down, hidden, top_k = shape
        try:
            ok, config = get_aiter_moe_config(
                M=1, E=experts, N1=gate_up, N2=down, K=hidden, top_k=top_k,
                block_size=0, dtype=torch.bfloat16, quant_type=MoeQuantType.W8A8,
                activation="silu", spec_sol_type=MoeSolutionType.MOE_C,
            )
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
            return False
        return bool(
            ok and config is not None
            and config.solution_type == MoeSolutionType.MOE_C
            and config.quant_type == MoeQuantType.W8A8
            and config.need_shuffle
        )

    @staticmethod
    @torch.no_grad()
    def _set_moe_c_layout(layer: torch.nn.Module, packed: bool) -> None:
        if getattr(layer, "_aiter_w8a8_int8_moe_c_weight_layout", False) == packed:
            return
        for w in (layer.w13_weight, layer.w2_weight):
            e, n, k = w.shape
            if packed:
                tiles = w.view(e, n // 16, 16, k // 64, 4, 16)
                ordered = tiles.permute(0, 3, 1, 4, 2, 5)
            else:
                tiles = w.view(e, k // 64, n // 16, 4, 16, 16)
                ordered = tiles.permute(0, 2, 4, 1, 3, 5)
            w.copy_(ordered.contiguous().view_as(w))
        layer._aiter_w8a8_int8_moe_c_weight_layout = packed

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_w8a8_int8_deepgemm_repacked", False):
            from sglang.srt.environ import envs

            if envs.SGLANG_HCU_GLM54_EPLB_MAP.get():
                raise RuntimeError("Packed DeepGEMM W8A8 discarded checkpoint parameters, restart to reload")
        if self._qwen4_moe_c:
            self._set_moe_c_layout(layer, False)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "use_int8_w8a8_deepgemm", False):
            from hcu_sglang.layers.quantization.hcu_deepgemm_w8a8_utils import (
                prepare_w8a8_int8_deepgemm_weights,
            )

            prepare_w8a8_int8_deepgemm_weights(layer)
            return

        self._normalize_weight_scales(layer)
        if self._qwen4_moe_c or self._should_use_hcu_aiter_int8_noshuffle(layer):
            from hcu_sglang.layers.moe.aiter_w4a8 import (
                process_weights_after_loading_aiter_w8a8_int8,
            )

            process_weights_after_loading_aiter_w8a8_int8(layer)
            if self._qwen4_moe_c:
                self._set_moe_c_layout(layer, True)
            return
        # HCU DeepSeek channel W8A8 has no matching no-shuffle ASM table.
        # The shuffled aiter_moe fallback is numerically wrong; Triton uses
        # the checkpoint layout.
        if _is_hcu or not _use_aiter_moe:
            return
        shuffled_w13 = self._shuffle_w8a8_gemm1(layer.w13_weight)
        layer.w13_weight = torch.nn.Parameter(
            shuffled_w13.view(*layer.w13_weight.shape), requires_grad=False
        )
        shuffled_w2 = self._shuffle_w8a8_gemm2(layer.w2_weight)
        layer.w2_weight = torch.nn.Parameter(
            shuffled_w2.view(*layer.w2_weight.shape), requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        use_noshuffle = self._should_use_hcu_aiter_int8_noshuffle(layer)
        self._qwen4_moe_c = (
            moe_runner_backend.is_aiter() and not use_noshuffle
            and self._can_use_qwen4_moe_c(layer)
        )
        if self._qwen4_moe_c and getattr(layer, "layer_id", None) == 0:
            logger.info("Using Qwen4 TP2 INT8 AITER moe_c with a single weight layout")
        if moe_runner_backend.is_auto():
            moe_runner_backend = (
                MoeRunnerBackend.AITER if use_noshuffle else MoeRunnerBackend.TRITON
            )
        elif moe_runner_backend.is_aiter() and not (use_noshuffle or self._qwen4_moe_c):
            # Explicit aiter without a matching no-shuffle table: keep the
            # legacy apply path (aiter_moe + shuffled weights), which uses a
            # Triton MoeRunner placeholder like the pre-Flash-Next INT8 code.
            moe_runner_backend = MoeRunnerBackend.TRITON
        if not moe_runner_backend.is_aiter():
            # Other backends (e.g. the HCU DeepEP INT8 DeepGEMM path, which is
            # selected after runner creation) keep the Triton runner placeholder.
            moe_runner_backend = MoeRunnerBackend.TRITON
        self.runner = MoeRunner(moe_runner_backend, moe_runner_config)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
        bias: torch.Tensor | None = None,
        i_q: torch.Tensor | None = None,
        i_s: torch.Tensor | None = None,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _router_logits = dispatch_output.topk_output

        if (
            (self._qwen4_moe_c or self._should_use_hcu_aiter_int8_noshuffle(layer))
            and self.runner.runner_backend.is_aiter()
        ):
            from hcu_sglang.layers.moe.aiter_w4a8 import (
                get_aiter_w8a8_int8_quant_info,
            )

            quant_info = get_aiter_w8a8_int8_quant_info(layer)
            if self._qwen4_moe_c:
                if not quant_info.moe_c_weight_layout:
                    raise RuntimeError("Qwen4 INT8 moe_c weights are not ready")
                quant_info.require_moe_c = True
            combine_input = self.runner.run(dispatch_output, quant_info)
            if bias is not None:
                return StandardCombineInput(
                    hidden_states=combine_input.hidden_states + bias
                )
            return combine_input

        # Shuffled aiter_moe is the wrong HCU fallback; Triton is below.
        if _use_aiter_moe and not _is_hcu:
            from aiter.moe import MoeQuantType, aiter_moe, get_aiter_moe_config

            E = layer.w13_weight.size(0)
            K = x.size(-1)
            N1 = layer.w13_weight.size(1)
            topk = topk_ids.size(1)
            w1_input = layer.w13_weight.view(E, N1, K)
            w2_input = layer.w2_weight.view(E, K, N1 // 2)

            status, moe_cfg = get_aiter_moe_config(
                M=x.shape[0],
                E=E,
                N1=N1,
                N2=N1 // 2,
                K=K,
                top_k=topk,
                block_size=None,
                dtype=x.dtype,
                quant_type=MoeQuantType.W8A8,
            )
            if not status:
                raise RuntimeError(
                    "aiter backend did not find a valid w8a8 moe config for "
                    f"M={x.shape[0]}, E={E}, N1={N1}, N2={N1 // 2}, K={K}, topk={topk}, "
                    f"dtype={x.dtype}"
                )
            output = aiter_moe(
                hidden_states=x,
                w1=w1_input,
                w2=w2_input,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_config=moe_cfg,
                activation=getattr(layer, "activation", "silu"),
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                a1_scale=getattr(layer, "w13_input_scale", None),
                a2_scale=getattr(layer, "w2_input_scale", None),
                global_num_experts=E,
                expert_map=getattr(layer, "expert_map", None),
            )
            return StandardCombineInput(hidden_states=output)

        # Triton fallback: route through MoeRunner with INT8 W8A8 quant info
        quant_info = TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
        )
        return self.runner.run(dispatch_output, quant_info)
