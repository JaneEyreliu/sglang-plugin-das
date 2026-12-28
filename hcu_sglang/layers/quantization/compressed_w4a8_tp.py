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

import torch
import torch.nn.functional as F
from typing import Optional
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.compressed_tensors.schemes import CompressedTensorsMoEScheme
from hcu_sglang.utils.detection import is_hcu

_is_hcu = is_hcu()


class HCUCompressedTensorsW4A8Int8DynamicMoE(CompressedTensorsMoEScheme):
    """HCU backends for dynamic-activation compressed-tensors W4A8 MoE."""

    def __init__(self, *args, **kwargs) -> None:
        if not _is_hcu:
            raise RuntimeError(
                "HCUCompressedTensorsW4A8Int8DynamicMoE is only available on HCU"
            )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
            CompressedTensorsWNA16MoE,
        )

        CompressedTensorsWNA16MoE.__init__(self, *args, **kwargs)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
            CompressedTensorsWNA16MoE,
        )

        CompressedTensorsWNA16MoE.create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )


    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        backend = get_moe_runner_backend()
        if backend.is_triton():
            self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)
        else:
            raise ValueError(
                f"Packed HCU W4A8 TP-MoE requires Triton, got {backend.value!r}"
            )
        self.runner_backend = backend
        self.moe_runner_config = moe_runner_config



    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Convert checkpoint [E, K/8, N] int32 to byte-packed [E, N, K/2].
        w13 = (
            layer.w13_weight_packed.data.transpose(1, 2)
            .contiguous()
            .view(torch.uint8)
        )
        w2 = layer.w2_weight_packed.data.transpose(1, 2).contiguous().view(torch.uint8)
        # Canonicalize singleton-dimension strides because LightOp consumes
        # that stride directly for per-channel scales.
        w13_scale = (
            layer.w13_weight_scale.data.transpose(1, 2)
            .squeeze(-1)
            .contiguous()
            .float()
            .unsqueeze(-1)
        )
        w2_scale = (
            layer.w2_weight_scale.data.transpose(1, 2)
            .squeeze(-1)
            .contiguous()
            .float()
            .unsqueeze(-1)
        )

        if self.runner_backend.is_triton():
            # Triton's packed-INT4 kernel consumes compressed-tensors' native
            # unsigned (q + 8), low-nibble-first representation. Keeping it
            # packed avoids doubling expert-weight memory during TP serving.
            layer.w13_weight_packed = torch.nn.Parameter(w13, requires_grad=False)
            layer.w2_weight_packed = torch.nn.Parameter(w2, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(
                w13_scale, requires_grad=False
            )
            layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)
            layer.is_hcu_w4a8_triton_converted = True
            return

        raise ValueError("Packed W4A8 TP-MoE requires the Triton runner")

    def _get_triton_quant_info(self, layer: torch.nn.Module):
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            # per_channel_quant distinguishes dynamic W4A8 from W4A16 while
            # reusing the packed-INT4 routing and shape contracts.
            use_int4_w4a16=True,
            per_channel_quant=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        )


    def apply_weights(self, layer: torch.nn.Module, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

        if self.runner_backend.is_triton():
            if not DispatchOutputChecker.format_is_standard(dispatch_output):
                raise ValueError(
                    "HCU compressed-tensors W4A8 Triton requires standard dispatch"
                )
            return self.runner.run(dispatch_output, self._get_triton_quant_info(layer))

        raise ValueError("Packed W4A8 TP-MoE requires standard Triton dispatch")
