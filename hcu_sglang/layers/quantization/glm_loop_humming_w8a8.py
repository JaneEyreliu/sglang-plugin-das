# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GLM Loop projections. Keep one reversible copy of each INT8 matrix."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

# The trace uses TP-local MLP weights. The bundled profile only measured
# unsplit Dense MLP. These two experiments are separate from the tuned table.
_DENSE_TRIALS = {(32768, 3072, 6144), (32768, 6144, 1536)}
_PROJECTIONS = {
    "fused_qkv_a_proj_with_mqa",
    "q_b_proj",
    "o_proj",
    "gate_up_proj",
    "down_proj",
}


@dataclass
class _QLora:
    norm: object
    projection: object
    source: torch.Tensor
    outputs: tuple | None = None
    kv: tuple | None = None


_qlora = ContextVar("glm_loop_qlora", default=None)


@contextmanager
def qlora_scope(attn, batch, x):
    from sglang.srt.runtime_context import get_forward

    from hcu_sglang.glm54 import gfx938
    from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
        effective_forward_mode,
    )

    proj = attn.q_b_proj
    scheme = getattr(proj, "scheme", None)
    mode = effective_forward_mode(batch)
    if not (
        (mode.is_decode() or mode.is_target_verify()
         or mode.name in ("DRAFT_EXTEND", "DRAFT_EXTEND_V2"))
        and getattr(proj, "_glm_loop_w8a8", False)
        and hasattr(proj, "_glm_w8_plan")
        and getattr(scheme, "strategy", None) == "channel"
        and scheme.input_symmetric and not scheme.is_static_input_scheme
        and proj.weight.dtype == torch.int8 and proj.weight.device == x.device
        and not get_forward().sp_active
        and not torch.compiler.is_compiling()
        and not any(
            m._forward_pre_hooks or m._forward_hooks
            for m in (attn.q_a_layernorm, proj)
        )
        and x.is_cuda and gfx938(x.device)
    ):
        yield
        return
    state = _QLora(attn.q_a_layernorm, proj, x)
    token = _qlora.set(state)
    try:
        yield state
    finally:
        _qlora.reset(token)


def prepare_qkv_norm(state, packed, kv_norm, kv_source):
    from sglang.srt.layers.layernorm import is_batch_invariant_mode_enabled

    from hcu_sglang.glm54.ops import qkv_rms_int8

    if (
        type(kv_norm) is not type(state.norm)
        or kv_norm._forward_pre_hooks or kv_norm._forward_hooks
        or is_batch_invariant_mode_enabled()
    ):
        return False
    result = qkv_rms_int8(
        packed, state.norm.weight, kv_norm.weight,
        state.norm.variance_epsilon, kv_norm.variance_epsilon,
    )
    if result is None:
        return False
    state.outputs, kv = result
    state.kv = kv_norm, kv_source, kv
    return True


def try_qlora_norm(norm, x):
    state = _qlora.get()
    if state is None:
        return None
    if state.kv is not None:
        kv_norm, kv_source, result = state.kv
        if norm is kv_norm and x is kv_source:
            state.kv = None
            return result
    if state.norm is not norm or state.source is not x:
        return None
    if state.kv is not None:
        return state.outputs[0]
    if state.outputs is not None:
        return None
    from hcu_sglang.glm54.ops import qlora_rms_int8

    state.outputs = qlora_rms_int8(x, norm.weight, norm.variance_epsilon)
    return state.outputs[0] if state.outputs is not None else None


def take_qlora_input(layer, x):
    state = _qlora.get()
    if state is None or state.projection is not layer or state.outputs is None:
        return None
    normalized, q, scales = state.outputs
    state.projection = None
    return (q, scales) if x is normalized else None


def mark_projection(scheme, config, layer, layer_name=None, matched_target=None):
    if (
        getattr(config, "_loop_rules", False)
        and (layer_name or "").split(".")[-1] in _PROJECTIONS
        and getattr(scheme, "w8a8_strategy", None) == 1
        and scheme.strategy == "channel"
        and scheme.input_symmetric
        and not scheme.is_static_input_scheme
    ):
        # CompressedTensorsConfig creates this dynamic INT8 scheme only for
        # token activations and symmetric weights. Exclude absorbed kv_b.
        layer._glm_loop_w8a8 = True


@dataclass(frozen=True)
class Plan:
    n: int
    k: int
    cu: int
    path: str | None
    arch: str

    def schedule(self, rows, caps):
        from humming.tune.hcu import hcu_heuristics_map
        from humming.tune.hcu_config import (
            get_config_manager,
            is_all_config_bypassed,
            is_external_config_bypassed,
            resolve_ctas_for_lookup,
        )
        from humming.tune.w8a8_pipeline import (
            W8_DENSE_BK128_PIPE_ID,
            w8a8_schedule_runtime_eligible,
        )

        def eligible(sid):
            return sid > 0 and w8a8_schedule_runtime_eligible(
                schedule_id=sid,
                arch=self.arch,
                is_fp8=False,
                bf16_output=True,
                is_dense=True,
                experts=1,
                rows=rows,
                n=self.n,
                k=self.k,
                w8a8_caps=caps,
            )

        if self.path and not (
            is_all_config_bypassed() or is_external_config_bypassed()
        ):
            hit = get_config_manager().lookup(
                family="w8a8_int8",
                arch=self.arch,
                num_cu=self.cu,
                mode="dense",
                experts=1,
                n=self.n,
                k=self.k,
                m=rows,
                config_path=self.path,
                include_builtin_layers=True,
                w8a8_caps=caps,
            )
            if hit is not None and hit.schedule_id and eligible(hit.schedule_id):
                ctas = resolve_ctas_for_lookup(
                    family="w8a8_int8",
                    res=hit,
                    cu_count=self.cu,
                    mode="dense",
                    experts=1,
                    n=self.n,
                    m_per_expert=rows,
                    arch=self.arch,
                )
                return int(hit.schedule_id), int(ctas)
            if (rows, self.n, self.k) in _DENSE_TRIALS and eligible(
                W8_DENSE_BK128_PIPE_ID
            ):
                return W8_DENSE_BK128_PIPE_ID, 0

        sid, ctas = hcu_heuristics_map[self.arch].select_w8a8_n32_schedule(
            gemm_type="dense",
            experts=1,
            n=self.n,
            k=self.k,
            rows=rows,
            cu_count=self.cu,
            is_fp8=False,
            bf16_output=True,
            w8a8_caps=caps,
        )
        return (int(sid), int(ctas)) if eligible(sid) else None


def _plan(n, k, cu, arch="gfx938"):
    from hcu_sglang.glm54 import selected_humming_config
    from humming.tune.hcu import hcu_heuristics_map

    if (
        n % 32
        or k % 64
        or not hcu_heuristics_map[arch].supports_w8a8_n32(1, n, k, is_dense=True)
    ):
        return None
    return Plan(n, k, cu, selected_humming_config(arch, cu), arch)


def _validate(weight, scale):
    if (
        weight.dtype != torch.int8
        or weight.ndim != 2
        or scale.shape not in ((weight.size(0),), (weight.size(0), 1))
        or scale.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or weight.device != scale.device
    ):
        raise ValueError(
            "GLM W8A8 requires INT8 [N,K] and a floating scale per channel"
        )


def prepare(layer):
    if hasattr(layer, "_glm_w8_plan"):
        return True
    if not getattr(layer, "_glm_loop_w8a8", False):
        return False
    if getattr(layer, "quantized_parameters_are_shared", False):
        return True  # the loader rebinds the owning layer after processing

    from hcu_sglang.glm54 import gfx936, gfx938
    from sglang.srt.environ import envs

    weight, scale = layer.weight, layer.weight_scale
    if not weight.is_cuda:
        return False
    if gfx938(weight.device):
        arch = "gfx938"
    elif gfx936(weight.device):
        arch = "gfx936"
    else:
        return False

    _validate(weight, scale)
    # Preserve the original Parameter, loader callbacks and storage identity.
    if scale.dtype != torch.float32:
        scale.data = scale.data.float()
    layer.input_scale = layer.input_zero_point = layer.azp_adj = None
    if (
        envs.SGLANG_HCU_W8A8_USE_LIGHTOP.get()
        or not weight.is_contiguous()
        or not scale.is_contiguous()
        or (weight.data_ptr() | scale.data_ptr()) & 15
        or getattr(layer, "bias", None) is not None
    ):
        layer._glm_w8_plan = None
        return True
    try:
        from humming.jit.hip import device_cu_count
        from humming.ops.hip_w8a8 import DENSE_INT8_BF16_SCALE_FIRST, pack_w8a8_n32
    except ModuleNotFoundError as exc:
        if exc.name != "humming":
            raise
        layer._glm_w8_plan = None
        return True
    plan = _plan(*weight.shape, device_cu_count(weight.device), arch)
    if plan is None or not DENSE_INT8_BF16_SCALE_FIRST:
        layer._glm_w8_plan = None
        return True
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "GLM W8A8 weights must be packed before capture and KV sizing"
        )
    # A single expert has identical byte layout and avoids reserving unrelated
    # decode split-K buffers. The temporary is released before the next layer.
    packed = pack_w8a8_n32(weight.detach().unsqueeze(0))
    if (
        packed.shape != (1, plan.k // 64, plan.n // 32, 2, 64, 4)
        or packed.dtype != torch.int32
        or packed.device != weight.device
        or not packed.is_contiguous()
    ):
        raise ValueError("Unexpected Humming W8A8 N32 packing ABI")
    weight.detach().copy_(packed.view(torch.int8).view_as(weight))
    layer._glm_w8_plan = plan
    return True


def unpack(weight):
    """Inverse of Humming's signed pack_w8a8_n32, preserving channel order."""
    n, k = weight.shape
    return (
        weight.detach()
        .view(torch.int32)
        .view(k // 64, n // 32, 2, 4, 4, 4, 2, 2)
        .permute(1, 5, 4, 6, 0, 3, 2, 7)
        .contiguous()
        .view(torch.int8)
        .view(n, k)
    )


def restore(original, method, layer):
    if getattr(layer, "quantized_parameters_are_shared", False):
        return original(method, layer)
    if getattr(layer, "_glm_w8_plan", None) is not None:
        layer.weight.detach().copy_(unpack(layer.weight))
    if hasattr(layer, "_glm_w8_plan"):
        del layer._glm_w8_plan
    return original(method, layer)


def project(layer, x, sx, dtype, bias, lightop):
    plan = layer._glm_w8_plan
    weight, sw = layer.weight, layer.weight_scale
    n, k = weight.shape
    if plan is not None and (plan.n, plan.k) != (n, k):
        raise ValueError("GLM N32 weight shape changed without restore")
    if (
        x.ndim != 2
        or x.shape[1] != k
        or x.dtype != torch.int8
        or sx.shape not in ((x.size(0),), (x.size(0), 1))
        or sx.dtype != torch.float32
        or sx.device != weight.device
        or x.device != weight.device
    ):
        raise ValueError("GLM W8A8 requires INT8 [M,K] and one FP32 scale per token")
    if not x.size(0):
        return x.new_empty((0, n), dtype=dtype)
    if (
        plan is not None
        and dtype == torch.bfloat16
        and bias is None
        and x.is_contiguous()
        and sx.is_contiguous()
        and not ((x.data_ptr() | sx.data_ptr()) & 15)
    ):
        from humming.jit.hip import w8a8_n32_capabilities
        from humming.ops.hip_w8a8 import (
            ensure_w8a8_workspace,
            hip_w8a8_gemm,
            w8a8_workspace_bytes,
        )

        schedule = plan.schedule(x.size(0), w8a8_n32_capabilities(plan.arch))
        if schedule is not None:
            sid, ctas = schedule
            required = w8a8_workspace_bytes(x.size(0), n, sid)
            workspace = None
            if required > 0:
                workspace = ensure_w8a8_workspace(x.device, required)
                if workspace is None or workspace.nbytes < required:
                    raise RuntimeError(
                        f"GLM W8A8 Split-K schedule {sid} needs {required} workspace bytes before capture"
                    )
                if torch.cuda.is_current_stream_capturing():
                    # Keep scratch in the capturing graph's own allocator pool.
                    # Concurrent replays must never alias the warmup stream cache.
                    workspace = x.new_empty(required // 4, dtype=torch.int32)
            return hip_w8a8_gemm(
                x,
                weight.detach().view(torch.int32),
                sx,
                sw,
                gemm_type="dense",
                outputs=x.new_empty((x.size(0), n), dtype=dtype),
                output_dtype=dtype,
                weight_format="mmac_n32",
                schedule_id=sid,
                persistent_ctas=ctas,
                workspace=workspace,
            )
    # Never let a LightOp miss consume packed bytes or mutate a shared alias.
    raw = unpack(weight) if plan is not None else weight
    return lightop(x, raw.t(), sx, sw, out_dtype=dtype, bias=bias)
