import ctypes as ct
import os

import torch

from . import gfx938
from .ops import launch, lib

ROUTER_K8 = os.environ.get("SGLANG_HCU_GLM54_ROUTER_K8", "0") == "1"
K8_SPLITS = 12


def fused(x, w, bias, prefill, scale, *, mask=None, count=None, workspace=None):
    from sglang.srt.environ import envs

    rows = x.size(0)
    if not (
        rows
        and x.shape == (rows, 6144)
        and w.shape == (256, 6144)
        and bias.shape == (256,)
        and x.dtype in (torch.bfloat16, torch.float32)
        and w.dtype == bias.dtype == torch.float32
        and w.data_ptr() % 16 == 0
        and x.data_ptr() % 16 == 0
    ):
        raise ValueError("FP32 GLM router tensor contract")
    if (
        ROUTER_K8
        and not prefill
        and rows > 4
        and x.is_cuda
        and gfx938(x.device)
        and x.is_contiguous()
        and w.is_contiguous()
        and bias.is_contiguous()
        and (mask is not None or count is None)
        and (
            mask is None
            or (
                mask.dtype == torch.bool
                and mask.device == x.device
                and mask.shape == (rows,)
                and mask.is_contiguous()
            )
        )
        and ((rows + 31) // 32) * 16 * K8_SPLITS
        <= torch.cuda.get_device_properties(x.device).multi_processor_count
        * (6 if x.dtype == torch.bfloat16 else 3)
        and hasattr(lib("router"), "run_router_k8")
    ):
        elements = rows * 256 * K8_SPLITS
        if workspace is None:
            workspace = x.new_empty((elements,), dtype=torch.float32)
        if (
            workspace.dtype != torch.float32
            or workspace.device != x.device
            or not workspace.is_contiguous()
            or workspace.numel() < elements
        ):
            raise ValueError("GLM54 Router K8 requires a private FP32 workspace")
        weights = x.new_empty((rows, 8), dtype=torch.float32)
        ids = x.new_empty((rows, 8), dtype=torch.int64)
        logits = x.new_empty((rows, 256), dtype=torch.float32)
        launch(
            "router",
            "run_router_k8",
            (x, w, bias, weights, ids, logits, workspace, mask),
            rows,
            x.element_size(),
            K8_SPLITS,
            ct.c_size_t(workspace.nbytes),
            ct.c_float(scale),
        )
        return weights, ids, logits
    x = x.float().contiguous()
    weights = x.new_empty((rows, 8))
    ids = x.new_empty((rows, 8), dtype=torch.int64)
    mode = 0 if rows <= 4 else 2
    logits = torch.mm(x, w.T) if mode == 2 else x.new_empty((rows, 256))
    masked = False
    if not prefill and envs.SGLANG_HCU_FUSE_ROUTER_MASK.get():
        if mask is not None:
            count = None
            masked = (
                mask.device == x.device
                and mask.dtype == torch.bool
                and mask.shape == (rows,)
                and mask.is_contiguous()
            )
        else:
            masked = count is None or (
                isinstance(count, torch.Tensor)
                and count.device == x.device
                and count.ndim <= 1
                and count.numel() == 1
                and count.dtype in (torch.int32, torch.int64)
            )
        masked = masked and hasattr(lib("router"), "run_router_masked")
    done = None
    if not masked or mode == 0:
        done = x.new_zeros(((rows + 3) // 4,), dtype=torch.int32)
    tensors = (x, w, bias, weights, ids, logits, done)
    if masked:
        launch(
            "router",
            "run_router_masked",
            (*tensors, mask, count),
            rows,
            mode,
            ct.c_float(scale),
            count.element_size() if count is not None else 0,
        )
    else:
        launch("router", "run_router", tensors, rows, mode, ct.c_float(scale))
        if mask is None and count is not None:
            mask = torch.arange(rows, device=x.device) < count
        if mask is not None:
            ids.masked_fill_(~mask[:, None], -1)
            weights.masked_fill_(~mask[:, None], 0)
    return weights, ids, logits


def _physical_ids(ids, mapping):
    return torch.where(ids < 0, ids, mapping[ids].to(ids.dtype))


def route(layer, x, batch, info):
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec

    from hcu_sglang.layers.moe.topk_source import StandardTopKOutput, TopKOutputFormat

    if (
        batch is None
        or (
            info is not None
            and (
                not envs.SGLANG_HCU_GLM54_EPLB_MAP.get()
                or info.ep_dispatch_algorithm != "static"
                or info.num_physical_experts != 256
                or info.partial_logical_to_rank_dispatch_physical_map is None
            )
        )
        or not x.is_cuda
        or not gfx938(x.device)
        or torch.compiler.is_compiling()
    ):
        return None
    cfg = layer.topk.topk_config
    bias = cfg.correction_bias
    w = layer.gate.weight
    if not (
        cfg.use_grouped_topk
        and cfg.num_expert_group == cfg.topk_group == 1
        and cfg.top_k == 8
        and cfg.renormalize
        and cfg.scoring_func == "sigmoid"
        and cfg.routed_scaling_factor == 2.5
        and cfg.num_shared_topk_slots == 0
        and not cfg.torch_native
        and not layer.topk.enable_waterfill
        and cfg.custom_routing_function is None
        and cfg.output_format in (None, TopKOutputFormat.STANDARD)
        and bias is not None
        and bias.dtype == w.dtype == torch.float32
        and w.is_contiguous()
        and bias.is_contiguous()
        and w.shape == (256, 6144)
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.ndim == 2
        and x.size(1) == 6144
        and not get_exec().deterministic.enable_deterministic_inference
        and not any(
            flag.get()
            for flag in (
                envs.SGLANG_SIMULATE_UNIFORM_EXPERTS,
                envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS,
                envs.SGLANG_SIMULATED_EXPERT_BALANCE,
            )
        )
    ):
        return None
    from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
        effective_forward_mode,
    )

    mode = effective_forward_mode(batch)
    prefill = mode.is_extend_without_speculative()
    if not (
        prefill
        or mode.is_decode()
        or mode.is_target_verify()
        or mode.name in ("DRAFT_EXTEND", "DRAFT_EXTEND_V2")
    ):
        return None
    count = batch.moe_num_token_non_padded()
    mask = getattr(batch, "hcu_moe_valid_token_mask", None)
    if mask is not None and (mask.shape != (x.size(0),) or mask.dtype != torch.bool):
        return None
    scale = (
        cfg.routed_scaling_factor if cfg.apply_routed_scaling_factor_on_output else 1.0
    )
    weights, ids, logits = fused(x, w, bias, prefill, scale, mask=mask, count=count)
    if info is not None:
        ids = _physical_ids(ids, info.partial_logical_to_rank_dispatch_physical_map)
    return StandardTopKOutput(weights, ids, logits)
