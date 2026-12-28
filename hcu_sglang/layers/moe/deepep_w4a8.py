# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import math
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.token_dispatcher.deepep import (
    DeepEPLLCombineInput,
    DeepEPNormalCombineInput,
)
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.runner import get_is_capture_mode


_W4A8_MASKED_WORKSPACE_CACHE: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}


def _get_w4a8_masked_workspace(
    shape, device, *, dtype=torch.bfloat16, allow_cache=True
):
    numel = math.prod(shape)
    if (
        not allow_cache
        or numel <= 0
        or device.type != "cuda"
        or getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
        or torch.cuda.is_current_stream_capturing()
        or get_is_capture_mode()
        or is_tbo_enabled()
    ):
        return torch.empty(shape, device=device, dtype=dtype)

    stream = torch.cuda.current_stream(device)
    key = (stream.device.index, stream.cuda_stream, dtype)
    slab = _W4A8_MASKED_WORKSPACE_CACHE.get(key)
    if slab is None or slab.numel() < numel:
        _W4A8_MASKED_WORKSPACE_CACHE.pop(key, None)
        del slab
        slab = torch.empty(numel, device=device, dtype=dtype)
        _W4A8_MASKED_WORKSPACE_CACHE[key] = slab
    return slab[:numel].view(shape)


def pad_contiguous_hipc_weights(layer):
    sizes = tuple(getattr(layer, name + "_weight_scale").size(1) for name in ("w13", "w2"))
    for name, width in zip(("w13", "w2"), sizes):
        padding = (-width) % 512
        if padding:
            for suffix in ("_weight", "_weight_scale"):
                attr = name + suffix
                tensor = getattr(layer, attr)
                padded = torch.nn.functional.pad(tensor.data, (0, 0, 0, padding))
                setattr(layer, attr, torch.nn.Parameter(padded, requires_grad=False))
    layer._hcu_w4a8_hipc_output_sizes = sizes


def _hcu_deepep_dispatcher(layer):
    """Return the HCU DeepEPDispatcher that actually backs `layer`.

    FusedMoE gets `layer.dispatcher` from create_moe_dispatcher, which returns
    MaybeTboDeepEPDispatcher: a wrapper holding one DeepEPDispatcher, or two
    when two-batch overlap is on. The plugin REPLACEs the DeepEPDispatcher
    class at registration time, so every inner is an HCU dispatcher. Only the
    inners know the resolved deepep_mode.
    """
    from hcu_sglang.layers.moe import deepep_current

    dispatcher = layer.dispatcher
    if isinstance(dispatcher, deepep_current.DeepEPDispatcher):
        return dispatcher
    inners = getattr(dispatcher, "_inners", None) or []
    if not inners or not all(
        isinstance(inner, deepep_current.DeepEPDispatcher) for inner in inners
    ):
        raise RuntimeError(
            "W4A8 HIPC requires the HCU DeepEP dispatcher, got "
            f"{type(dispatcher).__name__}"
        )
    return inners[0]


def configure_glm_loop_ep(layer, *, humming=False):
    from sglang.srt.layers.moe.utils import DispatcherOutputDtype
    from hcu_sglang.layers.moe import deepep_current

    dispatcher = layer.dispatcher
    if getattr(dispatcher, "hcu_mori_hipc", False):
        if humming and dispatcher.engine.normal and not dispatcher.decode:
            raise ValueError("GLM Loop Humming MoRI requires LL")
        contiguous = dispatcher.engine.normal and not dispatcher.decode
        masked = not contiguous
    else:
        inner = _hcu_deepep_dispatcher(layer)
        contiguous = inner.deepep_mode.enable_normal()
        masked = inner.deepep_mode.enable_low_latency()
        if humming and not (inner.deepep_mode.is_normal() or inner.deepep_mode.is_low_latency()):
            raise ValueError("GLM Loop W4A8 Humming requires DeepEP normal")
        if not deepep_current.use_groupgemm:
            raise RuntimeError("GLM Loop W4A8 DeepEP requires SGLANG_GROUPGEMM")
        if masked and not deepep_current._DEEPEP_LL_DISPATCH_USES_QUANT_TYPE:
            raise RuntimeError("GLM Loop W4A8 DeepEP low latency requires INT8 quant_type dispatch")
        dispatcher.set_quant_config({
            **(inner.quant_config or {}),
            "normal_dispatcher_output_dtype": "int8",
            "low_latency_dispatcher_output_dtype": "int8",
            "normal_expert_alignment": 256,
            "hcu_w4a8_int8_dispatch": True,
            "hcu_w4a8_deepep_ll_producer_event": masked,
        })
        for mode in ("normal", "low_latency"):
            impl = getattr(inner, f"_{mode}_dispatcher", None)
            if impl is not None and impl.deepep_output_dtype != DispatcherOutputDtype.INT8:
                raise ValueError("GLM Loop W4A8 requires --deepep-dispatcher-output-dtype auto or int8")
    if humming:
        return None
    import deepgemm

    for required, name in (
        (True, "pack_w4a8_moe_hipc_weight"),
        (contiguous, "m_grouped_w4a8_gemm_nt_contiguous_hipc"),
        (masked, "m_grouped_w4a8_gemm_nt_masked_hipc"),
    ):
        if required and not callable(getattr(deepgemm, name, None)):
            raise RuntimeError(f"GLM Loop W4A8 EP requires deepgemm.{name}")
    return deepgemm.pack_w4a8_moe_hipc_weight


def configure_hipc(layer, *, masked, contiguous):
    from hcu_sglang.layers.moe import deepep_current

    dispatcher = _hcu_deepep_dispatcher(layer)
    mode = dispatcher.deepep_mode
    # The caller already packed the weights into the HIPC layout, so silently
    # dropping a requested mode would run the HIPC kernel against Marlin-packed
    # weights. Fail loudly instead.
    if masked and not mode.enable_low_latency():
        raise RuntimeError(
            "SGLANG_USE_W4A8_MASKED_HIPC requires a low-latency DeepEP mode, "
            f"got deepep_mode={mode.value}"
        )
    if contiguous and not mode.enable_normal():
        raise RuntimeError(
            "SGLANG_USE_W4A8_CONTIGUOUS_HIPC requires a normal DeepEP mode, "
            f"got deepep_mode={mode.value}"
        )
    if not (masked or contiguous):
        return
    if not deepep_current.use_groupgemm:
        raise RuntimeError("SlimQuant W4A8 HIPC requires SGLANG_GROUPGEMM")
    if masked and not deepep_current._DEEPEP_LL_DISPATCH_USES_QUANT_TYPE:
        raise RuntimeError(
            "SlimQuant W4A8 masked HIPC requires DeepEP INT8 dispatch, but "
            + (deepep_current.deepep_ll_dispatch_abi_error() or "the quant_type ABI is unavailable")
        )
    if layer.moe_runner_config.activation != "silu":
        raise RuntimeError("SlimQuant W4A8 HIPC currently requires SiLU")

    import deepgemm

    quant_config = dict(dispatcher.quant_config or {})
    if masked:
        quant_config["hcu_w4a8_deepep_ll_producer_event"] = True
    for enabled, name in ((masked, "masked"), (contiguous, "contiguous")):
        if enabled:
            op = f"m_grouped_w4a8_gemm_nt_{name}_hipc"
            if not callable(getattr(deepgemm, op, None)):
                raise RuntimeError(f"SlimQuant W4A8 {name} HIPC requires deepgemm.{op}")
            quant_config[f"hcu_slimquant_w4a8_{name}_hipc"] = True
    # Push through layer.dispatcher, not the inner: the TBO wrapper fans the
    # config out to every inner dispatcher (there are two when TBO is on).
    layer.dispatcher.set_quant_config(quant_config)
    layer._hcu_slimquant_w4a8_hipc = masked
    layer._hcu_slimquant_w4a8_contiguous_hipc = contiguous


def _fuse_silu_mul_clamp_quant(gateup, limit, **kwargs):
    try:
        from lightop.activation import fuse_silu_mul_clamp_quant
    except ImportError:
        from lightop import fuse_silu_mul_clamp_quant

    return fuse_silu_mul_clamp_quant(gateup, float(limit), **kwargs)


def _masked_hipc_launch_kwargs(x, output, expected_m, tail_graph):
    if tail_graph:
        return {"config": {"MODE": 1162, "PERSISTENT_MULTIPLIER": 0}}
    if (
        envs.SGLANG_HCU_DSV41_W4A8_HIPC_TUNING.get()
        and x.device.type == "cuda"
        and x.ndim == output.ndim == 3
        and x.shape[0] == output.shape[0] == 48
        and (expected_m == 4 or 7 <= expected_m <= 13)
        and (output.shape[2], x.shape[2]) in ((4608, 5120), (5120, 2304))
    ):
        from hcu_sglang.layers.quantization.hcu_deepgemm_w8a8_utils import get_hcu_gfx_arch

        if get_hcu_gfx_arch() == "gfx936":
            return {"config": {"MODE": 1322, "PERSISTENT_MULTIPLIER": 2}}
    return {}


def run_masked_moe_core(layer, dispatch):
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc
    from lightop.activation import fuse_silu_mul_quant_ep
    from hcu_sglang.layers.moe.deepep_current import record_combine_input_ready_event
    from hcu_sglang.layers.moe.dsv41_prefill_graph import reusable_masked_gate_workspace

    x, scales, topk_ids, topk_weights, masked_m, expected_m = dispatch[:6]
    if x.dtype != torch.int8 or scales is None or scales.dtype != torch.float32:
        raise RuntimeError("SlimQuant W4A8 masked HIPC requires INT8 activations and FP32 scales")
    if layer.moe_runner_config.activation != "silu":
        raise ValueError("W4A8 masked HIPC requires SiLU")
    if (
        x.ndim != 3 or scales.shape != (*x.shape[:-1], 1)
        or not x.is_contiguous() or not scales.is_contiguous()
        or masked_m.dtype != torch.int32 or masked_m.shape != (x.shape[0],)
        or masked_m.device != x.device or scales.device != x.device
        or not masked_m.is_contiguous()
    ):
        raise ValueError("Invalid W4A8 masked dispatch layout, scales or expert counts")
    w13 = getattr(layer, "w13_weight_low_latency", layer.w13_weight)
    w2 = getattr(layer, "w2_weight_low_latency", layer.w2_weight)

    num_experts, capacity, _ = x.shape
    expected_m = min(capacity, expected_m)
    tail_graph = getattr(layer, "_dsv41_tail_graph", False)
    widths = getattr(layer, "_hcu_w4a8_hipc_output_sizes", None)
    allow_cache = (
        all(
            getattr(d, "overlap_args", None) is None
            for d in (layer.dispatcher, *getattr(layer.dispatcher, "_inners", ()))
        )
        and getattr(layer, "down_gemm_overlap_args", None) is None
    )
    with reusable_masked_gate_workspace(layer, x) as gateup:
        if gateup is None:
            gateup = _get_w4a8_masked_workspace(
                (num_experts, capacity, layer.w13_weight_scale.size(1)),
                x.device,
                dtype=torch.bfloat16,
                allow_cache=allow_cache,
            )
        m_grouped_w4a8_gemm_nt_masked_hipc(
            (x, scales),
            (w13, layer.w13_weight_scale),
            gateup,
            masked_m,
            expected_m,
            **_masked_hipc_launch_kwargs(x, gateup, expected_m, tail_graph),
        )

        if widths is not None:
            gateup = gateup[..., : widths[0]].contiguous()

        limit = layer.moe_runner_config.swiglu_limit
        if limit is None:
            quantized = fuse_silu_mul_quant_ep(
                gateup, tokens_per_expert=masked_m, expect_m=expected_m
            )
        else:
            try:
                from lightop import fuse_silu_mul_clamp_quant_ep
            except ImportError:
                quantized = _fuse_silu_mul_clamp_quant(
                    gateup, limit, mask_m=masked_m, expect_m=expected_m
                )
            else:
                quantized = fuse_silu_mul_clamp_quant_ep(
                    input=gateup, limit=float(limit), mask_m=masked_m, expect_m=expected_m
                )
        del gateup
    padded = getattr(layer, "w4a8_ll_padded_intermediate_size", None)
    if padded is None:
        padded = getattr(layer, "w4a8_padded_intermediate_size", quantized[0].shape[-1])
    quantized = _pad_intermediate(quantized, padded)

    output = _get_w4a8_masked_workspace(
        (num_experts, capacity, layer.w2_weight_scale.size(1)),
        quantized[0].device,
        dtype=torch.bfloat16,
        allow_cache=allow_cache,
    )
    m_grouped_w4a8_gemm_nt_masked_hipc(
        quantized,
        (w2, layer.w2_weight_scale),
        output,
        masked_m,
        expected_m,
        **_masked_hipc_launch_kwargs(quantized[0], output, expected_m, tail_graph),
    )
    if widths is not None:
        output = output[..., : widths[1]].contiguous()
    if not getattr(layer.dispatcher, "hcu_mori_hipc", False):
        record_combine_input_ready_event(layer.dispatcher, dispatch)
    return DeepEPLLCombineInput(output, topk_ids, topk_weights)


def _pad_intermediate(quantized, width):
    q, scales = quantized
    if q.dtype != torch.int8 or scales.dtype != torch.float32:
        raise ValueError("W4A8 activation requires INT8 values and FP32 scales")
    if q.shape[-1] > width:
        raise ValueError("W4A8 activation exceeds packed intermediate width")
    if q.shape[-1] == width:
        return quantized
    return torch.nn.functional.pad(q, (0, width - q.shape[-1])), scales


def _quantize_contiguous_gateup(layer, gateup, quant_buffers=None):
    from lightop.activation import fuse_silu_mul_quant

    widths = getattr(layer, "_hcu_w4a8_hipc_output_sizes", None)
    if widths is not None:
        gateup = gateup[:, : widths[0]].contiguous()
    config = layer.moe_runner_config
    if quant_buffers is not None:
        q, scales = quant_buffers
        _fuse_silu_mul_clamp_quant(gateup, config.swiglu_limit, output=q, scales=scales)
        quantized = q, scales
    elif config.swiglu_limit is None:
        if (
            getattr(layer.quant_method, "hcu_glm_loop_w4a8_ep", False)
            and gateup.is_cuda and gateup.size(0) <= 128
        ):
            from hcu_sglang.glm54.ops import swiglu

            quantized = swiglu(gateup)
        else:
            quantized = fuse_silu_mul_quant(gateup)
    else:
        quantized = _fuse_silu_mul_clamp_quant(gateup, config.swiglu_limit)
    return _pad_intermediate(
        quantized, getattr(layer, "w4a8_padded_intermediate_size", quantized[0].shape[-1])
    )


def _contiguous_expert_gemms(layer, grouped_x, grouped_scales, gateup, down, m_indices, quant_buffers=None):
    from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc

    m_grouped_w4a8_gemm_nt_contiguous_hipc(
        (grouped_x, grouped_scales),
        (layer.w13_weight, layer.w13_weight_scale),
        gateup,
        m_indices,
    )
    quantized = _quantize_contiguous_gateup(layer, gateup, quant_buffers)
    m_grouped_w4a8_gemm_nt_contiguous_hipc(
        quantized, (layer.w2_weight, layer.w2_weight_scale), down, m_indices
    )
    widths = getattr(layer, "_hcu_w4a8_hipc_output_sizes", None)
    return down if widths is None else down[:, : widths[1]].contiguous()


def run_contiguous_moe_core(layer, dispatch, *, humming_gemm=None):
    context = getattr(layer, "_dsv41_fixed_graph", None)
    if context is not None and humming_gemm is None:
        return DeepEPNormalCombineInput(
            context.experts(layer), dispatch.topk_ids, dispatch.topk_weights
        )
    from hcu_sglang.layers.moe.dsv41_prefill_graph import (
        replay_contiguous_gemms,
        reusable_contiguous_workspace,
    )
    from hcu_sglang.layers.moe.deepep_fp8 import (
        _ep_gather_with_optional_lightop,
        _ep_scatter_with_optional_lightop,
        copy_list_to_gpu_no_ce,
        get_offloader,
    )

    x, scales, topk_ids, topk_weights, counts = dispatch
    if counts and any(count < 0 or count % 256 for count in counts):
        raise RuntimeError(
            f"W4A8 contiguous requires 256-aligned DeepEP expert counts, got {counts}"
        )
    total_rows = sum(counts) if counts else 0
    if total_rows == 0:
        if getattr(getattr(layer, "quant_method", None), "hcu_glm_loop_w4a8_ep", False):
            return DeepEPNormalCombineInput(torch.zeros_like(x, dtype=torch.bfloat16), topk_ids, topk_weights)
        return DeepEPNormalCombineInput(x.bfloat16(), topk_ids, topk_weights)
    if x.dtype != torch.int8 or scales is None or scales.dtype != torch.float32:
        raise RuntimeError("SlimQuant W4A8 contiguous HIPC requires INT8 activations and FP32 scales")

    if get_offloader().forbid_copy_engine_usage:
        counts_device = copy_list_to_gpu_no_ce(counts)
    else:
        counts_device = torch.tensor(counts, dtype=torch.int32, pin_memory=True).to(
            x.device, non_blocking=True
        )

    gate_width = layer.w13_weight_scale.size(1)
    with reusable_contiguous_workspace(
        x, scales, total_rows, gate_width, layer.w2_weight_scale.size(1)
    ) as workspace:
        if workspace is None:
            grouped_x = x.new_empty((total_rows, x.shape[1]))
            grouped_scales = scales.new_empty((total_rows, 1))
        else:
            grouped_x, grouped_scales, gateup, down = workspace
        if humming_gemm is not None:
            offsets = counts_device.new_zeros(len(counts) + 1)
            torch.cumsum(counts_device, dim=0, dtype=torch.int32, out=offsets[1:])
            grouped_x.zero_()
            grouped_scales.zero_()
        m_indices, output_index = _ep_scatter_with_optional_lightop(
            x, scales, topk_ids, counts_device, grouped_x, grouped_scales, total_rows,
            counts_are_aligned=True,
        )
        if workspace is None:
            gateup = x.new_empty((total_rows, gate_width), dtype=torch.bfloat16)
        arena = getattr(layer, "_dsv41_compute_graph", None)
        replayed = False
        if humming_gemm is not None:
            humming_gemm(
                grouped_x, layer.w13_weight, grouped_scales, layer.w13_weight_scale,
                expert_layout=offsets, gemm_type="grouped_contiguous", outputs=gateup,
            )
            del grouped_x, grouped_scales
            q, scales = _quantize_contiguous_gateup(layer, gateup)
            del gateup
            down = humming_gemm(
                q, layer.w2_weight, scales, layer.w2_weight_scale,
                expert_layout=offsets, gemm_type="grouped_contiguous",
                outputs=down if workspace is not None else None,
            )
            del q
        elif (
            workspace is not None
            and arena is not None
            and layer.moe_runner_config.activation == "silu"
            and layer.moe_runner_config.swiglu_limit == 10.0
            and layer.w4a8_padded_intermediate_size == 2304
            and getattr(layer, "_hcu_w4a8_hipc_output_sizes", (4608, 5120)) == (4608, 5120)
        ):
            def run(rows, indices, quant_buffers=None):
                return _contiguous_expert_gemms(
                    layer, arena.a[:rows], arena.scale[:rows], arena.gate[:rows],
                    arena.down[:rows], indices, quant_buffers,
                )

            replayed = replay_contiguous_gemms(layer, m_indices, run, down)
        if humming_gemm is None and not replayed:
            from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc

            m_grouped_w4a8_gemm_nt_contiguous_hipc(
                (grouped_x, grouped_scales),
                (layer.w13_weight, layer.w13_weight_scale),
                gateup,
                m_indices,
            )
            del grouped_x, grouped_scales
            quantized = _quantize_contiguous_gateup(layer, gateup)
            del gateup
            if workspace is None:
                down = x.new_empty((total_rows, layer.w2_weight_scale.size(1)), dtype=torch.bfloat16)
            m_grouped_w4a8_gemm_nt_contiguous_hipc(
                quantized, (layer.w2_weight, layer.w2_weight_scale), down, m_indices
            )
            del quantized
            widths = getattr(layer, "_hcu_w4a8_hipc_output_sizes", None)
            if widths is not None:
                down = down[:, : widths[1]].contiguous()
        result = x.new_empty(x.shape, dtype=torch.bfloat16)
        _ep_gather_with_optional_lightop(down, topk_ids, topk_weights, output_index, result)
    return DeepEPNormalCombineInput(result, topk_ids, topk_weights)


def run_glm_humming_ll(layer, dispatch, gemm):
    from hcu_sglang.layers.moe.deepep_current import record_combine_input_ready_event
    from hcu_sglang.glm54.ops import swiglu

    x, scales, ids, weights, counts, expected = dispatch[:6]
    if scales.shape == x.shape[:-1]:
        scales = scales.unsqueeze(-1)
    if (
        scales.dtype != torch.float32 or scales.shape != (*x.shape[:-1], 1)
        or counts.shape != (x.size(0),)
        or counts.dtype != torch.int32
        or not all(t.is_contiguous() and t.device == x.device for t in (x, scales, counts))
    ):
        raise ValueError("Humming LL requires contiguous per-expert counts and FP32 row scales")
    if layer.moe_runner_config.swiglu_limit is not None:
        raise ValueError("GLM Loop N32 LL requires unclamped SwiGLU")
    # Use local TopK assignments as a balanced-load estimate, never as row bounds.
    # The device counts remain authoritative for skew, padding and empty experts.
    # MoRI normal returns received IDs, not the source assignments.
    mori = getattr(layer.dispatcher, "hcu_mori_hipc", False)
    hint = 0 if mori and layer.dispatcher.engine.normal else ids.numel()
    gate = gemm(
        x, layer.w13_weight, scales, layer.w13_weight_scale,
        expert_layout=counts, gemm_type="grouped_masked", valid_shape_m=hint,
    )
    if expected <= 128:
        q, qs = swiglu(gate, counts)
    else:
        from lightop.activation import fuse_silu_mul_quant_ep

        q, qs = fuse_silu_mul_quant_ep(
            gate, tokens_per_expert=counts, expect_m=min(expected, x.size(1))
        )
    out = gemm(
        q, layer.w2_weight, qs, layer.w2_weight_scale,
        expert_layout=counts, gemm_type="grouped_masked", valid_shape_m=hint,
    )
    if not getattr(layer.dispatcher, "hcu_mori_hipc", False):
        record_combine_input_ready_event(layer.dispatcher, dispatch)
    return DeepEPLLCombineInput(out, ids, weights)
