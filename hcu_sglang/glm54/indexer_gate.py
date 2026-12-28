import ctypes as ct

import torch

from .ops import launch, lib

_warmed_devices = set()


def try_indexer_gate(indexer, x, q_scale):
    if (
        indexer.glm5_next_fp32_head_gates
        or indexer.hcu_glm_dsa_bf16_head_gates
        or indexer.use_dsa_indexer_fusion
        or indexer.n_heads != 32
        or indexer.softmax_scale != 128**-0.5
        or torch.compiler.is_compiling()
        or not torch.version.hip
        or x is None
        or q_scale is None
    ):
        return None
    proj = indexer.weights_proj
    if (
        getattr(proj, "set_lora", False)
        or getattr(proj, "quant_config", None) is not None
        or proj.bias is not None
    ):
        return None
    w = proj.weight
    if not (
        x.is_cuda
        and x.ndim == 2
        and 0 < x.shape[0] <= 64
        and x.shape[1] == 6144
        and w.shape == (32, 6144)
        and q_scale.shape == (x.shape[0], 32, 1)
        and x.device == w.device == q_scale.device
        and x.dtype == w.dtype == torch.bfloat16
        and q_scale.dtype == torch.float32
        and x.is_contiguous()
        and w.is_contiguous()
        and q_scale.is_contiguous()
        and not (x.data_ptr() | w.data_ptr()) & 15
        and not q_scale.data_ptr() & 3
    ):
        return None
    props = torch.cuda.get_device_properties(x.device)
    if (
        getattr(props, "gcnArchName", "").split(":")[0] not in ("gfx936", "gfx938")
        or props.multi_processor_count <= 0
    ):
        return None
    if x.device not in _warmed_devices:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
        try:
            if not hasattr(lib("indexer_gate"), "indexer_gate_proj"):
                return None
        except OSError:
            return None
    out = torch.empty_like(q_scale)
    rows = x.shape[0]
    launch(
        "indexer_gate",
        "indexer_gate_proj",
        (x, w, q_scale, out),
        ct.c_size_t(rows),
        min(rows, props.multi_processor_count * 8),
    )
    _warmed_devices.add(x.device)
    return out
