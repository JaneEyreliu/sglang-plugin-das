import ctypes as ct
from contextvars import ContextVar

import torch

from . import gfx938
from .ops import lib

_prefill = ContextVar("glm54_prefill", default=False)


def prepare(original, self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    weight = getattr(getattr(self, "lm_head", None), "weight", None)
    if (
        weight is not None
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.size(1) == 6144
        and gfx938(weight.device)
    ):
        from humming.ops.hip_w16a16 import PackedW16A16LMHead, W16A16ScheduleId

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack GLM vocabulary before graph capture")
        previous = getattr(weight, "_glm54_projection", None)
        projection = PackedW16A16LMHead(weight)
        # One wave per N32 panel, including the tail of a TP vocabulary shard.
        # Avoid split-K partials when selecting between near-tied logits.
        projection.schedule = W16A16ScheduleId.DENSE_N32_W1
        if previous is not None:
            if previous.packed.shape != projection.packed.shape:
                raise RuntimeError(
                    "Vocabulary shard changed, rebuild the model and graphs"
                )
            previous.packed.copy_(projection.packed)
        else:
            weight._glm54_projection = projection
    return result


def scope(original, self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
    mode = logits_metadata.forward_mode
    token = _prefill.set(
        mode.is_extend_without_speculative() and not self._is_lm_head_vp(lm_head)
    )
    try:
        return original(self, hidden_states, lm_head, logits_metadata, *args, **kwargs)
    finally:
        _prefill.reset(token)


def matmul(x, w, out=None, index=-1):
    if not (
        x.is_cuda
        and torch.version.hip
        and x.ndim == w.ndim == 2
        and x.size(1) == w.size(1)
        and x.device == w.device
        and x.dtype == w.dtype == torch.bfloat16
        and x.numel()
        and w.numel()
        and x.is_contiguous()
        and w.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    m, k = x.shape
    n = w.size(0)
    if out is None:
        out = x.new_empty((m, n), dtype=torch.float32)
    elif not (
        out.device == x.device
        and out.dtype == torch.float32
        and out.shape == (m, n)
        and out.is_contiguous()
        and not any(torch._C._overlaps(out, t) for t in (x, w))
    ):
        return None
    selected = ct.c_int(-1)
    with torch.cuda.device(x.device):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = lib("lm").run_lm(
            *(ct.c_void_p(t.data_ptr()) for t in (x, w, out)),
            m,
            n,
            k,
            index,
            ct.byref(selected),
            stream,
        )
    if rc == 1 and index < 0:
        return None
    if rc:
        raise RuntimeError(f"hipBLASLt error {rc} for solution {index}")
    return out, selected.value


def compute(original, self, hidden_states, lm_head, embedding_bias=None, *, out=None):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    if (
        embedding_bias is None
        and hasattr(lm_head, "weight")
        and (self.use_fp32_lm_head or self.use_fp32_lm_head_output)
        and hidden_states.size(-1) == 6144
        and not hasattr(lm_head, "apply_lora")
        and not torch.compiler.is_compiling()
        and not should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )
    ):
        projection = getattr(lm_head.weight, "_glm54_projection", None)
        if (
            projection is not None
            and hidden_states.numel()
            and hidden_states.dtype == torch.bfloat16
        ):
            # Only the measured TP vocabulary tile shapes prefer native FP32.
            if (
                self.use_fp32_lm_head
                and projection.vocab_size == 9680
                and hidden_states.size(0) in (256, 320, 384, 480, 512, 768)
            ):
                return original(self, hidden_states, lm_head, embedding_bias, out=out)
            x = hidden_states.contiguous()
            if out is not None and (
                out.shape != (x.size(0), projection.vocab_size)
                or out.dtype != torch.float32
                or not out.is_contiguous()
            ):
                out = None
            if _prefill.get() and x.size(0) >= 16384:
                result = matmul(x, lm_head.weight, out)
                if result is not None:
                    return result[0]
            if out is None:
                out = x.new_empty(
                    (x.size(0), projection.vocab_size), dtype=torch.float32
                )
            return projection(x, outputs=out)
    return original(self, hidden_states, lm_head, embedding_bias, out=out)
