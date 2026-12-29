import ctypes as ct
import logging
import math
import os
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch
from sglang.srt.environ import envs

from . import draft_prefill

PMLA_R1_SCHED = os.environ.get("SGLANG_HCU_PMLA_R1_SCHED", "0") == "1"
UK_AG_OVERLAP = os.environ.get("SGLANG_HCU_CP_UK_AG_OVERLAP", "0") == "1"
CP_MROPE = os.environ.get("SGLANG_HCU_CP_MROPE", "1") == "1"
BMM_OVERLAP = os.environ.get("SGLANG_HCU_CP_BMM_OVERLAP", "0") == "1"
if UK_AG_OVERLAP and BMM_OVERLAP:
    logging.getLogger(__name__).warning(
        "SGLANG_HCU_CP_UK_AG_OVERLAP takes priority over SGLANG_HCU_CP_BMM_OVERLAP "
        "on eligible CP calls. Other calls keep CP_BMM_OVERLAP."
    )
STRIDED_STORE = os.environ.get("SGLANG_HCU_G128_STRIDED_STORE", "1") == "1"


@lru_cache(None)
def lib(name):
    return ct.CDLL(str(Path(__file__).parent / "lib" / (name + ".so")))


def launch(module, symbol, tensors, *args):
    device = tensors[0].device
    if device.type != "cuda" or not torch.version.hip:
        raise ValueError("GLM54 requires HIP")
    ptrs = []
    for index, t in enumerate(tensors):
        strided_q = (
            module == "pmla_r1"
            and symbol in ("launch_split", "launch_split_sched", "launch_split_v34")
            and index < 2
        )
        if module == "qlora_rms_int8" and index == 0:
            strided_q = True
        if module == "mrope":
            strided_q = (
                (symbol == "run_rope_joined" and index in (2, 3, 7))
                or (symbol == "run_store_g128" and index in (1, 2))
                or (symbol == "run_cp_mrope" and index in (0, 1))
            )
        if t is not None and (
            t.device != device or (not strided_q and not t.is_contiguous())
        ):
            raise ValueError(f"{symbol}: device or stride")
        ptrs.append(ct.c_void_p(t.data_ptr() if t is not None else 0))
    with torch.cuda.device(device):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = getattr(lib(module), symbol)(*ptrs, *args, stream)
        if rc:
            raise RuntimeError(f"{symbol} returned {rc}")


def blend(original, cycle_output, cycle_input, beta):
    from . import gfx938

    z, x = cycle_output, cycle_input
    if (
        x is None
        or beta is None
        or z.ndim != 2
        or z.shape != x.shape
        or beta.shape != (z.size(0), 1)
        or not z.numel()
        or not z.is_cuda
        or not gfx938(z.device)
        or not all(
            t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, z, beta)
        )
    ):
        return original(z, x, beta)
    result = torch.empty_like(z)
    launch("loop", "run_blend", (z, x, beta, result), *z.shape)
    return result


def mla_prefix(table, valid):
    if not (
        table.ndim == 2 and table.numel() and table.is_contiguous()
        and table.dtype in (torch.int32, torch.int64)
        and valid.shape == (table.size(0),) and valid.dtype == torch.bool
        and valid.device == table.device and valid.is_contiguous()
        and hasattr(lib("loop"), "run_mla_prefix")
    ):
        return table.masked_fill(~valid[:, None] | (table <= 0), -1)
    prefix = torch.empty_like(table)
    launch(
        "loop", "run_mla_prefix", (table, valid, prefix), *table.shape, table.element_size()
    )
    return prefix


def slots(table, requests, positions, valid, indices, window, mapping=None):
    rows, width = indices.shape
    if not (
        table.ndim == 2
        and table.dtype == indices.dtype == torch.int32
        and valid.dtype == torch.bool
        and valid.numel() == requests.numel() == positions.numel() == rows
        and rows
        and width
        and window >= 0
    ):
        raise ValueError("Loop table or rows")
    prefix = torch.empty_like(indices, memory_format=torch.contiguous_format)
    swa = indices.new_empty((rows, window))
    inputs = (
        table,
        requests.int().contiguous(),
        positions.long().contiguous(),
        valid.contiguous(),
        indices.contiguous(),
        prefix,
        swa,
    )
    sizes = (*table.shape, width, window, rows)
    if mapping is None:
        launch("loop", "run_slots", inputs, *sizes)
    else:
        if (
            mapping.ndim != 1 or mapping.dtype not in (torch.int32, torch.int64)
            or not 0 < mapping.numel() <= 2147483647
        ):
            raise ValueError("Invalid full-to-SWA mapping")
        launch(
            "loop", "run_slots_swa", (*inputs, mapping), *sizes,
            mapping.numel(), mapping.element_size(),
        )
    return prefix, swa


@lru_cache(None)
def _uk_stream(device):
    # NextN may have no alt_stream. Never borrow an indexer/collective stream.
    return torch.cuda.Stream(device=device)


class _UKCall:
    pending = None

    def join(self):
        if self.pending is not None:
            main, side = self.pending
            main.wait_stream(side)
            self.pending = None


_uk_call = ContextVar("glm54_uk_call", default=None)


def uk_scope(original, attn, *args, **kwargs):
    # One scope spans prepare AND core. Split execution without this scope
    # stays synchronous. Do not retain tensors on the module or the batch.
    batch = args[2] if len(args) > 2 else kwargs.get("forward_batch")
    if not getattr(attn, "loop_force_mla", False) or getattr(batch, "attn_cp_metadata", None) is None:
        return original(attn, *args, **kwargs)
    call = _UKCall()
    token = _uk_call.set(call)
    try:
        return original(attn, *args, **kwargs)
    finally:
        _uk_call.reset(token)
        call.join()  # errors and early exits, normally already joined at R1


def use_uk_overlap():
    return UK_AG_OVERLAP and _uk_call.get() is not None and draft_prefill.active() is None


def join_uk():
    call = _uk_call.get()
    if call is not None:
        call.join()


def cp_absorb(rot, positions, nope, weight, q, k, side, *, overlap_uk=False):
    """Return None for the ordinary BMM + framework rotary path."""
    rows = nope.shape[0]
    axes = getattr(rot, "axis_map", None)
    cache = getattr(rot, "cos_sin_cache", None)
    if not (
        CP_MROPE
        and rows
        and q is not None
        and k is not None
        and nope.shape == (rows, 64, 192)
        and weight.shape == (64, 192, 512)
        and q.shape == (rows, 64, 64)
        and k.shape == (rows, 1, 64)
        and q.dtype == k.dtype == nope.dtype == weight.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == 1
        and q.stride(1) >= 64
        and q.stride(0) >= q.stride(1) * 64
        and k.stride(0) >= 64
        and getattr(rot, "mrope_interleaved_glm", False)
        and rot.head_size == rot.rotary_dim == 64
        and axes is not None
        and axes.shape == (32,)
        and axes.dtype == torch.int64
        and cache is not None
        and cache.ndim == 2
        and cache.shape[1] == 64
        and cache.dtype in (torch.float32, torch.bfloat16)
        and positions.shape in ((rows,), (3, rows))
        and positions.dtype in (torch.int32, torch.int64)
        and all(t.device == q.device for t in (k, axes, cache, positions, nope, weight))
    ):
        return None
    # Allocate on the caller's stream. Join even if BMM enqueue fails.
    qo, ko = q.new_empty(q.shape), k.new_empty(k.shape)

    def rotate():
        trig = cache[positions].to(q.dtype).contiguous()
        launch(
            "mrope",
            "run_cp_mrope",
            (q, k, trig, axes.contiguous(), qo, ko),
            rows,
            ct.c_int64(q.stride(0)),
            ct.c_int64(q.stride(1)),
            ct.c_int64(k.stride(0)),
            int(positions.ndim == 2) | (int(rot.is_neox_style) << 1),
        )

    call = _uk_call.get() if overlap_uk else None
    if call is not None:
        main = torch.cuda.current_stream(q.device)
        bmm_stream = _uk_stream(q.device)
        lhs = nope.transpose(0, 1)
        product = nope.new_empty((lhs.size(0), rows, weight.size(2)))
        bmm_stream.wait_stream(main)
        call.pending = main, bmm_stream
        # record_stream on the split view covers the projection's storage.
        lhs.record_stream(bmm_stream)
        weight.record_stream(bmm_stream)
        product.record_stream(bmm_stream)
        with torch.cuda.stream(bmm_stream):
            torch.bmm(lhs, weight, out=product)
        rotate()
    elif BMM_OVERLAP and side is not None:
        current = torch.cuda.current_stream(q.device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                rotate()
            product = torch.bmm(nope.transpose(0, 1), weight)
        finally:
            current.wait_stream(side)
    else:
        product = torch.bmm(nope.transpose(0, 1), weight)
        rotate()
    return product, qo, ko


def rope(
    loc,
    x,
    k,
    pool,
    group,
    *,
    q=None,
    joined=None,
    coords=None,
    trig=None,
    axes=None,
    neox=True,
    native=False,
    skip_zero=False,
    strided=False,
):
    rows = loc.numel()
    if joined is not None and q is None:
        raise ValueError("Missing rotary input for joined query")
    if not (
        group in (0, 32, 128)
        and pool.is_contiguous()
        and rows
        and pool.dtype == (torch.uint8 if group else torch.bfloat16)
        and pool.shape[-1] == (656 if group else 576)
        and x.numel() == rows * 512
        and k.numel() == rows * 64
        and x.dtype == k.dtype == torch.bfloat16
        and loc.dtype in (torch.int32, torch.int64)
        and x.data_ptr() % 4 == pool.data_ptr() % 4 == 0
    ):
        raise ValueError("GLM54 KV producer layout")
    if (
        strided
        and STRIDED_STORE
        and group == 128
        and q is None
        and x.shape in ((rows, 512), (rows, 1, 512))
        and k.shape in ((rows, 64), (rows, 1, 64))
        and x.stride(-1) == k.stride(-1) == 1
        and x.stride(0) >= 512
        and x.stride(0) % 2 == 0
        and k.stride(0) >= 64
        and (not x.is_contiguous() or not k.is_contiguous())
    ):
        launch(
            "mrope",
            "run_store_g128",
            (loc.long().contiguous(), x, k, pool),
            rows,
            pool.numel() // 656,
            16 * skip_zero,
            ct.c_int64(x.stride(0)),
            ct.c_int64(k.stride(0)),
        )
        return None
    result = None
    heads = flags = npos = 0
    if q is not None:
        if not (
            q.ndim == 3
            and q.shape[0] == rows
            and q.size(2) == 64
            and q.dtype == torch.bfloat16
            and coords.shape in ((rows,), (3, rows))
            and coords.dtype in (torch.int32, torch.int64)
            and trig.ndim == 2
            and trig.size(1) == 64
            and trig.size(0) > 0
            and trig.dtype in (torch.bfloat16, torch.float32)
            and (axes is None or (axes.dtype == torch.int64 and axes.shape == (32,)))
        ):
            raise ValueError("GLM54 rotary layout")
        flags = (
            (coords.ndim == 2)
            + 2 * (trig.dtype == torch.float32)
            + 4 * neox
            + 8 * native
        )
        heads, npos = q.size(1), trig.size(0)
        coords = coords.long().contiguous()
        if joined is not None:
            if not (
                group == 128 and heads > 0 and joined.shape == (rows, heads, 576)
                and joined.dtype == q.dtype and joined.is_contiguous()
                and q.stride(2) == 1 and q.stride(1) >= 64
                and q.stride(0) >= heads * q.stride(1)
                and k.shape in ((rows, 1, 64), (rows, 64))
                and k.stride(-1) == 1 and k.stride(0) >= 64
                and all(
                    not torch._C._overlaps(joined, t)
                    for t in (loc, x, k, pool, q, coords, trig, axes) if t is not None
                )
            ):
                raise ValueError("GLM54 joined query layout")
            result = joined[..., 512:]
            launch(
                "mrope", "run_rope_joined",
                (loc.long().contiguous(), x.contiguous(), k, q, coords, trig, axes, result, pool),
                heads, flags + 16 * skip_zero, npos, pool.numel() // 656, rows,
                ct.c_int64(q.stride(0)), ct.c_int64(q.stride(1)), ct.c_int64(k.stride(0)),
            )
            return result
        q = q.contiguous()
        result = torch.empty_like(q)
    launch(
        "mrope",
        "run_rope",
        (
            loc.long().contiguous(),
            x.contiguous(),
            k.contiguous(),
            q,
            coords,
            trig,
            axes,
            result,
            pool,
        ),
        heads,
        flags + 16 * skip_zero,
        npos,
        pool.numel() // pool.size(-1),
        rows,
        group,
    )
    return result


def unpack(a, b):
    if any(
        t.dtype != torch.uint8 or t.ndim != 2 or t.shape[1] != 656 or t.data_ptr() % 16
        for t in (a, b)
    ):
        raise ValueError("656B requires explicit G32/G128")
    u, v = [
        torch.empty((len(t), 576), device=a.device, dtype=torch.bfloat16)
        for t in (a, b)
    ]
    launch("pmla_r1", "convert", (a, b, u, v), len(a), len(b))
    return u, v


def _prefill_outputs(q, a, b, i, j):
    rows = q.size(0)
    if not (
        rows
        and a.ndim == b.ndim == 2
        and a.size(1) == b.size(1) == 576
        and len(a)
        and len(b)
        and all(t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0 for t in (q, a, b))
        and i.shape == (rows, 2048)
        and j.ndim == 2
        and j.size(0) == rows
        and j.size(1) in (0, 128, 512)
        and i.dtype == j.dtype == torch.int32
    ):
        raise ValueError("GLM54 PMLA layout")
    out = q.new_empty((rows, 64, 512))
    lse = q.new_empty((rows, 64), dtype=torch.float32)
    return out, lse


def prefill(q, a, b, i, j, scale):
    rows = q.size(0)
    if q.shape != (rows, 64, 576):
        raise ValueError("GLM54 PMLA packed query")
    out, lse = _prefill_outputs(q, a, b, i, j)
    launch(
        "pmla_r1",
        "launch",
        (q, a, b, i, j if j.numel() else i, out, lse),
        rows,
        len(a),
        len(b),
        j.size(1),
        ct.c_float(scale),
        1,  # GLM Loop empty bank LSE is negative infinity.
    )
    return out, lse


def _vector_query(t):
    # Each lane reads a 16-byte vector. Only normalize an incompatible view.
    if t.stride(2) != 1 or (t.data_ptr() | (t.stride(0) * 2) | (t.stride(1) * 2)) & 15:
        return t.clone(memory_format=torch.contiguous_format)
    return t


@draft_prefill.tail_pmla
def prefill_split(nope, rotary, a, b, i, j, scale):
    rows = nope.size(0)
    if not (
        nope.shape == (rows, 64, 512)
        and rotary.shape == (rows, 64, 64)
        and nope.dtype == rotary.dtype == torch.bfloat16
        and nope.device == rotary.device
    ):
        raise ValueError("GLM54 PMLA split query")
    nope, rotary = _vector_query(nope), _vector_query(rotary)
    out, lse = _prefill_outputs(nope, a, b, i, j)
    keep = envs.SGLANG_HCU_PMLA_R1_V34.get()
    if keep in (2, 4):
        symbol = "launch_split_v34"
    else:
        keep = 0
        symbol = "launch_split_sched" if PMLA_R1_SCHED else "launch_split"
    launch(
        "pmla_r1",
        symbol,
        (nope, rotary, a, b, i, j if j.numel() else i, out, lse),
        rows,
        len(a),
        len(b),
        j.size(1),
        ct.c_float(scale),
        1,
        *(ct.c_int64(s) for t in (nope, rotary) for s in t.stride()[:2]),
        keep,
    )
    return out, lse


def qkv_rms_int8(packed, weight, kv_weight, eps, kv_eps):
    from . import gfx938

    if packed.ndim != 2:
        return None
    rows = packed.size(0)
    if not (
        packed.shape == (rows, 2624) and rows > 0
        and weight.shape == (2048,) and kv_weight.shape == (512,)
        and all(
            t.dtype == torch.bfloat16 and t.device == packed.device
            and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (packed, weight, kv_weight)
        )
        and all(math.isfinite(e) and e > 0 for e in (eps, kv_eps))
        and packed.is_cuda and gfx938(packed.device)
        and hasattr(lib("qlora_rms_int8"), "qkv_rms_int8")
    ):
        return None
    norm = packed.new_empty((rows, 2048))
    q = torch.empty_like(norm, dtype=torch.int8)
    scales = packed.new_empty((rows, 1), dtype=torch.float32)
    kv = packed.new_empty((rows, 512))
    launch(
        "qlora_rms_int8", "qkv_rms_int8", (packed, weight, kv_weight, norm, q, scales, kv),
        rows, ct.c_float(eps), ct.c_float(kv_eps),
    )
    return (norm, q, scales), kv


def qlora_rms_int8(x, weight, eps):
    from . import gfx938

    if not (
        x.ndim == 2 and 0 < x.size(0) <= 2147483647 and x.size(1) == 2048
        and x.dtype == weight.dtype == torch.bfloat16 and weight.shape == (2048,)
        and weight.device == x.device and weight.is_contiguous()
        and x.stride(1) == 1 and 2048 <= x.stride(0) <= 2147483647
        and x.stride(0) % 8 == 0 and (x.data_ptr() | weight.data_ptr()) % 16 == 0
        and math.isfinite(eps) and eps > 0
        and x.is_cuda and gfx938(x.device)
    ):
        return None
    norm = x.new_empty(x.shape)
    q = x.new_empty(x.shape, dtype=torch.int8)
    scales = x.new_empty((x.size(0), 1), dtype=torch.float32)
    launch(
        "qlora_rms_int8", "qlora_rms_int8", (x, weight, norm, q, scales),
        x.size(0), x.stride(0), ct.c_float(eps),
    )
    return norm, q, scales


def swiglu(x, counts=None, *, separate_quant=False):
    if x.ndim not in (2, 3) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("SwiGLU requires contiguous BF16 gate/up")
    experts, capacity = x.shape[:-1] if x.ndim == 3 else (1, x.size(0))
    if counts is not None and (
        counts.shape != (experts,)
        or counts.dtype != torch.int32
        or counts.device != x.device
    ):
        raise ValueError("Expected one INT32 count per expert")
    width = x.size(-1) // 2
    if x.size(-1) % 16 or not 0 < width <= 6144:
        raise ValueError("Invalid GLM SwiGLU width")
    q = x.new_empty((*x.shape[:-1], width), dtype=torch.int8)
    scales = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
    compact = (
        counts is not None and x.ndim == 3
        and envs.SGLANG_HCU_COMPACT_SWIGLU_QUANT.get()
    )
    launch(
        "fused_swiglu_quant",
        "swiglu_compact" if compact else "swiglu",
        (x, counts, q, scales),
        experts,
        capacity,
        width,
        int(separate_quant),
    )
    return q, scales
