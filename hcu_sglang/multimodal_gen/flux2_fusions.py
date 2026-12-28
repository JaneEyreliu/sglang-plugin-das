from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_gate_add(
    residual, update, gate, output, elements, width: tl.constexpr, block: tl.constexpr
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < elements
    r = tl.load(residual + index, valid, 0).to(tl.float32)
    u = tl.load(update + index, valid, 0).to(tl.float32)
    g = tl.load(gate + index % width).to(tl.float32)
    product = (u * g).to(tl.bfloat16).to(tl.float32)
    tl.store(output + index, (r + product).to(tl.bfloat16), valid)


@triton.jit
def _modulate(
    normalized,
    scale,
    shift,
    output,
    elements,
    width: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < elements
    column = index % width
    x = tl.load(normalized + index, valid, 0).to(tl.float32)
    s = tl.load(scale + column).to(tl.float32)
    t = tl.load(shift + column).to(tl.float32)
    multiplier = (1.0 + s).to(tl.bfloat16).to(tl.float32)
    scaled = (x * multiplier).to(tl.bfloat16).to(tl.float32)
    modulated = (scaled + t).to(tl.bfloat16)
    tl.store(output + index, modulated, valid)


def residual_gate_add_hcu(residual, update, gate):
    output = torch.empty_like(residual)
    block = 1024
    with torch.cuda.device(residual.device):
        _residual_gate_add[(triton.cdiv(residual.numel(), block),)](
            residual, update, gate, output, residual.numel(), residual.shape[-1],
            block, enable_fp_fusion=False,
        )
    return output


def norm_modulate_hcu(normalized, scale, shift):
    output = torch.empty_like(normalized)
    block = 1024
    with torch.cuda.device(normalized.device):
        _modulate[(triton.cdiv(normalized.numel(), block),)](
            normalized, scale, shift, output,
            normalized.numel(), normalized.shape[-1], block,
            enable_fp_fusion=False,
        )
    return output


@triton.jit
def _qk_mean_128(x, block: tl.constexpr):
    square = x * x
    even, odd = tl.split(tl.reshape(square, (block, 32, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    group_sum = ((first + second) + third) + fourth
    for width in tl.static_range(16, 0, -1):
        if width == 16 or width == 8 or width == 4 or width == 2:
            lo, hi = tl.split(tl.reshape(group_sum, (block, width, 2)))
            group_sum = lo + hi
    lo, hi = tl.split(group_sum)
    return (lo + hi) * (1.0 / 128)


@triton.jit
def _qk_rmsnorm(
    query, key, query_weight, key_weight, query_out, key_out,
    rows: tl.constexpr, token_stride: tl.constexpr, heads: tl.constexpr,
    eps: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    column = tl.arange(0, 128)
    if tl.program_id(1) == 0:
        x_ptr, w_ptr, out_ptr = query, query_weight, query_out
    else:
        x_ptr, w_ptr, out_ptr = key, key_weight, key_out
    start = row // heads * token_stride + row % heads * 128
    x = tl.load(x_ptr + start[:, None] + column[None, :],
                mask=row[:, None] < rows, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + column).to(tl.float32)
    variance = _qk_mean_128(x, block)
    rstd = tl.rsqrt((variance + eps).to(tl.float64)).to(tl.float32)
    y = x * rstd[:, None] * weight[None, :]
    tl.store(out_ptr + row[:, None] * 128 + column[None, :],
             y, mask=row[:, None] < rows)


def qk_rmsnorm_hcu(query, key, query_weight, key_weight, eps):
    query_out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    key_out = torch.empty_like(query_out)
    block = 16
    rows = query.shape[1] * query.shape[2]
    with torch.cuda.device(query.device):
        _qk_rmsnorm[(triton.cdiv(rows, block), 2)](
            query, key, query_weight, key_weight, query_out, key_out,
            rows, query.stride(1), query.shape[2], eps, block,
            num_warps=4, enable_fp_fusion=False,
        )
    return query_out, key_out
