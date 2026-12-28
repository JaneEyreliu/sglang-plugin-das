"""Fused Conv1D, Q/K normalization and gates for Qwen TP2 VERIFY4."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch


STEPS = 4
HEAD = 128
Q_HEADS = 8
QWIDTH = Q_HEADS * HEAD

@triton.jit
def _reference_norm(v):
    # AITER's aligned BF16 load gives two adjacent channels per wave64 lane.
    # gfx936 reduces a wave with DPP row_shr 8/4/2/1, then combines 16-lane rows.
    sq = v * v
    pairs = tl.sum(tl.reshape(sq, (64, 2)), axis=1)
    sums8 = tl.sum(tl.reshape(pairs, (4, 2, 8)), axis=1)
    sums4 = tl.sum(tl.reshape(sums8, (4, 2, 4)), axis=1)
    sums2 = tl.sum(tl.reshape(sums4, (4, 2, 2)), axis=1)
    rows = tl.sum(tl.reshape(sums2, (4, 2)), axis=1)
    halves = tl.sum(tl.reshape(rows, (2, 2)), axis=1)
    total = tl.sum(halves, axis=0)
    return tl.rsqrt(total + 1e-6)


@triton.jit
def _hip_exp(x):
    exponent = x * 1.4426950408889634
    subnormal = exponent < -126.0
    adjusted = exponent + tl.where(subnormal, 64.0, 0.0)
    value = tl.inline_asm_elementwise("v_exp_f32_e32 $0, $1", "=v,v", [adjusted],
                                      dtype=tl.float32, is_pure=True, pack=1)
    tiny_scale = tl.full((), 0x1f800000, tl.int32).to(tl.float32, bitcast=True)
    return value * tl.where(subnormal, tiny_scale, 1.0)


@triton.jit
def _hip_log(x):
    lg = tl.inline_asm_elementwise("v_log_f32_e32 $0, $1", "=v,v", [x],
                                   dtype=tl.float32, is_pure=True, pack=1)
    hi = tl.full((), 0x3f317217, tl.int32).to(tl.float32, bitcast=True)
    lo = tl.full((), 0x3377d1cf, tl.int32).to(tl.float32, bitcast=True)
    prod = lg * hi
    err = tl.fma(lg, hi, -prod)
    correction = tl.fma(lg, lo, err)
    return tl.fma(lg, hi, correction)


@triton.jit
def _load_prefix(qkvz, history, channels, first_row, position,
                 qkvz_stride: tl.constexpr, history_stride: tl.constexpr):
    old = history + (position + 3) * history_stride
    new = qkvz + (first_row + position) * qkvz_stride + channels
    return tl.load(tl.where(position < 0, old, new))


@triton.jit
def _bf16_pair(low, high):
    return low.to(tl.uint16, bitcast=True).to(tl.uint32) | (
        high.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
    )


@triton.jit
def _front(
    qkvz, ba, state, windows, weight, slots, dst, z,
    out_q, log4_k, beta_out, log4_decay, a_log, dt_bias,
    qkvz_s0: tl.constexpr, ba_s0: tl.constexpr,
    s0: tl.constexpr, s1: tl.constexpr, s2: tl.constexpr,
    m0: tl.constexpr, m2: tl.constexpr, m3: tl.constexpr,
    Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, TILE: tl.constexpr, Q_SCALE: tl.constexpr, GROUP: tl.constexpr,
    PACK_IO: tl.constexpr,
):
    request = tl.program_id(0)
    tile = tl.program_id(1)
    channel_start = tile * TILE
    lanes = tl.arange(0, TILE)
    c = channel_start + lanes
    first_row = request * 4
    first_step = tl.program_id(2) * GROUP if GROUP != 4 else 0
    slot = tl.load(slots + request).to(tl.int64)

    if channel_start < V:
        for offset in tl.static_range(GROUP):
            row = first_row + first_step + offset
            proj_z = tl.load(qkvz + row * qkvz_s0 + D + c)
            tl.store(z + row * V + c, proj_z)
    if channel_start == 0:
        gate_mask = lanes < H
        amplitude = _hip_exp(tl.load(a_log + lanes, gate_mask, other=0))
        bias = tl.load(dt_bias + lanes, gate_mask, other=0).to(tl.float32)
        for offset in tl.static_range(GROUP):
            row = first_row + first_step + offset
            gate_b = tl.load(ba + row * ba_s0 + lanes, gate_mask, other=0)
            beta = 1.0 / (1.0 + tl.exp(-gate_b.to(tl.float32)))
            tl.store(beta_out + row * H + lanes, beta, gate_mask)
            if slot >= 0:
                gate_a = tl.load(ba + row * ba_s0 + H + lanes, gate_mask, other=0)
                x = gate_a.to(tl.float32) + bias
                softplus = tl.where(x <= 20.0, _hip_log(1.0 + _hip_exp(x)), x)
                decay = _hip_exp(-amplitude * softplus)
                tl.store(log4_decay + row * H + lanes, decay, gate_mask)

    if slot < 0:
        # Legacy conv outputs are unspecified for a padded request.
        return
    s = state + slot * s0 + c * s1
    m = windows + request * m0 + c * m2
    if GROUP == 4:
        h0 = tl.load(s)
        h1 = tl.load(s + s2)
        h2 = tl.load(s + 2 * s2)
    else:
        h0 = _load_prefix(qkvz, s, c, first_row, first_step - 3, qkvz_s0, s2)
        h1 = _load_prefix(qkvz, s, c, first_row, first_step - 2, qkvz_s0, s2)
        h2 = _load_prefix(qkvz, s, c, first_row, first_step - 1, qkvz_s0, s2)
    if PACK_IO:
        pack = tl.load(weight.to(tl.pointer_type(tl.uint64)) + c)
        w0 = pack.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        w1 = (pack >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        w2 = (pack >> 32).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        w3 = (pack >> 48).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        row_pointer = qkvz + first_row * qkvz_s0 + c
        x0 = tl.load(row_pointer)
        x1 = tl.load(row_pointer + qkvz_s0)
        x2 = tl.load(row_pointer + 2 * qkvz_s0)
        x3 = tl.load(row_pointer + 3 * qkvz_s0)
        tl.store(m.to(tl.pointer_type(tl.uint32)), _bf16_pair(h1, h2))
        previous_input = tl.full((TILE,), 0.0, tl.bfloat16)
    else:
        w = weight + c * 4
        w0 = tl.load(w)
        w1 = tl.load(w + 1)
        w2 = tl.load(w + 2)
        w3 = tl.load(w + 3)

    for offset in tl.static_range(GROUP):
        step = first_step + offset
        row = first_row + step
        if PACK_IO:
            if offset == 0:
                current = x0
            elif offset == 1:
                current = x1
            elif offset == 2:
                current = x2
            else:
                current = x3
        else:
            current = tl.load(qkvz + row * qkvz_s0 + c)
        acc = tl.zeros((TILE,), dtype=tl.float32)
        acc += h0 * w0
        acc += h1 * w1
        acc += h2 * w2
        acc += current * w3
        # Rounding here matches the baseline's conv store followed by a BF16 Q/K load.
        value = (acc / (1 + tl.exp(-acc))).to(tl.bfloat16)
        if channel_start < 2 * Q:
            fp32_value = value.to(tl.float32)
            normalized = fp32_value * _reference_norm(fp32_value)
            if channel_start < Q:
                tl.store(out_q + row * Q + c, normalized * Q_SCALE)
            else:
                tl.store(log4_k + row * Q + c - Q, normalized)
        else:
            tl.store(dst + row * V + c - 2 * Q, value)
        # Scratch and live histories use independent slot maps.
        if PACK_IO:
            if offset % 2 == 1:
                tl.store(m.to(tl.pointer_type(tl.uint32)) + (offset // 2 + 1),
                         _bf16_pair(previous_input, current))
            else:
                previous_input = current
        else:
            if step == 0:
                tl.store(m, h1)
                tl.store(m + m3, h2)
            tl.store(m + (step + 2) * m3, current)
        h0, h1, h2 = h1, h2, current

    # The sampled accept commits the live window. Skipped requests retain their original history.


@lru_cache(maxsize=None)
def _device_arch(device_index: int) -> str:
    return get_gcn_arch(device_index).split(":", 1)[0]


def launch(qkvz, ba, state, windows, weight, slots, log4_k, log4_decay,
           a_log, dt_bias):
    """Write FP32 Q and the replay logs for K and the decay gate."""
    v_heads = a_log.numel()
    assert v_heads in (16, 24)
    v_width = v_heads * HEAD
    conv_width = 2 * QWIDTH + v_width
    rows = qkvz.shape[0]
    assert qkvz.shape == (rows, conv_width + v_width) and rows == STEPS * slots.numel()
    assert ba.shape == (rows, 2 * v_heads)
    assert state.shape[1:] == (conv_width, 3)
    assert windows.shape[0] >= slots.numel() and windows.shape[1:] == (STEPS, conv_width, 3)
    assert windows.stride() == (conv_width * 6, 1, 6, 1)
    assert weight.shape == (conv_width, 4) and weight.is_contiguous()
    assert qkvz.stride(-1) == ba.stride(-1) == 1
    assert slots.is_contiguous()
    assert qkvz.dtype == ba.dtype == state.dtype == windows.dtype == weight.dtype == torch.bfloat16

    assert log4_k.is_contiguous() and log4_k.dtype == torch.float32
    assert log4_k.shape[0] >= slots.numel() and log4_k.shape[1:] == (STEPS, Q_HEADS, HEAD)
    q = qkvz.new_empty((1, rows, Q_HEADS, HEAD), dtype=torch.float32)
    k = log4_k[:slots.numel()].view(1, rows, Q_HEADS, HEAD)
    v = qkvz.new_empty((1, rows, v_heads, HEAD))
    z = qkvz.new_empty((rows, v_heads, HEAD))
    assert log4_decay.is_contiguous() and log4_decay.dtype == torch.float32
    assert log4_decay.shape[0] >= slots.numel() and log4_decay.shape[1:] == (STEPS, v_heads)
    assert a_log.shape == dt_bias.shape == (v_heads,)
    assert a_log.is_contiguous() and dt_bias.is_contiguous()
    assert a_log.dtype == torch.float32 and dt_bias.dtype in (torch.bfloat16, torch.float32)
    beta = ba.new_empty((rows, v_heads), dtype=torch.float32)

    batch = rows // STEPS
    arch = _device_arch(qkvz.device.index) if v_heads == 16 else ""
    group = STEPS
    pack_io = False
    if arch == "gfx936" and batch:
        if batch <= 8:
            group = 1
        elif batch <= 16:
            group = 2
        else:
            pack_io = batch <= 256
    elif arch == "gfx938":
        if batch <= 8:
            group = 2
        else:
            pack_io = True
    pack_io = (
        pack_io
        and not torch.compiler.is_compiling()
        and windows.data_ptr() % 4 == 0
        and weight.data_ptr() % 8 == 0
    )
    _front[(batch, conv_width // HEAD, STEPS // group)](
        qkvz, ba, state, windows, weight, slots, v, z,
        q, k, beta, log4_decay, a_log, dt_bias,
        qkvz.stride(0), ba.stride(0), *state.stride(),
        windows.stride(0), windows.stride(2), windows.stride(3),
        QWIDTH, v_width, v_heads, conv_width, HEAD, HEAD**-0.5, group, pack_io,
        num_warps=2, num_stages=2,
    )
    return q, k, v, z, beta
