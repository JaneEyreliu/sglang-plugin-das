"""Standalone VERIFY4 over the prenormalized Log4 interface."""
from functools import lru_cache

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch

@triton.jit
def _verify(Q, K, V, Beta, Gamma, Live, Slots, Deltas, Output,
            CAP: tl.constexpr, ROWS: tl.constexpr, V_HEADS: tl.constexpr):
    req = tl.program_id(2)
    head = tl.program_id(1)
    khead = head // (V_HEADS // 8)
    slot = tl.load(Slots + req).to(tl.int64)
    if slot < 0 or slot >= CAP:
        return
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 128)
    idx = head * 128 * 128 + r[None, :] * 128 + c[:, None]
    state = tl.load(Live + slot * (V_HEADS * 128 * 128) + idx)
    for step in tl.range(4, loop_unroll_factor=1):
        t = req * 4 + step
        g = tl.load(Gamma + t * V_HEADS + head)
        beta = tl.load(Beta + t * V_HEADS + head)
        addr = (t * 8 + khead) * 128 + c
        k = tl.load(K + addr)
        q = tl.load(Q + addr)
        vaddr = (t * V_HEADS + head) * 128 + r
        v = tl.load(V + vaddr).to(tl.float32)
        state = state * g
        pred = tl.sum(state * k[:, None], axis=0)
        delta = (v - pred) * beta
        state = tl.fma(k[:, None], delta[None, :], state)
        tl.store(Deltas + vaddr, delta)
        tl.store(Output + vaddr, tl.sum(state * q[:, None], axis=0))


@triton.jit
def _step_inputs(Q, K, V, Beta, Gamma, token, head, khead, rows, cols,
                 V_HEADS: tl.constexpr):
    head_offset = token * V_HEADS + head
    decay = tl.load(Gamma + head_offset)
    beta = tl.load(Beta + head_offset)
    qk_index = (token * 8 + khead) * 128 + cols
    key = tl.load(K + qk_index)
    query = tl.load(Q + qk_index)
    value_index = head_offset * 128 + rows
    value = tl.load(V + value_index).to(tl.float32)
    return query, key, value, beta, decay, value_index


@triton.jit
def _verify_deferred(Q, K, V, Beta, Gamma, Live, Slots, Deltas, Output,
                     CAP: tl.constexpr, ROWS: tl.constexpr, V_HEADS: tl.constexpr):
    req = tl.program_id(2)
    head = tl.program_id(1)
    khead = head // (V_HEADS // 8)
    slot = tl.load(Slots + req).to(tl.int64)
    if slot < 0 or slot >= CAP:
        return

    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    index = head * (128 * 128) + rows[None, :] * 128 + cols[:, None]
    data = tl.load(Live + slot * (V_HEADS * 128 * 128) + index)
    query, key, value, beta, decay, address = _step_inputs(
        Q, K, V, Beta, Gamma, req * 4, head, khead, rows, cols, V_HEADS)
    data = data * decay
    prediction = tl.sum(data * key[:, None], axis=0)
    delta = (value - prediction) * beta
    data = tl.fma(key[:, None], delta[None, :], data)
    tl.store(Deltas + address, delta)
    previous_query = query
    previous_address = address
    for step in tl.range(1, 4, loop_unroll_factor=1):
        query, key, value, beta, decay, address = _step_inputs(
            Q, K, V, Beta, Gamma, req * 4 + step, head, khead, rows, cols, V_HEADS)
        previous_products = data * previous_query[:, None]
        data = data * decay
        prediction = tl.sum(data * key[:, None], axis=0)
        previous_output = tl.sum(previous_products, axis=0)
        tl.store(Output + previous_address, previous_output)
        delta = (value - prediction) * beta
        data = tl.fma(key[:, None], delta[None, :], data)
        tl.store(Deltas + address, delta)
        previous_query = query
        previous_address = address
    tl.store(Output + previous_address, tl.sum(data * previous_query[:, None], axis=0))


@lru_cache(maxsize=None)
def _launch_tile(device_index: int, wide: bool, small_qwen4: bool) -> tuple[int, int]:
    arch = get_gcn_arch(device_index).split(":", 1)[0]
    if arch == "gfx938":
        return (64 if wide else 32), 4
    if arch == "gfx936" and small_qwen4:
        return 16, 4
    return 8, 1


def launch(inputs, state, slots):
    """Verify four speculative candidates."""
    q, k, v, _, beta = inputs
    out = torch.empty_like(v)
    batch = slots.numel()
    if batch:
        v_heads = v.shape[-2]
        rows, warps = _launch_tile(
            v.device.index, wide=v_heads == 16 and batch >= 40,
            small_qwen4=v_heads == 16 and batch <= 8,
        )
        grid = (128 // rows, v_heads, batch)
        kernel = _verify_deferred if v_heads == 16 and rows == 32 and batch <= 16 else _verify
        kernel[grid](
            q, k, v, beta, state.log4_decay, state.temporal, slots,
            state.log4_delta, out, state.temporal.shape[0], rows, v_heads,
            num_warps=warps, num_stages=1, enable_fp_fusion=False,
        )
    return out
