"""Fused accepted-prefix SSM replay and Conv history commit."""
from functools import lru_cache

import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch


@triton.jit
def _replay(Live, K, Delta, Gamma, Slots, Last, Ids, Tracks, Window, History,
            TILES_PER_REQUEST: tl.constexpr, CAP: tl.constexpr, SCRATCH: tl.constexpr,
            S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
            ROWS: tl.constexpr, V_HEADS: tl.constexpr, TRACK: tl.constexpr):
    tile_req = tl.program_id(0)
    tile, req = tile_req % TILES_PER_REQUEST, tile_req // TILES_PER_REQUEST
    layer = tl.program_id(1).to(tl.int64)
    live = tl.load(Slots + req).to(tl.int64)
    last = tl.load(Last + req).to(tl.int32)
    if live < 0 or live >= CAP or last < 0 or last >= 4:
        return
    dst, tracked = tl.full((), 0, tl.int64), tl.full((), -1, tl.int32)
    if TRACK:
        dst = tl.load(Ids + req).to(tl.int64)
        tracked = tl.load(Tracks + req).to(tl.int32)
        tracked = tl.where((dst >= 0) & (dst < CAP) & (tracked <= last), tracked, -1)
    scratch = layer * SCRATCH + req
    tiles: tl.constexpr = 128 // ROWS
    conv_width: tl.constexpr = (2 * 8 + V_HEADS) * 128
    state_size: tl.constexpr = V_HEADS * 128 * 128
    if tile >= tiles * V_HEADS:
        ch = (tile - tiles * V_HEADS) * 256 + tl.arange(0, 256)
        window = Window + (scratch * conv_width + ch) * 6
        history = History + layer * S0 + ch * S2
        for i in tl.static_range(3):
            tl.store(history + live * S1 + i * S3, tl.load(window + last + i))
        if tracked >= 0:
            for i in tl.static_range(3):
                tl.store(history + dst * S1 + i * S3, tl.load(window + tracked + i))
        return
    head, block = tile // tiles, tile % tiles
    rows = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    local = head * 16384 + rows[:, None] * 128 + cols[None, :]
    base = Live + layer * CAP * state_size + local
    target = base + live * state_size
    state = tl.load(target)
    for step in range(last + 1):
        t = scratch * 4 + step
        key = tl.load(K + (t * 8 + head // (V_HEADS // 8)) * 128 + cols)
        delta = tl.load(Delta + (t * V_HEADS + head) * 128 + rows)
        decay = tl.load(Gamma + t * V_HEADS + head)
        state = tl.fma(key[None, :], delta[:, None], state * decay)
        if TRACK:
            if step == tracked:
                tl.store(base + dst * state_size, state)
    tl.store(target, state)


@lru_cache(maxsize=None)
def _launch_tile(device_index: int) -> tuple[int, int]:
    if get_gcn_arch(device_index).split(":", 1)[0] == "gfx938":
        return 32, 2
    return 8, 4


def launch(pool, slots, accepted, checkpoint_slots=None, checkpoint_steps=None,
           *, disable_radix_cache=False):
    """Commit live state and optionally save a Radix checkpoint."""
    batch = slots.numel()
    if not batch:
        return None
    state, hist = pool.mamba_cache.temporal, pool.mamba_cache.conv[0]
    layers, capacity = state.shape[:2]
    v_heads = state.shape[-3]
    conv_width = hist.shape[-2]
    scratch = pool.log4_k.shape[1]
    rows, warps = _launch_tile(state.device.index) if v_heads == 16 else (8, 4)
    track = (
        not disable_radix_cache
        and checkpoint_slots is not None
        and checkpoint_steps is not None
    )
    if not track:
        # Keep the Triton pointer signature while specializing out checkpoint IO.
        checkpoint_slots, checkpoint_steps = slots, accepted
    tiles_per_request = v_heads * (128 // rows) + conv_width // 256
    grid = (tiles_per_request * batch, layers)
    return _replay[grid](
        state, pool.log4_k, pool.log4_delta, pool.log4_decay,
        slots, accepted, checkpoint_slots, checkpoint_steps, pool.log4_conv, hist,
        tiles_per_request, capacity, scratch, *hist.stride(), rows, v_heads, track,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
