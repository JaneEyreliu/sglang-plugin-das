import triton
import triton.language as tl


@triton.jit
def _top8(logits, expert_ids):
    bits = logits.to(tl.uint16, bitcast=True).to(tl.uint32)
    bits = tl.where((bits & 32767) == 0, 0, bits)
    order = tl.where((bits & 32768) != 0, 65535 - bits, bits + 32768)
    keys = order * 256 + (255 - expert_ids[None, :]).to(tl.uint32)
    best = tl.topk(keys, 8, dim=1)
    return keys, best, (255 - (best & 255)).to(tl.int32)


@triton.jit
def _weights(best, ROWS: tl.constexpr):
    order = best >> 8
    bits = tl.where((order & 32768) != 0, order - 32768, 65535 - order)
    chosen = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    v = tl.exp2((chosen - tl.max(chosen, 1)[:, None]) * 1.44269504089)
    # Pair slots in native XOR order 4, 2, 1, then do native rounded reciprocal.
    pairs = tl.sum(tl.reshape(v, (ROWS, 2, 4)), 1)
    quads = tl.sum(tl.reshape(pairs, (ROWS, 2, 2)), 1)
    inv = tl.div_rn(1., tl.sum(quads, 1)[:, None] + 1.e-6)
    return v * inv


@triton.jit
def _popcount(bits):
    return tl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0, $1, 0", "=v,v", [bits.to(tl.uint32)],
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _publish(WAVES: tl.constexpr):
    # Work on every physical lane. All producing waves drain VMEM before one
    # lane publishes their writes through the CTA's device-scope release.
    lanes = tl.arange(0, WAVES * 64)
    tl.inline_asm_elementwise(
        asm="s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, $1",
        constraints="=v,v,~{memory}", args=[lanes], dtype=tl.int32,
        is_pure=False, pack=1,
    )
    tl.debug_barrier()


@triton.jit
def _write_metadata(
    SortedIds, SortedWeights, Experts, Valid, Positions, m,
    counts, padded, starts, group, EXPERTS: tl.constexpr, MAX_TILES: tl.constexpr,
):
    experts = group * EXPERTS + tl.arange(0, EXPERTS)
    if EXPERTS < 256:
        count = tl.gather(counts, experts, 0)
        size = tl.gather(padded, experts, 0)
        start = tl.gather(starts, experts, 0)
    else:
        count = counts
        size = padded
        start = starts
    tl.store(Positions + experts, count)
    tl.store(Positions + 256 + experts, start)
    if group == 0:
        tl.store(Valid, tl.sum(padded, 0))

    lane = tl.arange(0, 16)
    dest = start[:, None] + count[:, None] + lane[None, :]
    tail = lane[None, :] < (size - count)[:, None]
    tl.store(SortedIds + dest, m | (8 << 24), tail)
    tl.store(SortedWeights + dest, 0., tail)
    tile = tl.arange(0, MAX_TILES)
    tile_dest = (start // 16)[:, None] + tile[None, :]
    tl.store(Experts + tile_dest, experts[:, None], tile[None, :] < (size // 16)[:, None])


@triton.jit
def _small(
    Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Moe, m,
):
    pid = tl.program_id(0)
    if pid < 5:
        rows = tl.arange(0, 4)
        cols = tl.arange(0, 256)
        x = tl.load(Logits + rows[:, None] * 256 + cols[None, :], rows[:, None] < m, 0.)
        keys, best, expert = _top8(x, cols)
        selected = (keys >= tl.min(best, 1)[:, None]) & (rows[:, None] < m)
        bit = (1 << (rows % 32)).to(tl.uint32)
        mask = tl.sum(tl.where(selected, bit[:, None], 0), 0)
        counts = _popcount(mask)
        padded = tl.cdiv(counts, 16) * 16
        starts = tl.cumsum(padded, 0) - padded
        if pid == 0:
            weights = _weights(best, 4)
            route = tl.arange(0, 32)
            token = route // 8
            eid = tl.reshape(expert, (32,))
            word = tl.gather(mask, eid, 0)
            lower = word & ((1 << (token % 32)).to(tl.uint32) - 1)
            dest = tl.gather(starts, eid, 0) + _popcount(lower)
            w = tl.reshape(weights, (32,))
            live = route < m * 8
            tl.store(Ids + route, eid, live)
            tl.store(Weights + route, w, live)
            tl.store(SortedIds + dest, token | ((route % 8) << 24), live)
            tl.store(SortedWeights + dest, w, live)
        else:
            _write_metadata(
                SortedIds, SortedWeights, Experts, Valid, Positions, m, counts, padded,
                starts, pid - 1, 64, 1,
            )
    else:
        offset = (pid - 5) * 512 + tl.arange(0, 512)
        tl.store(Moe + offset, 0.)


@triton.jit
def _route_rows(Logits, Ids, Weights, m, group, ROWS: tl.constexpr, MASK: tl.constexpr):
    row = group * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    ptr = Logits + row[:, None] * 256 + col[None, :]
    if MASK:
        x = tl.load(ptr, row[:, None] < m, 0.)
    else:
        x = tl.load(ptr)
    _, best, expert = _top8(x, col)
    weight = _weights(best, ROWS)
    route = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    if MASK:
        tl.store(Ids + route, expert, row[:, None] < m)
        tl.store(Weights + route, weight, row[:, None] < m)
    else:
        tl.store(Ids + route, expert)
        tl.store(Weights + route, weight)
    return expert


@triton.jit
def _ballot_rank(experts, ROUTES: tl.constexpr):
    expert = tl.reshape(experts, (ROUTES // 32, 32))
    lane = tl.arange(0, 32)
    bit = 1 << lane.to(tl.uint32)
    matches = tl.full((ROUTES // 32, 32), 0xffffffff, tl.uint32)
    for b in tl.static_range(8):
        take = (expert & (1 << b)) != 0
        ballot = tl.sum(tl.where(take, bit[None, :], 0).to(tl.uint32), 1)
        matches &= tl.where(take, ballot[:, None], ~ballot[:, None])
    return tl.reshape(_popcount(matches & (bit[None, :] - 1)), (ROUTES,))


@triton.jit(do_not_specialize=["m", "groups"])
def _ballot(
    Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Moe,
    Counter, m, groups, ROW_CAP: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < groups:
        _route_rows(Logits, Ids, Weights, m, pid, 1, True)
        _publish(4)
        arrival = tl.atomic_add(Counter, 1, sem="acq_rel", scope="gpu")
        if arrival == groups - 1:
            ROUTES: tl.constexpr = ROW_CAP * 8
            route = tl.arange(0, ROUTES)
            live = route < m * 8
            eid = tl.load(Ids + route, live, 256, cache_modifier=".cg")
            w = tl.load(Weights + route, live, 0., cache_modifier=".cg")
            group = route // 32
            BINS: tl.constexpr = ROUTES // 32 * 256
            h = tl.reshape(
                tl.histogram(tl.where(live, group * 256 + eid, BINS), BINS),
                (ROUTES // 32, 256),
            )
            counts = tl.sum(h, 0)
            padded = tl.cdiv(counts, 16) * 16
            starts = tl.cumsum(padded, 0) - padded
            prefix = tl.cumsum(h, 0) - h + starts[None, :]
            rank = _ballot_rank(eid, ROUTES)
            lookup = group * 256 + tl.minimum(eid, 255)
            dest = tl.gather(tl.reshape(prefix, (BINS,)), lookup, 0) + rank
            tl.store(SortedIds + dest, route // 8 | ((route % 8) << 24), live)
            tl.store(SortedWeights + dest, w, live)
            _write_metadata(
                SortedIds, SortedWeights, Experts, Valid, Positions, m, counts, padded,
                starts, 0, 256, triton.cdiv(ROW_CAP, 16),
            )
            _publish(4)
            tl.atomic_xchg(Counter, 0, sem="release", scope="gpu")
    else:
        offset = (pid - groups) * 1024 + tl.arange(0, 1024)
        tl.store(Moe + offset, 0., offset < m * 2048)


@triton.jit
def _bitset_finish(
    Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Bitmap,
    m, words, WORD_CAP: tl.constexpr, ROUTES: tl.constexpr, MAX_TILES: tl.constexpr,
):
    expert = tl.arange(0, 256)
    word = tl.arange(0, WORD_CAP)
    index = word[:, None] * 256 + expert[None, :]
    masks = tl.load(Bitmap + index, word[:, None] < words, 0, cache_modifier=".cg")
    per_word = _popcount(masks)
    counts = tl.sum(per_word, 0)
    padded = tl.cdiv(counts, 16) * 16
    starts = tl.cumsum(padded, 0) - padded
    _write_metadata(
        SortedIds, SortedWeights, Experts, Valid, Positions, m, counts, padded,
        starts, 0, 256, MAX_TILES,
    )
    # Ranks are exclusive popcounts of all earlier words and lower row bits.
    base = starts[None, :] + tl.cumsum(per_word, 0) - per_word
    route = tl.arange(0, ROUTES)
    row = route // 8
    live = route < m * 8
    eid = tl.load(Ids + route, live, 0, cache_modifier=".cg")
    weight = tl.load(Weights + route, live, 0., cache_modifier=".cg")
    lookup = (row // 32) * 256 + eid
    bits = tl.gather(tl.reshape(masks, (WORD_CAP * 256,)), lookup, 0)
    first = tl.gather(tl.reshape(base, (WORD_CAP * 256,)), lookup, 0)
    dest = first + _popcount(bits & ((1 << (row % 32)) - 1))
    tl.store(SortedIds + dest, row | ((route % 8) << 24), live)
    tl.store(SortedWeights + dest, weight, live)
    tl.store(Bitmap + index, 0, word[:, None] < words)


@triton.jit
def _bitset(
    Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Moe,
    Counter, Bitmap, m, groups, words, buf_size, ROWS: tl.constexpr,
    WORD_CAP: tl.constexpr, ROUTES: tl.constexpr, MAX_TILES: tl.constexpr,
    ZERO_BLOCK: tl.constexpr, WAVES: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < groups:
        expert = _route_rows(Logits, Ids, Weights, m, pid, ROWS, False)
        rows = pid * ROWS + tl.arange(0, ROWS)
        ptr = Bitmap + (rows[:, None] // 32) * 256 + expert
        tl.atomic_or(ptr, 1 << (rows[:, None] % 32), sem="relaxed", scope="gpu")
        _publish(WAVES)
        arrival = tl.atomic_add(Counter, 1, sem="acq_rel", scope="gpu")
        if arrival == groups - 1:
            _bitset_finish(
                Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions,
                Bitmap, m, words, WORD_CAP, ROUTES, MAX_TILES,
            )
            _publish(WAVES)
            tl.atomic_xchg(Counter, 0, sem="release", scope="gpu")
    else:
        offset = (pid - groups) * ZERO_BLOCK + tl.arange(0, ZERO_BLOCK)
        tl.store(Moe + offset, 0., offset < buf_size)


@triton.jit(do_not_specialize=["m", "groups", "words", "buf_size"])
def _bitset_bucket(
    Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Moe,
    Counter, Bitmap, m, groups, words, buf_size, WORD_CAP: tl.constexpr,
    ROUTES: tl.constexpr, MAX_TILES: tl.constexpr, WAVES: tl.constexpr,
):
    _bitset(
        Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions,
        Moe, Counter, Bitmap, m, groups, words, buf_size, 1, WORD_CAP, ROUTES,
        MAX_TILES, 2048, WAVES,
    )


@triton.jit
def _bitset_static(
    Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions, Moe,
    Counter, Bitmap, M: tl.constexpr, WORD_CAP: tl.constexpr, ROUTES: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    _bitset(
        Logits, Ids, Weights, SortedIds, SortedWeights, Experts, Valid, Positions,
        Moe, Counter, Bitmap, M, M // 2, triton.cdiv(M, 32), M * 2048, 2,
        WORD_CAP, ROUTES, MAX_TILES, 1024, 4,
    )


def workspace_words(m):
    if m == 4 or 80 <= m <= 128:
        return 0
    return triton.cdiv(m, 32) * 256


def launch(
    logits, topk_ids, topk_weights, sorted_ids, sorted_weights, sorted_experts,
    num_valid, positions, moe_buf, counter, workspace,
):
    m = logits.shape[0]
    args = (
        logits, topk_ids, topk_weights, sorted_ids, sorted_weights, sorted_experts,
        num_valid, positions, moe_buf,
    )
    if m == 4:
        return _small[(5 + m * 2048 // 512,)](*args, m, num_warps=4)

    buf_size = m * 2048
    row_cap = triton.next_power_of_2(m)
    if 80 <= m <= 128:
        return _ballot[(m + buf_size // 1024,)](*args, counter, m, m, row_cap, num_warps=4)

    words = triton.cdiv(m, 32)
    word_cap = triton.next_power_of_2(words)
    routes = row_cap * 8
    max_tiles = triton.next_power_of_2(triton.cdiv(m, 16))
    if m <= 76:
        waves = 4 if m <= 32 else 8
        return _bitset_bucket[(m + buf_size // 2048,)](
            *args, counter, workspace, m, m, words, buf_size,
            word_cap, routes, max_tiles, waves, num_warps=waves,
        )
    return _bitset_static[(m // 2 + buf_size // 1024,)](
        *args, counter, workspace, m, word_cap, routes, max_tiles, num_warps=4,
    )
