# SPDX-License-Identifier: Apache-2.0
# Adapted from SGLang 4517a5ff1bbd1f944d6bde1819300ed14af7b698:
# _hc_mix_reduce_sinkhorn_kernel. Only independent row batching is changed.
import triton
import triton.language as tl


@triton.jit
def reduce_sinkhorn_rows(
    PART,
    SQ,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    M,
    INV_K,
    RMS_EPS,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    SLICES: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, HC)
    valid = row < M
    a_pre = tl.zeros((ROWS, HC), tl.float32)
    a_post = tl.zeros((ROWS, HC), tl.float32)
    a_comb = tl.zeros((ROWS, HC, HC), tl.float32)
    sq = tl.zeros((ROWS,), tl.float32)
    for s in tl.static_range(SLICES):
        offset = (s * M + row) * MIX
        a_pre += tl.load(PART + offset[:, None] + col[None, :], valid[:, None], 0)
        a_post += tl.load(PART + offset[:, None] + HC + col[None, :], valid[:, None], 0)
        a_comb += tl.load(
            PART
            + offset[:, None, None]
            + 2 * HC
            + col[None, :, None] * HC
            + col[None, None, :],
            valid[:, None, None],
            0,
        )
        sq += tl.load(SQ + s * M + row, valid, 0)
    rsqrt = 1.0 / tl.sqrt(sq * INV_K + RMS_EPS)
    pre = (
        tl.sigmoid(
            a_pre * rsqrt[:, None] * tl.load(SCALE) + tl.load(BASE + col)[None, :]
        )
        + EPS
    )
    post = 2.0 * tl.sigmoid(
        a_post * rsqrt[:, None] * tl.load(SCALE + 1) + tl.load(BASE + HC + col)[None, :]
    )
    tl.store(PRE + row[:, None] * HC + col[None, :], pre, valid[:, None])
    tl.store(POST + row[:, None] * HC + col[None, :], post, valid[:, None])
    comb = a_comb * rsqrt[:, None, None] * tl.load(SCALE + 2)
    comb += tl.load(BASE + 2 * HC + col[:, None] * HC + col[None, :])[None, :, :]
    comb = tl.exp(comb - tl.max(comb, 2)[:, :, None])
    comb = comb / tl.sum(comb, 2)[:, :, None] + EPS
    comb = comb / (tl.sum(comb, 1)[:, None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, 2)[:, :, None] + EPS)
        comb = comb / (tl.sum(comb, 1)[:, None, :] + EPS)
    tl.store(
        COMB
        + row[:, None, None] * HC * HC
        + col[None, :, None] * HC
        + col[None, None, :],
        comb,
        valid[:, None, None],
    )
