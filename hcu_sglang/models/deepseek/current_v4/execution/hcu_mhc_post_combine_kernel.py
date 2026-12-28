# SPDX-License-Identifier: Apache-2.0
# Experimental composition of pinned SGLang post and combine_norm arithmetic.
# Uses measured AITER post contraction and RTZ; combine/norm retain RNE.
import triton
import triton.language as tl


@triton.jit
def post_combine_norm(X, R, W, P, C, PRE, U, Y, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 8192)
    x = tl.load(X + row * 5120 + h, h < 5120, 0).to(tl.float32)
    r0 = tl.load(R + row * 20480 + h, h < 5120, 0).to(tl.float32)
    r1 = tl.load(R + row * 20480 + 5120 + h, h < 5120, 0).to(tl.float32)
    r2 = tl.load(R + row * 20480 + 10240 + h, h < 5120, 0).to(tl.float32)
    r3 = tl.load(R + row * 20480 + 15360 + h, h < 5120, 0).to(tl.float32)
    value = tl.full((8192,), 0, tl.float32)
    for i in tl.static_range(4):
        post = tl.load(P + row * 4 + i)
        pre = tl.load(PRE + row * 4 + i)
        acc = tl.load(C + row * 16 + i) * r0
        acc = tl.fma(post, x, acc)
        acc = tl.fma(tl.load(C + row * 16 + 4 + i), r1, acc)
        acc = tl.fma(tl.load(C + row * 16 + 8 + i), r2, acc)
        acc = tl.fma(tl.load(C + row * 16 + 12 + i), r3, acc)
        rounded = acc.to(tl.bfloat16, fp_downcast_rounding="rtz")
        tl.store(U + row * 20480 + i * 5120 + h, rounded, h < 5120)
        value = tl.fma(pre, rounded.to(tl.float32), value)
    value = value.to(tl.bfloat16).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / 5120 + EPS)
    w = tl.load(W + h, h < 5120, 0).to(tl.float32)
    tl.store(Y + row * 5120 + h, (value * inverse) * w, h < 5120)
