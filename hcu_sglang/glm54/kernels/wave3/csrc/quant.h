#pragma once
#include "common.h"

using i8x8 = int8_t __attribute__((ext_vector_type(8)));
DEV f8 widen(b8 x) { return __builtin_convertvector(x, f8); }
DEV b8 round8(f8 x) { return __builtin_convertvector(x, b8); }

template <bool Max> DEV float reduce_row(float v, float *s) {
    int lane = threadIdx.x & 63;
#pragma unroll
    for (int d = 32; d; d >>= 1) {
        float y = __shfl_xor(v, d, 64);
        v = Max ? fmaxf(v, y) : v + y;
    }
    if (!lane) s[threadIdx.x >> 6] = v;
    __syncthreads();
    float a = s[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) a = Max ? fmaxf(a, s[i]) : a + s[i];
    return a;
}

template <int Packs>
DEV void quantize(const b8 (&values)[Packs], int width, int8_t *out, float *scale,
                  float *scratch, float floor_abs) {
    float peak = floor_abs;
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
        f8 v = widen(values[j]);
#pragma unroll
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = reduce_row<true>(peak, scratch);
    if (!threadIdx.x) *scale = peak / 127.f;
    float inv = peak == 0 ? 0.f : 127.f / peak;
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
        int k = j * 256 + threadIdx.x;
        if (k * 8 < width) {
            f8 y = widen(values[j]) * inv;
            i8x8 q;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                q[i] = int8_t(nearbyintf(fminf(127.f, fmaxf(-128.f, y[i]))));
            reinterpret_cast<i8x8 *>(out)[k] = q;
        }
    }
}
