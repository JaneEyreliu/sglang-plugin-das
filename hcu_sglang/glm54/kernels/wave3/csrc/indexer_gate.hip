#include "common.h"

__global__ __launch_bounds__(256) void glm_indexer_gate_proj(
        const b8 *__restrict__ x, const b8 *__restrict__ weight,
        const float *__restrict__ q, float *__restrict__ out, size_t rows) {
    const unsigned lane = threadIdx.x & 63;
    const unsigned head = blockIdx.y * 4 + threadIdx.x / 64;
    const b8 *w = weight + head * 768;
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const b8 *a = x + row * 768;
        float dot = 0.f;
#pragma unroll 4
        for (unsigned k = lane; k < 768; k += 64) {
            const f8 av = __builtin_convertvector(a[k], f8);
            const f8 wv = __builtin_convertvector(w[k], f8);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dot = __builtin_fmaf(av[j], wv[j], dot);
        }
#pragma unroll
        for (int delta = 32; delta; delta >>= 1)
            dot += __shfl_down(dot, delta, 64);
        if (!lane) {
            const size_t index = row * 32 + head;
            out[index] = (dot * 0x1p-6f) * q[index];
        }
    }
}

extern "C" int indexer_gate_proj(const b8 *x, const b8 *weight, const float *q,
                                 float *out, size_t rows, unsigned blocks, hipStream_t stream) {
    if (!rows) return hipSuccess;
    if (!x || !weight || !q || !out || !blocks || rows > SIZE_MAX / 12288 ||
        ((uintptr_t(x) | uintptr_t(weight)) & 15) || ((uintptr_t(q) | uintptr_t(out)) & 3))
        return hipErrorInvalidValue;
    Span spans[] = {{out, rows * 128}, {x, rows * 12288}, {weight, 32 * 12288}, {q, rows * 128}};
    if (aliases(spans, 1)) return hipErrorInvalidValue;
    glm_indexer_gate_proj<<<dim3(blocks, 8), 256, 0, stream>>>(x, weight, q, out, rows);
    return hipGetLastError();
}
