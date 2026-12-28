#include "quant.h"

DEV bf norm_bf16(float value) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
    const uint16_t bits = __builtin_hcu_cvt_bf16_f32(value, false, false);
#else
    const uint16_t bits = (__float_as_uint(value) + 0x8000u) >> 16;
#endif
    return __builtin_bit_cast(bf, bits);
}

__global__ __launch_bounds__(256) void glm_qlora_rms_int8(
        const b8 *x, const b8 *weight, b8 *norm, int8_t *q, float *scale,
        int stride, float eps) {
    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const f8 values = widen(x[row * stride + tid]);
    const f8 weights = widen(weight[tid]);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += values[i] * values[i];
#pragma unroll
    for (int d = 32; d; d >>= 1) sum += __shfl_down(sum, d, 64);
    __shared__ float scratch[4];
    __shared__ float rstd;
    if (!(tid & 63)) scratch[tid >> 6] = sum;
    __syncthreads();
    if (!tid) {
        const float total = (scratch[0] + scratch[2]) + (scratch[1] + scratch[3]);
        rstd = rsqrtf(total / 2048.f + eps);
    }
    __syncthreads();
    b8 rounded[1];
    bool invalid = __builtin_isnan(rstd);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rounded[0][i] = norm_bf16(values[i] * rstd * weights[i]);
        invalid |= !__builtin_isfinite(float(rounded[0][i]));
    }
    norm[row * 256 + tid] = rounded[0];
    quantize(rounded, 2048, q + row * 2048, scale + row, scratch, 1.e-10f);
    if (__syncthreads_or(invalid) && !tid) scale[row] = NAN;
}

extern "C" int qlora_rms_int8(const b8 *x, const b8 *weight, b8 *norm, int8_t *q,
                              float *scale, int rows, int stride, float eps, hipStream_t stream) {
    if (!rows) return hipSuccess;
    if (!x || !weight || !norm || !q || !scale || rows < 0 || stride < 2048 || stride % 8 ||
        !(eps > 0.f) || !__builtin_isfinite(eps) ||
        ((uintptr_t(x) | uintptr_t(weight) | uintptr_t(norm)) & 15) ||
        (uintptr_t(q) & 7) || (uintptr_t(scale) & 3)) return hipErrorInvalidValue;
    const size_t items = size_t(rows) * 2048;
    Span spans[] = {{norm, items * 2}, {q, items}, {scale, size_t(rows) * 4},
                    {x, (size_t(rows - 1) * stride + 2048) * 2}, {weight, 4096}};
    if (aliases(spans, 3)) return hipErrorInvalidValue;
    glm_qlora_rms_int8<<<rows, 256, 0, stream>>>(x, weight, norm, q, scale, stride / 8, eps);
    return hipGetLastError();
}
