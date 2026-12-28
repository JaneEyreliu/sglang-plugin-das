#include "quant.h"

// Dense and [experts,capacity,2*width] layouts. Inactive rows are untouched.
template <int Packs>
DEV void swiglu_row(const b8 *x, int8_t *q, float *scale, size_t row, int width,
                    float floor_abs, float *scratch) {
    const int stride = width / 8;
    x += row * stride * 2;
    b8 values[Packs] = {};
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
        int k = threadIdx.x + j * 256;
        if (k < stride) {
            f8 gate = widen(x[k]), up = widen(x[stride + k]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
                gate[i] /= 1.f + __builtin_amdgcn_exp2f(-gate[i] * 1.4426950408889634f);
#endif
            }
            values[j] = round8(widen(round8(gate)) * up);
        }
    }
    quantize(values, width, q + row * width, scale + row, scratch, floor_abs);
}

template <int Packs>
__global__ __launch_bounds__(256) void w3_swiglu_int8(const b8 *x, const int *valid, int8_t *q,
                                                     float *scale, int capacity, int width,
                                                     float floor_abs) {
    const size_t row = blockIdx.x;
    if (valid && int(row % capacity) >= valid[row / capacity]) return;
    __shared__ float scratch[4];
    swiglu_row<Packs>(x, q, scale, row, width, floor_abs, scratch);
}

template <int Packs>
__global__ __launch_bounds__(256) void w3_swiglu_compact(
        const b8 *x, const int *valid, int8_t *q, float *scale, int experts,
        int capacity, int width, float floor_abs) {
    __shared__ float scratch[4];
    size_t offset = blockIdx.x;
    for (int e = 0; e < experts; ++e) {
        const int count = valid[e];
        if (count <= 0) continue;
        const size_t n = count < capacity ? count : capacity;
        for (; offset < n; offset += gridDim.x) {
            const size_t row = size_t(e) * capacity + offset;
            swiglu_row<Packs>(x, q, scale, row, width, floor_abs, scratch);
            __syncthreads();
        }
        offset -= n;
    }
}

template <bool Compact>
static int launch_swiglu(const b8 *x, const int *valid, int8_t *q, float *scale, int experts,
                         int capacity, int width, int separate_quant, hipStream_t stream) {
    if (!experts || !capacity) return hipSuccess;
    if (experts < 0 || capacity < 0 || experts > INT_MAX / capacity ||
        width <= 0 || width % 8 || width > 6144 || !x || !q || !scale ||
        (uintptr_t(x) & 15) || (uintptr_t(q) & 7)) return hipErrorInvalidValue;
    int rows = experts * capacity;
    const size_t items = size_t(rows) * width;
    Span spans[] = {{q, items}, {scale, size_t(rows)*4}, {x, items*4}, {valid, size_t(experts)*4}};
    if (aliases(spans, 2)) return hipErrorInvalidValue;
    float floor_abs = separate_quant ? 1.e-10f : 0.f;
    if (Compact) {
        if (!valid) return hipErrorInvalidValue;
        int device, cu;
        hipError_t rc = hipGetDevice(&device);
        if (rc != hipSuccess) return rc;
        rc = hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, device);
        if (rc != hipSuccess) return rc;
        if (cu <= 0) return hipErrorInvalidValue;
        const int blocks = cu > rows / 2 ? rows : cu * 2;
        if (width <= 2048)
            w3_swiglu_compact<1><<<blocks, 256, 0, stream>>>(
                x, valid, q, scale, experts, capacity, width, floor_abs);
        else
            w3_swiglu_compact<3><<<blocks, 256, 0, stream>>>(
                x, valid, q, scale, experts, capacity, width, floor_abs);
    } else if (width <= 2048)
        w3_swiglu_int8<1><<<rows, 256, 0, stream>>>(x, valid, q, scale, capacity, width, floor_abs);
    else
        w3_swiglu_int8<3><<<rows, 256, 0, stream>>>(x, valid, q, scale, capacity, width, floor_abs);
    return hipGetLastError();
}

extern "C" int swiglu(const b8 *x, const int *valid, int8_t *q, float *scale, int experts,
                      int capacity, int width, int separate_quant, hipStream_t stream) {
    return launch_swiglu<false>(x, valid, q, scale, experts, capacity, width, separate_quant, stream);
}

extern "C" int swiglu_compact(const b8 *x, const int *valid, int8_t *q, float *scale, int experts,
                              int capacity, int width, int separate_quant, hipStream_t stream) {
    return launch_swiglu<true>(x, valid, q, scale, experts, capacity, width, separate_quant, stream);
}
