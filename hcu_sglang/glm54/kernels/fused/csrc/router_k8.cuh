using V2 = float __attribute__((ext_vector_type(2)));
using V4 = float __attribute__((ext_vector_type(4)));
#include <type_traits>

template <class T, int Split>
__global__ void router_k8(const T *__restrict__ a, const float *__restrict__ w,
                          float *__restrict__ part, int rows) {
    int l = threadIdx.x, r = blockIdx.y * 32 + l % 16, n = blockIdx.x % 16 * 16,
        s = blockIdx.x / 16;
    const T *x0 = a + size_t(min(rows - 1, r)) * 6144;
    const T *x1 = a + size_t(min(rows - 1, r + 16)) * 6144;
    const float *b = w + (n + l % 16) * 6144;
    V4 c[2] = {};
    constexpr int width = 6144 / Split;
#pragma unroll 4
    for (int j = 0; j < width; j += 16) {
        int k = s * width + j + (l / 16) * 4;
        using X = typename std::conditional<sizeof(T) == 2, ushort4, float4>::type;
        float4 z = *reinterpret_cast<const float4 *>(b + k);
        float4 u = expand4(*reinterpret_cast<const X *>(x0 + k));
        float4 v = expand4(*reinterpret_cast<const X *>(x1 + k));
        c[0] =
            __builtin_hcu_mmac_16x16x8_f32_lit_lts(V2{z.x, z.y}, V2{u.x, u.y}, c[0], false, false);
        c[1] =
            __builtin_hcu_mmac_16x16x8_f32_lit_lts(V2{z.x, z.y}, V2{v.x, v.y}, c[1], false, false);
        c[0] =
            __builtin_hcu_mmac_16x16x8_f32_lit_lts(V2{z.z, z.w}, V2{u.z, u.w}, c[0], false, false);
        c[1] =
            __builtin_hcu_mmac_16x16x8_f32_lit_lts(V2{z.z, z.w}, V2{v.z, v.w}, c[1], false, false);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int p = 0; p < 4; p++) {
            int row = blockIdx.y * 32 + 16 * i + l / 16 + 4 * p;
            if (row < rows)
                part[(size_t(s) * rows + row) * 256 + n + l % 16] = c[i][p];
        }
}

template <class T, int Split>
__global__ void router_reduce(const T *x, const float *w, const float *bias, float *v, i64 *ids,
                              float *logits, const float *part, const u8 *valid, int rows,
                              float scale) {
    int r = blockIdx.x, l = threadIdx.x;
    V4 acc = {};
#pragma unroll
    for (int i = 0; i < Split; i++)
        acc += reinterpret_cast<const V4 *>(part)[(size_t(i) * rows + r) * 64 + l];
    float *y = logits + size_t(r) * 256;
    reinterpret_cast<V4 *>(y)[l] = acc;
    using X = typename std::conditional<sizeof(T) == 2, ushort4, float4>::type;
    checked_route(reinterpret_cast<const X *>(x), reinterpret_cast<const float4 *>(w), bias, v, ids,
                  logits, r, scale);
    RowMask{valid, nullptr, 0}.apply(r, v, ids);
}

template <class T, int S>
int start_router_k8(const void *x, const float *w, const float *bias, float *v, i64 *ids,
                    float *logits, float *part, const u8 *valid, int rows, float scale,
                    hipStream_t stream) {
    auto a = static_cast<const T *>(x);
    router_k8<T, S><<<dim3(S * 16, (rows - 1) / 32 + 1), 64, 0, stream>>>(a, w, part, rows);
    auto err = hipGetLastError();
    if (err != hipSuccess)
        return err;
    router_reduce<T, S>
        <<<rows, 64, 0, stream>>>(a, w, bias, v, ids, logits, part, valid, rows, scale);
    return hipGetLastError();
}
extern "C" int run_router_k8(const void *x, const float *w, const float *bias, float *v, i64 *ids,
                             float *logits, float *part, const u8 *valid, int rows, int bytes,
                             int split, size_t capacity, float scale, hipStream_t stream) {
    if (rows <= 0 || (bytes != 2 && bytes != 4) || split != 12)
        return hipErrorInvalidValue;
    size_t size = size_t(rows) * split * 1024;
    uintptr_t p = uintptr_t(part);
    auto bad = [=](const void *a, size_t n) {
        uintptr_t q = uintptr_t(a);
        return !q || (p < q ? q - p < size : p - q < n);
    };
    if (uintptr_t(x) % 16 || uintptr_t(w) % 16 || !p || p % 16 || capacity < size ||
        bad(x, size_t(rows) * 6144 * bytes) || bad(w, 256 * 6144 * 4) || bad(bias, 1024) ||
        bad(v, size_t(rows) * 32) || bad(ids, size_t(rows) * 64) ||
        bad(logits, size_t(rows) * 1024) || (valid && bad(valid, rows)))
        return hipErrorInvalidValue;
    if (bytes == 2)
        return start_router_k8<u16, 12>(x, w, bias, v, ids, logits, part, valid, rows, scale,
                                        stream);
    return start_router_k8<float, 12>(x, w, bias, v, ids, logits, part, valid, rows, scale, stream);
}
