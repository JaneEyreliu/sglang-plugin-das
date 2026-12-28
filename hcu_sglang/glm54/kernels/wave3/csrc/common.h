#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <limits.h>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx936__) && !defined(__gfx938__)
#error "Wave3 requires a gfx936 or gfx938 wave64 target"
#endif

#define DEV __device__ __forceinline__
using bf = __bf16;
using b4 = bf __attribute__((ext_vector_type(4)));
using b8 = bf __attribute__((ext_vector_type(8)));
using f4 = float __attribute__((ext_vector_type(4)));
using f8 = float __attribute__((ext_vector_type(8)));
using u32 = uint32_t;

#if defined(__HIP_DEVICE_COMPILE__)
DEV f4 mma(b4 a, b4 b, f4 c) {
#ifdef __gfx938__
    // Keep non-LIT operand layout until an independent LIT packing path is validated.
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#endif
}
#endif

// All byte spans are half open. Check by subtraction to avoid pointer wrap.
inline bool overlaps(const void *a, size_t n, const void *b, size_t m) {
    if (!a || !b || !n || !m) return false;
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x <= y ? y - x < n : x - y < m;
}

struct Span { const void *ptr; size_t len; };

// First N spans are writable. Read-only inputs may share backing storage.
template <size_t N>
inline bool aliases(const Span (&spans)[N], size_t writes) {
    for (size_t i = 0; i < writes; ++i)
        for (size_t j = i + 1; j < N; ++j)
            if (overlaps(spans[i].ptr, spans[i].len, spans[j].ptr, spans[j].len))
                return true;
    return false;
}
