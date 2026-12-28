#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using i64 = int64_t;
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__

DEV float to_fp32(u16 x) { return __uint_as_float(u32(x) << 16); }
DEV u16 to_bf16(float x) {
    u32 v = __float_as_uint(x);
    return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}
DEV u32 ordered(float x) {
    u32 v = x == 0 ? 0 : __float_as_uint(x);
    return v ^ (int(v) < 0 ? 0xffffffffu : 0x80000000u);
}
DEV float warp_sum(float x) {
    x += __shfl_xor(x, 32);
    x += __shfl_xor(x, 16);
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x140, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x141, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, true));
    return x;
}
DEV u32 warp_max(u32 x) {
    x = max(x, u32(__builtin_amdgcn_mov_dpp(int(x), 0xb1, 15, 15, true)));
    x = max(x, u32(__builtin_amdgcn_mov_dpp(int(x), 0x4e, 15, 15, true)));
    x = max(x, u32(__builtin_amdgcn_mov_dpp(int(x), 0x141, 15, 15, true)));
    x = max(x, u32(__builtin_amdgcn_mov_dpp(int(x), 0x140, 15, 15, true)));
    u32 a = __builtin_amdgcn_readlane(x, 0);
    u32 b = __builtin_amdgcn_readlane(x, 16);
    u32 c = __builtin_amdgcn_readlane(x, 32);
    u32 d = __builtin_amdgcn_readlane(x, 48);
    return max(max(a, b), max(c, d));
}
DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
