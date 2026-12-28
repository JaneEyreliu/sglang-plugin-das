#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

using BF16 = hip_bfloat16;
using Packed = uint64_t;
constexpr int width = 4096;
constexpr int threads = 256;
constexpr int wave_size = 64;

struct Stats {
    float mean;
    float m2;
};

__device__ float get(Packed value, int lane) {
    return float(__builtin_bit_cast(BF16, uint16_t(value >> (lane * 16))));
}

__device__ Packed insert(Packed value, BF16 element, int lane) {
    return value | (Packed(__builtin_bit_cast(uint16_t, element)) << (lane * 16));
}

__device__ Stats merge(Stats b, Stats a, float n) {
    const float delta = b.mean - a.mean;
    return {fmaf(0.5f, a.mean, 0.5f * b.mean),
            fmaf(delta * delta * n, 0.5f, a.m2 + b.m2)};
}

template <bool KeepValues, bool WithResidual = true>
__global__ void adaln_next(
    const Packed* input, const Packed* update, const Packed* gate,
    const Packed* scale, const Packed* shift, Packed* output, Packed* residual,
    float eps) {
    constexpr int vectors = width / 4;
    constexpr int slices = vectors / threads;
    __shared__ Stats partial[4];
    __shared__ Stats reduced;
    const int tid = threadIdx.x;
    const int lane = tid % wave_size;
    const int wave = tid / wave_size;
    const int base = blockIdx.x * vectors;
    Packed saved[slices];
    Stats state{0, 0};
    #pragma unroll
    for (int slice = 0; slice < slices; ++slice) {
        const int col = tid + slice * threads;
        const Packed x = input[base + col];
        const Packed u = WithResidual ? update[base + col] : 0;
        const Packed g = WithResidual ? gate[col] : 0;
        Packed r = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const BF16 product(get(u, i) * get(g, i));
            const BF16 y(WithResidual ? get(x, i) + float(product) : get(x, i));
            r = insert(r, y, i);
            const float delta = float(y) - state.mean;
            float inv_count;
            const float count = float(slice * 4 + i + 1);
            asm("v_rcp_f32 %0, %1" : "=v"(inv_count) : "v"(count));
            const float mean = fmaf(delta, inv_count, state.mean);
            const float rest = float(y) - mean;
            state.m2 = i < 2 ? fmaf(delta, rest, state.m2) : state.m2 + delta * rest;
            state.mean = mean;
        }
        if constexpr (WithResidual) residual[base + col] = r;
        if constexpr (KeepValues) saved[slice] = r;
    }
    #pragma unroll
    for (int step = 0; step < 6; ++step) {
        const int offset = 32 >> step;
        const Stats next{__shfl_down(state.mean, offset), __shfl_down(state.m2, offset)};
        state = merge(state, next, float(16 << step));
    }
    if (lane == 0) partial[wave] = state;
    __syncthreads();
    if (tid == 0) {
        const Stats lo = merge(partial[0], partial[2], 1024.0f);
        const Stats hi = merge(partial[1], partial[3], 1024.0f);
        const Stats all = merge(lo, hi, 2048.0f);
        reduced = {all.mean, __builtin_amdgcn_rsqf(all.m2 / float(width) + eps)};
    }
    __syncthreads();
    const Stats stats = reduced;
    #pragma unroll
    for (int slice = 0; slice < slices; ++slice) {
        const int col = tid + slice * threads;
        const Packed r = KeepValues ? saved[slice] : residual[base + col];
        const Packed s = scale[col];
        const Packed t = shift[col];
        Packed y = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const BF16 norm(stats.m2 * (get(r, i) - stats.mean));
            const BF16 gain(1.0f + get(s, i));
            const BF16 shifted(float(norm) * float(gain));
            y = insert(y, BF16(float(shifted) + get(t, i)), i);
        }
        output[base + col] = y;
    }
    return;
}

namespace wide16 {
using BF16 = hip_bfloat16;
using Pack8 = uint64_t;
using Pack16 = uint64_t __attribute__((ext_vector_type(2)));
constexpr int width = 4096;
constexpr int threads = 128;
constexpr int group = 32;
constexpr int vectors = width / 8;
constexpr int slices = vectors / threads;

struct Stats {
    float mean;
    float m2;
};

__device__ float wide_get(Pack8 x, int i) {
    return float(__builtin_bit_cast(BF16, uint16_t(x >> (i * 16))));
}

__device__ Pack8 wide_insert(Pack8 x, BF16 y, int i) {
    return x | (Pack8(__builtin_bit_cast(uint16_t, y)) << (i * 16));
}

__device__ Stats wide_merge(Stats b, Stats a, float n) {
    const float delta = b.mean - a.mean;
    return {fmaf(0.5f, a.mean, 0.5f * b.mean),
            fmaf(delta * delta * n, 0.5f, a.m2 + b.m2)};
}

template <bool WithResidual>
__global__ void adaln_16b(const Pack16* x, const Pack16* update, const Pack16* gate,
                        const Pack16* scale, const Pack16* shift, Pack16* output,
                        Pack16* residual, float eps) {
    __shared__ Stats partial[4];
    __shared__ Stats reduced;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * vectors;
    Pack16 saved[slices];
    Stats states[2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll
    for (int slice = 0; slice < slices; ++slice) {
        const int col = tid + slice * threads;
        const Pack16 xx = x[base + col];
        const Pack16 uu = WithResidual ? update[base + col] : Pack16{};
        const Pack16 gg = WithResidual ? gate[col] : Pack16{};
        Pack16 rr{};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Pack8 buf = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const BF16 product(wide_get(uu[j], i) * wide_get(gg[j], i));
                const BF16 value(WithResidual ? wide_get(xx[j], i) + float(product) : wide_get(xx[j], i));
                buf = wide_insert(buf, value, i);
                float inv_count;
                const float count = float(slice * 4 + i + 1);
                asm("v_rcp_f32 %0, %1" : "=v"(inv_count) : "v"(count));
                const float delta = float(value) - states[j].mean;
                const float mean = fmaf(delta, inv_count, states[j].mean);
                const float rest = float(value) - mean;
                states[j].m2 = i < 2 ? fmaf(delta, rest, states[j].m2) : states[j].m2 + delta * rest;
                states[j].mean = mean;
            }
            rr[j] = buf;
        }
        saved[slice] = rr;
        if constexpr (WithResidual) residual[base + col] = rr;
    }
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int offset = 16 >> step;
            const Stats next{__shfl_down(states[j].mean, offset, group),
                             __shfl_down(states[j].m2, offset, group)};
            states[j] = wide_merge(states[j], next, float(16 << step));
        }
    }
    if (tid % group == 0) partial[tid / group] = wide_merge(states[0], states[1], 512.f);
    __syncthreads();
    if (tid == 0) {
        const Stats lo = wide_merge(partial[0], partial[2], 1024.f);
        const Stats hi = wide_merge(partial[1], partial[3], 1024.f);
        const Stats all = wide_merge(lo, hi, 2048.f);
        reduced = {all.mean, __builtin_amdgcn_rsqf(all.m2 / float(width) + eps)};
    }
    __syncthreads();
    const Stats stats = reduced;
    #pragma unroll
    for (int slice = 0; slice < slices; ++slice) {
        const int col = tid + slice * threads;
        const Pack16 rr = saved[slice];
        const Pack16 ss = scale[col];
        const Pack16 tt = shift[col];
        Pack16 yy{};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Pack8 buf = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const BF16 norm(stats.m2 * (wide_get(rr[j], i) - stats.mean));
                const BF16 gain(1.f + wide_get(ss[j], i));
                const BF16 scaled(float(norm) * float(gain));
                buf = wide_insert(buf, BF16(float(scaled) + wide_get(tt[j], i)), i);
            }
            yy[j] = buf;
        }
        output[base + col] = yy;
    }
    return;
}

}  // namespace wide16

extern "C" int launch(int rows,
    const Packed* x, const Packed* u, const Packed* g,
    const Packed* s, const Packed* t, Packed* y, Packed* r,
    float eps, hipStream_t stream) {
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(u) | reinterpret_cast<uintptr_t>(g)
        | reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(t)
        | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(r);
    if (rows >= 1024 && (pointers & 15) == 0) {
        using Wide = wide16::Pack16;
        if (u) {
            wide16::adaln_16b<true><<<rows, wide16::threads, 0, stream>>>(
                reinterpret_cast<const Wide*>(x), reinterpret_cast<const Wide*>(u),
                reinterpret_cast<const Wide*>(g), reinterpret_cast<const Wide*>(s),
                reinterpret_cast<const Wide*>(t), reinterpret_cast<Wide*>(y),
                reinterpret_cast<Wide*>(r), eps);
        } else {
            wide16::adaln_16b<false><<<rows, wide16::threads, 0, stream>>>(
                reinterpret_cast<const Wide*>(x), nullptr, nullptr,
                reinterpret_cast<const Wide*>(s), reinterpret_cast<const Wide*>(t),
                reinterpret_cast<Wide*>(y), nullptr, eps);
        }
        return hipGetLastError();
    }
    if (u) {
        adaln_next<true, true><<<rows, threads, 0, stream>>>(x, u, g, s, t, y, r, eps);
    } else {
        adaln_next<true, false><<<rows, threads, 0, stream>>>(x, nullptr, nullptr, s, t, y, nullptr, eps);
    }
    return hipGetLastError();
}
