/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include "common.h"
#define PMLA_KERNEL w3_pmla_r1
constexpr int GROUP = 1, SLOTS = 5;

using u4 = unsigned __attribute__((ext_vector_type(4)));
using u2 = unsigned __attribute__((ext_vector_type(2)));
using lds8 = b8 __attribute__((address_space(3)));
using lds16 = __fp16 __attribute__((address_space(3)));
union Frag {
    b8 x;
    b4 half[2];
};
union Pack {
    b4 x;
    uint16_t h[4];
};
#define BARRIER()                                                                                  \
    do {                                                                                           \
        __builtin_amdgcn_sched_barrier(0);                                                         \
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");                   \
        __builtin_amdgcn_sched_barrier(0);                                                         \
    } while (0)

struct Inputs {
    const bf *nope, *pe, *a, *b;
    int64_t nope_row, nope_head, pe_row, pe_head;
    const int *ia, *ib;
    bf *o;
    float *lse;
    int na, nb, swa;
    float softmax_scale, empty_lse;
};

#if defined(__HIP_DEVICE_COMPILE__)
DEV u4 desc(const bf *kv, int rows) {
    uintptr_t p = reinterpret_cast<uintptr_t>(kv);
    return u4{unsigned(p), unsigned(p >> 32) | (1152u << 16) | 0x40000000u, unsigned(rows),
              0x20000u};
}

// Each 4 KiB slot holds a 64-token slice of 32 BF16 columns.
template <int slot, int offset> DEV void issue_slice(int base, u2 io, u4 d) {
    // The scalar offset selects the KV column. The ISA immediate on an
    // LDS load also affects its destination, so it must remain zero.
    unsigned saved;
    asm volatile("s_mov_b32 %0, m0\n\ts_mov_b32 m0, %2\n\ts_nop 0\n\t"
                 "buffer_load_dwordx4 %1, %3, %4 idxen offen lds\n\t"
                 "s_mov_b32 m0, %0"
                 : "=&s"(saved)
                 : "v"(io), "s"(base + slot * 4096), "s"(d), "s"(offset * 64)
                 : "memory");
}

template <int I> DEV void issue(int base, u2 key, u2 value, u4 d) {
    constexpr int slot = I % SLOTS;
    constexpr int offset = I < 18 ? 17 - I : I - 18;
    u2 io = I < 18 ? key : value;
    issue_slice<slot, offset>(base, io, d);
}

template <int I, int N> DEV void fill(int base, u2 key, u2 value, u4 d) {
    if constexpr (N > 0 && I < 34) {
        issue<I>(base, key, value, d);
        fill<I + 1, N - 1>(base, key, value, d);
    }
}

template <int I> DEV void retire(int base, u2 key, u2 value, u4 d) {
    // A group retires with one CTA barrier. Refill only slots read by
    // the PREVIOUS group, after lgkmcnt(0) on every participating wave.
    if constexpr (I % GROUP == 0) {
        constexpr int ahead = SLOTS - (I == 0 ? GROUP : 2 * GROUP);
        constexpr int tail = 34 - I - GROUP;
        constexpr int count = ahead < tail ? ahead : tail;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)\n\ts_barrier" :: "n"(count) : "memory");
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (I > 0)
            fill<I + SLOTS - GROUP, GROUP>(base, key, value, d);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int I> DEV void dot_k(int base, u2 key, u2 value, u4 d, int ka, Frag *q, f4 *s) {
    retire<I>(base, key, value, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        Frag k;
        k.x = *reinterpret_cast<const lds8 *>(ka + (I % SLOTS) * 4096 + j * 1024);
        s[j] = mma(q[17 - I].half[0], k.half[0], s[j]);
        s[j] = mma(q[17 - I].half[1], k.half[1], s[j]);
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(s[0]), "+v"(s[1]), "+v"(s[2]), "+v"(s[3]));
    if constexpr (I < 17)
        dot_k<I + 1>(base, key, value, d, ka, q, s);
}

template <int I> DEV void consume_v(int va, b4 *p, f4 *out) {
    auto step = [&]<int J>() {
        Frag v;
        v.x = __builtin_amdgcn_ds_read_m32x16f16_alt(reinterpret_cast<lds16 *>(va),
                                                     (I % SLOTS) * 4096 + J * 1024);
        constexpr int offset = 2 * (I - 18);
        out[offset] = mma(p[J], v.half[0], out[offset]);
        out[offset + 1] = mma(p[J], v.half[1], out[offset + 1]);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    __builtin_amdgcn_sched_barrier(0);
}

template <int I, int Last> DEV void dot_v(int base, u2 key, u2 value, u4 d, int va, b4 *p, f4 *out) {
    retire<I>(base, key, value, d);
    consume_v<I>(va, p, out);
    if constexpr (I < Last)
        dot_v<I + 1, Last>(base, key, value, d, va, p, out);
}

// Stay inside a single K or V sweep. I has already retired, and its
// first read is in flight. Only the last fragment crosses retire<I+1>.
template <int I, int J> DEV Frag read_fragment(int addr) {
    constexpr int offset = (I % SLOTS) * 4096 + J * 1024;
    Frag x;
    if constexpr (I < 18)
        x.x = *reinterpret_cast<const lds8 *>(addr + offset);
    else
        x.x = __builtin_amdgcn_ds_read_m32x16f16_alt(reinterpret_cast<lds16 *>(addr), offset);
    return x;
}

template <int I> DEV void scheduled(int base, u2 key, u2 value, u4 d, int addr, Frag first,
                                    const Frag *q, const b4 *p, f4 *acc) {
    static_assert(GROUP == 1 && SLOTS == 5);
    auto pair = [&]<int J>(Frag x) {
        if constexpr (I < 18) {
            acc[J] = mma(q[17 - I].half[0], x.half[0], acc[J]);
            acc[J] = mma(q[17 - I].half[1], x.half[1], acc[J]);
        } else {
            constexpr int o = 2 * (I - 18);
            acc[o] = mma(p[J], x.half[0], acc[o]);
            acc[o + 1] = mma(p[J], x.half[1], acc[o + 1]);
        }
    };
    pair.template operator()<0>(first);
    pair.template operator()<1>(read_fragment<I, 1>(addr));
    pair.template operator()<2>(read_fragment<I, 2>(addr));
    Frag last = read_fragment<I, 3>(addr);
    if constexpr (I == 17 || I == 29) {
        pair.template operator()<3>(last);
        __builtin_amdgcn_sched_barrier(0);
    } else {
        // Finish all four waves' reads before refill can overwrite slot I.
        // The same CTA barrier makes I+1 visible. No speculative LDS reads.
        asm volatile("" : "+v"(last.x));
        retire<I + 1>(base, key, value, d);
        Frag next = read_fragment<I + 1, 0>(addr);
        __builtin_amdgcn_sched_barrier(0);
        pair.template operator()<3>(last);
        __builtin_amdgcn_sched_barrier(0);
        scheduled<I + 1>(base, key, value, d, addr, next, q, p, acc);
    }
}

template <int Pair> DEV void load_pair(int base, u2 io, u4 d) {
    constexpr int first = 2 * (Pair & 1);
    issue_slice<first, Pair * 2>(base, io, d);
    issue_slice<first + 1, Pair * 2 + 1>(base, io, d);
}

template <int Col> DEV void qk_slice(int addr, Frag query, f4 *scores) {
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
        Frag k0, k1;
        k0.x = *reinterpret_cast<const lds8 *>(addr + (Col % 4) * 4096 + j * 1024);
        k1.x = *reinterpret_cast<const lds8 *>(addr + (Col % 4) * 4096 + (j + 1) * 1024);
        scores[j] = mma(query.half[0], k0.half[0], scores[j]);
        scores[j + 1] = mma(query.half[0], k1.half[0], scores[j + 1]);
        scores[j] = mma(query.half[1], k0.half[1], scores[j]);
        scores[j + 1] = mma(query.half[1], k1.half[1], scores[j + 1]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int Pair, int Keep>
DEV void produce_k(int slot, u2 key, u2 value, u4 d, int ka, int shared_ka,
                   const Frag *q, const bf *pe, f4 *s) {
    BARRIER();
    if constexpr (Pair > 0)
        load_pair<Pair - 1>(slot, 2 * Pair <= Keep ? value : key, d);
    else if constexpr (Keep == 2)
        load_pair<1>(slot, value, d);
    constexpr int col = 2 * Pair;
    if constexpr (Pair == 8) {
        Frag rope;
        rope.x = *reinterpret_cast<const volatile b8 *>(pe + 32);
        qk_slice<17>(ka, rope, s);
        rope.x = *reinterpret_cast<const volatile b8 *>(pe);
        qk_slice<16>(ka, rope, s);
    } else {
        const int addr = col < Keep ? shared_ka : ka;
        qk_slice<col + 1>(addr, q[col + 1], s);
        qk_slice<col>(addr, q[col], s);
    }
    if constexpr (Pair > 0)
        produce_k<Pair - 1, Keep>(slot, key, value, d, ka, shared_ka, q, pe, s);
}

template <int Pair> DEV void pv_pair(int va, const b4 *p, f4 *out, float alpha, bool update) {
    constexpr int first = 4 * Pair;
    constexpr int offset = (Pair & 1) * 8192;
    auto step = [&]<int J>() {
        Frag a, b;
        a.x = __builtin_amdgcn_ds_read_m32x16f16_alt(reinterpret_cast<lds16 *>(va),
                                                      offset + J * 1024);
        b.x = __builtin_amdgcn_ds_read_m32x16f16_alt(reinterpret_cast<lds16 *>(va),
                                                      offset + 4096 + J * 1024);
        if constexpr (J == 0) {
            if (update) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    out[first + i] *= alpha;
            }
        }
        out[first] = mma(p[J], a.half[0], out[first]);
        out[first + 1] = mma(p[J], a.half[1], out[first + 1]);
        out[first + 2] = mma(p[J], b.half[0], out[first + 2]);
        out[first + 3] = mma(p[J], b.half[1], out[first + 3]);
        __builtin_amdgcn_sched_barrier(0);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
}

template <int Pair>
DEV void produce_v(int slot, u2 value, u4 d, int va, const b4 *p, f4 *out, float alpha, bool update) {
    BARRIER();
    load_pair<Pair + 1>(slot, value, d);
    pv_pair<Pair>(va, p, out, alpha, update);
    if constexpr (Pair < 6)
        produce_v<Pair + 1>(slot, value, d, va, p, out, alpha, update);
}

template <bool Pipeline, bool Schedule = false, int Keep = 0>
DEV void work(Inputs x, unsigned char *storage) {

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    const int row = blockIdx.x, head = wave * 16 + r;
    const int64_t qr = int64_t(row) * 64 + head;
    const int base = static_cast<int>(reinterpret_cast<uintptr_t>(storage));
    const int ka = base + r * 64 + (((r >> 1) ^ g) & 3) * 16;
    int va = base + (lane ^ ((lane >> 3) & 3) ^ (Keep ? lane >> 5 : 0)) * 16;
    const int slot = base + wave * 1024;
    const u4 ba = desc(x.a, x.na), bb = desc(x.b, x.nb);
    const int *ia = x.ia + int64_t(row) * 2048, *ib = x.ib + int64_t(row) * x.swa;
    const bf *nope = x.nope + row * x.nope_row + head * x.nope_head;
    const bf *pe = x.pe + row * x.pe_row + head * x.pe_head;
    static_assert(Keep == 0 || ((Keep == 2 || Keep == 4) && !Pipeline && !Schedule));
    constexpr int stored = Keep ? 16 : 18;
    Frag q[stored];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        q[i].x = *reinterpret_cast<const b8 *>(nope + i * 32 + g * 8);
#pragma unroll
    for (int i = 16; i < stored; ++i)
        q[i].x = *reinterpret_cast<const b8 *>(pe + (i - 16) * 32 + g * 8);
    int ahead = ia[lane];
    int future = Pipeline ? ia[64 + lane] : 0;
    __builtin_amdgcn_s_waitcnt(0);
#pragma unroll
    for (int i = 0; i < stored; ++i)
        asm volatile("" : "+v"(q[i].x));
    f4 out[32] = {};
    float anchor = -INFINITY, sum = 0;
    const float scale = 1.4426950408889634f * x.softmax_scale;
    const int count = (2048 + x.swa) / 64;
#pragma unroll 1
    for (int tile = 0; tile < count; ++tile) {
        // Both banks share one FP32 numerator, denominator and log2 anchor.
        // Repeated indices are independent contributions, including overlap.
        bool second = tile >= 32;
        int raw = ahead;
        bool in_range = unsigned(raw) < unsigned(second ? x.nb : x.na);
        unsigned long long valid = __ballot(in_range);
        if (!in_range)
            raw = 0;
        unsigned voff = ((lane & 3) ^ ((lane >> 3) & 3)) * 16;
        u2 key{unsigned(__shfl(raw, wave * 16 + (lane >> 2), 64)), voff};
        // MMAC emits token g+4*i. Reorder the V gather instead of
        // transposing four probability vectors across the wave.
        u2 value{unsigned(__shfl(raw, wave * 16 + (r >> 2) * 4 + g, 64)), voff};
        u4 d = second ? bb : ba;
        if constexpr (Keep) {
            if (tile == 0)
                load_pair<8>(slot, key, d);
        } else if constexpr (Pipeline) {
            if (tile == 0) {
                fill<0, SLOTS>(slot, key, value, d);
            } else {
                // Wait for V33 readers of slot 3 without draining the three
                // incoming K loads. retire<0> fences their first consumption.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                fill<3, SLOTS - 3>(slot, key, value, d);
            }
        } else {
            BARRIER();
            // The first wait also retires the ID read. The final iteration wraps.
            int next = tile + 1 < count ? tile + 1 : 0;
            const int *ptr = next >= 32 ? ib + (next - 32) * 64 : ia + next * 64;
            asm volatile("global_load_dword %0, %1, off" : "=v"(ahead) : "v"(ptr + lane) : "memory");
            fill<0, SLOTS>(slot, key, value, d);
        }
        f4 s[4] = {};
        if constexpr (Keep) {
            const int t = (r & 3) * 4 + (r >> 2);
            const int shared_ka = base + t * 64 + (((t >> 1) ^ (t >> 3) ^ g) & 3) * 16;
            value[1] ^= (lane >> 5) * 16;
            produce_k<8, Keep>(slot, key, value, d, ka, shared_ka, q, pe + g * 8, s);
        } else if constexpr (Schedule) {
            retire<0>(slot, key, value, d);
            scheduled<0>(slot, key, value, d, ka, read_fragment<0, 0>(ka), q, nullptr, s);
        } else {
            dot_k<0>(slot, key, value, d, ka, q, s);
        }
        if (valid != ~0ull) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (!((valid >> g) & (1ull << (j * 16 + i * 4))))
                        s[j][i] = -INFINITY;
            }
        }
        f4 m = s[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                m[i] = fmaxf(m[i], s[j][i]);
        }
        float hi = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3])) * scale;
        // An eight-bit margin limits rescaling. An empty tile has zero
        // weight. When a larger anchor is needed, rescale both states.
        const bool update = __any(hi > anchor);
        float alpha = 1.f;
        if (update) {
            hi = fmaxf(hi, __shfl_xor(hi, 16, 64));
            hi = fmaxf(hi, __shfl_xor(hi, 32, 64));
            float a = hi > anchor ? hi + 8.f : anchor;
            alpha = a == anchor ? 1.f : __builtin_amdgcn_exp2f(anchor - a);
            sum *= alpha;
            if constexpr (!Keep) {
#pragma unroll
                for (int i = 0; i < 32; ++i)
                    out[i] *= alpha;
            }
            anchor = a;
        }
        float c = anchor == -INFINITY ? 0.f : anchor;
        b4 p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s[j][i] = __builtin_amdgcn_exp2f(fmaf(s[j][i], scale, -c));
            sum += (s[j][0] + s[j][1]) + (s[j][2] + s[j][3]);
            // Keep whole-vector BF16 conversions on AICC clang 22.
            p[j] = __builtin_convertvector(s[j], b4);
            asm volatile("" : "+v"(p[j]), "+v"(sum));
            __builtin_amdgcn_sched_barrier(0);
        }
        asm volatile("" : "+v"(va));
        if constexpr (Keep) {
            const int next = tile + 1;
            if (next < count) {
                const int *ptr = next >= 32 ? ib + (next - 32) * 64 : ia + next * 64;
                ahead = *reinterpret_cast<const volatile int *>(ptr + lane);
            }
            pv_pair<0>(va, p, out, alpha, update);
            produce_v<1>(slot, value, d, va, p, out, alpha, update);
            BARRIER();
            if (next < count) {
                const bool next_b = next >= 32;
                int id = unsigned(ahead) < unsigned(next_b ? x.nb : x.na) ? ahead : 0;
                u2 next_key{unsigned(__shfl(id, wave * 16 + (lane >> 2), 64)), voff};
                load_pair<8>(slot, next_key, next_b ? bb : ba);
            }
            pv_pair<7>(va, p, out, alpha, update);
        } else if constexpr (Pipeline) {
            static_assert(SLOTS == 5 && GROUP == 1 && 33 % SLOTS == 3);
            dot_v<18, 32>(slot, key, value, d, va, p, out);
            retire<33>(slot, key, value, d);
            // All waves have retired V30..32 (slots 0..2). Issue the ID for
            // tile+2 first, then gather K0..2 for tile+1 while computing V33.
            // The next retire<0> leaves only four loads outstanding.
            if (tile + 1 < count) {
                ahead = future;
                const bool next_b = tile + 1 >= 32;
                int id = unsigned(ahead) < unsigned(next_b ? x.nb : x.na) ? ahead : 0;
                u2 next_key{unsigned(__shfl(id, wave * 16 + (lane >> 2), 64)), voff};
                int next = tile + 2;
                if (next < count) {
                    const int *ptr = next >= 32 ? ib + (next - 32) * 64 : ia + next * 64;
                    // Inline asm outputs are considered ready on return. Fence before
                    // any backedge VGPR copy (RSI-1 moved v201 into v230 too soon).
                    // retire<33> already drained VMEM. K0..2 still overlap V33.
                    asm volatile("global_load_dword %0, %1, off\n\ts_waitcnt vmcnt(0)"
                                 : "=v"(future) : "v"(ptr + lane) : "memory");
                }
                fill<0, 3>(slot, next_key, next_key, next_b ? bb : ba);
            }
            consume_v<33>(va, p, out);
        } else if constexpr (Schedule) {
            retire<18>(slot, key, value, d);
            scheduled<18>(slot, key, value, d, va, read_fragment<18, 0>(va), nullptr, p, out);
            // Keep the drain in its original MMAC mode when refills stop.
            dot_v<30, 33>(slot, key, value, d, va, p, out);
        } else {
            dot_v<18, 33>(slot, key, value, d, va, p, out);
        }
    }
    sum += __shfl_xor(sum, 16, 64);
    sum += __shfl_xor(sum, 32, 64);
    if (g == 0)
        x.lse[qr] = sum > 0 ? anchor * 0.6931471805599453f + __logf(sum) : x.empty_lse;
    float inv = sum > 0 ? 1.f / sum : 0.f;
    BARRIER();
    auto *stage = reinterpret_cast<unsigned *>(storage);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        Pack a, b;
        a.x = __builtin_convertvector(out[2 * n] * inv, b4);
        b.x = __builtin_convertvector(out[2 * n + 1] * inv, b4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned packed = unsigned(a.h[i]) | (unsigned(b.h[i]) << 16);
            // Each group of 32 lanes covers 32 different LDS banks in
            // both directions. A wave owns a disjoint 256-word region.
            stage[wave * 256 + i * 64 + (lane ^ (i * 16))] = packed;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        u4 vec;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            vec[j] = stage[wave * 256 + g * 64 + (lane ^ (j * 16))];
        b8 z = __builtin_bit_cast(b8, vec);
        __builtin_nontemporal_store(z, reinterpret_cast<b8 *>(x.o + qr * 512 + n * 32 + g * 8));
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
}
#endif

extern "C" __global__ __launch_bounds__(256) void PMLA_KERNEL(Inputs x) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) unsigned char storage[SLOTS * 4096];
    work<false>(x, storage);
#endif
}

extern "C" __global__ __launch_bounds__(256) void w3_pmla_r1_sched(Inputs x) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) unsigned char storage[SLOTS * 4096];
    work<false, true>(x, storage);
#endif
}

extern "C" __global__ __launch_bounds__(256) void w3_pmla_r1_v34_r2(Inputs x) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) unsigned char storage[4 * 4096];
    work<false, false, 2>(x, storage);
#endif
}

extern "C" __global__ __launch_bounds__(256) void w3_pmla_r1_v34_r4(Inputs x) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ __align__(16) unsigned char storage[4 * 4096];
    work<false, false, 4>(x, storage);
#endif
}

#ifdef PMLA_BENCH
extern "C" int pmla_occupancy(int mode, int *blocks) {
    switch (mode) {
    case 0: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, PMLA_KERNEL, 256, 0);
    case 2: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, w3_pmla_r1_v34_r2, 256, 0);
    case 4: return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, w3_pmla_r1_v34_r4, 256, 0);
    default: return hipErrorInvalidValue;
    }
}
#endif

// Include holes in row/head-transposed views when checking output aliases.
static bool query_span(Span &span, const bf *q, int m, int width, int64_t row, int64_t head) {
    if (!q || (uintptr_t(q) & 15) || row < 0 || head < 0 || ((row | head) & 7)) return false;
    const size_t limit = (UINTPTR_MAX - uintptr_t(q)) / sizeof(bf);
    if (limit < size_t(width) || size_t(head) > (limit - width) / 63) return false;
    const size_t last = size_t(head) * 63 + width;
    if (m > 1 && size_t(row) > (limit - last) / (m - 1)) return false;
    span = {q, (size_t(row) * (m - 1) + last) * sizeof(bf)};
    return true;
}

template <bool Schedule, bool V34 = false>
static int launch_checked(const bf *nope, const bf *pe, const bf *a, const bf *b,
                          const int *ia, const int *ib, bf *o, float *lse,
                          int m, int na, int nb, int swa, float softmax_scale,
                          int negative_empty, int64_t nope_row, int64_t nope_head,
                          int64_t pe_row, int64_t pe_head, int mode, hipStream_t stream) {
    if (!m) return hipSuccess;
    if (!(softmax_scale > 0 && softmax_scale < INFINITY)) return hipErrorInvalidValue;
    if (m <= 0 || na <= 0 || (swa && nb <= 0) || (swa != 0 && swa != 128 && swa != 512))
        return hipErrorInvalidValue;
    Span ns, ps;
    if (!query_span(ns, nope, m, 512, nope_row, nope_head) ||
        !query_span(ps, pe, m, 64, pe_row, pe_head) ||
        !a || !ia || !o || !lse || (swa && (!b || !ib)) ||
        ((uintptr_t(a) | uintptr_t(b) | uintptr_t(o)) & 15) ||
        ((uintptr_t(ia) | uintptr_t(ib) | uintptr_t(lse)) & 3))
        return hipErrorInvalidValue;
    if (!swa) { b = a; ib = ia; nb = na; }
    const size_t rows = size_t(m) * 64;
    Span spans[] = {{o, rows*1024}, {lse, rows*4}, ns, ps,
                    {a, size_t(na)*1152}, {b, size_t(nb)*1152},
                    {ia, size_t(m)*2048*4}, {ib, size_t(m)*swa*4}};
    if (aliases(spans, 2)) return hipErrorInvalidValue;
    Inputs args{nope, pe, a, b, nope_row, nope_head, pe_row, pe_head,
                ia, ib, o, lse, na, nb, swa, softmax_scale,
                negative_empty ? -INFINITY : INFINITY};
    if (!V34 && mode) return hipErrorInvalidValue;
    if constexpr (V34) {
        if (mode == 2)
            w3_pmla_r1_v34_r2<<<m, 256, 0, stream>>>(args);
        else if (mode == 4)
            w3_pmla_r1_v34_r4<<<m, 256, 0, stream>>>(args);
        else
            return hipErrorInvalidValue;
    } else if constexpr (Schedule)
        w3_pmla_r1_sched<<<m, 256, 0, stream>>>(args);
    else
        PMLA_KERNEL<<<m, 256, 0, stream>>>(args);
    return hipGetLastError();
}

extern "C" int launch_split(const bf *nope, const bf *pe, const bf *a, const bf *b,
                            const int *ia, const int *ib, bf *o, float *lse,
                            int m, int na, int nb, int swa, float softmax_scale,
                            int negative_empty, int64_t nope_row, int64_t nope_head,
                            int64_t pe_row, int64_t pe_head, int pipeline, hipStream_t stream) {
    return launch_checked<false>(nope, pe, a, b, ia, ib, o, lse, m, na, nb, swa, softmax_scale,
                                 negative_empty, nope_row, nope_head, pe_row, pe_head, pipeline, stream);
}

extern "C" int launch_split_sched(const bf *nope, const bf *pe, const bf *a, const bf *b,
                                  const int *ia, const int *ib, bf *o, float *lse,
                                  int m, int na, int nb, int swa, float softmax_scale,
                                  int negative_empty, int64_t nope_row, int64_t nope_head,
                                  int64_t pe_row, int64_t pe_head, int pipeline, hipStream_t stream) {
    return launch_checked<true>(nope, pe, a, b, ia, ib, o, lse, m, na, nb, swa, softmax_scale,
                                 negative_empty, nope_row, nope_head, pe_row, pe_head, pipeline, stream);
}

extern "C" int launch_split_v34(const bf *nope, const bf *pe, const bf *a, const bf *b,
                                const int *ia, const int *ib, bf *o, float *lse,
                                int m, int na, int nb, int swa, float softmax_scale,
                                int negative_empty, int64_t nope_row, int64_t nope_head,
                                int64_t pe_row, int64_t pe_head, int keep, hipStream_t stream) {
    return launch_checked<false, true>(nope, pe, a, b, ia, ib, o, lse, m, na, nb, swa, softmax_scale,
                                       negative_empty, nope_row, nope_head, pe_row, pe_head, keep, stream);
}

extern "C" int launch(const bf *q, const bf *a, const bf *b, const int *ia, const int *ib, bf *o,
                      float *lse, int m, int na, int nb, int swa, float softmax_scale,
                      int negative_empty, hipStream_t stream) {
    if (!m) return hipSuccess;
    return launch_split(q, q ? q + 512 : nullptr, a, b, ia, ib, o, lse, m, na, nb, swa,
                        softmax_scale, negative_empty, 64 * 576, 576, 64 * 576, 576, 0, stream);
}

// V32 has 512 OCP E4M3FN values, four FP32 scales and 64 BF16 RoPE values.
// Convert through IEEE half. The bias difference 15 - 7 is corrected by 2^8.
// 0x7e is finite (448). Only 0x7f and 0xff are NaNs.

using U8 = unsigned char __attribute__((ext_vector_type(8)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using S8 = uint16_t __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));
using B8 = __bf16 __attribute__((ext_vector_type(8)));

extern "C" __global__ void w3_unpack_v32(const unsigned char *a, const unsigned char *b, __bf16 *u,
                                    __bf16 *v, int n, int m) {
    int64_t row = int64_t(blockIdx.x) * 4 + (threadIdx.x >> 6);
    if (row >= n + m)
        return;
    int lane = threadIdx.x & 63;
    const unsigned char *x = row < n ? a + row * 656 : b + (row - n) * 656;
    __bf16 *out = row < n ? u + row * 576 : v + (row - n) * 576;
    U8 z = reinterpret_cast<const U8 *>(x)[lane];
    float scale = reinterpret_cast<const float *>(x + 512)[lane / 16];
    S8 bits;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int mag = z[i] & 127;
        bits[i] = (mag == 127 ? 0x7e00 : mag << 7) | ((z[i] & 128) << 8);
    }
    H8 h = __builtin_bit_cast(H8, bits);
    F8 fp = __builtin_convertvector(h, F8) * 256.f;
    reinterpret_cast<B8 *>(out)[lane] = __builtin_convertvector(fp * scale, B8);
    if (lane < 8)
        reinterpret_cast<B8 *>(out + 512)[lane] = reinterpret_cast<const B8 *>(x + 528)[lane];
}

extern "C" int convert(const unsigned char *a, const unsigned char *b, __bf16 *u, __bf16 *v, int n,
                       int m, hipStream_t stream) {
    if (!a || !u || n <= 0 || m < 0 || n > INT_MAX - 3 - m || (m && (!b || !v)) ||
        ((uintptr_t(a) | uintptr_t(b) | uintptr_t(u) | uintptr_t(v)) & 15) ||
        overlaps(u, size_t(n)*1152, v, size_t(m)*1152) ||
        overlaps(u, size_t(n)*1152, a, size_t(n)*656) ||
        overlaps(u, size_t(n)*1152, b, size_t(m)*656) ||
        overlaps(v, size_t(m)*1152, a, size_t(n)*656) ||
        overlaps(v, size_t(m)*1152, b, size_t(m)*656))
        return hipErrorInvalidValue;
    w3_unpack_v32<<<(n + m + 3) / 4, 256, 0, stream>>>(a, b, u, v, n, m);
    return hipGetLastError();
}
