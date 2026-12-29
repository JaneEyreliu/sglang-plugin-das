#include "common.h"

// One wave owns a row. Bias is used only to rank the original probabilities.
template <bool guard = false>
DEV bool route(const float *logits, const float *bias, float *values, i64 *ids,
               float scale, u32 *retry = nullptr) {
    const int lane = threadIdx.x % 64;
    float p[4];
    u32 keys[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int e = lane * 4 + i;
        p[i] = sigmoid(logits[e]);
        keys[i] = ordered(p[i] + bias[e]);
    }
    float selected = 0;
    int expert = 0;
    u32 prev = 0xffffffffu, prev_expert = 0, marked = 0;
    bool close = false;
#pragma unroll 4
    for (int slot = 0; slot < 8; slot++) {
        u32 local_max = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
        u32 best = warp_max(local_max);
        int local = 3;
        float prob = p[3];
#pragma unroll
        for (int i = 2; i >= 0; --i) {
            if (keys[i] == best) {
                local = i;
                prob = p[i];
            }
        }
        int leader = __ffsll(__ballot(best == local_max)) - 1;
        int winner = leader * 4 + __builtin_amdgcn_readlane(local, leader);
        if constexpr (guard) {
            if (prev - best <= 16) {
                close = true;
                if (prev_expert / 4 == lane) marked |= 1u << (prev_expert % 4);
                if (winner / 4 == lane) marked |= 1u << (winner % 4);
            }
            prev = best;
            prev_expert = winner;
        }
        float winner_p = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(prob), leader));
        if (lane == slot) {
            selected = winner_p;
            expert = winner;
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (4 * lane + i == winner) keys[i] = 0;
    }
    if constexpr (guard) {
        u32 next = warp_max(max(max(keys[0], keys[1]), max(keys[2], keys[3])));
        if (prev - next <= 16) {
            close = true;
            if (prev_expert / 4 == lane) marked |= 1u << (prev_expert % 4);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (prev - keys[j] <= 16) marked |= 1u << j;
        }
        *retry = marked;
        if (close) return true;
    }
    float denom = warp_sum(selected);
    if (lane < 8) {
        values[lane] = (selected / fmaxf(denom, 1.e-20f)) * scale;
        ids[lane] = expert;
    }
    return false;
}


DEV float4 expand4(ushort4 v) {
    return make_float4(to_fp32(v.x), to_fp32(v.y), to_fp32(v.z), to_fp32(v.w));
}
DEV float4 expand4(float4 v) { return v; }

template <class X>
DEV void checked_route(const X *x, const float4 *w, const float *bias,
                       float *values, i64 *ids, float *scratch, int r, float scale) {
    u32 marked = 0;
    if (!route<true>(scratch+r*256,bias,values+r*8,ids+r*8,scale,&marked)) return;
    const int lane=threadIdx.x%64;
    for(int part=0;part<4;++part) {
        auto mask=__ballot((marked>>part)&1u);
        while(mask) {
            int e=part+4*(__ffsll(mask)-1);
            double sum=0;
            for(int i=lane;i<1536;i+=64) {
                float4 a=expand4(x[size_t(r)*1536+i]), b=w[e*1536+i];
                sum+=double(a.x)*b.x+double(a.y)*b.y;
                sum+=double(a.z)*b.z+double(a.w)*b.w;
            }
            for(int i=32;i;i/=2) sum+=__shfl_xor(sum,i);
            if(!lane) scratch[size_t(r)*256+e]=float(sum);
            mask &= mask-1;
        }
    }
    __threadfence_block();
    __builtin_amdgcn_wave_barrier();
    route(scratch+r*256,bias,values+r*8,ids+r*8,scale);
}

// Each CTA computes one whole column for four rows. Only the last producer
// routes a tile. Other CTAs never wait. The counter belongs to this invocation
// (zero on entry and exit), and is never shared by concurrent graphs.
struct RowMask {
    const u8 *valid;
    const void *count;
    int bytes;

    DEV void apply(int row, float *values, i64 *ids) const {
        const int lane = threadIdx.x % 64;
        const bool live = valid ? valid[row] : !count ||
            (bytes == 4 ? row < *static_cast<const int *>(count)
                        : row < *static_cast<const i64 *>(count));
        if (!live && lane < 8) {
            ids[row * 8 + lane] = -1;
            values[row * 8 + lane] = 0.f;
        }
    }
};

template <bool Masked = false, typename T>
DEV void decode_gate(const T *__restrict__ x, const T *__restrict__ w, const float *bias,
                     float *values, i64 *ids, float *scratch, u32 *done, int rows, float scale, RowMask mask = {}) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int e = blockIdx.x, base = blockIdx.y * 4;
    __shared__ float sums[4][4];
    __shared__ int last;
    float acc[4] = {};
#pragma unroll 3
    for (int k = 0; k < 1536; k += 256) {
        float4 b = expand4(w[e * 1536 + k + tid]);
#pragma unroll
        for (int r = 0; r < 4; r++) {
            float4 a = expand4(x[min(base + r, rows - 1) * 1536 + k + tid]);
            acc[r] = fmaf(a.x, b.x, acc[r]);
            acc[r] = fmaf(a.y, b.y, acc[r]);
            acc[r] = fmaf(a.z, b.z, acc[r]);
            acc[r] = fmaf(a.w, b.w, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float s = warp_sum(acc[r]);
        if (!lane) sums[r][wave] = s;
    }
    __syncthreads();
    if (!tid) {
#pragma unroll
        for (int r = 0; r < 4; r++)
            if (base + r < rows)
                scratch[(base + r) * 256 + e] =
                    (sums[r][0] + sums[r][1]) + (sums[r][2] + sums[r][3]);
        __threadfence();
        last = atomicInc(done + blockIdx.y, 255u) == 255;
        if (last) __threadfence();
    }
    __syncthreads();
    if (last && base + wave < rows) {
        int r = base + wave;
        checked_route(x,w,bias,values,ids,scratch,r,scale);
        if constexpr (Masked) mask.apply(r, values, ids);
    }
    return;
}

KERNEL __launch_bounds__(256) void fused_moe_router_top8_gate(const float4 *x, const float4 *w,
                                                              const float *bias, float *v, i64 *ids,
                                                              float *scratch, u32 *done, int rows, float scale) {
    decode_gate(x, w, bias, v, ids, scratch, done, rows, scale);
    return;
}
#if defined(WAVE1_ROUTER_MMAC)
// Cooperative matrix multiply. Each wave computes a 32x64 FP32 tile using
// gfx936 MMAC. Separate FP32 and BF16 specializations preserve the input type.
using fs2 = float __attribute__((ext_vector_type(2)));
using fs4 = float __attribute__((ext_vector_type(4)));
using b4 = short __attribute__((ext_vector_type(4)));
using b8 = short __attribute__((ext_vector_type(8)));

template <typename V> DEV V lds_read(const V *s, int row, int sub) {
    return s[row * 8 + (sub ^ ((row >> 1) & 7))];
}

template <typename V, typename G> DEV void lds_write(V *s, int row, int sub, G v) {
    s[row * 8 + (sub ^ ((row >> 1) & 7))] = v.lo;
    s[row * 8 + ((sub + 1) ^ ((row >> 1) & 7))] = v.hi;
    return;
}

template <bool bf, typename V, typename G>
DEV void mm_route(const G *__restrict__ x, const G *__restrict__ w, const float *bias,
                  float *values, i64 *ids, float *scratch, u32 *done, int rows, float scale) {
    const int t = threadIdx.x, wave = t / 64, lane = t % 64;
    const int m = blockIdx.y * 128, n = blockIdx.x * 128;
    const int row = t / 4, step = t % 4, sub = lane / 16;
    const int a0 = (wave / 2) * 32 + lane % 16;
    const int b0 = (wave % 2) * 64 + lane % 16;
    constexpr int stride = bf ? 768 : 1536;
    __shared__ V smem[256 * 8];
    __shared__ int last;
    fs4 acc[2][4] = {};
    int a_idx = min(m + row, rows - 1) * stride + step;
    int b_idx = (n + row) * stride + step;
    G pa = x[a_idx], pb = w[b_idx];
#pragma unroll 2
    for (int k = 0; k < stride; k += 4) {
        __syncthreads();
        lds_write(smem, row, step * 2, pa);
        lds_write(smem, row + 128, step * 2, pb);
        __syncthreads();
        if (k + 4 < stride) {
            pa = x[a_idx + k + 4];
            pb = w[b_idx + k + 4];
        }
#pragma unroll
        for (int z = 0; z < 8; z += 4) {
            V a[2], b[4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                a[i] = lds_read(smem, a0 + i * 16, z + sub);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                b[j] = lds_read(smem, 128 + b0 + j * 16, z + sub);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if constexpr (bf) {
                        auto &sum = acc[i][j];
                        sum = __builtin_amdgcn_mmac_f32_16x16x16bf16(a[i], b[j], sum);
                    } else {
                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x8f32(a[i], b[j], acc[i][j]);
                    }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = m + a0 + i * 16;
        if (r < rows)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    scratch[r * 256 + n + (wave % 2) * 64 + j * 16 + sub + p * 4] = acc[i][j][p];
    }
    __threadfence();
    __syncthreads();
    if (!t) last = atomicInc(done + blockIdx.y, 1u) == 1;
    __syncthreads();
    if (last) {
        __threadfence();
        for (int r = m + wave; r < min(m + 128, rows); r += 8) {
            checked_route(reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(w),
                          bias,values,ids,scratch,r,scale);
        }
    }
}

KERNEL __launch_bounds__(512) void fused_moe_router_fp32(const fs4 *x, const fs4 *w,
                                                         const float *bias, float *values, i64 *ids,
                                                         float *scratch, u32 *done, int rows, float scale) {
    mm_route<false, fs2>(x, w, bias, values, ids, scratch, done, rows, scale);
    return;
}

#endif
KERNEL void wave1_router_post(const float4 *x,const float4 *w,const float *bias,
        float *v,i64 *ids,float *scratch,int rows,float scale) {
    int row=blockIdx.x*4+threadIdx.x/64;
    if(row<rows) checked_route(x,w,bias,v,ids,scratch,row,scale);
}

extern "C" int run_router(const float *x,const float *w,const float *bias,float *v,i64 *ids,
        float *scratch,u32 *done,int rows,int prefill,float scale,hipStream_t stream) {
    if(prefill==2) {
        wave1_router_post<<<(rows+3)/4,256,0,stream>>>(
            reinterpret_cast<const float4*>(x),reinterpret_cast<const float4*>(w),
            bias,v,ids,scratch,rows,scale);
    } else if(prefill) {
#if defined(WAVE1_ROUTER_MMAC)
        fused_moe_router_fp32<<<dim3(2,(rows+127)/128),512,0,stream>>>(
            reinterpret_cast<const fs4*>(x),reinterpret_cast<const fs4*>(w),
            bias,v,ids,scratch,done,rows,scale);
#else
        return hipErrorInvalidValue;
#endif
    } else {
        fused_moe_router_top8_gate<<<dim3(256,(rows+3)/4),256,0,stream>>>(
            reinterpret_cast<const float4*>(x),reinterpret_cast<const float4*>(w),
            bias,v,ids,scratch,done,rows,scale);
    }
    return hipGetLastError();
}

KERNEL void wave1_router_post_masked(const float4 *x, const float4 *w, const float *bias,
        float *v, i64 *ids, float *scratch, int rows, float scale, RowMask mask) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row < rows) {
        checked_route(x, w, bias, v, ids, scratch, row, scale);
        mask.apply(row, v, ids);
    }
}

KERNEL __launch_bounds__(256) void wave1_router_gate_masked(const float4 *x, const float4 *w,
        const float *bias, float *v, i64 *ids, float *scratch, u32 *done,
        int rows, float scale, RowMask mask) {
    decode_gate<true>(x, w, bias, v, ids, scratch, done, rows, scale, mask);
}

extern "C" int run_router_masked(const float4 *x, const float4 *w, const float *bias,
        float *v, i64 *ids, float *scratch, u32 *done, const u8 *valid, const void *count,
        int rows, int mode, float scale, int bytes, hipStream_t stream) {
    if (!x || !w || !bias || !v || !ids || !scratch || rows <= 0 ||
        (count && bytes != 4 && bytes != 8)) return hipErrorInvalidValue;
    RowMask mask{valid, count, bytes};
    if (mode == 2)
        wave1_router_post_masked<<<(rows + 3) / 4, 256, 0, stream>>>(
            x, w, bias, v, ids, scratch, rows, scale, mask);
    else if (mode == 0 && done)
        wave1_router_gate_masked<<<dim3(256, (rows + 3) / 4), 256, 0, stream>>>(
            x, w, bias, v, ids, scratch, done, rows, scale, mask);
    else
        return hipErrorInvalidValue;
    return hipGetLastError();
}

#ifdef GLM54_ROUTER_K8
#include "router_k8.cuh"
#endif
