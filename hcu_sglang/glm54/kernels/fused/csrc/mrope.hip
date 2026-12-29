#include "common.h"

// Finite OCP E4M3FN, bias 7. Add half minus 1 plus retained LSB to
// implement ties-to-even. The subnormal grid spacing is 2^-9.
DEV u8 e4m3fn(float x) {
    u32 bits = __float_as_uint(x);
    u32 sign = (bits >> 24) & 128;
    u32 mag = bits & 0x7fffffff;
    u32 code = mag < 0x3c800000 ? __float2uint_rn(fabsf(x) * 512.f)
                                : ((mag + 0x7ffff + ((mag >> 20) & 1)) >> 20) - 960;
    return sign | min(126u, code);
}

DEV float rounded(float x) { return to_fp32(to_bf16(x)); }

DEV void rotate_pair(const u16 *src, u16 *dst, int d, bool neox, float cs, float sn, bool native) {
    int a = neox ? d : 2*d, b = neox ? d+32 : 2*d+1;
    float x = to_fp32(src[a]), y = to_fp32(src[b]);
    dst[a] = to_bf16(native ? rounded(x*cs) - rounded(y*sn) : x*cs-y*sn);
    dst[b] = to_bf16(native ? rounded(y*cs) + rounded(x*sn) : y*cs+x*sn);
}

template<int group>
__global__ __launch_bounds__(256) void wave1_mrope_store(
    const i64 *loc, const u16 *x, const u16 *k, const u16 *q,
    const i64 *coords, const void *trig, const i64 *axes, u16 *result,
    u8 *pool, int heads, int flags, int npos, int slots, i64 x_row, i64 k_row,
    i64 qr, i64 qh, i64 dst_head) {
    const int row = blockIdx.x, t = threadIdx.x, d = t % 32;
    float cs=1.f, sn=0.f;
    bool skip = false;
    if (q) {
        const int axis = axes ? int(axes[d]) : int(d>=11)+int(d>=22);
        i64 pos = coords[(flags & 1 ? axis : 0) * size_t(gridDim.x) + row];
        const bool bad = pos < 0 || pos >= npos;
        skip = __any(bad);
        size_t off=(bad ? 0 : pos)*64+d;
        cs = flags&2 ? rounded(static_cast<const float*>(trig)[off]) : to_fp32(static_cast<const u16*>(trig)[off]);
        sn = flags&2 ? rounded(static_cast<const float*>(trig)[off+32]) : to_fp32(static_cast<const u16*>(trig)[off+32]);
        if (bad) { cs=1.f; sn=0.f; }
        for (int h=t/32; h<heads; h+=8) {
            rotate_pair(q + row * qr + h * qh, result + (i64(row) * heads + h) * dst_head,
                        d, flags&4, cs, sn, flags&8);
        }
    }
    i64 slot=loc[row];
    if (skip || slot < 0 || slot >= slots || (slot==0 && (flags&16))) return;
    u8 *dest=pool+slot*(group ? 656 : 1152);
    if (t<32) {
        u16 *rope=reinterpret_cast<u16*>(dest+(group ? 528 : 1024));
        const u16 *src=k+size_t(row)*k_row;
        if (q) rotate_pair(src,rope,d,flags&4,cs,sn,flags&8);
        else { rope[d]=src[d]; rope[d+32]=src[d+32]; }
    }
    const u32 pair=reinterpret_cast<const u32*>(x + size_t(row)*x_row)[t];
    if constexpr (!group) {
        reinterpret_cast<u32*>(dest)[t]=pair;
    } else {
        float a = to_fp32(pair), b = to_fp32(pair >> 16);
        float peak = fmaxf(fabsf(a), fabsf(b));
        if (!isfinite(a) || !isfinite(b)) peak = INFINITY;
    #pragma unroll
        for (int s = group / 4; s; s /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, s, group / 2));
        // Match FlashMLA's G32 floor and the host's unrounded G128 scale.
        bool invalid = !isfinite(peak);
        float scale = peak * (1.f / 448.f);
        if constexpr (group == 32) {
            u32 exp = (__float_as_uint(fmaxf(scale, 1.e-4f)) + 0x7fffff) >> 23;
            if (invalid) exp = 255;
            scale = __uint_as_float(exp << 23);
            if (!(t % 16)) dest[512 + t / 16] = exp;
        } else {
            if (!(t % 64)) reinterpret_cast<float *>(dest + 512)[t / 64] = scale;
        }
        float inv = scale == 0.f ? 0.f : 1.f / scale;
        reinterpret_cast<u16 *>(dest)[t] = invalid ? 0x7f7f :
            u16(e4m3fn(a * inv)) | (u16(e4m3fn(b * inv)) << 8);
    }
}

extern "C" int run_rope(const i64 *loc,const u16 *x,const u16 *k,const u16 *q,
        const i64 *coords,const void *trig,const i64 *axes,u16 *result,u8 *pool,
        int heads,int flags,int npos,int slots,int rows,int group,hipStream_t stream) {
#define RUN(G) wave1_mrope_store<G><<<rows,256,0,stream>>>(loc,x,k,q,coords,trig,axes,result,pool,heads,flags,npos,slots,512,64,i64(heads)*64,64,64)
    if (group==128) { RUN(128); }
    else if (group==32) { RUN(32); }
    else if (!group) { RUN(0); }
    else return hipErrorInvalidValue;
    return hipGetLastError();
}

extern "C" int run_rope_joined(const i64 *loc, const u16 *x, const u16 *k, const u16 *q,
        const i64 *coords, const void *trig, const i64 *axes, u16 *result, u8 *pool,
        int heads, int flags, int npos, int slots, int rows, i64 qr, i64 qh, i64 kr,
        hipStream_t stream) {
    if (!loc || !x || !k || !q || !coords || !trig || !result || !pool ||
        rows <= 0 || heads <= 0 || npos <= 0 || slots <= 0 || qh < 64 || qr / heads < qh ||
        kr < 64 || qr > INT64_MAX / rows / 2 || kr > INT64_MAX / rows / 2 ||
        ((uintptr_t(x) | uintptr_t(pool)) & 3)) return hipErrorInvalidValue;
    wave1_mrope_store<128><<<rows, 256, 0, stream>>>(loc, x, k, q, coords, trig, axes,
        result, pool, heads, flags, npos, slots, 512, kr, qr, qh, 576);
    return hipGetLastError();
}

extern "C" int run_store_g128(const i64 *loc, const u16 *x, const u16 *k, u8 *pool,
        int rows, int slots, int flags, i64 x_row, i64 k_row, hipStream_t stream) {
    if (!loc || !x || !k || !pool || rows <= 0 || slots <= 0 || x_row < 512 ||
        k_row < 64 || (x_row & 1) || (uintptr_t(x) & 3) || (uintptr_t(pool) & 3) ||
        x_row > INT64_MAX / rows / 2 || k_row > INT64_MAX / rows / 2)
        return hipErrorInvalidValue;
    wave1_mrope_store<128><<<rows,256,0,stream>>>(loc, x, k, nullptr, nullptr, nullptr,
        nullptr, nullptr, pool, 0, flags, 0, slots, x_row, k_row, 0, 0, 0);
    return hipGetLastError();
}

// CP-local rotation before K all-gather. Host indexing keeps native position
// checks and casts trig to BF16. Each pair retains both product roundings.
KERNEL void glm_cp_mrope(const u16 *q, const u16 *k, const u16 *trig,
        const i64 *axes, u16 *qo, u16 *ko, i64 qr, i64 qh, i64 kr, int flags) {
    const int row = blockIdx.x, t = threadIdx.x, d = t % 32;
    const i64 axis = (flags & 1) ? axes[d] : 0;
    const u16 *cs = trig + (axis * gridDim.x + row) * 64 + d;
    const float c = to_fp32(cs[0]), s = to_fp32(cs[32]);
    for (int h = t / 32; h < 64; h += 8)
        rotate_pair(q + row * qr + h * qh, qo + (i64(row) * 64 + h) * 64,
                    d, flags & 2, c, s, true);
    if (t < 32) rotate_pair(k + row * kr, ko + i64(row) * 64, d, flags & 2, c, s, true);
}

extern "C" int run_cp_mrope(const u16 *q, const u16 *k, const u16 *trig, const i64 *axes,
        u16 *qo, u16 *ko, int rows, i64 qr, i64 qh, i64 kr, int flags, hipStream_t stream) {
    if (!q || !k || !trig || !axes || !qo || !ko || rows <= 0 || qh < 64 ||
        qh > qr / 64 || kr < 64 || qr > INT64_MAX / rows / 2 || kr > INT64_MAX / rows / 2)
        return hipErrorInvalidValue;
    glm_cp_mrope<<<rows,256,0,stream>>>(q,k,trig,axes,qo,ko,qr,qh,kr,flags);
    return hipGetLastError();
}
