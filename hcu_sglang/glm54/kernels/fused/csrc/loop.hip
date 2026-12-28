#include "common.h"

KERNEL void wave1_loop_blend(const u16 *z, const u16 *x, const u16 *beta, u16 *out, int width) {
    size_t start=size_t(blockIdx.x)*width;
    float b=to_fp32(beta[blockIdx.x]);
    for (int d=threadIdx.x;d<width;d+=blockDim.x) {
        size_t i=start+d;
        float a=to_fp32(x[i]);
        float diff=to_fp32(to_bf16(to_fp32(z[i])-a));
        out[i]=to_bf16(a+to_fp32(to_bf16(b*diff)));
    }
}

template <class Slot>
DEV void loop_slots(const int *table, const int *req, const i64 *pos,
        const u8 *active, const int *source, int *bank0, int *swa,
        int requests, int stride, int width, int window, const Slot *mapping, int length) {
    size_t row=blockIdx.x;
    const bool live=active[row];
    for(int j=threadIdx.x;j<width;j+=blockDim.x){
        size_t i=row*width+j;
        int v=source[i];
        bank0[i]=live && v>0 ? v : -1;
    }
    for(int j=threadIdx.x;j<window;j+=blockDim.x){
        int back=window-1-j;
        i64 col=pos[row]>=back ? pos[row]-back : -1;
        int r=req[row], slot=-1;
        if(live && unsigned(r)<unsigned(requests) && col>=0 && col<stride)
            slot=table[size_t(r)*stride+col];
        if (mapping) {
            const Slot mapped = slot > 0 && slot < length ? mapping[slot] : -1;
            swa[row*window+j] = mapped > 0 ? int(mapped) : -1;
        } else {
            swa[row*window+j]=slot>0 ? slot : -1;
        }
    }
}

KERNEL void wave1_loop_slots(const int *table, const int *req, const i64 *pos,
        const u8 *active, const int *source, int *bank0, int *swa,
        int requests, int stride, int width, int window) {
    loop_slots<int>(table, req, pos, active, source, bank0, swa, requests, stride,
                    width, window, nullptr, 0);
}

template <class Slot>
__global__ void glm_loop_slots_swa(const int *table, const int *req, const i64 *pos,
        const u8 *active, const int *source, int *bank0, int *swa,
        const Slot *mapping, int requests, int stride, int width, int window, int length) {
    loop_slots(table, req, pos, active, source, bank0, swa, requests, stride,
               width, window, mapping, length);
}

KERNEL void wave1_loop_append(const i64 *loc,const u16 *x,const u16 *k,u16 *pool,int slots) {
    i64 s=loc[blockIdx.x];
    if (s<=0 || s>=slots) return;
    for(int d=threadIdx.x;d<576;d+=blockDim.x)
        pool[s*576+d]=d<512 ? x[size_t(blockIdx.x)*512+d] : k[size_t(blockIdx.x)*64+d-512];
}

extern "C" int run_blend(const u16 *z,const u16 *x,const u16 *b,u16 *out,
                         int rows,int width,hipStream_t stream) {
    wave1_loop_blend<<<rows,256,0,stream>>>(z,x,b,out,width);
    return hipGetLastError();
}
extern "C" int run_slots(const int *table,const int *req,const i64 *pos,const u8 *active,
        const int *source,int *bank0,int *swa,int requests,int stride,int width,int window,
        int rows,hipStream_t stream) {
    wave1_loop_slots<<<rows,256,0,stream>>>(table,req,pos,active,source,bank0,swa,requests,stride,width,window);
    return hipGetLastError();
}
extern "C" int run_slots_swa(const int *table, const int *req, const i64 *pos, const u8 *active,
        const int *source, int *bank0, int *swa, const void *mapping, int requests,
        int stride, int width, int window, int rows, int length, int itemsize, hipStream_t stream) {
    if (!rows) return hipSuccess;
    if (!table || !req || !pos || !active || !source || !bank0 || !mapping || (!swa && window) ||
        requests <= 0 || stride <= 0 || width <= 0 || window < 0 || rows < 0 || length <= 0 ||
        (itemsize != 4 && itemsize != 8)) return hipErrorInvalidValue;
    if (itemsize == 4)
        glm_loop_slots_swa<int><<<rows, 256, 0, stream>>>(
            table, req, pos, active, source, bank0, swa, static_cast<const int *>(mapping),
            requests, stride, width, window, length);
    else
        glm_loop_slots_swa<i64><<<rows, 256, 0, stream>>>(
            table, req, pos, active, source, bank0, swa, static_cast<const i64 *>(mapping),
            requests, stride, width, window, length);
    return hipGetLastError();
}
extern "C" int run_append(const i64 *loc,const u16 *x,const u16 *k,u16 *pool,int slots,
                          int rows,hipStream_t stream) {
    wave1_loop_append<<<rows,256,0,stream>>>(loc,x,k,pool,slots);
    return hipGetLastError();
}

// Keep duplicate slots and their original order. Each bank has its own map.
KERNEL void glm_remap_slots(const int *src, const int *pages, int *dst,
                            int count, int capacity, int page_size) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(count)) return;
    const int slot = src[i];
    const int page = slot / page_size;
    const int target = page > 0 && page < capacity ? pages[page] : -1;
    dst[i] = target > 0 ? target * page_size + slot % page_size : -1;
}

extern "C" int run_remap(const int *src, const int *pages, int *dst,
                         int count, int capacity, int page_size, hipStream_t stream) {
    if (!src || !pages || !dst || count <= 0 || capacity <= 0 || page_size <= 0 ||
        int64_t(capacity) * page_size > INT32_MAX)
        return hipErrorInvalidValue;
    glm_remap_slots<<<(unsigned(count) + 255) / 256, 256, 0, stream>>>(
        src, pages, dst, count, capacity, page_size);
    return hipGetLastError();
}

template <class Slot>
__global__ void glm_mla_prefix(const Slot *table, const u8 *valid, Slot *out, int width) {
    const size_t row = blockIdx.x;
    const bool live = valid[row];
    const size_t start = row * width;
    for (unsigned j = threadIdx.x; j < unsigned(width); j += blockDim.x) {
        const Slot slot = table[start + j];
        out[start + j] = live && slot > 0 ? slot : Slot(-1);
    }
}

extern "C" int run_mla_prefix(const void *table, const u8 *valid, void *out,
        int rows, int width, int bytes, hipStream_t stream) {
    if (!table || !valid || !out || rows <= 0 || width <= 0 ||
        (bytes != 4 && bytes != 8)) return hipErrorInvalidValue;
    if (bytes == 4)
        glm_mla_prefix<<<rows, 256, 0, stream>>>(
            static_cast<const int *>(table), valid, static_cast<int *>(out), width);
    else
        glm_mla_prefix<<<rows, 256, 0, stream>>>(
            static_cast<const i64 *>(table), valid, static_cast<i64 *>(out), width);
    return hipGetLastError();
}
