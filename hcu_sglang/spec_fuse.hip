#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ int64_t read_idx(const void* ptr, int64_t idx, int is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ void write_idx(void* ptr, int64_t idx, int64_t val, int is_i64) {
    if (is_i64) {
        reinterpret_cast<int64_t*>(ptr)[idx] = val;
    } else {
        reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
    }
}

struct PrepareArgs {
    const void* req_pool_indices;
    const void* start_positions;
    const void* verify_cache_locs;
    const void* req_to_device_buffer;
    int32_t* req_device_buffer_tokens;
    int32_t* req_device_buffer_token_locs;
    void* mapping;
    int64_t devbuf_stride0;
    int64_t tok_stride0;
    int64_t tok_stride1;
    int64_t loc_stride0;
    int64_t loc_stride1;
    int32_t bs;
    int32_t width;
    int32_t extra_start;
    int32_t num_layers;
    int32_t rid_i64;
    int32_t pos_i64;
    int32_t vcl_i64;
    int32_t devbuf_i64;
    int32_t map_i64;
};

__global__ void spec_prepare_verify_kernel(PrepareArgs a) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = a.bs * a.width;
    if (tid >= total) return;

    int r = tid / a.width;
    int off = tid % a.width;
    int64_t rid = read_idx(a.req_pool_indices, r, a.rid_i64);
    int64_t pos = read_idx(a.start_positions, r, a.pos_i64) + off;
    int64_t col = static_cast<int64_t>(a.extra_start) + off;
    int64_t dev_loc = read_idx(a.req_to_device_buffer, rid * a.devbuf_stride0 + col, a.devbuf_i64);

    int32_t pos32 = static_cast<int32_t>(pos);
    int32_t loc32 = static_cast<int32_t>(dev_loc);
    int64_t tok_base = rid * a.tok_stride1 + col;
    int64_t loc_base = rid * a.loc_stride1 + col;
    for (int l = 0; l < a.num_layers; ++l) {
        a.req_device_buffer_tokens[static_cast<int64_t>(l) * a.tok_stride0 + tok_base] = pos32;
        a.req_device_buffer_token_locs[static_cast<int64_t>(l) * a.loc_stride0 + loc_base] = loc32;
    }
    int64_t vcl = read_idx(a.verify_cache_locs, tid, a.vcl_i64);
    write_idx(a.mapping, vcl, dev_loc, a.map_i64);
}

struct CommitArgs {
    const void* req_pool_indices;
    const void* seq_lens;
    const void* accept_indices;
    const void* verify_cache_locs;
    void* mapping;
    const void* req_to_token;
    const void* req_to_device_buffer;
    const void* req_to_host_pool;
    int32_t* req_device_buffer_tokens;
    int32_t* req_device_buffer_token_locs;
    void* out_src_dev_locs;
    void* out_dst_dev_locs;
    void* out_host_locs;
    int64_t rtt_stride0;
    int64_t devbuf_stride0;
    int64_t host_stride0;
    int64_t tok_stride0;
    int64_t tok_stride1;
    int64_t loc_stride0;
    int64_t loc_stride1;
    int32_t bs;
    int32_t width;
    int32_t verify_width;
    int32_t device_buffer_size;
    int32_t bank_start;
    int32_t num_layers;
    int32_t rid_i64;
    int32_t seq_i64;
    int32_t acc_i64;
    int32_t vcl_i64;
    int32_t map_i64;
    int32_t rtt_i64;
    int32_t devbuf_i64;
    int32_t host_i64;
};

__global__ void spec_commit_accept_kernel(CommitArgs a) {
    int tid = threadIdx.x;
    int total = a.bs * a.width;

    int64_t rid = 0;
    int64_t pos = 0;
    int64_t canon_loc = 0;
    int64_t cache_pos = 0;
    int64_t cache_loc = 0;
    int valid = 0;
    int cache_mask = 0;
    int s = 0;

    if (tid < total) {
        int r = tid / a.width;
        s = tid % a.width;
        int64_t acc = read_idx(a.accept_indices, tid, a.acc_i64);
        valid = (acc >= 0) ? 1 : 0;

        int count = 0;
        int row_base = r * a.width;
        for (int k = 0; k < a.width; ++k) {
            if (read_idx(a.accept_indices, row_base + k, a.acc_i64) >= 0) {
                ++count;
            }
        }

        rid = read_idx(a.req_pool_indices, r, a.rid_i64);
        pos = read_idx(a.seq_lens, r, a.seq_i64) + s;

        int64_t src_off = valid ? acc : static_cast<int64_t>(r * a.verify_width + s);
        int64_t vcl_src = read_idx(a.verify_cache_locs, src_off, a.vcl_i64);
        int64_t src_dev_loc = read_idx(a.mapping, vcl_src, a.map_i64);

        canon_loc = read_idx(a.req_to_token, rid * a.rtt_stride0 + pos, a.rtt_i64);
        cache_mask = (valid && ((pos < a.device_buffer_size) || (s == count - 1))) ? 1 : 0;
        int64_t clamped_pos = (pos < a.device_buffer_size) ? pos : static_cast<int64_t>(a.device_buffer_size);
        cache_pos = cache_mask ? clamped_pos : (static_cast<int64_t>(a.bank_start) + s);
        cache_loc = read_idx(a.req_to_device_buffer, rid * a.devbuf_stride0 + cache_pos, a.devbuf_i64);
        int64_t dst_dev_loc = cache_mask ? cache_loc : src_dev_loc;
        int64_t host_loc = read_idx(a.req_to_host_pool, rid * a.host_stride0 + pos, a.host_i64);

        write_idx(a.out_src_dev_locs, tid, src_dev_loc, a.map_i64);
        write_idx(a.out_dst_dev_locs, tid, dst_dev_loc, a.map_i64);
        write_idx(a.out_host_locs, tid, host_loc, a.host_i64);
    }

    __syncthreads();

    int total_vcl = a.bs * a.verify_width;
    for (int i = tid; i < total_vcl; i += blockDim.x) {
        int64_t vcl = read_idx(a.verify_cache_locs, i, a.vcl_i64);
        write_idx(a.mapping, vcl, 0, a.map_i64);
    }

    __syncthreads();

    if (tid < total) {
        write_idx(a.mapping, canon_loc, cache_mask ? cache_loc : 0, a.map_i64);
        int64_t bank_col = static_cast<int64_t>(a.bank_start) + s;
        int32_t bank_val = (valid && !cache_mask) ? static_cast<int32_t>(pos) : -1;
        int64_t bank_base = rid * a.tok_stride1 + bank_col;
        for (int l = 0; l < a.num_layers; ++l) {
            a.req_device_buffer_tokens[static_cast<int64_t>(l) * a.tok_stride0 + bank_base] = bank_val;
        }
    }

    __syncthreads();

    if (tid < total && cache_mask) {
        int32_t pos32 = static_cast<int32_t>(pos);
        int32_t loc32 = static_cast<int32_t>(cache_loc);
        int64_t tok_base = rid * a.tok_stride1 + cache_pos;
        int64_t loc_base = rid * a.loc_stride1 + cache_pos;
        for (int l = 0; l < a.num_layers; ++l) {
            a.req_device_buffer_tokens[static_cast<int64_t>(l) * a.tok_stride0 + tok_base] = pos32;
            a.req_device_buffer_token_locs[static_cast<int64_t>(l) * a.loc_stride0 + loc_base] = loc32;
        }
    }
}

extern "C" int launch_spec_prepare_verify(const PrepareArgs* args, hipStream_t stream) {
    int total = args->bs * args->width;
    if (total <= 0) return 0;
    int threads = 128;
    int blocks = (total + threads - 1) / threads;
    hipLaunchKernelGGL(spec_prepare_verify_kernel, dim3(blocks), dim3(threads), 0, stream, *args);
    return static_cast<int>(hipGetLastError());
}

extern "C" int launch_spec_commit_accept(const CommitArgs* args, hipStream_t stream) {
    int total = args->bs * args->width;
    if (total <= 0 || total > 256) return -1;
    int threads = 64;
    while (threads < total && threads < 256) threads <<= 1;
    hipLaunchKernelGGL(spec_commit_accept_kernel, dim3(1), dim3(threads), 0, stream, *args);
    return static_cast<int>(hipGetLastError());
}
