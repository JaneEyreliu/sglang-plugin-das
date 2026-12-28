#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/hip/block_reduce.cuh>
#include <utility>

using BF16 = hip_bfloat16;
using Stats = at::native::WelfordData<float, int64_t>;
using Reduce = at::native::WelfordOps<float, float, int64_t, std::pair<float, float>>;

static_assert(sizeof(Stats) == 24, "Unexpected Welford scratch layout");
constexpr int native_threads = 512;
constexpr int wave_size = 64;
constexpr int native_waves = native_threads / wave_size;
constexpr int split_threads = 256;
constexpr int prefetch = 8;

__global__ __launch_bounds__(split_threads)
void partial_stats(int64_t group_size, const BF16* input, Stats* partial) {
    const int group = blockIdx.x;
    const int native_lane = blockIdx.y * split_threads + threadIdx.x;
    const BF16* group_start = input + group * group_size;
    Reduce op(0, false);
    Stats state(0, 0, 0, 0);
    for (int64_t i = native_lane; i < group_size; i += native_threads * prefetch) {
        float data[prefetch];
        #pragma unroll
        for (int step = 0; step < prefetch; ++step) {
            data[step] = float(group_start[i + step * native_threads]);
        }
        #pragma unroll
        for (int step = 0; step < prefetch; ++step) {
            state = op.reduce(state, data[step], i + step * native_threads);
        }
    }
    state = at::native::cuda_utils::WarpReduce(state, op);
    if ((threadIdx.x % wave_size) == 0) {
        partial[group * native_waves + native_lane / wave_size] = state;
    }
}

__global__ __launch_bounds__(wave_size)
void finish_stats(const Stats* partial, BF16 eps, float* mean, float* rstd) {
    const int group = blockIdx.x;
    Reduce op(0, false);
    Stats state = threadIdx.x < native_waves
        ? partial[group * native_waves + threadIdx.x] : Stats(0, 0, 0, 0);
    state = at::native::cuda_utils::WarpReduce(state, op);
    if (threadIdx.x == 0) {
        auto [v, m] = op.project(state);
        mean[group] = m;
        rstd[group] = c10::cuda::compat::rsqrt(v + float(eps));
    }
}

extern "C" int launch(
    int groups, int64_t group_size, const BF16* input, Stats* partial,
    float* mean, float* rstd, float eps, hipStream_t stream) {
    if (group_size <= 0 || group_size % (native_threads * prefetch) != 0)
        return hipErrorInvalidValue;
    partial_stats<<<dim3(groups, native_threads / split_threads), split_threads, 0, stream>>>(
        group_size, input, partial);
    int err = hipGetLastError();
    if (err) return err;
    finish_stats<<<groups, wave_size, 0, stream>>>(partial, BF16(eps), mean, rstd);
    return hipGetLastError();
}
