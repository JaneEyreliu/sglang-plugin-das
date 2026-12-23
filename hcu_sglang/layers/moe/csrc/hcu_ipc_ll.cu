// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native single-node 8-GPU HIP IPC Low-Latency All-to-All v2 for HY4-Flash W4A8 MoE.
// Improvements in v2:
//   - Multi-slot ping-pong (3 slots): eliminates Dispatch's leading barrier whenever
//     slot != *last_slot (41/41 layers on HY4-Flash -> 2 barriers/layer instead of 3),
//     while automatically falling back to a leading barrier if slot == *last_slot.
//   - Single-pass register quantization in Dispatch (reads BF16 x_row once from HBM).
//   - LDS pointer/weight cache + 4x unrolled pipelined uint4 P2P PULL in Combine.

#include <ATen/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace hcu_ipc_ll {
namespace {

constexpr int kMaxWorldSize = 8;
constexpr int kFixedGrid = 48;  // Strictly <= 80 CUs on gfx936 -> 100% co-resident, deadlock-free.
constexpr int kMaxFastK = 32;   // HY4-Flash uses K=16.

#define HCU_HIP_CHECK(call)                                                    \
  do {                                                                         \
    hipError_t _err = (call);                                                  \
    if (_err != hipSuccess) {                                                  \
      throw std::runtime_error(std::string("HIP error in ") + #call + ": " +   \
                               hipGetErrorString(_err));                       \
    }                                                                          \
  } while (0)

__device__ __forceinline__ void cross_gpu_barrier(
    uint64_t* __restrict__ local_epoch,
    uint64_t* __restrict__ local_cta_arrived,
    uint64_t* const* __restrict__ peer_barrier_flags,
    int rank,
    int world_size) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev_ep = __hip_atomic_load(
        local_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t target_ep = prev_ep + 1ULL;
    __threadfence_system();
    uint64_t ticket = __hip_atomic_fetch_add(
                          local_cta_arrived, 1ULL, __ATOMIC_ACQ_REL,
                          __HIP_MEMORY_SCOPE_AGENT) +
                      1ULL;
    if (ticket == target_ep * static_cast<uint64_t>(kFixedGrid)) {
      for (int p = 0; p < world_size; ++p) {
        __hip_atomic_store(&peer_barrier_flags[p][rank], target_ep,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      uint64_t* my_flags = peer_barrier_flags[rank];
      for (int p = 0; p < world_size; ++p) {
        while (__hip_atomic_load(&my_flags[p], __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < target_ep) {
          // Spin wait on uncached peer flag
        }
      }
      __hip_atomic_store(local_epoch, target_ep, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
      while (__hip_atomic_load(local_epoch, __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_SYSTEM) < target_ep) {
        // Wait for last CTA to finish cross-GPU barrier; SYSTEM acquire invalidates CU L1
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Dispatch Kernel v2:
//   - If *last_slot == slot (single-slot or wrap collision): zero own recv_count + Barrier 1.
//   - Otherwise (*last_slot != slot): NO leading barrier! All peers already zeroed recv_count[slot]
//     during the prior Combine of `slot` and passed >= 2 full barriers since `slot` was last read.
//   - Single-pass register quantization (for H <= 2048) + 4-wavefront uint4 HSW PUSH.
//   - Single trailing Cross-GPU Barrier (ensures all peer writes & recv_counts visible).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
ipc_ll_dispatch_kernel(
    const __hip_bfloat16* __restrict__ x,          // [T, H] bf16
    const int64_t* __restrict__ topk_ids,          // [T, K] int64
    int8_t* const* __restrict__ peer_recv_x,       // [world_size] -> [E_local, cap, H] int8
    float* const* __restrict__ peer_recv_scales,   // [world_size] -> [E_local, cap] fp32
    int32_t* const* __restrict__ peer_recv_count,  // [world_size] -> [E_local] int32
    int32_t* __restrict__ dst_slots,               // [T, K] int32
    uint64_t* __restrict__ local_epoch,
    uint64_t* __restrict__ local_cta_arrived,
    uint64_t* const* __restrict__ peer_barrier_flags,
    int64_t* __restrict__ last_slot,
    int slot_id,
    int T,
    int H,
    int K,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  extern __shared__ uint8_t smem[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(smem);
  float* s_amax = reinterpret_cast<float*>(smem + ((H + 15) & ~15));

  const int tid = threadIdx.x;
  const int wf_id = tid >> 6;   // 0..3 (wavefront size 64 on gfx936)
  const int lane = tid & 63;    // 0..63

  // Leading barrier ONLY when reusing the exact same slot back-to-back.
  const int prev_s = static_cast<int>(
      __hip_atomic_load(last_slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
  if (prev_s == slot_id) {
    if (blockIdx.x == 0) {
      for (int e = tid; e < E_local; e += 256) {
        peer_recv_count[rank][e] = 0;
      }
    }
    cross_gpu_barrier(local_epoch, local_cta_arrived, peer_barrier_flags,
                      rank, world_size);
  }

  const int H_u4 = H >> 4;   // H / 16 (96 for H=1536)
  const int H_u64 = H >> 3;  // fallback H / 8
  const bool use_u4 = ((H & 15) == 0);
  const bool single_pass_reg = (H <= 2048);
  const int total_experts = E_local * world_size;

  for (int t = blockIdx.x; t < T; t += kFixedGrid) {
    const __hip_bfloat16* x_row = x + static_cast<int64_t>(t) * H;

    // 3a. Load x_row once into registers (H <= 2048 -> <= 8 elems/thread) and compute absmax.
    float reg_v[8];
    float local_max = 0.0f;
    if (single_pass_reg) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        if (d < H) {
          float v = __bfloat162float(x_row[d]);
          reg_v[i] = v;
          float av = fabsf(v);
          if (av > local_max) local_max = av;
        }
      }
    } else {
      for (int d = tid; d < H; d += 256) {
        float av = fabsf(__bfloat162float(x_row[d]));
        if (av > local_max) local_max = av;
      }
    }

    for (int offset = 32; offset > 0; offset >>= 1) {
      float o = __shfl_down(local_max, offset, 64);
      if (o > local_max) local_max = o;
    }
    if (lane == 0) s_amax[wf_id] = local_max;
    __syncthreads();
    if (tid == 0) {
      float m = s_amax[0];
      if (s_amax[1] > m) m = s_amax[1];
      if (s_amax[2] > m) m = s_amax[2];
      if (s_amax[3] > m) m = s_amax[3];
      float scale = (m > 1e-12f ? m : 1e-12f) / 127.0f;
      s_amax[0] = scale;
      s_amax[1] = 1.0f / scale;
    }
    __syncthreads();
    const float scale = s_amax[0];
    const float inv_scale = s_amax[1];

    // 3b. Quantize directly from registers into LDS (zero second HBM read).
    if (single_pass_reg) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        if (d < H) {
          float qf = rintf(reg_v[i] * inv_scale);
          if (qf > 127.0f) qf = 127.0f;
          if (qf < -127.0f) qf = -127.0f;
          s_xq[d] = static_cast<int8_t>(static_cast<int>(qf));
        }
      }
    } else {
      for (int d = tid; d < H; d += 256) {
        float qf = rintf(__bfloat162float(x_row[d]) * inv_scale);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        s_xq[d] = static_cast<int8_t>(static_cast<int>(qf));
      }
    }
    __syncthreads();

    const uint4* s_xq_u4 = reinterpret_cast<const uint4*>(s_xq);
    const uint64_t* s_xq_u64 = reinterpret_cast<const uint64_t*>(s_xq);

    // 3c. Parallel 4-wavefront HSW peer scatter.
    for (int k = wf_id; k < K; k += 4) {
      const int64_t e = topk_ids[static_cast<int64_t>(t) * K + k];
      if (e < 0 || e >= total_experts) {
        if (lane == 0) dst_slots[static_cast<int64_t>(t) * K + k] = -1;
        continue;
      }
      const int dst_rank = static_cast<int>(e / E_local);
      const int local_e = static_cast<int>(e % E_local);

      int slot = 0;
      if (lane == 0) {
        slot = __hip_atomic_fetch_add(&peer_recv_count[dst_rank][local_e], 1,
                                      __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_SYSTEM);
        if (slot < cap) {
          dst_slots[static_cast<int64_t>(t) * K + k] = slot;
          peer_recv_scales[dst_rank][static_cast<int64_t>(local_e) * cap + slot] =
              scale;
        } else {
          dst_slots[static_cast<int64_t>(t) * K + k] = -1;
        }
      }
      slot = __shfl(slot, 0, 64);
      if (slot < 0 || slot >= cap) continue;

      int8_t* dst_base = peer_recv_x[dst_rank] +
                         (static_cast<int64_t>(local_e) * cap + slot) * H;
      if (use_u4) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_base);
        for (int u = lane; u < H_u4; u += 64) {
          dst_u4[u] = s_xq_u4[u];
        }
      } else {
        uint64_t* dst_u64 = reinterpret_cast<uint64_t*>(dst_base);
        for (int u = lane; u < H_u64; u += 64) {
          dst_u64[u] = s_xq_u64[u];
        }
      }
    }
    __syncthreads();
  }

  // Trailing Cross-GPU Barrier: guarantees all peer writes & recv_counts visible for W4A8.
  cross_gpu_barrier(local_epoch, local_cta_arrived, peer_barrier_flags,
                    rank, world_size);
}

// ---------------------------------------------------------------------------
// Split-Phase Dispatch PUSH Kernel (no trailing spin-wait!):
//   Same quant + 4-wavefront HSW PUSH as ipc_ll_dispatch_kernel, but the last CTA
//   signals peer_barrier_flags[p][rank] = target_ep and returns IMMEDIATELY without
//   waiting for peers. Allows single-stream overlap (e.g. shared_experts W8A8)
//   before ipc_ll_dispatch_wait_kernel completes the barrier.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
ipc_ll_dispatch_push_kernel(
    const __hip_bfloat16* __restrict__ x,          // [T, H] bf16
    const int64_t* __restrict__ topk_ids,          // [T, K] int64
    int8_t* const* __restrict__ peer_recv_x,       // [world_size] -> [E_local, cap, H] int8
    float* const* __restrict__ peer_recv_scales,   // [world_size] -> [E_local, cap] fp32
    int32_t* const* __restrict__ peer_recv_count,  // [world_size] -> [E_local] int32
    int32_t* __restrict__ dst_slots,               // [T, K] int32
    uint64_t* __restrict__ local_epoch,
    uint64_t* __restrict__ local_cta_arrived,
    uint64_t* const* __restrict__ peer_barrier_flags,
    int64_t* __restrict__ last_slot,
    int slot_id,
    int T,
    int H,
    int K,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  extern __shared__ uint8_t smem[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(smem);
  float* s_amax = reinterpret_cast<float*>(smem + ((H + 15) & ~15));

  const int tid = threadIdx.x;
  const int wf_id = tid >> 6;
  const int lane = tid & 63;

  const int prev_s = static_cast<int>(
      __hip_atomic_load(last_slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
  if (prev_s == slot_id) {
    if (blockIdx.x == 0) {
      for (int e = tid; e < E_local; e += 256) {
        peer_recv_count[rank][e] = 0;
      }
    }
    cross_gpu_barrier(local_epoch, local_cta_arrived, peer_barrier_flags,
                      rank, world_size);
  }

  const int H_u4 = H >> 4;
  const int H_u64 = H >> 3;
  const bool use_u4 = ((H & 15) == 0);
  const bool single_pass_reg = (H <= 2048);
  const int total_experts = E_local * world_size;

  for (int t = blockIdx.x; t < T; t += kFixedGrid) {
    const __hip_bfloat16* x_row = x + static_cast<int64_t>(t) * H;

    float reg_v[8];
    float local_max = 0.0f;
    if (single_pass_reg) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        if (d < H) {
          float v = __bfloat162float(x_row[d]);
          reg_v[i] = v;
          float av = fabsf(v);
          if (av > local_max) local_max = av;
        }
      }
    } else {
      for (int d = tid; d < H; d += 256) {
        float av = fabsf(__bfloat162float(x_row[d]));
        if (av > local_max) local_max = av;
      }
    }

    for (int offset = 32; offset > 0; offset >>= 1) {
      float o = __shfl_down(local_max, offset, 64);
      if (o > local_max) local_max = o;
    }
    if (lane == 0) s_amax[wf_id] = local_max;
    __syncthreads();
    if (tid == 0) {
      float m = s_amax[0];
      if (s_amax[1] > m) m = s_amax[1];
      if (s_amax[2] > m) m = s_amax[2];
      if (s_amax[3] > m) m = s_amax[3];
      float scale = (m > 1e-12f ? m : 1e-12f) / 127.0f;
      s_amax[0] = scale;
      s_amax[1] = 1.0f / scale;
    }
    __syncthreads();
    const float scale = s_amax[0];
    const float inv_scale = s_amax[1];

    if (single_pass_reg) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        if (d < H) {
          float qf = rintf(reg_v[i] * inv_scale);
          if (qf > 127.0f) qf = 127.0f;
          if (qf < -127.0f) qf = -127.0f;
          s_xq[d] = static_cast<int8_t>(static_cast<int>(qf));
        }
      }
    } else {
      for (int d = tid; d < H; d += 256) {
        float qf = rintf(__bfloat162float(x_row[d]) * inv_scale);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        s_xq[d] = static_cast<int8_t>(static_cast<int>(qf));
      }
    }
    __syncthreads();

    const uint4* s_xq_u4 = reinterpret_cast<const uint4*>(s_xq);
    const uint64_t* s_xq_u64 = reinterpret_cast<const uint64_t*>(s_xq);

    for (int k = wf_id; k < K; k += 4) {
      const int64_t e = topk_ids[static_cast<int64_t>(t) * K + k];
      if (e < 0 || e >= total_experts) {
        if (lane == 0) dst_slots[static_cast<int64_t>(t) * K + k] = -1;
        continue;
      }
      const int dst_rank = static_cast<int>(e / E_local);
      const int local_e = static_cast<int>(e % E_local);

      int slot = 0;
      if (lane == 0) {
        slot = __hip_atomic_fetch_add(&peer_recv_count[dst_rank][local_e], 1,
                                      __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_SYSTEM);
        if (slot < cap) {
          dst_slots[static_cast<int64_t>(t) * K + k] = slot;
          peer_recv_scales[dst_rank][static_cast<int64_t>(local_e) * cap + slot] =
              scale;
        } else {
          dst_slots[static_cast<int64_t>(t) * K + k] = -1;
        }
      }
      slot = __shfl(slot, 0, 64);
      if (slot < 0 || slot >= cap) continue;

      int8_t* dst_base = peer_recv_x[dst_rank] +
                         (static_cast<int64_t>(local_e) * cap + slot) * H;
      if (use_u4) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_base);
        for (int u = lane; u < H_u4; u += 64) {
          dst_u4[u] = s_xq_u4[u];
        }
      } else {
        uint64_t* dst_u64 = reinterpret_cast<uint64_t*>(dst_base);
        for (int u = lane; u < H_u64; u += 64) {
          dst_u64[u] = s_xq_u64[u];
        }
      }
    }
    __syncthreads();
  }

  // Signal-only trailing half-barrier: last CTA notifies all peers and exits immediately!
  __syncthreads();
  if (tid == 0) {
    uint64_t prev_ep = __hip_atomic_load(
        local_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t target_ep = prev_ep + 1ULL;
    __threadfence_system();
    uint64_t ticket = __hip_atomic_fetch_add(
                          local_cta_arrived, 1ULL, __ATOMIC_ACQ_REL,
                          __HIP_MEMORY_SCOPE_AGENT) +
                      1ULL;
    if (ticket == target_ep * static_cast<uint64_t>(kFixedGrid)) {
      for (int p = 0; p < world_size; ++p) {
        __hip_atomic_store(&peer_barrier_flags[p][rank], target_ep,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Split-Phase Dispatch WAIT Kernel (1 CTA, 1 thread):
//   Waits until all peers have signaled target_ep = *local_epoch + 1, then advances
//   *local_epoch = target_ep. Usually completes instantly after shared_experts!
// ---------------------------------------------------------------------------
__global__ void ipc_ll_dispatch_wait_kernel(
    uint64_t* __restrict__ local_epoch,
    uint64_t* const* __restrict__ peer_barrier_flags,
    int rank,
    int world_size) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t target_ep = __hip_atomic_load(
        local_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1ULL;
    uint64_t* my_flags = peer_barrier_flags[rank];
    for (int p = 0; p < world_size; ++p) {
      while (__hip_atomic_load(&my_flags[p], __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_SYSTEM) < target_ep) {
        // Spin wait on uncached peer flag
      }
    }
    __hip_atomic_store(local_epoch, target_ep, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// ---------------------------------------------------------------------------
// Combine Kernel v2 (Pipelined 4x Unrolled PULL + LDS ptr cache):
//   1) CTA 0 zeros own local_recv_count[slot_id] (W4A8 already finished reading it!)
//      and records *last_slot = slot_id BEFORE the barrier.
//   2) Cross-GPU Barrier (ensures all peers finished W2 GEMM AND zeroed their recv_count[slot_id]).
//   3) Each CTA caches the K peer row pointers & scaled weights in LDS once per token,
//      then 192 threads pull 4 peers in flight at a time (uint4 = 8 BF16) and accumulate in
//      exact deterministic FP32 order k=0..K-1.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void accum_u4_bf16(
    const uint4& raw,
    float w,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7) {
  const __hip_bfloat16* bf = reinterpret_cast<const __hip_bfloat16*>(&raw);
  acc0 += __bfloat162float(bf[0]) * w;
  acc1 += __bfloat162float(bf[1]) * w;
  acc2 += __bfloat162float(bf[2]) * w;
  acc3 += __bfloat162float(bf[3]) * w;
  acc4 += __bfloat162float(bf[4]) * w;
  acc5 += __bfloat162float(bf[5]) * w;
  acc6 += __bfloat162float(bf[6]) * w;
  acc7 += __bfloat162float(bf[7]) * w;
}

__global__ void __launch_bounds__(192, 2)
ipc_ll_combine_kernel(
    const __hip_bfloat16* const* __restrict__ peer_combine_in,  // [world_size] -> [E_local, cap, H] bf16
    const int64_t* __restrict__ topk_ids,                       // [T, K] int64
    const float* __restrict__ topk_weights,                     // [T, K] fp32
    const int32_t* __restrict__ dst_slots,                      // [T, K] int32
    __hip_bfloat16* __restrict__ out,                           // [T, H] bf16
    int32_t* __restrict__ local_recv_count,                     // [E_local] int32 for this slot
    uint64_t* __restrict__ local_epoch,
    uint64_t* __restrict__ local_cta_arrived,
    uint64_t* const* __restrict__ peer_barrier_flags,
    int64_t* __restrict__ last_slot,
    int slot_id,
    float post_scale,
    int T,
    int H,
    int K,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  const int tid = threadIdx.x;  // 0..191

  // Step 1a: Reset own recv_count for this slot & publish last_slot before Barrier.
  if (blockIdx.x == 0) {
    for (int e = tid; e < E_local; e += 192) {
      local_recv_count[e] = 0;
    }
    if (tid == 0) {
      __hip_atomic_store(last_slot, static_cast<int64_t>(slot_id),
                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }

  // Step 1b: Cross-GPU Barrier (all peers finished W2 GEMM AND zeroed recv_count[slot_id]).
  cross_gpu_barrier(local_epoch, local_cta_arrived, peer_barrier_flags,
                    rank, world_size);

  __shared__ const uint4* s_src_u4[kMaxFastK];
  __shared__ float s_w[kMaxFastK];

  const int H_u4 = H >> 3;      // H / 8 (192 for H=1536)
  const int total_experts = E_local * world_size;
  const bool fast_lds = (K <= kMaxFastK);

  for (int t = blockIdx.x; t < T; t += kFixedGrid) {
    const int64_t* ids_row = topk_ids + static_cast<int64_t>(t) * K;
    const float* w_row = topk_weights + static_cast<int64_t>(t) * K;
    const int32_t* slot_row = dst_slots + static_cast<int64_t>(t) * K;
    uint4* out_u4 =
        reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H);

    if (fast_lds) {
      if (tid < K) {
        const int64_t e = ids_row[tid];
        const int32_t sl = slot_row[tid];
        if (e >= 0 && e < total_experts && sl >= 0 && sl < cap) {
          const int dst_rank = static_cast<int>(e / E_local);
          const int local_e = static_cast<int>(e % E_local);
          s_src_u4[tid] = reinterpret_cast<const uint4*>(
              peer_combine_in[dst_rank] +
              (static_cast<int64_t>(local_e) * cap + sl) * H);
          s_w[tid] = w_row[tid] * post_scale;
        } else {
          s_src_u4[tid] = nullptr;
          s_w[tid] = 0.0f;
        }
      }
      __syncthreads();

      for (int col = tid; col < H_u4; col += 192) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        int k = 0;
        // 4-way pipelined P2P PULL: issues 4 independent uncached uint4 loads in flight!
        for (; k + 3 < K; k += 4) {
          const uint4* p0 = s_src_u4[k];
          const uint4* p1 = s_src_u4[k + 1];
          const uint4* p2 = s_src_u4[k + 2];
          const uint4* p3 = s_src_u4[k + 3];
          uint4 r0 = p0 ? p0[col] : make_uint4(0, 0, 0, 0);
          uint4 r1 = p1 ? p1[col] : make_uint4(0, 0, 0, 0);
          uint4 r2 = p2 ? p2[col] : make_uint4(0, 0, 0, 0);
          uint4 r3 = p3 ? p3[col] : make_uint4(0, 0, 0, 0);
          if (p0) accum_u4_bf16(r0, s_w[k], acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
          if (p1) accum_u4_bf16(r1, s_w[k + 1], acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
          if (p2) accum_u4_bf16(r2, s_w[k + 2], acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
          if (p3) accum_u4_bf16(r3, s_w[k + 3], acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
        }
        for (; k < K; ++k) {
          const uint4* p = s_src_u4[k];
          if (p) {
            uint4 r = p[col];
            accum_u4_bf16(r, s_w[k], acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
          }
        }

        uint4 res;
        __hip_bfloat16* rbf = reinterpret_cast<__hip_bfloat16*>(&res);
        rbf[0] = __float2bfloat16(acc0);
        rbf[1] = __float2bfloat16(acc1);
        rbf[2] = __float2bfloat16(acc2);
        rbf[3] = __float2bfloat16(acc3);
        rbf[4] = __float2bfloat16(acc4);
        rbf[5] = __float2bfloat16(acc5);
        rbf[6] = __float2bfloat16(acc6);
        rbf[7] = __float2bfloat16(acc7);
        out_u4[col] = res;
      }
      __syncthreads();
    } else {
      for (int col = tid; col < H_u4; col += 192) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int k = 0; k < K; ++k) {
          const int64_t e = ids_row[k];
          const int32_t sl = slot_row[k];
          if (e < 0 || e >= total_experts || sl < 0 || sl >= cap) continue;
          const float w = w_row[k] * post_scale;
          const int dst_rank = static_cast<int>(e / E_local);
          const int local_e = static_cast<int>(e % E_local);
          const uint4* src_u4 = reinterpret_cast<const uint4*>(
              peer_combine_in[dst_rank] +
              (static_cast<int64_t>(local_e) * cap + sl) * H);
          uint4 raw = src_u4[col];
          accum_u4_bf16(raw, w, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
        }
        uint4 res;
        __hip_bfloat16* rbf = reinterpret_cast<__hip_bfloat16*>(&res);
        rbf[0] = __float2bfloat16(acc0);
        rbf[1] = __float2bfloat16(acc1);
        rbf[2] = __float2bfloat16(acc2);
        rbf[3] = __float2bfloat16(acc3);
        rbf[4] = __float2bfloat16(acc4);
        rbf[5] = __float2bfloat16(acc5);
        rbf[6] = __float2bfloat16(acc6);
        rbf[7] = __float2bfloat16(acc7);
        out_u4[col] = res;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Python/PyBind wrappers
// ---------------------------------------------------------------------------

bool enable_peer_access(int world_size) {
  int cur_dev = 0;
  HCU_HIP_CHECK(hipGetDevice(&cur_dev));
  for (int p = 0; p < world_size; ++p) {
    if (p == cur_dev) continue;
    int can = 0;
    HCU_HIP_CHECK(hipDeviceCanAccessPeer(&can, cur_dev, p));
    if (!can) return false;
    hipError_t err = hipDeviceEnablePeerAccess(p, 0);
    if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
      return false;
    }
    if (err == hipErrorPeerAccessAlreadyEnabled) {
      (void)hipGetLastError();
    }
  }
  return true;
}

std::pair<torch::Tensor, py::bytes> alloc_ipc_tensor(
    std::vector<int64_t> shape,
    int64_t dtype_code,  // 0=int8, 1=int32, 2=int64, 3=fp32, 4=bf16
    bool uncached) {
  int cur_dev = 0;
  HCU_HIP_CHECK(hipGetDevice(&cur_dev));
  int64_t numel = 1;
  for (auto s : shape) numel *= s;

  at::ScalarType st;
  size_t elem_size = 1;
  switch (dtype_code) {
    case 0: st = at::kChar; elem_size = 1; break;
    case 1: st = at::kInt; elem_size = 4; break;
    case 2: st = at::kLong; elem_size = 8; break;
    case 3: st = at::kFloat; elem_size = 4; break;
    case 4: st = at::kBFloat16; elem_size = 2; break;
    default: throw std::invalid_argument("Unsupported dtype_code");
  }
  size_t nbytes = std::max<size_t>(numel * elem_size, 256);

  void* ptr = nullptr;
  if (uncached) {
    HCU_HIP_CHECK(hipExtMallocWithFlags(&ptr, nbytes, hipDeviceMallocUncached));
  } else {
    HCU_HIP_CHECK(hipMalloc(&ptr, nbytes));
  }
  HCU_HIP_CHECK(hipMemset(ptr, 0, nbytes));

  hipIpcMemHandle_t handle;
  std::memset(&handle, 0, sizeof(handle));
  HCU_HIP_CHECK(hipIpcGetMemHandle(&handle, ptr));

  auto options = torch::TensorOptions().dtype(st).device(torch::kCUDA, cur_dev);
  torch::Tensor t = torch::from_blob(
      ptr, shape,
      [](void* p) {
        if (p) (void)hipFree(p);
      },
      options);

  py::bytes handle_bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
  return {t, handle_bytes};
}

int64_t open_ipc_handle(py::bytes handle_bytes) {
  std::string s = handle_bytes;
  if (s.size() != sizeof(hipIpcMemHandle_t)) {
    throw std::invalid_argument("Invalid hipIpcMemHandle_t size");
  }
  hipIpcMemHandle_t handle;
  std::memcpy(&handle, s.data(), sizeof(handle));
  void* ptr = nullptr;
  HCU_HIP_CHECK(
      hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr_int) {
  if (ptr_int != 0) {
    (void)hipIpcCloseMemHandle(reinterpret_cast<void*>(ptr_int));
  }
}

void launch_dispatch(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor peer_recv_x_ptrs,
    torch::Tensor peer_recv_scale_ptrs,
    torch::Tensor peer_recv_count_ptrs,
    torch::Tensor dst_slots,
    torch::Tensor local_epoch,
    torch::Tensor local_cta_arrived,
    torch::Tensor peer_barrier_ptrs,
    torch::Tensor last_slot,
    int slot_id,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kLong);
  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int K = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK((H % 8) == 0, "H must be divisible by 8");
  size_t smem_bytes = ((H + 15) & ~15) + 16 * sizeof(float);
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

  hipLaunchKernelGGL(
      ipc_ll_dispatch_kernel,
      dim3(kFixedGrid), dim3(256), smem_bytes, stream,
      reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
      topk_ids.data_ptr<int64_t>(),
      reinterpret_cast<int8_t* const*>(peer_recv_x_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<float* const*>(peer_recv_scale_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<int32_t* const*>(peer_recv_count_ptrs.data_ptr<int64_t>()),
      dst_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(local_epoch.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t*>(local_cta_arrived.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t* const*>(peer_barrier_ptrs.data_ptr<int64_t>()),
      last_slot.data_ptr<int64_t>(),
      slot_id,
      T, H, K, E_local, cap, rank, world_size);
}

void launch_dispatch_push(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor peer_recv_x_ptrs,
    torch::Tensor peer_recv_scale_ptrs,
    torch::Tensor peer_recv_count_ptrs,
    torch::Tensor dst_slots,
    torch::Tensor local_epoch,
    torch::Tensor local_cta_arrived,
    torch::Tensor peer_barrier_ptrs,
    torch::Tensor last_slot,
    int slot_id,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kLong);
  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int K = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK((H % 8) == 0, "H must be divisible by 8");
  size_t smem_bytes = ((H + 15) & ~15) + 16 * sizeof(float);
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

  hipLaunchKernelGGL(
      ipc_ll_dispatch_push_kernel,
      dim3(kFixedGrid), dim3(256), smem_bytes, stream,
      reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
      topk_ids.data_ptr<int64_t>(),
      reinterpret_cast<int8_t* const*>(peer_recv_x_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<float* const*>(peer_recv_scale_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<int32_t* const*>(peer_recv_count_ptrs.data_ptr<int64_t>()),
      dst_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(local_epoch.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t*>(local_cta_arrived.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t* const*>(peer_barrier_ptrs.data_ptr<int64_t>()),
      last_slot.data_ptr<int64_t>(),
      slot_id,
      T, H, K, E_local, cap, rank, world_size);
}

void launch_dispatch_wait(
    torch::Tensor local_epoch,
    torch::Tensor peer_barrier_ptrs,
    int rank,
    int world_size) {
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  hipLaunchKernelGGL(
      ipc_ll_dispatch_wait_kernel,
      dim3(1), dim3(1), 0, stream,
      reinterpret_cast<uint64_t*>(local_epoch.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t* const*>(peer_barrier_ptrs.data_ptr<int64_t>()),
      rank, world_size);
}

void launch_combine(
    torch::Tensor peer_combine_in_ptrs,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor dst_slots,
    torch::Tensor out,
    torch::Tensor local_recv_count,
    torch::Tensor local_epoch,
    torch::Tensor local_cta_arrived,
    torch::Tensor peer_barrier_ptrs,
    torch::Tensor last_slot,
    int slot_id,
    double post_scale,
    int E_local,
    int cap,
    int rank,
    int world_size) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kLong);
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() && topk_weights.scalar_type() == at::kFloat);
  const int T = static_cast<int>(out.size(0));
  const int H = static_cast<int>(out.size(1));
  const int K = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK((H % 8) == 0, "H must be divisible by 8");
  hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

  hipLaunchKernelGGL(
      ipc_ll_combine_kernel,
      dim3(kFixedGrid), dim3(192), 0, stream,
      reinterpret_cast<const __hip_bfloat16* const*>(peer_combine_in_ptrs.data_ptr<int64_t>()),
      topk_ids.data_ptr<int64_t>(),
      topk_weights.data_ptr<float>(),
      dst_slots.data_ptr<int32_t>(),
      reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
      local_recv_count.data_ptr<int32_t>(),
      reinterpret_cast<uint64_t*>(local_epoch.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t*>(local_cta_arrived.data_ptr<int64_t>()),
      reinterpret_cast<uint64_t* const*>(peer_barrier_ptrs.data_ptr<int64_t>()),
      last_slot.data_ptr<int64_t>(),
      slot_id,
      static_cast<float>(post_scale),
      T, H, K, E_local, cap, rank, world_size);
}

}  // namespace
}  // namespace hcu_ipc_ll

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("enable_peer_access", &hcu_ipc_ll::enable_peer_access);
  m.def("alloc_ipc_tensor", &hcu_ipc_ll::alloc_ipc_tensor);
  m.def("open_ipc_handle", &hcu_ipc_ll::open_ipc_handle);
  m.def("close_ipc_handle", &hcu_ipc_ll::close_ipc_handle);
  m.def("launch_dispatch", &hcu_ipc_ll::launch_dispatch);
  m.def("launch_dispatch_push", &hcu_ipc_ll::launch_dispatch_push);
  m.def("launch_dispatch_wait", &hcu_ipc_ll::launch_dispatch_wait);
  m.def("launch_combine", &hcu_ipc_ll::launch_combine);
}
