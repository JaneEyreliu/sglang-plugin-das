// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

namespace glm_top2048 {

constexpr uint32_t SplitFloor = 32768;
constexpr uint32_t K = 2048, Capacity = 4096, Bins = 4096, Threads = 256;
SGL_DEVICE_HOST constexpr uint32_t RowWords(uint32_t split) {
  return split * Bins + 2 * Capacity + 32;
}

struct Params {
  const float* scores;
  const int32_t *lengths, *starts, *requests, *pages, *offsets;
  int32_t *out, *raw;
  uint32_t* workspace;
  int64_t stride, page_stride, page_rows, page_cols;
  uint32_t width, page_bits, split;

  SGL_DEVICE uint32_t length(uint32_t row) const {
    const int32_t n = lengths[row];
    if (page_rows && n > 0 && ((n - 1) >> page_bits) >= page_cols) __builtin_trap();
    const uint32_t start = starts ? starts[row] : 0;
    return start <= width && uint32_t(n) <= width - start ? n : 0;
  }

  SGL_DEVICE void write(uint32_t row, uint32_t slot, int32_t id) const {
    const size_t dst = size_t(row) * K + slot;
    if (raw) raw[dst] = id;
    int64_t result = id;
    if (id >= 0 && page_rows) {
      const int64_t request = requests ? int64_t(requests[row]) : int64_t(row);
      const uint32_t col = id >> page_bits;
      if (!pages || request < 0 || request >= page_rows || col >= page_cols) {
        result = -1;
      } else {
        const int32_t page = pages[request * page_stride + col];
        result = int64_t(page) * (1LL << page_bits) + (id & ((1u << page_bits) - 1));
      }
    } else if (id >= 0 && offsets) {
      result += offsets[row];
    }
    out[dst] = result >= 0 && result <= INT_MAX ? int32_t(result) : -1;
  }
};

struct Shared {
  uint32_t data[Bins], digits[256], waves[8], threshold, count;
};

SGL_DEVICE uint32_t prefix(uint32_t value, Shared& s, uint32_t& total) {
  const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
  for (uint32_t d = 1; d < warpSize; d *= 2) {
    const uint32_t v = __shfl_up(value, d);
    if (lane >= d) value += v;
  }
  if (lane == warpSize - 1) s.waves[wave] = value;
  __syncthreads();
  total = 0;
  for (uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
    if (w < wave) value += s.waves[w];
    total += s.waves[w];
  }
  __syncthreads();
  return value;
}

SGL_DEVICE void histogram(const float* x, uint32_t n, Shared& s) {
  const uint32_t t = threadIdx.x;
  for (uint32_t i = t; i < Bins; i += blockDim.x) s.data[i] = 0;
  __syncthreads();
  const uint32_t head = min(n, uint32_t((0u - (uintptr_t(x) / sizeof(float))) & 3u));
  const uint32_t end = head + (n - head) / 4 * 4;
  for (uint32_t i = t; i < head; i += blockDim.x)
    atomicAdd(s.data + (impl::extract_exact_bin(x[i]) >> 20), 1u);
  for (uint32_t i = head + 4 * t; i < end; i += 4 * blockDim.x) {
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    atomicAdd(s.data + (impl::extract_exact_bin(v.x) >> 20), 1u);
    atomicAdd(s.data + (impl::extract_exact_bin(v.y) >> 20), 1u);
    atomicAdd(s.data + (impl::extract_exact_bin(v.z) >> 20), 1u);
    atomicAdd(s.data + (impl::extract_exact_bin(v.w) >> 20), 1u);
  }
  for (uint32_t i = end + t; i < n; i += blockDim.x)
    atomicAdd(s.data + (impl::extract_exact_bin(x[i]) >> 20), 1u);
  __syncthreads();
}

SGL_DEVICE void cutoff(const uint32_t* hist, uint32_t bins, uint32_t rank, Shared& s) {
  const uint32_t step = bins / blockDim.x;
  const uint32_t hi = bins - threadIdx.x * step;
  uint32_t sum = 0, total;
  for (uint32_t i = hi - step; i < hi; ++i) sum += hist[i];
  uint32_t above = prefix(sum, s, total) - sum;
  if (above < rank && above + sum >= rank) {
    for (uint32_t i = hi; i > hi - step;) {
      above += hist[--i];
      if (above >= rank) {
        s.threshold = i;
        s.count = above;
        break;
      }
    }
  }
  __syncthreads();
}

SGL_DEVICE uint32_t compact(
    const float* x, uint32_t lo, uint32_t hi, uint32_t bin, uint32_t base,
    uint32_t* ids, uint32_t* keys, Shared& s) {
  uint32_t pos = base;
  for (uint32_t b = lo; b < hi; b += 4 * blockDim.x) {
    const uint32_t i = b + 4 * threadIdx.x;
    float4 v{};
    if (i + 3 < hi && (uintptr_t(x + i) & 15u) == 0) {
      v = *reinterpret_cast<const float4*>(x + i);
    } else if (i < hi) {
      v.x = x[i];
      if (i + 1 < hi) v.y = x[i + 1];
      if (i + 2 < hi) v.z = x[i + 2];
      if (i + 3 < hi) v.w = x[i + 3];
    }
    const uint32_t key[] = {impl::extract_exact_bin(v.x), impl::extract_exact_bin(v.y),
                            impl::extract_exact_bin(v.z), impl::extract_exact_bin(v.w)};
    uint32_t keep = 0, size;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j)
      keep += i + j < hi && (key[j] >> 20) >= bin;
    uint32_t dst = pos + prefix(keep, s, size) - keep;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if (i + j < hi && (key[j] >> 20) >= bin && dst < Capacity) {
        ids[dst] = i + j;
        if (keys) keys[dst] = key[j];
        ++dst;
      }
    }
    pos += size;
  }
  __syncthreads();
  return pos - base;
}

SGL_DEVICE void finish(
    const Params& p, uint32_t row, const float* x, uint32_t n, uint32_t count,
    const uint32_t* ids, const uint32_t* keys, Shared& s) {
  const bool fallback = count < K || count > Capacity;
  const uint32_t t = threadIdx.x;
  if (fallback) {
    count = n;
    const uint32_t first = impl::extract_exact_bin(x[0]);
    bool different = false;
    for (uint32_t i = t; i < n && !different; i += blockDim.x)
      different = impl::extract_exact_bin(x[i]) != first;
    if (!__syncthreads_or(different)) {
      for (uint32_t i = t; i < K; i += blockDim.x) p.write(row, i, i);
      return;
    }
  }
  uint32_t key = 0, mask = 0, need = K;
  if (count > K) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint32_t i = t; i < 256; i += blockDim.x) s.digits[i] = 0;
      __syncthreads();
      for (uint32_t i = t; i < count; i += blockDim.x) {
        const uint32_t v = !fallback && keys ? keys[i] : impl::extract_exact_bin(x[fallback ? i : ids[i]]);
        if ((v & mask) == key) atomicAdd(s.digits + ((v >> shift) & 255), 1u);
      }
      __syncthreads();
      cutoff(s.digits, 256, need, s);
      need -= s.count - s.digits[s.threshold];
      key |= s.threshold << shift;
      mask |= 255u << shift;
      __syncthreads();
    }
  }
  uint32_t written = 0, ties = 0;
  for (uint32_t b = 0; b < count && written < K; b += blockDim.x) {
    const uint32_t i = b + t;
    const uint32_t id = i >= count ? 0 : fallback ? i : ids[i];
    const uint32_t v = i >= count ? 0 : !fallback && keys ? keys[i] : impl::extract_exact_bin(x[id]);
    uint32_t equal, size;
    const uint32_t ordinal = ties + prefix(i < count && v == key, s, equal);
    const bool keep = i < count && (v > key || (v == key && ordinal <= need));
    const uint32_t slot = written + prefix(keep, s, size) - 1;
    if (keep) p.write(row, slot, id);
    written += size;
    ties += equal;
  }
}

__global__ __launch_bounds__(Threads) void glm_top2048_hist(Params p) {
  const uint32_t row = blockIdx.x, rank = blockIdx.y, n = p.length(row);
  if (n < SplitFloor) return;
  __shared__ Shared s;
  const uint32_t lo = uint64_t(n) * rank / p.split, hi = uint64_t(n) * (rank + 1) / p.split;
  histogram(p.scores + row * p.stride + (p.starts ? p.starts[row] : 0) + lo, hi - lo, s);
  auto* hist = p.workspace + size_t(row) * RowWords(p.split) + rank * Bins;
  for (uint32_t i = threadIdx.x; i < Bins; i += blockDim.x) hist[i] = s.data[i];
}

__global__ __launch_bounds__(Threads) void glm_top2048_compact(Params p) {
  const uint32_t row = blockIdx.x, rank = blockIdx.y, n = p.length(row);
  if (n < SplitFloor) return;
  __shared__ Shared s;
  auto* hist = p.workspace + size_t(row) * RowWords(p.split);
  auto* ids = hist + p.split * Bins;
  auto* counts = ids + 2 * Capacity;
  for (uint32_t i = threadIdx.x; i < Bins; i += blockDim.x) {
    uint32_t sum = 0;
    for (uint32_t r = 0; r < p.split; ++r) sum += hist[r * Bins + i];
    s.data[i] = sum;
  }
  __syncthreads();
  cutoff(s.data, Bins, K, s);
  uint32_t count = 0;
  if (s.count <= Capacity) {
    uint32_t partial = 0, base;
    for (uint32_t r = 0; r < rank; ++r)
      for (uint32_t i = s.threshold + threadIdx.x; i < Bins; i += blockDim.x)
        partial += hist[r * Bins + i];
    prefix(partial, s, base);
    const uint32_t lo = uint64_t(n) * rank / p.split, hi = uint64_t(n) * (rank + 1) / p.split;
    count = compact(p.scores + row * p.stride + (p.starts ? p.starts[row] : 0),
                    lo, hi, s.threshold, base, ids, ids + Capacity, s);
  } else {
    count = rank == 0 ? s.count : 0;
  }
  if (threadIdx.x == 0) counts[rank] = count;
}

__global__ __launch_bounds__(Threads) void glm_top2048_finalize(Params p) {
  const uint32_t row = blockIdx.x, n = p.length(row);
  if (n <= K) {
    for (uint32_t i = threadIdx.x; i < K; i += blockDim.x) p.write(row, i, i < n ? int32_t(i) : -1);
    return;
  }
  __shared__ Shared s;
  const auto* x = p.scores + row * p.stride + (p.starts ? p.starts[row] : 0);
  uint32_t count = 0;
  uint32_t* ids = s.data;
  uint32_t* keys = nullptr;
  if (p.split > 1 && n >= SplitFloor) {
    ids = p.workspace + size_t(row) * RowWords(p.split) + p.split * Bins;
    keys = ids + Capacity;
    for (uint32_t r = 0; r < p.split; ++r) count += keys[Capacity + r];
  } else {
    histogram(x, n, s);
    cutoff(s.data, Bins, K, s);
    count = s.count;
    if (count <= Capacity) count = compact(x, 0, n, s.threshold, 0, ids, nullptr, s);
  }
  finish(p, row, x, n, count, ids, keys, s);
}

}
